"""创新点一自研多源模型本体：Qwen3.5-4B + [SEG] 联动 + SAM-2（official/light_proxy）+ 物理适配器。"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_interpreter import (
    BaseLandslideInterpreter,
    ImageInput,
    InterpreterPrediction,
    JsonValue,
    RagContextInput,
    format_rag_prompt,
    load_rgb_array,
    load_single_channel_array,
)
from ..rag.observations import (
    ALIASES, SEGMENT, Layer, Observation, limitation, observe, read_layer, fingerprint,
)
from .losses import MaskLoss
from .physical_adapter import (
    PhysicalModalityAdapter,
    PhysicalTensorBatch,
    build_physical_feature_tensor,
    choose_group_count,
)

logger = logging.getLogger(__name__)

DEFAULT_SEG_TOKEN = "[SEG]"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ABSTAIN_STATUS_PHRASES = (
    "无法判断",
    "证据不足",
    "无法可靠判别",
    "无法可靠判定",
    "无法确认",
)
NEGATIVE_STATUS_PHRASES = (
    "未检测到滑坡",
    "未发现滑坡",
    "未见明显滑坡",
    "没有滑坡",
    "无滑坡",
)


@dataclass(kw_only=True)
class Qwen35Sam2Config:
    """自研 Qwen3.5-4B + SAM-2 + 物理适配器模型的完整结构与运行配置。"""

    qwen_model_path: str = "checkpoints/Qwen3.5-4B"
    llm_backend: str = "qwen3_5"
    sam2_backend: str = "official"
    sam2_config_name: str = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    sam2_checkpoint_path: str = "checkpoints/sam2/sam2.1_hiera_base_plus.pt"
    seg_token: str = DEFAULT_SEG_TOKEN
    sam2_image_size: int = 512
    sam2_embed_dim: int = 256
    high_res_channels: tuple[int, int] = (32, 64)
    adapter_base_channels: int = 64
    scale_mm_year: float = 10.
    maximum_mm_year: float = 200.
    num_seg_prompt_tokens: int = 2
    mask_threshold: float = 0.5
    max_new_tokens: int = 320
    max_seq_len: int = 4096
    vlm_image_edge: int = 512
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    dice_loss_weight: float = 1.0
    bce_loss_weight: float = 2.0
    device: str = "cuda"
    dtype: str = "bfloat16"
    proxy_hidden_size: int = 64
    proxy_vocab_size: int = 256


@dataclass(kw_only=True)
class TrainingForwardOutput:
    """单步前向训练输出，包含总损失、分项损失与解码掩码分数。"""

    total_loss: torch.Tensor
    lm_loss: torch.Tensor | None
    mask_loss: torch.Tensor | None
    pred_mask_logits: torch.Tensor | None
    seg_token_count: int


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    """将配置字符串转换为 PyTorch 数据类型。"""
    normalized = dtype_name.strip().lower()
    if normalized in ("bf16", "bfloat16"):
        return torch.bfloat16
    elif normalized in ("fp16", "float16"):
        return torch.float16
    elif normalized in ("fp32", "float32"):
        return torch.float32
    else:
        raise ValueError(f"不支持的数据类型: {dtype_name!r}")


def clean_model_answer(raw_text: str, seg_token: str) -> str:
    """移除定位特殊标记与思考标签，保留供用户和评测阅读的纯文本回答。"""
    after_think = raw_text.split("</think>")[-1]
    stripped = after_think.replace(seg_token, "")
    stripped = re.sub(r"<bbox>.*?</bbox>|<\|[^>]+\|>|</?think>|</?mask>", "", stripped, flags=re.S)
    return stripped.strip()


def answer_forbids_mask(raw_text: str) -> bool:
    """检查回答的判断状态是否明确声明无滑坡或证据不足拒答。"""
    after_think = raw_text.split("</think>")[-1]
    match = re.search(r"[\[【]\s*判断状态\s*[\]】]\s*[:：]?\s*([^\n]+)", after_think)
    status_line = match.group(1) if match is not None else after_think
    if any(phrase in status_line for phrase in ABSTAIN_STATUS_PHRASES):
        return True
    elif any(phrase in status_line for phrase in NEGATIVE_STATUS_PHRASES):
        return True
    else:
        return False


def rgb_array_to_sam2_tensor(
    rgb_array: np.ndarray,
    target_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """将 uint8 RGB 图像归一化并缩放为 SAM-2 输入张量 (1, 3, target_size, target_size)。"""
    rgb_writable = np.ascontiguousarray(rgb_array, dtype=np.uint8).copy()
    rgb_float = torch.from_numpy(rgb_writable).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0
    if rgb_float.shape[-2:] != (target_size, target_size):
        rgb_float = F.interpolate(
            rgb_float,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
        )
    else:
        pass
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    normalized = (rgb_float - mean) / std
    return normalized.to(device=device, dtype=dtype)


class SegTokenProjector(nn.Module):
    """将语言模型 [SEG] 末层隐状态投影为 SAM-2 sparse prompt embeddings。"""

    def __init__(
        self,
        llm_hidden_size: int,
        sam2_embed_dim: int = 256,
        num_prompt_tokens: int = 2,
    ) -> None:
        super().__init__()
        self.num_prompt_tokens = int(num_prompt_tokens)
        self.sam2_embed_dim = int(sam2_embed_dim)
        hidden_dim = max(sam2_embed_dim, min(llm_hidden_size, 1024))
        self.network = nn.Sequential(
            nn.LayerNorm(llm_hidden_size),
            nn.Linear(llm_hidden_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_prompt_tokens * sam2_embed_dim),
        )

    def forward(self, seg_hidden_states: torch.Tensor) -> torch.Tensor:
        """输入 (N_seg, llm_hidden_size)，输出 (N_seg, num_prompt_tokens, sam2_embed_dim)。"""
        projected = self.network(seg_hidden_states.to(dtype=self.network[1].weight.dtype))
        return projected.view(seg_hidden_states.shape[0], self.num_prompt_tokens, self.sam2_embed_dim)


class LightProxySam2ImageEncoder(nn.Module):
    """与 SAM-2 多尺度金字塔结构等价的轻量化图像编码器，仅用于开发期 CPU/显存冒烟。"""

    def __init__(
        self,
        high_res_channels: tuple[int, int] = (32, 64),
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        ch_s0, ch_s1 = high_res_channels
        self.stem_s0 = nn.Sequential(
            nn.Conv2d(3, ch_s0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(ch_s0), ch_s0),
            nn.GELU(),
            nn.Conv2d(ch_s0, ch_s0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(ch_s0), ch_s0),
            nn.GELU(),
        )
        self.stage_s1 = nn.Sequential(
            nn.Conv2d(ch_s0, ch_s1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(ch_s1), ch_s1),
            nn.GELU(),
        )
        self.stage_s2 = nn.Sequential(
            nn.Conv2d(ch_s1, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(embed_dim), embed_dim),
            nn.GELU(),
        )

    def forward(self, rgb_tensor: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        encoder_dtype = self.stem_s0[0].weight.dtype
        feat_s0 = self.stem_s0(rgb_tensor.to(dtype=encoder_dtype))
        feat_s1 = self.stage_s1(feat_s0)
        image_embed = self.stage_s2(feat_s1)
        return image_embed, [feat_s0, feat_s1]


class LightProxySam2MaskDecoder(nn.Module):
    """结构等价于 SAM-2 双向提示解码器与高分辨率跳跃融合头，保留 stride-4 极小目标细节。"""

    def __init__(
        self,
        high_res_channels: tuple[int, int] = (32, 64),
        embed_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        ch_s0, ch_s1 = high_res_channels
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.token_to_image_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.image_to_token_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.token_norm = nn.LayerNorm(embed_dim)
        self.image_norm = nn.LayerNorm(embed_dim)

        self.up_s1 = nn.ConvTranspose2d(embed_dim, ch_s1, kernel_size=2, stride=2)
        self.fuse_s1 = nn.Sequential(
            nn.Conv2d(ch_s1, ch_s1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(ch_s1), ch_s1),
            nn.GELU(),
        )
        self.up_s0 = nn.ConvTranspose2d(ch_s1, ch_s0, kernel_size=2, stride=2)
        self.fuse_s0 = nn.Sequential(
            nn.Conv2d(ch_s0, ch_s0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(ch_s0), ch_s0),
            nn.GELU(),
        )
        self.hyper_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, ch_s0),
        )
        self.mask_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        image_embeddings: torch.Tensor,
        high_res_features: list[torch.Tensor],
        sparse_prompt_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """输出 (N_prompt, 1, H/4, W/4) 原始掩码分数。"""
        decoder_dtype = self.up_s1.weight.dtype
        num_prompts = sparse_prompt_embeddings.shape[0]
        if image_embeddings.shape[0] == 1 and num_prompts > 1:
            img_embed = image_embeddings.expand(num_prompts, -1, -1, -1).to(dtype=decoder_dtype)
            feat_s0 = high_res_features[0].expand(num_prompts, -1, -1, -1).to(dtype=decoder_dtype)
            feat_s1 = high_res_features[1].expand(num_prompts, -1, -1, -1).to(dtype=decoder_dtype)
        else:
            img_embed = image_embeddings.to(dtype=decoder_dtype)
            feat_s0 = high_res_features[0].to(dtype=decoder_dtype)
            feat_s1 = high_res_features[1].to(dtype=decoder_dtype)

        batch_size, channels, grid_h, grid_w = img_embed.shape
        image_seq = img_embed.flatten(2).transpose(1, 2)
        mask_queries = self.mask_token.to(dtype=decoder_dtype).expand(batch_size, -1, -1)
        prompt_seq = torch.cat([mask_queries, sparse_prompt_embeddings.to(dtype=decoder_dtype)], dim=1)

        attended_tokens, _ = self.token_to_image_attn(prompt_seq, image_seq, image_seq, need_weights=False)
        refined_tokens = self.token_norm(prompt_seq + attended_tokens)
        attended_image, _ = self.image_to_token_attn(image_seq, refined_tokens, refined_tokens, need_weights=False)
        refined_image = self.image_norm(image_seq + attended_image)
        refined_grid = refined_image.transpose(1, 2).reshape(batch_size, channels, grid_h, grid_w)

        up1 = self.up_s1(refined_grid)
        if up1.shape[-2:] != feat_s1.shape[-2:]:
            up1 = F.interpolate(up1, size=feat_s1.shape[-2:], mode="bilinear", align_corners=False)
        else:
            pass
        fused_s1 = self.fuse_s1(up1 + feat_s1)

        up0 = self.up_s0(fused_s1)
        if up0.shape[-2:] != feat_s0.shape[-2:]:
            up0 = F.interpolate(up0, size=feat_s0.shape[-2:], mode="bilinear", align_corners=False)
        else:
            pass
        pixel_embeddings = self.fuse_s0(up0 + feat_s0)

        mask_weights = self.hyper_mlp(refined_tokens[:, 0, :])
        logits = torch.einsum("bc,bchw->bhw", mask_weights, pixel_embeddings) + self.mask_bias.to(dtype=decoder_dtype)
        return logits.unsqueeze(1)


class LightProxySam2Module(nn.Module):
    """封装 light_proxy 编码器与解码器，提供与 OfficialSam2Module 完全一致的方法签名。"""

    backend_name: str = "light_proxy"

    def __init__(
        self,
        high_res_channels: tuple[int, int] = (32, 64),
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.image_encoder = LightProxySam2ImageEncoder(
            high_res_channels=high_res_channels,
            embed_dim=embed_dim,
        )
        self.mask_decoder = LightProxySam2MaskDecoder(
            high_res_channels=high_res_channels,
            embed_dim=embed_dim,
        )

    def encode_image(self, rgb_tensor: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.image_encoder(rgb_tensor)

    def decode_masks(
        self,
        image_embeddings: torch.Tensor,
        high_res_features: list[torch.Tensor],
        sparse_prompt_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return self.mask_decoder(image_embeddings, high_res_features, sparse_prompt_embeddings)

    def freeze_image_encoder(self) -> None:
        for param in self.image_encoder.parameters():
            param.requires_grad_(False)

    def set_mask_decoder_trainable(self, trainable: bool) -> None:
        for param in self.mask_decoder.parameters():
            param.requires_grad_(trainable)
            if trainable:
                param.data = param.data.float()
            else:
                pass


class OfficialSam2Module(nn.Module):
    """按需加载官方 SAM-2 权重并暴露与 LightProxySam2Module 一致的多尺度接口。"""

    backend_name: str = "official"

    def __init__(
        self,
        config_name: str,
        checkpoint_path: str,
        device: str,
    ) -> None:
        super().__init__()
        try:
            from sam2.build_sam import build_sam2
        except ImportError as exc:
            raise ImportError(
                "未安装 sam2 依赖，无法加载 sam2_backend='official'。"
                "请先安装 SAM-2（如 pip install git+https://github.com/facebookresearch/sam2.git），"
                "或仅在开发期冒烟中使用 sam2_backend='light_proxy'。"
            ) from exc

        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(
                f"未找到 SAM-2 权重文件: {ckpt_file}，请下载并放置在指定路径。"
            )
        else:
            pass
        self.sam2_model = build_sam2(config_file=config_name, ckpt_path=str(ckpt_file), device=device)

    def encode_image(self, rgb_tensor: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        encoder_param = next(self.sam2_model.image_encoder.parameters())
        rgb_in = rgb_tensor.to(device=encoder_param.device, dtype=encoder_param.dtype)
        backbone_out = self.sam2_model.forward_image(rgb_in)
        num_levels = int(getattr(self.sam2_model, "num_feature_levels", 3))
        feature_maps = backbone_out["backbone_fpn"][-num_levels:]
        if bool(getattr(self.sam2_model, "use_high_res_features_in_sam", True)):
            # SAM2Base.forward_image 内部已对前两层应用 conv_s0 与 conv_s1，禁止重复投影。
            feat_s0 = feature_maps[0]
            feat_s1 = feature_maps[1]
        else:
            feat_s0 = self.sam2_model.sam_mask_decoder.conv_s0(feature_maps[0])
            feat_s1 = self.sam2_model.sam_mask_decoder.conv_s1(feature_maps[1])
        image_embed = feature_maps[-1]
        if bool(getattr(self.sam2_model, "directly_add_no_mem_embed", False)):
            no_mem = self.sam2_model.no_mem_embed.reshape(1, -1, 1, 1).to(
                device=image_embed.device,
                dtype=image_embed.dtype,
            )
            image_embed = image_embed + no_mem
        else:
            pass
        return image_embed, [feat_s0, feat_s1]

    def decode_masks(
        self,
        image_embeddings: torch.Tensor,
        high_res_features: list[torch.Tensor],
        sparse_prompt_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        num_prompts = sparse_prompt_embeddings.shape[0]
        spatial_hw = (int(image_embeddings.shape[-2]), int(image_embeddings.shape[-1]))
        # 按实际特征图网格动态生成位置编码，兼容 512 与 1024 等不同输入尺寸。
        dense_pe = self.sam2_model.sam_prompt_encoder.pe_layer(spatial_hw).unsqueeze(0).to(
            device=image_embeddings.device,
            dtype=image_embeddings.dtype,
        )
        no_mask_embed = self.sam2_model.sam_prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).to(
            device=image_embeddings.device,
            dtype=image_embeddings.dtype,
        )
        dense_prompt = no_mask_embed.expand(num_prompts, -1, spatial_hw[0], spatial_hw[1])
        repeat_image = image_embeddings.shape[0] == 1 and num_prompts > 1
        low_res_masks, _iou_preds, _sam_tokens, _obj_scores = self.sam2_model.sam_mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=dense_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings.to(dtype=image_embeddings.dtype),
            dense_prompt_embeddings=dense_prompt,
            multimask_output=False,
            repeat_image=repeat_image,
            high_res_features=[feat.to(dtype=image_embeddings.dtype) for feat in high_res_features],
        )
        return low_res_masks

    def freeze_image_encoder(self) -> None:
        # 先冻结 SAM-2 全部参数（含视频记忆分支与提示编码器），随后仅放开掩码解码器。
        for param in self.sam2_model.parameters():
            param.requires_grad_(False)

    def set_mask_decoder_trainable(self, trainable: bool) -> None:
        for name, param in self.sam2_model.sam_mask_decoder.named_parameters():
            # conv_s0 与 conv_s1 在 frozen image_encoder 的 no_grad 路径中执行，保持冻结。
            if name.startswith("conv_s0.") or name.startswith("conv_s1."):
                param.requires_grad_(False)
            else:
                param.requires_grad_(trainable)
                if trainable:
                    param.data = param.data.float()
                else:
                    pass


class LightProxyTokenizer:
    """极轻量字符级词表分词器，仅用于无外部大模型权重时的纯 CPU 冒烟测试。"""

    def __init__(self, seg_token: str = DEFAULT_SEG_TOKEN, vocab_size: int = 256) -> None:
        self.seg_token = seg_token
        self.vocab_size = max(int(vocab_size), 64)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.seg_token_id = 2
        self.token_to_id_map: dict[str, int] = {
            "<pad>": self.pad_token_id,
            "<eos>": self.eos_token_id,
            self.seg_token: self.seg_token_id,
        }
        self.id_to_token_map: dict[int, str] = {
            self.pad_token_id: "<pad>",
            self.eos_token_id: "<eos>",
            self.seg_token_id: self.seg_token,
        }

    def __len__(self) -> int:
        return self.vocab_size

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.token_to_id_map.get(token, self.seg_token_id if token == self.seg_token else 3)

    def encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        parts = text.split(self.seg_token)
        for idx, segment in enumerate(parts):
            for ch in segment:
                token_id = 4 + (ord(ch) % (self.vocab_size - 4))
                ids.append(token_id)
            if idx < len(parts) - 1:
                ids.append(self.seg_token_id)
            else:
                pass
        if not ids:
            ids.append(4)
        else:
            pass
        return ids

    def decode(self, token_ids: torch.Tensor | list[int], skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, torch.Tensor):
            id_list = [int(v) for v in token_ids.flatten().tolist()]
        else:
            id_list = [int(v) for v in token_ids]
        pieces: list[str] = []
        for token_id in id_list:
            if token_id == self.seg_token_id:
                if not skip_special_tokens:
                    pieces.append(self.seg_token)
                else:
                    pass
            elif token_id in (self.pad_token_id, self.eos_token_id):
                pass
            else:
                pieces.append("x")
        return "".join(pieces)


class LightProxyVlmBackbone(nn.Module):
    """极轻量纯 PyTorch 语言骨干桩，支持与 Qwen3.5 相同的 last_hidden_state 提取。"""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.image_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(1),
            nn.Linear(3 * 4, hidden_size),
        )
        self.layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        rgb_hint: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        if rgb_hint is not None:
            visual_bias = self.image_proj(rgb_hint.to(dtype=hidden.dtype)).unsqueeze(1)
            hidden = hidden + 0.1 * visual_bias
        else:
            pass
        seq_len = input_ids.shape[1]
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.layer(hidden, src_mask=causal_mask)
        return self.norm(hidden)


class LightProxyVlm(nn.Module):
    """纯 CPU 冒烟用轻量语言模型，仅用于验证 [SEG] 联动、LoRA 结构与梯度通路。"""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64, seg_token: str = DEFAULT_SEG_TOKEN) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.seg_token = seg_token
        self.model = LightProxyVlmBackbone(vocab_size=self.vocab_size, hidden_size=self.hidden_size)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        self.proxy_generation_mode: str = "auto"

    def forward_hidden(self, input_ids: torch.Tensor, rgb_hint: torch.Tensor | None = None) -> torch.Tensor:
        return self.model(input_ids=input_ids, rgb_hint=rgb_hint)

    def synthesize_proxy_response(self, prompt_text: str, rgb_array: np.ndarray) -> str:
        """按模式或输入图像线索生成结构化五段式响应，用于纯 CPU 冒烟验证。"""
        mode = self.proxy_generation_mode
        if mode == "auto":
            if "无法判断" in prompt_text and "严重遮挡" in prompt_text:
                mode = "abstain"
            elif float(rgb_array.std()) < 3.0:
                mode = "negative"
            else:
                mode = "positive"
        else:
            pass

        if mode == "abstain":
            return (
                "[形态部位] 图像受严重遮挡且辅助观测失相干，无法辨别滑坡边界。\n"
                "[周边环境] 周边未见明显人工设施或无法辨认。\n"
                "[证据依据] 光学有效像元不足且 InSAR 失相干。\n"
                "[判断状态] 无法判断（证据不足）\n"
                "[定位区域] 无"
            )
        elif mode == "negative":
            return (
                "[形态部位] 光学影像及地形特征平缓，未见明显滑坡体形态。\n"
                "[周边环境] 周边未见明显人工设施或无法辨认。\n"
                "[证据依据] 光学与地形特征一致显示背景坡面。\n"
                "[判断状态] 可判断：未检测到滑坡\n"
                "[定位区域] 无"
            )
        else:
            return (
                "[形态部位] 图像中央可见浅褐色裸露滑坡体，呈连续块状分布。\n"
                "[周边环境] 周边未见明显人工设施或无法辨认。\n"
                "[证据依据] 光学色调反差与 DEM 陡坡、InSAR 局部相对偏移一致。\n"
                "[判断状态] 可判断：检测到滑坡\n"
                f"[定位区域] <bbox>[250, 250, 750, 750]</bbox>{self.seg_token}"
            )


class Qwen35Sam2LandslideModel(nn.Module):
    """自研多源解译网络本体：Qwen3.5-4B + [SEG] 投影 + PhysicalModalityAdapter + SAM-2。"""

    def __init__(self, config: Qwen35Sam2Config) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = resolve_torch_dtype(config.dtype)
        self.seg_token = config.seg_token
        self.lora_injected = False

        if config.llm_backend == "qwen3_5":
            self.vlm, self.processor, self.llm_hidden_size, self.seg_token_id = self.load_qwen35_backbone(config)
        elif config.llm_backend == "light_proxy":
            self.vlm = LightProxyVlm(
                vocab_size=config.proxy_vocab_size,
                hidden_size=config.proxy_hidden_size,
                seg_token=config.seg_token,
            )
            self.processor = LightProxyTokenizer(
                seg_token=config.seg_token,
                vocab_size=config.proxy_vocab_size,
            )
            self.llm_hidden_size = config.proxy_hidden_size
            self.seg_token_id = self.processor.seg_token_id
        else:
            raise ValueError(f"不支持的 llm_backend: {config.llm_backend!r}")

        if config.sam2_backend == "official":
            self.sam2_module: OfficialSam2Module | LightProxySam2Module = OfficialSam2Module(
                config_name=config.sam2_config_name,
                checkpoint_path=config.sam2_checkpoint_path,
                device=config.device,
            )
        elif config.sam2_backend == "light_proxy":
            self.sam2_module = LightProxySam2Module(
                high_res_channels=config.high_res_channels,
                embed_dim=config.sam2_embed_dim,
            )
        else:
            raise ValueError(
                f"不支持的 sam2_backend: {config.sam2_backend!r}，可选值为 'official' 或 'light_proxy'"
            )

        self.seg_projector = SegTokenProjector(
            llm_hidden_size=self.llm_hidden_size,
            sam2_embed_dim=config.sam2_embed_dim,
            num_prompt_tokens=config.num_seg_prompt_tokens,
        )
        self.physical_adapter = PhysicalModalityAdapter(
            high_res_channels=config.high_res_channels,
            embed_dim=config.sam2_embed_dim,
            base_channels=config.adapter_base_channels,
        )
        self.mask_loss_fn = MaskLoss(
            dice_weight=config.dice_loss_weight,
            bce_weight=config.bce_loss_weight,
            chunk_size=8,
        )
        self.seg_token_embedding_delta = nn.Parameter(
            torch.zeros(self.llm_hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        base_seg_vec = self.get_vlm_input_embedding_module().weight[self.seg_token_id].detach().float().clone()
        self.register_buffer("seg_token_base_embedding", base_seg_vec, persistent=False)
        lm_head_weight = self.vlm.lm_head.weight
        self.lm_head_tied_to_input = lm_head_weight.data_ptr() == self.get_vlm_input_embedding_module().weight.data_ptr()
        base_lm_vec = lm_head_weight[self.seg_token_id].detach().float().clone()
        self.register_buffer("seg_token_base_lm_head", base_lm_vec, persistent=False)
        self.seg_embedding_applied_to_weights = False
        self.register_seg_input_embedding_hook()

    @staticmethod
    def load_qwen35_backbone(
        config: Qwen35Sam2Config,
    ) -> tuple[nn.Module, object, int, int]:
        """按需加载本地 Qwen3.5-4B 权重并扩展 [SEG] 特殊 token。"""
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        model_dir = Path(config.qwen_model_path)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"未找到 Qwen3.5-4B 权重目录: {model_dir}，请先下载或通过 --qwen-model 指定路径。"
            )
        else:
            pass

        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)
        edge_pixels = config.vlm_image_edge * config.vlm_image_edge
        if hasattr(processor, "image_processor"):
            processor.image_processor.size = {
                "shortest_edge": 256 * 256,
                "longest_edge": edge_pixels,
            }
            processor.image_processor.min_pixels = 256 * 256
            processor.image_processor.max_pixels = edge_pixels
        else:
            pass

        tokenizer = processor.tokenizer
        added_count = tokenizer.add_special_tokens({"additional_special_tokens": [config.seg_token]})
        seg_token_id = int(tokenizer.convert_tokens_to_ids(config.seg_token))

        dtype = resolve_torch_dtype(config.dtype)
        vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(model_dir),
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
        )

        current_vocab_size = int(vlm.get_input_embeddings().weight.shape[0])
        required_vocab_size = max(len(tokenizer), current_vocab_size)
        if required_vocab_size > current_vocab_size:
            vlm.resize_token_embeddings(required_vocab_size)
        else:
            pass
        if added_count > 0:
            # 用中文语义相关词嵌入均值初始化新增 [SEG] 向量，提升 Stage 1 冻结特征对齐质量。
            with torch.no_grad():
                anchor_ids = tokenizer.encode("滑坡区域分割定位", add_special_tokens=False)
                emb_weight = vlm.get_input_embeddings().weight
                if anchor_ids:
                    valid_ids = [idx for idx in anchor_ids if idx < emb_weight.shape[0]]
                    if valid_ids:
                        emb_weight[seg_token_id].copy_(emb_weight[valid_ids].mean(dim=0))
                    else:
                        pass
                else:
                    pass
        else:
            pass

        text_cfg = getattr(vlm.config, "text_config", vlm.config)
        llm_hidden_size = int(getattr(text_cfg, "hidden_size", 2560))
        return vlm, processor, llm_hidden_size, seg_token_id

    def get_vlm_input_embedding_module(self) -> nn.Embedding:
        """统一获取 Qwen3.5 或 light_proxy 的词嵌入层，便于同步新增 [SEG] 向量。"""
        if self.config.llm_backend == "qwen3_5":
            embed_module = self.vlm.get_input_embeddings()
            assert isinstance(embed_module, nn.Embedding)
            return embed_module
        else:
            assert isinstance(self.vlm, LightProxyVlm)
            return self.vlm.model.embed_tokens

    def register_seg_input_embedding_hook(self) -> None:
        """训练期仅在 [SEG] 输入位置叠加 2560 维可训练增量，避免解冻整张词表膨胀显存。"""
        embed_module = self.get_vlm_input_embedding_module()

        def apply_seg_delta_hook(
            _module: nn.Module,
            inputs: tuple[object, ...],
            output: torch.Tensor,
        ) -> torch.Tensor:
            if not self.training or not self.seg_token_embedding_delta.requires_grad:
                return output
            else:
                token_ids = inputs[0]
                assert isinstance(token_ids, torch.Tensor)
                seg_mask = token_ids == self.seg_token_id
                if not bool(seg_mask.any().item()):
                    return output
                else:
                    delta = self.seg_token_embedding_delta.to(device=output.device, dtype=output.dtype)
                    return output + seg_mask.unsqueeze(-1).to(dtype=output.dtype) * delta

        embed_module.register_forward_hook(apply_seg_delta_hook)

    def sync_seg_token_embedding(self, apply_delta: bool) -> None:
        """推理前将 [SEG] 增量写回词表使 generate 原生生效，切回训练前恢复基准值避免重复叠加。"""
        embed_weight = self.get_vlm_input_embedding_module().weight
        base_in = self.seg_token_base_embedding.to(device=embed_weight.device, dtype=torch.float32)
        delta_vec = self.seg_token_embedding_delta.detach().to(device=embed_weight.device, dtype=torch.float32)
        with torch.no_grad():
            if apply_delta:
                embed_weight[self.seg_token_id].copy_((base_in + delta_vec).to(dtype=embed_weight.dtype))
                if not self.lm_head_tied_to_input:
                    lm_weight = self.vlm.lm_head.weight
                    base_lm = self.seg_token_base_lm_head.to(device=lm_weight.device, dtype=torch.float32)
                    lm_weight[self.seg_token_id].copy_((base_lm + delta_vec).to(dtype=lm_weight.dtype))
                else:
                    pass
                self.seg_embedding_applied_to_weights = True
            else:
                embed_weight[self.seg_token_id].copy_(base_in.to(dtype=embed_weight.dtype))
                if not self.lm_head_tied_to_input:
                    lm_weight = self.vlm.lm_head.weight
                    base_lm = self.seg_token_base_lm_head.to(device=lm_weight.device, dtype=torch.float32)
                    lm_weight[self.seg_token_id].copy_(base_lm.to(dtype=lm_weight.dtype))
                else:
                    pass
                self.seg_embedding_applied_to_weights = False

    def train(self, mode: bool = True) -> "Qwen35Sam2LandslideModel":
        super().train(mode)
        self.sync_seg_token_embedding(apply_delta=not mode)
        return self

    def move_modules_to_device(self, device: torch.device | str) -> None:
        """将模型全部子模块迁移至目标设备，保持可训练解码分支在 FP32。"""
        target_device = torch.device(device)
        if self.config.llm_backend == "qwen3_5":
            self.vlm.to(device=target_device)
        else:
            self.vlm.to(device=target_device, dtype=torch.float32)
        self.sam2_module.to(device=target_device)
        self.seg_projector.to(device=target_device, dtype=torch.float32)
        self.physical_adapter.to(device=target_device, dtype=torch.float32)
        self.seg_token_embedding_delta.data = self.seg_token_embedding_delta.data.to(
            device=target_device, dtype=torch.float32
        )
        self.seg_token_base_embedding = self.seg_token_base_embedding.to(device=target_device)
        self.seg_token_base_lm_head = self.seg_token_base_lm_head.to(device=target_device)

    def inject_language_lora(self) -> None:
        """为 Qwen3.5 语言层注入低秩 LoRA 适配器（仅在 Stage 2 启用）。"""
        if self.lora_injected:
            return
        else:
            pass
        if self.config.llm_backend == "qwen3_5":
            from peft import LoraConfig, inject_adapter_in_model

            target_names = [
                name
                for name, module in self.vlm.named_modules()
                if name.startswith("model.language_model.layers.") and isinstance(module, nn.Linear)
            ]
            if not target_names:
                raise RuntimeError("未在 Qwen3.5 语言层中定位到可注入 LoRA 的线性层")
            else:
                pass
            lora_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=target_names,
            )
            self.vlm = inject_adapter_in_model(lora_config, self.vlm)
            self.lora_injected = True
            logger.info(
                f"已向 Qwen3.5 语言层注入 LoRA: layers={len(target_names)}, "
                f"rank={self.config.lora_rank}, alpha={self.config.lora_alpha}"
            )
        else:
            # light_proxy 桩直接放开语言层参数模拟 Stage 2 联合微调。
            self.lora_injected = True

    def configure_training_stage(self, stage: int, gradient_checkpointing: bool = True) -> None:
        """按阶段冻结与解冻参数：Stage 1 仅训投影与解码器，Stage 2 叠加辅助分支和语言 LoRA。"""
        if stage not in (1, 2):
            raise ValueError(f"训练阶段必须为 1 或 2，实际为 {stage}")
        else:
            pass

        for param in self.vlm.parameters():
            param.requires_grad_(False)
        self.sam2_module.freeze_image_encoder()
        self.sam2_module.set_mask_decoder_trainable(True)

        for param in self.physical_adapter.parameters():
            param.requires_grad_(stage == 2)
            param.data = param.data.float()
        for param in self.seg_projector.parameters():
            param.requires_grad_(True)
            param.data = param.data.float()

        if stage == 2:
            self.inject_language_lora()
            self.seg_token_embedding_delta.requires_grad_(True)
            self.seg_token_embedding_delta.data = self.seg_token_embedding_delta.data.float()
            if self.config.llm_backend == "qwen3_5":
                for name, param in self.vlm.named_parameters():
                    if "lora_" in name:
                        param.requires_grad_(True)
                        param.data = param.data.float()
                    else:
                        param.requires_grad_(False)
                if gradient_checkpointing and hasattr(self.vlm, "gradient_checkpointing_enable"):
                    self.vlm.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                    self.vlm.config.use_cache = False
                else:
                    pass
            else:
                for param in self.vlm.parameters():
                    param.requires_grad_(True)
        else:
            self.seg_token_embedding_delta.requires_grad_(False)
            if self.config.llm_backend == "qwen3_5" and hasattr(self.vlm, "config"):
                self.vlm.config.use_cache = False
            else:
                pass

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """仅导出当前可训练参数字典，避免重复保存 4B 冻结主干权重。"""
        return {
            name: param.detach().cpu()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    def load_trainable_state_dict(self, state_dict: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
        """按非严格模式加载 Stage 1 / Stage 2 可训练权重检查点，并同步 [SEG] 嵌入。"""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        trainable_names = {name for name, param in self.named_parameters() if param.requires_grad}
        missing_trainable = [name for name in missing if name in trainable_names]
        self.sync_seg_token_embedding(apply_delta=not self.training)
        return missing_trainable, list(unexpected)

    def parameter_summary(self) -> dict[str, int]:
        """统计各子模块与可训练参数量，供交接报告与显存审计使用。"""
        total_params = sum(param.numel() for param in self.parameters())
        trainable_params = sum(param.numel() for param in self.parameters() if param.requires_grad)
        adapter_params = sum(param.numel() for param in self.physical_adapter.parameters())
        projector_params = sum(param.numel() for param in self.seg_projector.parameters())
        if isinstance(self.sam2_module, LightProxySam2Module):
            decoder_params = sum(param.numel() for param in self.sam2_module.mask_decoder.parameters())
            sam2_encoder_params = sum(param.numel() for param in self.sam2_module.image_encoder.parameters())
        else:
            decoder_params = sum(
                param.numel() for param in self.sam2_module.sam2_model.sam_mask_decoder.parameters()
            )
            sam2_encoder_params = sum(
                param.numel() for param in self.sam2_module.sam2_model.image_encoder.parameters()
            )
        lora_params = sum(
            param.numel() for name, param in self.vlm.named_parameters() if "lora_" in name
        )
        return {
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "physical_adapter_parameters": int(adapter_params),
            "seg_projector_parameters": int(projector_params),
            "sam2_mask_decoder_parameters": int(decoder_params),
            "sam2_image_encoder_parameters": int(sam2_encoder_params),
            "lora_parameters": int(lora_params),
            "seg_embedding_delta_parameters": int(self.seg_token_embedding_delta.numel()),
        }

    def decode_from_seg_hidden(
        self,
        rgb_sam2_tensor: torch.Tensor,
        seg_hidden_states: torch.Tensor,
        physical_batch: PhysicalTensorBatch | None,
    ) -> torch.Tensor:
        """从 RGB、物理特征与 [SEG] 隐状态执行特征级多源对齐并解码分割 logits。"""
        with torch.no_grad():
            image_embed, high_res_feats = self.sam2_module.encode_image(rgb_sam2_tensor)
        image_embed = image_embed.detach().float()
        high_res_float = [feat.detach().float() for feat in high_res_feats]
        mod_embed, mod_high_res = self.physical_adapter.modulate_features(
            image_embeddings=image_embed,
            high_res_features=high_res_float,
            physical_batch=physical_batch,
        )
        sparse_prompts = self.seg_projector(seg_hidden_states.float())
        return self.sam2_module.decode_masks(
            image_embeddings=mod_embed,
            high_res_features=mod_high_res,
            sparse_prompt_embeddings=sparse_prompts,
        )

    def compute_sparse_lm_loss(
        self,
        last_hidden_state: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """仅对非 -100 的监督回复 token 投影词表并计算交叉熵，大幅降低 24 GB 显存峰值。"""
        shift_hidden = last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        if not bool(valid_mask.any().item()):
            return shift_hidden.sum() * 0.0
        else:
            selected_hidden = shift_hidden[valid_mask]
            selected_labels = shift_labels[valid_mask]
            lm_head = self.vlm.lm_head
            logits = lm_head(selected_hidden.to(dtype=lm_head.weight.dtype)).float()
            if self.seg_token_embedding_delta.requires_grad:
                # 仅在 [SEG] 词位叠加可训练增量投影，使语言输出端学会清晰区分 [SEG] 与正文。
                seg_delta_logits = torch.matmul(
                    selected_hidden.float(),
                    self.seg_token_embedding_delta.to(device=logits.device, dtype=torch.float32),
                )
                logits = logits.clone()
                logits[:, self.seg_token_id] = logits[:, self.seg_token_id] + seg_delta_logits
            else:
                pass
            return F.cross_entropy(logits, selected_labels.long(), reduction="mean")

    def forward_train(
        self,
        vlm_inputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
        rgb_sam2_tensor: torch.Tensor,
        physical_batch: PhysicalTensorBatch | None,
        mask_target: torch.Tensor | None,
        mask_valid: torch.Tensor | None,
        stage: int,
        lm_loss_weight: float = 1.0,
        mask_loss_weight: float = 1.0,
    ) -> TrainingForwardOutput:
        """单样本前向训练，兼容正样本分割与负样本/拒答纯语言监督。"""
        input_ids = vlm_inputs["input_ids"]
        if stage == 1:
            physical_batch = None
            with torch.no_grad():
                last_hidden = self.extract_vlm_hidden_states(vlm_inputs, rgb_sam2_tensor)
            lm_loss: torch.Tensor | None = None
        else:
            last_hidden = self.extract_vlm_hidden_states(vlm_inputs, rgb_sam2_tensor)
            if lm_loss_weight > 0.0:
                lm_loss = self.compute_sparse_lm_loss(last_hidden, labels) * lm_loss_weight
            else:
                lm_loss = None

        seg_positions = (input_ids[0] == self.seg_token_id).nonzero(as_tuple=False).flatten()
        # 仅取回复段中的 [SEG] 位置，避免误捕获提示词模板里示范用的 [SEG]。
        assistant_seg_positions = [
            int(pos.item()) for pos in seg_positions if int(labels[0, int(pos.item())].item()) != -100
        ]

        mask_loss: torch.Tensor | None = None
        pred_logits: torch.Tensor | None = None
        if assistant_seg_positions and mask_target is not None:
            pos_index = torch.tensor(assistant_seg_positions, device=last_hidden.device, dtype=torch.long)
            seg_hidden = last_hidden[0, pos_index, :]
            pred_logits = self.decode_from_seg_hidden(
                rgb_sam2_tensor=rgb_sam2_tensor,
                seg_hidden_states=seg_hidden,
                physical_batch=physical_batch,
            )
            merged_logits = pred_logits.amax(dim=0, keepdim=True)
            resized_logits = F.interpolate(
                merged_logits.float(),
                size=mask_target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            mask_loss = self.mask_loss_fn(resized_logits, mask_target, mask_valid) * mask_loss_weight
        else:
            pass

        if lm_loss is not None and mask_loss is not None:
            total_loss = lm_loss + mask_loss
        elif mask_loss is not None:
            total_loss = mask_loss
        elif lm_loss is not None:
            total_loss = lm_loss
        else:
            total_loss = last_hidden.sum() * 0.0

        return TrainingForwardOutput(
            total_loss=total_loss,
            lm_loss=lm_loss,
            mask_loss=mask_loss,
            pred_mask_logits=pred_logits,
            seg_token_count=len(assistant_seg_positions),
        )

    def extract_vlm_hidden_states(
        self,
        vlm_inputs: dict[str, torch.Tensor],
        rgb_sam2_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """获取语言模型末层隐状态；不物化完整词表 logits 以节省显存。"""
        if self.config.llm_backend == "qwen3_5":
            outputs = self.vlm.model(**vlm_inputs, use_cache=False, return_dict=True)
            return outputs.last_hidden_state
        else:
            assert isinstance(self.vlm, LightProxyVlm)
            return self.vlm.forward_hidden(vlm_inputs["input_ids"], rgb_hint=rgb_sam2_tensor)


PHYSICAL_VERSION = "optical-gate-v2"


def make_observation(rgb,dem=None,insar=None,aux_modalities=None,spacing=None) -> Observation:
    if isinstance(rgb, Layer):
        optical = rgb
    elif isinstance(rgb,(str,Path)) and Path(rgb).suffix.lower() in (".tif",".tiff"):
        optical = read_layer(rgb)
        optical.values = load_rgb_array(optical.values)
    else:
        values = load_rgb_array(rgb)
        mask = np.ones(values.shape[:2],bool)
        if isinstance(rgb,np.ndarray) and rgb.shape == values.shape:
            mask &= np.isfinite(rgb).all(-1)
        optical = Layer(values=values,valid_mask=mask)
    layers = {"RGB":optical}
    for key,source in {"DEM":dem,"InSAR":insar,**(aux_modalities or {})}.items():
        if source is None:
            continue
        name = ALIASES.get(key.lower(),key)
        if name == "RGB" or name in layers:
            raise ValueError(f"重复图层 {name}")
        if name not in ("DEM","InSAR","IR","RGB_pre","roads"):
            layers[name] = optical  # 仅登记被忽略的名称，不解引用未知文件
        elif isinstance(source,Layer):
            layers[name] = source
        elif isinstance(source,(str,Path)):
            layers[name] = read_layer(source)
        else:
            value = np.asarray(source) if name in ("IR","RGB_pre") else load_single_channel_array(source)
            layers[name] = Layer(values=value,valid_mask=np.ones(value.shape[:2],bool))
    basis = np.diag([spacing[0],-spacing[1]]) if spacing else None
    return observe(layers,basis=basis)


def condition_mask(mask, state, prompt):
    """只选择满足条件的预测连通域，距离用域内最近点，速率用域内均值。"""
    from scipy.ndimage import label
    components,n = label(mask)
    tests = []
    for name,pattern in (("roads",r"道路.{0,5}?(小于|大于|低于|超过|<|>)\s*([\d.]+)\s*米"),
                         ("InSAR",r"(?:速率|形变).{0,5}?(小于|大于|低于|超过|<|>)\s*(-?[\d.]+)\s*(?:mm/yr|毫米/年)"),
                         ("DEM",r"坡度.{0,3}?(小于|大于|低于|超过|<|>)\s*([\d.]+)\s*[度°]")):
        match = re.search(pattern,prompt,re.I)
        if not match:
            if re.search(
                {"roads":"道路","InSAR":"形变|速率","DEM":"坡度"}[name],prompt):
                return np.zeros_like(mask),"无法量测此条件"
            continue
        tests.append((name,match[1],float(match[2])))
    if not tests:
        return np.zeros_like(mask),"不支持此条件"
    chosen = np.zeros_like(mask)
    for i in range(1,n+1):
        region = components==i
        facts = observe(state.layers,region,basis=state.basis).stats
        for name,op,limit in tests:
            value = facts.get({"roads":"nearest_road_m","InSAR":"mean_los_mm_yr","DEM":"mean_slope_deg"}[name])
            if value is None or not (value<limit if op in ("小于","低于","<") else value>limit):
                break
        else:
            chosen |= region
    return chosen,None


def evidence_prompt(state, prompt, retriever=None, query=None):
    """只使用当前有效层重建上下文。检索端只接收查询身份、范围和初判。"""
    result = None
    if retriever is not None:
        allowed = {"query_id","query_source_id","query_footprint","query_event","query_dhash","query_phash",
                   "preliminary_probability","auxiliary_probability","matched_calibration","adaptive_trigger",
                   "query_optical_sha256","query_image_sha256","query_visual","excluded_ids","top_k_rules","top_k_cases"}
        from ..rag.case_store import extract_visual_descriptor
        query = dict(query or {})
        rgb = state.layers["RGB"]
        query["query_visual"] = extract_visual_descriptor([np.where(rgb.valid_mask[...,None],rgb.values,0).astype("uint8")])
        result = retriever.retrieve(state.stats,[],use_rule_rag=True,use_case_rag=True,
            available_modalities=tuple(state.layers),quantitative=state.quantitative,supplied=state.supplied,
            question=prompt.removeprefix(SEGMENT),**{k:v for k,v in (query or {}).items() if k in allowed})
    text,meta = format_rag_prompt(result,prompt=prompt,seg_token="[SEG]")
    if state.stats["optical_occluded"]:
        text+="\n光学观测严重遮挡，无法判断时说明原因。"
    if len(state.layers)>1:
        text += "\n本次观测（仅用于相应区域）" + state.summary
    meta.update(prompt_sha256=fingerprint(text),trace=result.trace if result else {},
                citations=([v["rule_id"] for v in result.rules]+[v["case_id"] for v in result.cases]) if result else [])
    return text,meta


class Qwen35Sam2Interpreter(BaseLandslideInterpreter):
    """自研 Qwen3.5-4B + SAM-2 + PhysicalModalityAdapter 统一解译器实现。"""

    def __init__(
        self,
        config: Qwen35Sam2Config | None = None,
        checkpoint: str | Path | None = None,
        lazy_load: bool = True,
        model_name: str = "qwen35_sam2",
        qwen_model_path: str | None = None,
        llm_backend: str | None = None,
        sam2_backend: str | None = None,
        sam2_config_name: str | None = None,
        sam2_checkpoint_path: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        pixel_resolution_meters: tuple[float, float] | None = None,
        preloaded_model: Qwen35Sam2LandslideModel | None = None,
    ) -> None:
        base_config = config if config is not None else Qwen35Sam2Config()
        self.config = Qwen35Sam2Config(
            qwen_model_path=qwen_model_path if qwen_model_path is not None else base_config.qwen_model_path,
            llm_backend=llm_backend if llm_backend is not None else base_config.llm_backend,
            sam2_backend=sam2_backend if sam2_backend is not None else base_config.sam2_backend,
            sam2_config_name=sam2_config_name if sam2_config_name is not None else base_config.sam2_config_name,
            sam2_checkpoint_path=(
                sam2_checkpoint_path if sam2_checkpoint_path is not None else base_config.sam2_checkpoint_path
            ),
            seg_token=base_config.seg_token,
            sam2_image_size=base_config.sam2_image_size,
            sam2_embed_dim=base_config.sam2_embed_dim,
            high_res_channels=base_config.high_res_channels,
            adapter_base_channels=base_config.adapter_base_channels,
            scale_mm_year=base_config.scale_mm_year, maximum_mm_year=base_config.maximum_mm_year,
            num_seg_prompt_tokens=base_config.num_seg_prompt_tokens,
            mask_threshold=base_config.mask_threshold,
            max_new_tokens=base_config.max_new_tokens,
            max_seq_len=base_config.max_seq_len,
            vlm_image_edge=base_config.vlm_image_edge,
            lora_rank=base_config.lora_rank,
            lora_alpha=base_config.lora_alpha,
            lora_dropout=base_config.lora_dropout,
            dice_loss_weight=base_config.dice_loss_weight,
            bce_loss_weight=base_config.bce_loss_weight,
            device=device if device is not None else base_config.device,
            dtype=dtype if dtype is not None else base_config.dtype,
            proxy_hidden_size=base_config.proxy_hidden_size,
            proxy_vocab_size=base_config.proxy_vocab_size,
        )
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.model_name = model_name
        self.weight_status = "preloaded" if preloaded_model else "untrained"
        self.pixel_resolution_meters = pixel_resolution_meters
        self.model: Qwen35Sam2LandslideModel | None = preloaded_model
        if not lazy_load and self.model is None:
            self.load_model()
        else:
            pass

    def load_model(self) -> Qwen35Sam2LandslideModel:
        """按需初始化网络本体并加载可选的 Stage 1 / Stage 2 可训练权重。"""
        if self.model is not None:
            return self.model
        else:
            if self.config.sam2_backend == "light_proxy" or self.config.llm_backend == "light_proxy":
                logger.warning(
                    "当前使用 light_proxy 后端，仅限开发期 CPU/显存冒烟测试，严禁用于正式指标宣称。"
                )
            else:
                pass
            model = Qwen35Sam2LandslideModel(self.config)
            if self.checkpoint is not None:
                if not self.checkpoint.exists():
                    raise FileNotFoundError(f"未找到自研模型权重文件: {self.checkpoint}")
                else:
                    pass
                state = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
                trainable = state.get("trainable", state)
                if any("lora_" in key for key in trainable.keys()):
                    model.inject_language_lora()
                else:
                    pass
                revised = state.get("physical_version") == PHYSICAL_VERSION
                stage = int(state.get("stage",2 if any("lora_" in k for k in trainable) else 1))
                if not revised:
                    logger.warning("历史权重，仅复用语言及分割参数，忽略整个旧物理编码器，新插件未经训练")
                    trainable = {k:v for k,v in trainable.items() if not k.startswith("physical_adapter.")}
                model.configure_training_stage(stage,gradient_checkpointing=False)
                expected={k for k,param in model.named_parameters() if param.requires_grad}
                if not set(trainable)<=expected:
                    raise ValueError("权重含非本阶段可训练参数")
                missing,unexpected = model.load_trainable_state_dict(trainable)
                required = [k for k in missing if revised or not k.startswith("physical_adapter.")]
                if required or unexpected:
                    raise ValueError(f"权重不兼容，缺项 {required[:4]}，多余 {unexpected[:4]}")
                self.weight_status = ("v2_stage"+str(stage) if revised else "historical_transfer_untrained_adapter")
            else:
                pass
            model.move_modules_to_device(self.config.device)
            model.eval()
            self.model = model
            return model

    def predict(
        self,
        rgb: ImageInput,
        dem: ImageInput | None = None,
        insar: ImageInput | None = None,
        rag_context: RagContextInput = None,
        prompt: str = "",
        *,
        aux_modalities: dict | None = None,
        observation: Observation | None = None,
        task: str | None = None,
        retriever=None,
        query: dict | None = None,
    ) -> InterpreterPrediction:
        start_seconds = time.monotonic()
        model = self.load_model()
        state = observation or make_observation(rgb,dem,insar,aux_modalities,self.pixel_resolution_meters)
        optical = state.layers["RGB"]
        rgb_array = np.where(optical.valid_mask[...,None],optical.values,0).astype(np.uint8)
        orig_height, orig_width = rgb_array.shape[:2]
        prompt = prompt or SEGMENT
        if task is None:
            task = ("T3" if re.search("条件|小于|大于|超过",prompt) else "T5" if "报告" in prompt else
                    "T2" if re.search("分割|标记|定位|SEG|勾画",prompt) else
                    "T1" if re.search("是否|能否|有无",prompt) else "T4")
        issues = state.issues(prompt.removeprefix(SEGMENT))
        base = SEGMENT if task=="T2" and prompt.startswith(SEGMENT) else prompt
        # 将可见性判断单独交给训练过的结构化提问。量值和拒答仍逐项取自同一观测。
        # T1、T4、T5 即使生成了定位标记也不调用掩膜解码器。
        optical_part = bool(
            task in ("T1", "T4", "T5") and "RGB" not in issues
            and (re.search(r"(能否看出|是否存在|有无|看得到|可见形态|能否识别).*滑坡|滑坡.{0,5}形态", prompt)
                 or task == "T5" and "滑坡" in prompt)
        )
        if optical_part:
            base = SEGMENT
        if task in ("T2","T3") and "[SEG]" not in base:
            base += "\n"+SEGMENT
        query=dict(query or {})
        preliminary=None
        if (retriever is not None and retriever.case_store and retriever.case_store.cases and task in ("T2","T3")
                and "preliminary_probability" not in query and not state.stats["optical_occluded"]):
            # 独立的无检索初判。概率来自同区域的分割头，未校准，不从最终文字倒推。
            initial=self.predict(rgb,prompt=prompt,observation=state,task=task)
            region=initial.mask & optical.valid_mask
            if region.any():
                query["preliminary_probability"]=float(initial.prob_map[region].mean())
            preliminary=dict(source="分割概率，未校准",seconds=initial.seconds,
                             probability=query.get("preliminary_probability"))
        composed_prompt,prompt_meta = evidence_prompt(state,base,retriever,query)
        if preliminary:
            prompt_meta["preliminary"]=preliminary
        # 保持历史位置参数。只有旧式直接调用可接收经检索接口过滤的结果，升级入口始终重算。
        from ..rag.retriever import RetrievalResult
        if (isinstance(rag_context,RetrievalResult) and observation is None and aux_modalities is None
                and retriever is None and set(rag_context.active_modalities)==set(state.layers)
                and not issues and all(set(x.get("required_modalities",()))<=set(state.layers)
                    and set(x.get("quantitative",()))<=state.quantitative
                    and (not x.get("trigger_conditions") or set(x["trigger_conditions"])<=set(state.stats))
                    for x in rag_context.rules+rag_context.cases)):
            composed_prompt,prompt_meta = format_rag_prompt(rag_context,prompt=base,seg_token=self.config.seg_token)
            composed_prompt += "\n"+state.summary
        elif rag_context is not None:
            prompt_meta["discarded_legacy_context"] = True
        prompt_meta["optical_subquestion"] = optical_part
        prompt_meta["question_sha256"] = fingerprint([task, prompt])
        target_device = torch.device(self.config.device)
        rgb_sam2_tensor = rgb_array_to_sam2_tensor(
            rgb_array=rgb_array,
            target_size=self.config.sam2_image_size,
            device=target_device,
            dtype=torch.float32,
        )
        model.physical_adapter.last_gates = {}
        physical_batch = None
        if set(state.layers) - {"RGB","roads"}:
            physical_batch = build_physical_feature_tensor(
                self.config.sam2_image_size,self.config.sam2_image_size,device=target_device,observation=state,
                scale_mm_year=self.config.scale_mm_year,maximum_mm_year=self.config.maximum_mm_year)

        with torch.inference_mode():
            if self.config.llm_backend == "qwen3_5":
                raw_answer, seg_hidden, prompt_tokens, generated_tokens = self.run_qwen35_generation(
                    model=model,
                    rgb_array=rgb_array,
                    prompt_text=composed_prompt,
                    device=target_device,
                )
            else:
                raw_answer, seg_hidden, prompt_tokens, generated_tokens = self.run_proxy_generation(
                    model=model,
                    rgb_array=rgb_array,
                    rgb_sam2_tensor=rgb_sam2_tensor,
                    prompt_text=composed_prompt,
                    device=target_device,
                )

            forbids_mask = (answer_forbids_mask(raw_answer) or task not in ("T2","T3")
                            or "RGB" in issues or (task=="T3" and bool(issues)))
            if seg_hidden is None or seg_hidden.shape[0] == 0 or forbids_mask:
                prob_map = np.zeros((orig_height, orig_width), dtype=np.float32)
                mask_bool = np.zeros((orig_height, orig_width), dtype=np.bool_)
                mask_count = 0
            else:
                mask_logits = model.decode_from_seg_hidden(
                    rgb_sam2_tensor=rgb_sam2_tensor,
                    seg_hidden_states=seg_hidden,
                    physical_batch=physical_batch,
                )
                merged_probs = mask_logits.sigmoid().amax(dim=0, keepdim=True)
                resized_probs = F.interpolate(
                    merged_probs.float(),
                    size=(orig_height, orig_width),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                prob_map = np.clip(resized_probs.detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
                mask_bool = (prob_map >= self.config.mask_threshold).astype(np.bool_)
                mask_count = int(seg_hidden.shape[0])

        prob_map[~optical.valid_mask] = 0
        mask_bool &= optical.valid_mask
        unsupported = None
        if task=="T3" and not forbids_mask:
            mask_bool,unsupported = condition_mask(mask_bool,state,prompt)
            prob_map[~mask_bool] = 0
        if not mask_bool.any():
            mask_count=0
        region = observe(state.layers,mask_bool,basis=state.basis) if mask_bool.any() else state
        cleaned_answer = clean_model_answer(raw_answer,self.config.seg_token)
        if observation is not None or aux_modalities is not None or issues or task!="T2":
            # 历史模型会生成无来源的面积、量值或案例。只呈现可见描述，数值由当前区域计算。
            lines = (s.strip() for s in cleaned_answer.splitlines())
            kept = [s for s in lines if s and not re.search(
                "定位区域|bbox|形变|速率|沉降|活动|海拔|坡度|坡向|高程|距离|米|道路|°|%|InSAR|DEM|案例|规则|成因|降雨",s,re.I)]
            if (task=="T4" and issues and not re.search("滑坡|形态|能否|看出",prompt)
                    or "RGB" in issues or task=="T3" and (issues or unsupported)):
                kept = []
            if task=="T3" and not issues and not unsupported:
                kept = [f"按条件筛选后的预测区共 {int(mask_bool.sum())} 个像素。"]
            if len(region.layers)>1 and task in ("T1","T2","T4","T5"):
                kept.append(region.summary)
            if "坡向" in prompt and "downslope_aspect_deg" in region.stats:
                kept.append(f"下坡方向 {region.stats['downslope_aspect_deg']:.1f}°（从北顺时针）。")
            if unsupported:
                kept.append(unsupported)
            kept.extend(limitation(k,v,state.supplied) for k,v in issues.items())
            if task=="T5" and prompt_meta.get("citations"):
                kept.append("参考 " + "、".join(prompt_meta["citations"]))
            if task=="T5" and issues:
                kept.append("建议补充同地点、同时段且量纲明确的观测。")
            cleaned_answer = "\n".join(kept)
        location = None
        if mask_bool.any() and re.search("位置|定位|框|坐标", prompt):
            y, x = np.where(mask_bool)
            location = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
        elapsed_seconds = max(0.0,time.monotonic()-start_seconds)
        extra: dict[str, JsonValue] = {
            "llm_backend": self.config.llm_backend,
            "sam2_backend": self.config.sam2_backend,
            "formal_metrics_eligible": False,
            "weight_status": self.weight_status,
            "task":task,"issues":issues,"unsupported":unsupported,
            "supplied":sorted(state.supplied),"active_modalities":sorted(state.layers),
            "quantitative":sorted(state.quantitative),"rejected":state.rejected,
            "coverage":state.stats,"region":region.summary,"regional_stats":region.stats,"gates":model.physical_adapter.last_gates,
            "has_dem":"DEM" in state.layers,
            "has_insar":"InSAR" in state.layers,
            "prompt_meta": prompt_meta,
            "pixel_bbox_xyxy": location,
            "status_forbids_mask": forbids_mask,
            "prediction_positive": bool(mask_bool.any()),
        }
        return InterpreterPrediction(
            mask=mask_bool,
            prob_map=prob_map,
            answer=cleaned_answer,
            raw_answer=raw_answer,
            mask_count=mask_count,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            seconds=elapsed_seconds,
            model_name=self.model_name,
            extra=extra,
        )

    def run_qwen35_generation(
        self,
        model: Qwen35Sam2LandslideModel,
        rgb_array: np.ndarray,
        prompt_text: str,
        device: torch.device,
    ) -> tuple[str, torch.Tensor | None, int, int]:
        """运行真实 Qwen3.5-4B 自由生成并重放一次提取 [SEG] 末层隐状态。"""
        rgb_pil = Image.fromarray(rgb_array)
        bound = self.config.vlm_image_edge
        ratio = bound / max(rgb_pil.size)
        resized_size = (
            max(32, round(rgb_pil.size[0] * ratio / 32) * 32),
            max(32, round(rgb_pil.size[1] * ratio / 32) * 32),
        )
        rgb_resized = rgb_pil.resize(resized_size, Image.Resampling.BICUBIC)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb_resized},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        prefix = model.processor.apply_chat_template(  # type: ignore[attr-defined]
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        raw_inputs = model.processor(  # type: ignore[operator]
            text=[prefix],
            images=[rgb_resized],
            return_tensors="pt",
            add_special_tokens=False,
        )
        vlm_inputs: dict[str, torch.Tensor] = {
            key: value.to(device)
            for key, value in raw_inputs.items()
            if isinstance(value, torch.Tensor)
        }
        prompt_tokens = int(vlm_inputs["input_ids"].shape[1])
        if prompt_tokens > self.config.max_seq_len:
            raise ValueError(
                f"输入序列长度 {prompt_tokens} 超出上限 {self.config.max_seq_len}，拒绝静默截断"
            )
        else:
            pass

        use_autocast = device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=model.compute_dtype, enabled=use_autocast):
            generated_ids = model.vlm.generate(  # type: ignore[operator]
                **vlm_inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        completion_ids = generated_ids[:, prompt_tokens:]
        generated_tokens = int(completion_ids.shape[1])
        tokenizer = model.processor.tokenizer  # type: ignore[attr-defined]
        raw_answer = str(tokenizer.decode(completion_ids[0], skip_special_tokens=False))
        thought_seg_count = (
            raw_answer.split("</think>")[0].count(self.config.seg_token)
            if "</think>" in raw_answer
            else 0
        )
        positions = (completion_ids[0] == model.seg_token_id).nonzero(as_tuple=False).flatten()
        positions = positions[thought_seg_count:] + prompt_tokens
        if positions.numel() == 0:
            return raw_answer, None, prompt_tokens, generated_tokens
        else:
            replay_inputs = dict(vlm_inputs)
            replay_inputs["input_ids"] = generated_ids
            replay_inputs["attention_mask"] = torch.ones_like(generated_ids)
            if "mm_token_type_ids" in replay_inputs:
                replay_inputs["mm_token_type_ids"] = torch.cat(
                    [vlm_inputs["mm_token_type_ids"], torch.zeros_like(completion_ids)],
                    dim=1,
                )
            else:
                pass
            with torch.autocast(device_type=device.type, dtype=model.compute_dtype, enabled=use_autocast):
                last_hidden = model.vlm.model(**replay_inputs, use_cache=False, return_dict=True).last_hidden_state
            seg_hidden = last_hidden[0, positions, :].detach()
            return raw_answer, seg_hidden, prompt_tokens, generated_tokens

    def run_proxy_generation(
        self,
        model: Qwen35Sam2LandslideModel,
        rgb_array: np.ndarray,
        rgb_sam2_tensor: torch.Tensor,
        prompt_text: str,
        device: torch.device,
    ) -> tuple[str, torch.Tensor | None, int, int]:
        """纯 CPU 冒烟用轻量生成路径，真实执行 [SEG] 隐状态抽取。"""
        assert isinstance(model.vlm, LightProxyVlm)
        assert isinstance(model.processor, LightProxyTokenizer)
        prompt_ids = model.processor.encode_text(prompt_text)
        raw_answer = model.vlm.synthesize_proxy_response(prompt_text, rgb_array)
        completion_ids = model.processor.encode_text(raw_answer)
        full_ids = torch.tensor([prompt_ids + completion_ids], device=device, dtype=torch.long)
        last_hidden = model.vlm.forward_hidden(full_ids, rgb_hint=rgb_sam2_tensor)
        comp_tensor = torch.tensor(completion_ids, device=device, dtype=torch.long)
        rel_positions = (comp_tensor == model.seg_token_id).nonzero(as_tuple=False).flatten()
        if rel_positions.numel() == 0:
            return raw_answer, None, len(prompt_ids), len(completion_ids)
        else:
            abs_positions = rel_positions + len(prompt_ids)
            seg_hidden = last_hidden[0, abs_positions, :].detach()
            return raw_answer, seg_hidden, len(prompt_ids), len(completion_ids)
