"""轻量级多源物理适配器：特征级融合 DEM 与 InSAR，并以零残差门控注入 SAM-2 多尺度解码特征。"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

DEM_FEATURE_CHANNELS = 4
INSAR_FEATURE_CHANNELS = 4


@dataclass(kw_only=True)
class PhysicalTensorBatch:
    """对齐到统一空间分辨率的 DEM 与 InSAR 物理特征张量及有效门控。"""

    dem_tensor: torch.Tensor
    insar_tensor: torch.Tensor
    dem_valid_mask: torch.Tensor
    insar_valid_mask: torch.Tensor


@dataclass(kw_only=True)
class PhysicalPyramidFeatures:
    """与 SAM-2 高分辨率特征及主嵌入对应的多尺度物理表征与门控。"""

    stride4_feature: torch.Tensor
    stride8_feature: torch.Tensor
    stride16_feature: torch.Tensor
    stride4_gate: torch.Tensor
    stride8_gate: torch.Tensor
    stride16_gate: torch.Tensor


def resize_2d_array(
    array: np.ndarray,
    target_height: int,
    target_width: int,
    nearest: bool = False,
) -> np.ndarray:
    """将二维物理栅格或有效掩码插值至目标尺寸，保持 float32 数值类型。"""
    if array.shape == (target_height, target_width):
        return array.astype(np.float32)
    else:
        tensor = torch.from_numpy(array.astype(np.float32))[None, None]
        if nearest:
            resized = F.interpolate(
                tensor,
                size=(target_height, target_width),
                mode="nearest",
            )
        else:
            resized = F.interpolate(
                tensor,
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            )
        return resized[0, 0].numpy().astype(np.float32)


def box_mean_3x3_numpy(array: np.ndarray) -> np.ndarray:
    """纯 numpy 3x3 局部均值滤波，用于估算 InSAR 局地高频噪点代理。"""
    padded = np.pad(array.astype(np.float32), 1, mode="edge")
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0


def local_relief_3x3_numpy(array: np.ndarray) -> np.ndarray:
    """计算 3x3 邻域局地高差（最大减最小），突出滑坡后壁与陡坎微地貌。"""
    padded = np.pad(array.astype(np.float32), 1, mode="edge")
    neighbors = np.stack(
        [
            padded[:-2, :-2],
            padded[:-2, 1:-1],
            padded[:-2, 2:],
            padded[1:-1, :-2],
            padded[1:-1, 1:-1],
            padded[1:-1, 2:],
            padded[2:, :-2],
            padded[2:, 1:-1],
            padded[2:, 2:],
        ],
        axis=0,
    )
    return (neighbors.max(axis=0) - neighbors.min(axis=0)).astype(np.float32)


def build_physical_feature_tensor(
    target_height: int,
    target_width: int,
    dem_elevation_meters: np.ndarray | None = None,
    insar_encoded_values: np.ndarray | None = None,
    dem_valid: np.ndarray | None = None,
    insar_valid: np.ndarray | None = None,
    pixel_resolution_meters: tuple[float, float] = (10.0, 10.0),
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> PhysicalTensorBatch:
    """从配准后的 DEM 与 InSAR 栅格构造物理特征张量；缺失模态严格置零。"""
    dx_meters = max(float(pixel_resolution_meters[0]), 1e-3)
    dy_meters = max(float(pixel_resolution_meters[1]), 1e-3)

    dem_channels = np.zeros((DEM_FEATURE_CHANNELS, target_height, target_width), dtype=np.float32)
    dem_mask_arr = np.zeros((1, target_height, target_width), dtype=np.float32)
    if dem_elevation_meters is not None:
        dem_raw = np.asarray(dem_elevation_meters, dtype=np.float32)
        if dem_valid is None:
            dem_valid_bool = np.isfinite(dem_raw)
        else:
            dem_valid_bool = np.asarray(dem_valid, dtype=np.bool_) & np.isfinite(dem_raw)
        dem_valid_resized = resize_2d_array(
            dem_valid_bool.astype(np.float32), target_height, target_width, nearest=True
        ) > 0.5
        if dem_valid_resized.any():
            dem_safe = np.where(dem_valid_bool, dem_raw, 0.0)
            dem_resized = resize_2d_array(dem_safe, target_height, target_width, nearest=False)
            valid_values = dem_resized[dem_valid_resized]
            median_val = float(np.median(valid_values))
            q25, q75 = np.percentile(valid_values, [25.0, 75.0])
            relief_span = float(valid_values.max() - valid_values.min())
            scale_meters = max(float(q75 - q25), relief_span * 0.25, 1.0)
            filled_dem = np.where(dem_valid_resized, dem_resized, median_val)

            dem_norm = np.clip((filled_dem - median_val) / scale_meters, -3.0, 3.0)
            grad_y, grad_x = np.gradient(filled_dem, dy_meters, dx_meters)
            slope_norm = np.arctan(np.hypot(grad_x, grad_y)) / (math.pi * 0.5)
            local_relief_norm = np.clip(local_relief_3x3_numpy(filled_dem) / 50.0, 0.0, 2.0)
            valid_float = dem_valid_resized.astype(np.float32)

            dem_channels[0] = dem_norm * valid_float
            dem_channels[1] = slope_norm.astype(np.float32) * valid_float
            dem_channels[2] = local_relief_norm * valid_float
            dem_channels[3] = valid_float
            dem_mask_arr[0] = valid_float
        else:
            pass
    else:
        pass

    insar_channels = np.zeros((INSAR_FEATURE_CHANNELS, target_height, target_width), dtype=np.float32)
    insar_mask_arr = np.zeros((1, target_height, target_width), dtype=np.float32)
    if insar_encoded_values is not None:
        insar_raw = np.asarray(insar_encoded_values, dtype=np.float32)
        if insar_valid is None:
            insar_valid_bool = np.isfinite(insar_raw)
        else:
            insar_valid_bool = np.asarray(insar_valid, dtype=np.bool_) & np.isfinite(insar_raw)
        insar_valid_resized = resize_2d_array(
            insar_valid_bool.astype(np.float32), target_height, target_width, nearest=True
        ) > 0.5
        if insar_valid_resized.any():
            insar_safe = np.where(insar_valid_bool, insar_raw, 0.0)
            insar_resized = resize_2d_array(insar_safe, target_height, target_width, nearest=False)
            valid_values = insar_resized[insar_valid_resized]
            median_val = float(np.median(valid_values))
            std_val = float(valid_values.std())
            filled_insar = np.where(insar_valid_resized, insar_resized, median_val)

            # InSAR 为 0-255 编码相对值，此处仅编码相对偏移与高频噪声抑制代理，绝不假定 mm/yr。
            signed_deviation = np.clip((filled_insar - median_val) / 64.0, -3.0, 3.0)
            abs_deviation = np.abs(signed_deviation)
            if std_val < 1.0:
                coherence_proxy = np.ones_like(filled_insar, dtype=np.float32)
            else:
                high_freq_residual = np.abs(filled_insar - box_mean_3x3_numpy(filled_insar))
                noise_ratio = np.clip(high_freq_residual / max(std_val, 1.0), 0.0, 1.0)
                coherence_proxy = (1.0 - noise_ratio).astype(np.float32)
            valid_float = insar_valid_resized.astype(np.float32)

            insar_channels[0] = signed_deviation.astype(np.float32) * valid_float
            insar_channels[1] = abs_deviation.astype(np.float32) * valid_float
            insar_channels[2] = coherence_proxy * valid_float
            insar_channels[3] = valid_float
            insar_mask_arr[0] = valid_float
        else:
            pass
    else:
        pass

    return PhysicalTensorBatch(
        dem_tensor=torch.from_numpy(dem_channels).unsqueeze(0).to(device=device, dtype=dtype),
        insar_tensor=torch.from_numpy(insar_channels).unsqueeze(0).to(device=device, dtype=dtype),
        dem_valid_mask=torch.from_numpy(dem_mask_arr).unsqueeze(0).to(device=device, dtype=dtype),
        insar_valid_mask=torch.from_numpy(insar_mask_arr).unsqueeze(0).to(device=device, dtype=dtype),
    )


def choose_group_count(channels: int) -> int:
    """选择能整除通道数的 GroupNorm 组数，确保任意小通道配置均合法。"""
    for candidate in (8, 4, 2, 1):
        if channels % candidate == 0:
            return candidate
        else:
            pass
    return 1


class ResidualDownsampleBlock(nn.Module):
    """轻量级残差下采样卷积块。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        groups_out = choose_group_count(out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups_out, out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups_out, out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups_out, out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(features)
        hidden = self.act(self.norm1(self.conv1(features)))
        hidden = self.norm2(self.conv2(hidden))
        return self.act(hidden + residual)


class SpatialFiLMCrossGate(nn.Module):
    """空间 FiLM 缩放平移 + 跨模态门控残差注入单元，无有效物理输入时严格退化为零残差。"""

    def __init__(
        self,
        visual_channels: int,
        physical_channels: int,
        initial_modulation_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.film_projection = nn.Conv2d(physical_channels, visual_channels * 2, kernel_size=1)
        self.residual_projection = nn.Conv2d(physical_channels, visual_channels, kernel_size=1)
        self.cross_gate_projection = nn.Sequential(
            nn.Conv2d(visual_channels + physical_channels, visual_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # 使用小初值可学习缩放参数，首步即对上游物理分支回传非零梯度，同时不破坏预训练视觉特征。
        self.modulation_scale = nn.Parameter(
            torch.full((1, visual_channels, 1, 1), float(initial_modulation_scale))
        )

    def forward(
        self,
        visual_feature: torch.Tensor,
        physical_feature: torch.Tensor,
        valid_gate: torch.Tensor,
    ) -> torch.Tensor:
        target_spatial = visual_feature.shape[-2:]
        if physical_feature.shape[-2:] != target_spatial:
            phys_aligned = F.interpolate(
                physical_feature,
                size=target_spatial,
                mode="bilinear",
                align_corners=False,
            )
        else:
            phys_aligned = physical_feature
        if valid_gate.shape[-2:] != target_spatial:
            gate_aligned = F.interpolate(
                valid_gate,
                size=target_spatial,
                mode="bilinear",
                align_corners=False,
            )
        else:
            gate_aligned = valid_gate

        gate_aligned = gate_aligned.clamp(0.0, 1.0).to(dtype=visual_feature.dtype)
        phys_cast = phys_aligned.to(dtype=visual_feature.dtype)
        scale_cast = self.modulation_scale.to(dtype=visual_feature.dtype)

        film_params = self.film_projection(phys_cast)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        cross_gate = self.cross_gate_projection(torch.cat([visual_feature, phys_cast], dim=1))
        residual_delta = self.residual_projection(phys_cast)

        scaled_gate = gate_aligned * scale_cast
        modulated = visual_feature * (1.0 + scaled_gate * torch.tanh(gamma))
        modulated = modulated + scaled_gate * (beta + cross_gate * residual_delta)
        return modulated


class PhysicalModalityAdapter(nn.Module):
    """多尺度 DEM + InSAR 物理特征适配器，与 SAM-2 的 stride-4/8/16 解码特征层精确对齐。"""

    def __init__(
        self,
        high_res_channels: tuple[int, int] = (32, 64),
        embed_dim: int = 256,
        base_channels: int = 64,
        initial_modulation_scale: float = 0.05,
    ) -> None:
        super().__init__()
        if base_channels < 16 or base_channels % 2 != 0:
            raise ValueError(f"base_channels 必须为不小于 16 的偶数，实际为 {base_channels}")
        else:
            pass
        branch_channels = base_channels // 2
        self.high_res_channels = high_res_channels
        self.embed_dim = int(embed_dim)
        self.base_channels = int(base_channels)

        self.dem_stem = nn.Sequential(
            ResidualDownsampleBlock(DEM_FEATURE_CHANNELS, branch_channels, stride=2),
            ResidualDownsampleBlock(branch_channels, branch_channels, stride=2),
        )
        self.insar_stem = nn.Sequential(
            ResidualDownsampleBlock(INSAR_FEATURE_CHANNELS, branch_channels, stride=2),
            ResidualDownsampleBlock(branch_channels, branch_channels, stride=2),
        )

        self.fusion_stride4 = ResidualDownsampleBlock(base_channels, base_channels, stride=1)
        self.encoder_stride8 = ResidualDownsampleBlock(base_channels, base_channels * 2, stride=2)
        self.encoder_stride16 = ResidualDownsampleBlock(base_channels * 2, base_channels * 2, stride=2)

        self.modulator_stride4 = SpatialFiLMCrossGate(
            visual_channels=high_res_channels[0],
            physical_channels=base_channels,
            initial_modulation_scale=initial_modulation_scale,
        )
        self.modulator_stride8 = SpatialFiLMCrossGate(
            visual_channels=high_res_channels[1],
            physical_channels=base_channels * 2,
            initial_modulation_scale=initial_modulation_scale,
        )
        self.modulator_stride16 = SpatialFiLMCrossGate(
            visual_channels=embed_dim,
            physical_channels=base_channels * 2,
            initial_modulation_scale=initial_modulation_scale,
        )

    def forward(
        self,
        dem_tensor: torch.Tensor,
        insar_tensor: torch.Tensor,
        dem_valid_mask: torch.Tensor,
        insar_valid_mask: torch.Tensor,
    ) -> PhysicalPyramidFeatures:
        """编码双物理模态并按有效门控融合为 stride-4/8/16 三层特征金字塔。"""
        adapter_dtype = self.fusion_stride4.conv1.weight.dtype
        dem_in = dem_tensor.to(dtype=adapter_dtype)
        insar_in = insar_tensor.to(dtype=adapter_dtype)
        dem_mask = dem_valid_mask.to(dtype=adapter_dtype).clamp(0.0, 1.0)
        insar_mask = insar_valid_mask.to(dtype=adapter_dtype).clamp(0.0, 1.0)

        dem_feat_s4 = self.dem_stem(dem_in)
        insar_feat_s4 = self.insar_stem(insar_in)

        s4_spatial = dem_feat_s4.shape[-2:]
        dem_gate_s4 = F.adaptive_avg_pool2d(dem_mask, s4_spatial)
        insar_gate_s4 = F.adaptive_avg_pool2d(insar_mask, s4_spatial)
        # 模态级门控屏蔽缺失分支的卷积偏置，避免无效模态向融合层注入常数噪声。
        dem_present = (dem_mask.flatten(1).amax(dim=1) > 0.0).to(dtype=adapter_dtype).view(-1, 1, 1, 1)
        insar_present = (insar_mask.flatten(1).amax(dim=1) > 0.0).to(dtype=adapter_dtype).view(-1, 1, 1, 1)

        gated_dem_s4 = dem_feat_s4 * dem_gate_s4 * dem_present
        gated_insar_s4 = insar_feat_s4 * insar_gate_s4 * insar_present
        combined_gate_s4 = torch.maximum(dem_gate_s4 * dem_present, insar_gate_s4 * insar_present)

        fused_s4 = self.fusion_stride4(torch.cat([gated_dem_s4, gated_insar_s4], dim=1)) * combined_gate_s4
        fused_s8 = self.encoder_stride8(fused_s4)
        combined_gate_s8 = F.adaptive_avg_pool2d(combined_gate_s4, fused_s8.shape[-2:])
        fused_s8 = fused_s8 * combined_gate_s8

        fused_s16 = self.encoder_stride16(fused_s8)
        combined_gate_s16 = F.adaptive_avg_pool2d(combined_gate_s8, fused_s16.shape[-2:])
        fused_s16 = fused_s16 * combined_gate_s16

        return PhysicalPyramidFeatures(
            stride4_feature=fused_s4,
            stride8_feature=fused_s8,
            stride16_feature=fused_s16,
            stride4_gate=combined_gate_s4,
            stride8_gate=combined_gate_s8,
            stride16_gate=combined_gate_s16,
        )

    def modulate_features(
        self,
        image_embeddings: torch.Tensor,
        high_res_features: list[torch.Tensor],
        physical_batch: PhysicalTensorBatch | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """将多尺度物理门控特征注入 SAM-2 图像嵌入及高分辨率特征层；无物理输入时零改动直通。"""
        if len(high_res_features) != 2:
            raise ValueError(
                f"SAM-2 高分辨率特征层必须包含 stride-4 与 stride-8 两级，实际为 {len(high_res_features)}"
            )
        else:
            pass
        if physical_batch is None:
            return image_embeddings, list(high_res_features)
        else:
            dem_any = bool((physical_batch.dem_valid_mask > 0.0).any().item())
            insar_any = bool((physical_batch.insar_valid_mask > 0.0).any().item())
            if not dem_any and not insar_any:
                return image_embeddings, list(high_res_features)
            else:
                pyramid = self.forward(
                    dem_tensor=physical_batch.dem_tensor,
                    insar_tensor=physical_batch.insar_tensor,
                    dem_valid_mask=physical_batch.dem_valid_mask,
                    insar_valid_mask=physical_batch.insar_valid_mask,
                )
                mod_s0 = self.modulator_stride4(
                    high_res_features[0],
                    pyramid.stride4_feature,
                    pyramid.stride4_gate,
                )
                mod_s1 = self.modulator_stride8(
                    high_res_features[1],
                    pyramid.stride8_feature,
                    pyramid.stride8_gate,
                )
                mod_embed = self.modulator_stride16(
                    image_embeddings,
                    pyramid.stride16_feature,
                    pyramid.stride16_gate,
                )
                return mod_embed, [mod_s0, mod_s1]
