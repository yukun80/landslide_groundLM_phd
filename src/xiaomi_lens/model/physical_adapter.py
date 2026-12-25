"""按观测独立编码和注入。输入 B×4×H×W，有效区 B×1×H×W。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..rag.observations import AUXILIARIES, Layer, Observation, terrain


@dataclass(kw_only=True)
class PhysicalTensorBatch:
    dem_tensor: torch.Tensor
    insar_tensor: torch.Tensor
    dem_valid_mask: torch.Tensor
    insar_valid_mask: torch.Tensor
    other: dict[str,tuple[torch.Tensor,torch.Tensor]] = field(default_factory=dict)

    def inputs(self) -> dict[str,tuple[torch.Tensor,torch.Tensor]]:
        return {"DEM":(self.dem_tensor,self.dem_valid_mask),
                "InSAR":(self.insar_tensor,self.insar_valid_mask),**self.other}


def choose_group_count(channels: int) -> int:
    return next(i for i in (8,4,2,1) if channels % i == 0)


def normalize_velocity(values: np.ndarray, scale_mm_year: float=10., maximum_mm_year: float=200.) -> np.ndarray:
    if not (np.isfinite([scale_mm_year,maximum_mm_year]).all() and min(scale_mm_year,maximum_mm_year)>0):
        raise ValueError("形变尺度及上限必须为有限正数")
    return np.arcsinh(np.clip(values,-maximum_mm_year,maximum_mm_year)/scale_mm_year) / math.asinh(maximum_mm_year/scale_mm_year)


def channels_for(name: str, layer: Layer, basis: np.ndarray | None, scale: float, maximum: float) -> np.ndarray:
    valid = layer.valid_mask
    if name=="DEM":
        relative,slope,aspect = terrain(layer,basis)
        low,high = np.percentile(relative[valid],[25,75])
        bands = [np.clip(relative/max(high-low,1e-6),-3,3),slope/(np.pi/2),np.sin(aspect),np.cos(aspect)]
    elif name=="InSAR":
        raw = np.where(valid,layer.values,0).astype(np.float64)
        if layer.velocity:
            signed = normalize_velocity(raw*layer.scale,scale,maximum)
        else:
            # 未标定的产品只编码无量纲纹理，禁止解释为绝对速度。
            signed = raw/(1+np.abs(raw))
        roughness = np.zeros_like(raw)
        for axis in (0,1):
            step = np.diff(raw,axis=axis,prepend=np.take(raw,[0],axis=axis))
            paired = valid & np.roll(valid,1,axis)
            roughness += np.where(paired,np.abs(step),0)
        bands = [signed,np.abs(signed),1/(1+roughness),np.full_like(raw,float(layer.velocity))]
    else:
        image = layer.values.astype(np.float32)
        if image.ndim == 2:
            image = np.repeat(image[...,None],3,axis=2)
        if image.shape[2] != 3:
            raise ValueError(f"{name} 仅接受单通道或三通道")
        values = image / 255 if layer.values.dtype==np.uint8 else image/(1+np.abs(image))
        bands = [*values.transpose(2,0,1),valid]
    return np.stack(bands).astype(np.float32)


def build_physical_feature_tensor(
    target_height: int, target_width: int, dem_elevation_meters: np.ndarray | None=None,
    insar_encoded_values: np.ndarray | None=None, dem_valid: np.ndarray | None=None,
    insar_valid: np.ndarray | None=None, pixel_resolution_meters: tuple[float,float] | None=None,
    device: torch.device | str="cpu", dtype: torch.dtype=torch.float32, *,
    observation: Observation | None=None, scale_mm_year: float=10., maximum_mm_year: float=200.,
) -> PhysicalTensorBatch:
    size=(target_height,target_width)
    if observation is None:
        basis = np.diag([pixel_resolution_meters[0],-pixel_resolution_meters[1]]) if pixel_resolution_meters else None
        layers = {}
        for name,array,mask,unit in (("DEM",dem_elevation_meters,dem_valid,"m"),
                                     ("InSAR",insar_encoded_values,insar_valid,None)):
            if array is not None:
                layers[name]=Layer(values=array,valid_mask=mask if mask is not None else np.isfinite(array),unit=unit)
    else:
        layers,basis=observation.layers,observation.basis
    inputs={}
    for name in AUXILIARIES:
        if name not in layers or not layers[name].valid_mask.any():
            continue
        layer=layers[name]
        bands=channels_for(name,layer,basis,scale_mm_year,maximum_mm_year)
        ok=np.isfinite(bands)&layer.valid_mask[None]
        valid=torch.from_numpy(layer.valid_mask.astype("f"))[None,None]
        weights=torch.from_numpy(ok.astype("f"))[None]
        tensor=torch.from_numpy(np.where(ok,bands,0))[None]
        if tensor.shape[-2:] != size:
            valid=F.interpolate(valid,size=size,mode="nearest")
            tensor=F.interpolate(tensor,size=size,mode="bilinear",align_corners=False)
            weights=F.interpolate(weights,size=size,mode="bilinear",align_corners=False)
            tensor=tensor/weights.clamp_min(1e-6)
            tensor=tensor*F.interpolate(torch.from_numpy(ok.astype("f"))[None],size=size,mode="nearest")
        inputs[name]=((tensor*valid).to(device=device,dtype=dtype),valid.to(device=device,dtype=dtype))
    empty=(torch.zeros((1,4,*size),device=device,dtype=dtype),torch.zeros((1,1,*size),device=device,dtype=dtype))
    dem,dem_mask=inputs.pop("DEM",empty)
    insar,insar_mask=inputs.pop("InSAR",empty)
    return PhysicalTensorBatch(dem_tensor=dem,dem_valid_mask=dem_mask,insar_tensor=insar,
                               insar_valid_mask=insar_mask,other=inputs)


class PhysicalModalityAdapter(nn.Module):
    """各层用同一光学特征作为锚点，按模态身份、局部有效比例与内容逐像素门控。"""
    def __init__(self, high_res_channels: tuple[int,int]=(32,64),embed_dim: int=256,
                 base_channels: int=64,initial_modulation_scale: float=.05) -> None:
        super().__init__()
        if base_channels<16 or base_channels%2:
            raise ValueError("插件宽度应为至少 16 的偶数")
        width=base_channels//2
        self.encoder=nn.Sequential(nn.Conv2d(4,width,3,2,1),nn.GELU(),nn.Conv2d(width,width,3,2,1),nn.GELU())
        self.identity=nn.Embedding(len(AUXILIARIES),width)
        channels=(*high_res_channels,embed_dim)
        self.projections=nn.ModuleList(nn.Conv2d(width,c,1) for c in channels)
        self.gates=nn.ModuleList(nn.Conv2d(c+width+1,1,1) for c in channels)
        self.strength=nn.Parameter(torch.full((3,),initial_modulation_scale))
        self.last_gates: dict[str,list[dict]]={}

    def modulate_features(self,image_embeddings: torch.Tensor, high_res_features: list[torch.Tensor],
                          physical_batch: PhysicalTensorBatch | None=None) -> tuple[torch.Tensor,list[torch.Tensor]]:
        if len(high_res_features)!=2:
            raise ValueError("需要两个高分辨率特征层")
        self.last_gates={}
        if physical_batch is None:
            return image_embeddings, list(high_res_features)
        optical=[*high_res_features,image_embeddings]
        fused=list(optical)
        for name,(values,valid) in physical_batch.inputs().items():
            indices=(valid.flatten(1).amax(dim=1)>0).nonzero(as_tuple=True)[0]
            if indices.numel()==0:
                continue
            mask=valid.index_select(0,indices)
            features=self.encoder(values.index_select(0,indices)*mask)
            features=features+self.identity.weight[AUXILIARIES.index(name)][None,:,None,None]
            self.last_gates[name]=[]
            for i,anchor in enumerate(optical):
                size=anchor.shape[-2:]
                quality=F.adaptive_avg_pool2d(mask,size)
                # 保守下采样，接收野内含无效像素时不注入此位置。
                allowed=(F.adaptive_max_pool2d(1-mask,size)==0).to(anchor.dtype)
                local=F.interpolate(features,size=size,mode="bilinear",align_corners=False)
                logits=self.gates[i](torch.cat([anchor.index_select(0,indices),local,quality],dim=1))
                gate=allowed*torch.sigmoid(logits)
                residual=(gate*self.projections[i](local)*self.strength[i]).to(anchor.dtype)
                merged=torch.zeros_like(anchor).index_copy(0,indices,residual)
                fused[i]=fused[i]+merged
                self.last_gates[name].append(dict(min=float(gate.detach().amin()),max=float(gate.detach().amax()),
                                                   valid=float(allowed.mean())))
        return fused[-1],fused[:2]
