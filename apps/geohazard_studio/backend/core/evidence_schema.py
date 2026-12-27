"""v5 模态白名单原子证据 Schema、枚举词典与纯光学填槽提示词构造。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: str = "v5.0"

SurfaceCover = Literal[
    "bare_soil_rock",
    "sparse_vegetation",
    "dense_vegetation",
    "mixed_cover",
    "occluded_or_unclear",
]
ToneContrast = Literal[
    "bright_exposed",
    "dark_moist_shadow",
    "moderate_contrast",
    "low_contrast_camouflaged",
]
PlanShape = Literal[
    "elongated_strip",
    "tongue_or_fan",
    "irregular_patch",
    "arc_or_horseshoe",
    "multi_patch_cluster",
]
BoundaryClarity = Literal["sharp", "partially_blurred", "diffuse_unclear"]
MicroFeature = Literal[
    "head_scarp",
    "lateral_flank",
    "deposition_toe",
    "tension_crack",
    "gully_erosion",
]
ConfusionRisk = Literal[
    "none_obvious",
    "road_cut_or_quarry",
    "bare_slope_or_riverbed",
    "shadow_or_cloud",
    "low_res_ambiguity",
]
OpticalVisibility = Literal[
    "clear_landslide_signature",
    "weak_or_subtle_signature",
    "visually_concealed",
]

SURFACE_COVER_ZH: dict[str, str] = {
    "bare_soil_rock": "裸土/裸岩暴露为主",
    "sparse_vegetation": "稀疏植被与局部裸露相间",
    "dense_vegetation": "致密植被覆盖为主",
    "mixed_cover": "植被与裸露混合覆盖",
    "occluded_or_unclear": "受云雾或阴影遮挡难以辨识",
}
TONE_CONTRAST_ZH: dict[str, str] = {
    "bright_exposed": "呈浅亮色调，与周边背景反差明显",
    "dark_moist_shadow": "色调偏暗，呈湿润裸露或阴影纹理",
    "moderate_contrast": "色调与周边存在中等反差",
    "low_contrast_camouflaged": "色调与周边背景接近，视觉反差微弱",
}
PLAN_SHAPE_ZH: dict[str, str] = {
    "elongated_strip": "狭长条带状",
    "tongue_or_fan": "舌状或扇状展布",
    "irregular_patch": "不规则斑块状",
    "arc_or_horseshoe": "弧形或马蹄形展布",
    "multi_patch_cluster": "多处分散或群发斑块",
}
BOUNDARY_CLARITY_ZH: dict[str, str] = {
    "sharp": "边界较清晰",
    "partially_blurred": "边界局部模糊",
    "diffuse_unclear": "边界过渡平缓、难以精确界定",
}
MICRO_FEATURE_ZH: dict[str, str] = {
    "head_scarp": "后缘壁/错落陡坎",
    "lateral_flank": "两侧侧翼边界",
    "deposition_toe": "前缘堆积体",
    "tension_crack": "地表拉张裂缝",
    "gully_erosion": "表面冲沟侵蚀痕迹",
}
CONFUSION_RISK_ZH: dict[str, str] = {
    "none_obvious": "未见明显非灾混淆地物",
    "road_cut_or_quarry": "需与道路人工切坡或采石开挖面鉴别",
    "bare_slope_or_riverbed": "需与自然裸坡、河滩或冲洪积裸地鉴别",
    "shadow_or_cloud": "局部受山体阴影或云雾干扰",
    "low_res_ambiguity": "受限于影像空间分辨率，细部地貌辨识度有限",
}
OPTICAL_VISIBILITY_ZH: dict[str, str] = {
    "clear_landslide_signature": "光学表征较清晰",
    "weak_or_subtle_signature": "光学表征较微弱",
    "visually_concealed": "光学影像呈隐蔽特征",
}


class VisualEvidence(BaseModel):
    """VLM 在干净单张光学轮廓图上唯一允许填写的纯视觉槽位。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    surface_cover: SurfaceCover
    tone_contrast: ToneContrast
    plan_shape: PlanShape
    boundary_clarity: BoundaryClarity
    micro_features: list[MicroFeature] = Field(default_factory=list, max_length=5)
    confusion_risk: ConfusionRisk
    optical_visibility: OpticalVisibility
    visual_summary: str = Field(min_length=15, max_length=90)

    @model_validator(mode="after")
    def deduplicate_micro(self) -> "VisualEvidence":
        self.micro_features = list(dict.fromkeys(self.micro_features))
        return self


class AtomicEvidence(BaseModel):
    """单一事实源：保存纯视觉槽位、分辨率层级、策略角色与弱语义诊断标签。"""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = SCHEMA_VERSION
    hazard_type: str = "landslide"
    resolution_tier: Literal["high_res", "mid_low_res"] = "high_res"
    policy_role: Literal["dev_and_train", "cross_domain_eval_only"] = "dev_and_train"
    visual: VisualEvidence | None = None
    scene_hint: Literal[
        "regular", "hidden_conflict", "negative_confusion", "evidence_insufficient"
    ] = "regular"
    diagnostic_tags: list[str] = Field(default_factory=list)


def build_visual_slot_prompt(
    *,
    hazard_name: str,
    resolution_tier: Literal["high_res", "mid_low_res"],
    instance_count: int,
    primary_grid: str,
    area_grade_label: str,
    business_guide: str = "",
    retry_feedback: str = "",
) -> str:
    """构造模态盲、分辨率分级的纯光学视觉槽位提取提示词。"""
    if resolution_tier == "mid_low_res":
        resolution_rule = (
            "当前影像分辨率等级为 mid_low_res（约 10 米级中低分辨率切片）："
            "仅描述宏观色调、植被覆盖反差与大致斑块轮廓；"
            "严禁填写或提及拉张裂缝、剪切裂缝、后缘陡坎、错坎、孤石、碎石等微地貌细节，"
            "micro_features 必须严格输出空列表 []。"
        )
    else:
        resolution_rule = (
            "当前影像分辨率等级为 high_res（高分辨率光学影像）："
            "仅当肉眼清晰可辨时才在 micro_features 中选择对应微地貌项，看不清则留空列表 []；"
            "可客观提及画面内肉眼可见的道路、河道或沟谷环境，但严禁编造任何定量距离（如多少米）或 GIS 矢量关系。"
        )
    guide_block = f"灾种观察要点：{business_guide.strip()}\n" if business_guide.strip() else ""
    retry_block = (
        f"\n【重试修正要求】上次输出未通过质量门禁，请务必修正：{retry_feedback.strip()}\n"
        if retry_feedback.strip()
        else ""
    )
    return (
        f"你是遥感地质灾害解译视觉标注员。图中细半透明轮廓已标出经人工复核的{hazard_name}目标区域"
        f"（共 {instance_count} 处，主要位于画面{primary_grid}区域，属{area_grade_label}）。\n"
        f"{guide_block}"
        f"{resolution_rule}\n"
        "【严守红线】\n"
        "1. 仅作纯光学视觉观察：严禁提及或推断坡度、高程、高差、海拔、度数(°)、InSAR、形变、沉降、活动性、年速率(mm/yr)或定量距离。\n"
        "2. 严禁出现界面或拼图词汇：禁止写左图、右图、拼图、编号图、红框、绿框、轮廓线、网格、掩膜、掩码、像素、待核验、待人工、模型、分歧。\n"
        "3. 仅输出一个严格合法的 JSON 对象，不要包含任何 Markdown 代码块或额外解释，字段必须且只能包含以下 8 个键：\n"
        '  - "surface_cover": 选其一 ["bare_soil_rock","sparse_vegetation","dense_vegetation","mixed_cover","occluded_or_unclear"]\n'
        '  - "tone_contrast": 选其一 ["bright_exposed","dark_moist_shadow","moderate_contrast","low_contrast_camouflaged"]\n'
        '  - "plan_shape": 选其一 ["elongated_strip","tongue_or_fan","irregular_patch","arc_or_horseshoe","multi_patch_cluster"]\n'
        '  - "boundary_clarity": 选其一 ["sharp","partially_blurred","diffuse_unclear"]\n'
        '  - "micro_features": 列表，元素选自 ["head_scarp","lateral_flank","deposition_toe","tension_crack","gully_erosion"]（mid_low_res 必为 []）\n'
        '  - "confusion_risk": 选其一 ["none_obvious","road_cut_or_quarry","bare_slope_or_riverbed","shadow_or_cloud","low_res_ambiguity"]\n'
        '  - "optical_visibility": 选其一 ["clear_landslide_signature","weak_or_subtle_signature","visually_concealed"]\n'
        '  - "visual_summary": 25～60 个汉字的客观纯光学外观描述句（直接写目标区地物颜色、纹理、植被覆盖与形态边界，不写“轮廓内/红框”，不重复数量或面积数字）。'
        f"{retry_block}"
    )


def slot_enum_catalog() -> dict[str, dict[str, str]]:
    """供前端原子槽位审核卡片直接渲染中文选项。"""
    return {
        "surface_cover": SURFACE_COVER_ZH,
        "tone_contrast": TONE_CONTRAST_ZH,
        "plan_shape": PLAN_SHAPE_ZH,
        "boundary_clarity": BOUNDARY_CLARITY_ZH,
        "micro_features": MICRO_FEATURE_ZH,
        "confusion_risk": CONFUSION_RISK_ZH,
        "optical_visibility": OPTICAL_VISIBILITY_ZH,
    }
