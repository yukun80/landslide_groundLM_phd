"""大尺幅遥感影像由粗到精（Coarse-to-Fine）解译包。"""

from xiaomi_lens.large_scale.dynamic_window import (
    DynamicWindowConfig,
    ExpandedWindowPlan,
    WindowInterpretationRecord,
    expand_roi_window,
    interpret_window_plans,
)
from xiaomi_lens.large_scale.geo_aggregator import (
    GeoAggregationConfig,
    GeoGridAggregator,
    export_hazards_and_cards,
    roundtrip_geojson_pixel_error,
    write_fused_mask_geotiff,
)
from xiaomi_lens.large_scale.pipeline import (
    LargeScalePipelineConfig,
    LargeScaleScene,
    OpticalScreeningConfig,
    StrategyRunResult,
    assert_no_edge_metrics,
    create_interpreter_from_backend,
    run_large_scale_strategy,
    run_three_strategy_comparison,
)
from xiaomi_lens.large_scale.prior_screening import (
    PriorRegionOfInterest,
    PriorScreeningResult,
    ScreeningConfig,
    screen_physical_priors,
)

__all__ = [
    "DynamicWindowConfig",
    "ExpandedWindowPlan",
    "GeoAggregationConfig",
    "GeoGridAggregator",
    "LargeScalePipelineConfig",
    "LargeScaleScene",
    "OpticalScreeningConfig",
    "PriorRegionOfInterest",
    "PriorScreeningResult",
    "ScreeningConfig",
    "StrategyRunResult",
    "WindowInterpretationRecord",
    "assert_no_edge_metrics",
    "create_interpreter_from_backend",
    "expand_roi_window",
    "export_hazards_and_cards",
    "interpret_window_plans",
    "roundtrip_geojson_pixel_error",
    "run_large_scale_strategy",
    "run_three_strategy_comparison",
    "screen_physical_priors",
    "write_fused_mask_geotiff",
]
