"""Backend configuration with stable dataclass serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Mapping, Tuple, Type, TypeVar

T = TypeVar("T")


@dataclass
class DocumentConfig:
    width_mm: float = 180.0
    max_size_px: int = 720


@dataclass
class InputToneConfig:
    gamma: float = 0.95
    auto_levels: bool = True
    white_percentile: float = 6.0
    black_percentile: float = 99.2
    target_blur_sigma: float = 0.55


@dataclass
class AnalysisConfig:
    tensor_sigma: float = 2.2
    orientation_smooth_sigma: float = 2.0
    edge_sensitivity: float = 1.0


@dataclass
class MaterialConfig:
    stroke_width_px: float = 1.0
    graphite_beta: float = 1.10
    graphite_gain_initial: float = 0.050
    graphite_gain_final: float = 0.032
    structural_gain: float = 0.035
    overdark_penalty: float = 9.0
    underdark_penalty: float = 1.0


@dataclass
class TonalModelingLayerConfig:
    enabled: bool = True
    max_passes: int = 18
    candidate_seeds_per_pass: int = 900
    max_sheets_per_pass: int = 120
    stop_mean_residual: float = 0.012
    stop_peak_residual: float = 0.055
    residual_seed_power: float = 1.35
    min_seed_residual: float = 0.024
    seed_suppression_px: float = 5.0
    low_coherence_broad_angle_weight: float = 0.82
    broad_angles_deg: Tuple[float, ...] = (32.0, -24.0, 12.0, -54.0, 68.0)
    history_weight: float = 0.36
    reinforcement_angle_deg: float = 38.0
    strong_reinforcement_angle_deg: float = 58.0
    trace_step_px: float = 1.35
    min_stroke_length_px: float = 5.0
    max_stroke_length_initial_px: float = 48.0
    max_stroke_length_final_px: float = 18.0
    max_turn_deg: float = 34.0
    low_residual_stop_fraction: float = 0.26
    low_residual_grace_steps: int = 3
    simplify_step_px: float = 2.4
    min_sheet_strokes: int = 2
    max_sheet_strokes: int = 7
    min_sheet_spacing_px: float = 2.4
    max_sheet_spacing_px: float = 7.2
    seed_offset_jitter_px: float = 0.42
    sheet_angle_jitter_deg: float = 4.0
    patch_packets: bool = True
    min_patch_scale_px: float = 2.0
    max_patch_scale_px: float = 18.0
    patch_length_scale: float = 1.65
    patch_spacing_scale: float = 0.42
    detail_spacing_scale: float = 0.32
    support_radius_factor: float = 1.35
    min_packet_strokes: int = 2
    max_packet_strokes: int = 9
    packet_length_falloff: float = 0.10
    base_curvature_gain: float = 0.22
    detail_curvature_gain: float = 0.10
    curvature_budget_deg: float = 24.0
    detail_curvature_budget_deg: float = 14.0
    edge_stop_threshold: float = 0.48
    packet_angle_jitter_deg: float = 2.2
    patch_scale_edge_shorten: float = 0.50
    patch_scale_residual_boost: float = 0.25
    natural_support: bool = True
    natural_support_radius_factor: float = 1.35
    natural_support_max_radius_px: float = 34.0
    natural_support_min_area_px: int = 10
    natural_support_max_area_px: int = 1200
    natural_support_cost_threshold: float = 1.00
    natural_support_value_weight: float = 0.95
    natural_support_edge_weight: float = 1.10
    natural_support_orientation_weight: float = 0.55
    natural_support_distance_weight: float = 0.65
    natural_support_residual_floor_fraction: float = 0.36
    natural_support_line_jitter_px: float = 0.28
    natural_support_gap_fraction: float = 0.13
    natural_support_fill_fraction: float = 0.92
    material: str = "graphite"


@dataclass
class MassHatchLayerConfig:
    enabled: bool = False
    strength: float = 0.30
    band_min: float = 0.18
    band_max: float = 0.82
    band_count: int = 5
    angle_schedule_deg: Tuple[float, ...] = (25.0, -35.0, 55.0, -10.0)
    follow_field: float = 0.45
    hatch_spacing_px: float = 5.5
    min_stroke_length_px: float = 5.0
    max_stroke_length_px: float = 52.0
    end_gap_px: float = 1.8
    stroke_gain: float = 0.028
    safe_margin_px: float = 2.0
    min_mass_to_fill: float = 0.012
    min_region_area_px: int = 18
    max_region_area_px: int = 6000
    max_strokes_per_mass_sheet: int = 12
    max_mass_sheet_bbox_area_px: int = 6000
    leakage_tolerance: float = 0.0
    inside_ratio: float = 0.985
    hard_clip_to_allowed_mask: bool = True
    overfill_safety_margin: float = 0.025
    overfill_limit: float = 0.18
    material: str = "graphite"


@dataclass
class StructuralLayerConfig:
    enabled: bool = True
    seed_count: int = 420
    edge_quantile: float = 0.90
    max_length_px: float = 28.0
    suppression_px: float = 4.0
    material: str = "graphite"


@dataclass
class DetailLayerConfig:
    enabled: bool = True
    seed_count: int = 420
    edge_quantile: float = 0.86
    max_length_px: float = 18.0
    suppression_px: float = 3.0
    gain_scale: float = 0.70
    material: str = "graphite"


@dataclass
class AcceptanceConfig:
    loss_padding_px: int = 4
    accept_margin: float = 2.0e-5
    min_sheet_utility: float = 0.006


@dataclass
class OutputConfig:
    optimize_travel: bool = True
    preserve_layer_order: bool = True


@dataclass
class PencilAppConfig:
    document: DocumentConfig = field(default_factory=DocumentConfig)
    input_tone: InputToneConfig = field(default_factory=InputToneConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    material: MaterialConfig = field(default_factory=MaterialConfig)
    tonal: TonalModelingLayerConfig = field(default_factory=TonalModelingLayerConfig)
    mass_fill: MassHatchLayerConfig = field(default_factory=MassHatchLayerConfig)
    structure: StructuralLayerConfig = field(default_factory=StructuralLayerConfig)
    detail: DetailLayerConfig = field(default_factory=DetailLayerConfig)
    acceptance: AcceptanceConfig = field(default_factory=AcceptanceConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 4

    def validate(self) -> "PencilAppConfig":
        self.document.max_size_px = max(16, int(self.document.max_size_px))
        self.document.width_mm = max(1.0, float(self.document.width_mm))
        self.input_tone.gamma = max(0.05, float(self.input_tone.gamma))
        self.tonal.max_passes = max(0, int(self.tonal.max_passes))
        self.tonal.min_sheet_strokes = max(1, int(self.tonal.min_sheet_strokes))
        self.mass_fill.band_count = max(1, int(self.mass_fill.band_count))
        self.mass_fill.strength = min(1.0, max(0.0, float(self.mass_fill.strength)))
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PencilAppConfig":
        cfg = cls(
            document=_nested(DocumentConfig, data.get("document", {})),
            input_tone=_nested(InputToneConfig, data.get("input_tone", {})),
            analysis=_nested(AnalysisConfig, data.get("analysis", {})),
            material=_nested(MaterialConfig, data.get("material", {})),
            tonal=_nested(TonalModelingLayerConfig, data.get("tonal", {})),
            mass_fill=_nested(MassHatchLayerConfig, data.get("mass_fill", {})),
            structure=_nested(StructuralLayerConfig, data.get("structure", {})),
            detail=_nested(DetailLayerConfig, data.get("detail", {})),
            acceptance=_nested(AcceptanceConfig, data.get("acceptance", {})),
            output=_nested(OutputConfig, data.get("output", {})),
            seed=int(data.get("seed", 4)),
        )
        return cfg.validate()

    @classmethod
    def preset(cls, name: str) -> "PencilAppConfig":
        cfg = cls()
        key = name.lower().replace("_", " ").strip()
        if key == "fast draft":
            cfg.document.max_size_px = 480
            cfg.tonal.max_passes = 8
            cfg.tonal.candidate_seeds_per_pass = 350
            cfg.tonal.max_sheets_per_pass = 55
            cfg.detail.enabled = False
        elif key == "portrait soft":
            cfg.material.graphite_beta = 1.0
            cfg.tonal.max_passes = 20
            cfg.tonal.natural_support = True
            cfg.mass_fill.enabled = True
            cfg.mass_fill.strength = 0.22
        elif key == "high detail":
            cfg.document.max_size_px = 900
            cfg.tonal.max_passes = 24
            cfg.tonal.candidate_seeds_per_pass = 1200
            cfg.detail.seed_count = 700
        elif key == "expressive sketch":
            cfg.tonal.max_passes = 12
            cfg.tonal.packet_angle_jitter_deg = 4.0
            cfg.tonal.base_curvature_gain = 0.32
            cfg.mass_fill.enabled = False
        return cfg.validate()


def _nested(cls: Type[T], data: Mapping[str, Any]) -> T:
    if not is_dataclass(cls):
        raise TypeError(cls)
    allowed = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in dict(data).items() if k in allowed}
    return cls(**kwargs)  # type: ignore[misc]
