"""Shared backend data types."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np

Point = Tuple[float, float]
BBox = Tuple[int, int, int, int]


@dataclass
class Stroke:
    points: List[Point]
    layer: int
    width_px: float = 1.0
    gain: float = 0.06
    kind: str = "tone"
    material: str = "graphite"

    @property
    def start(self) -> Point:
        return self.points[0]

    @property
    def end(self) -> Point:
        return self.points[-1]

    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        return float(
            sum(
                math.hypot(x1 - x0, y1 - y0)
                for (x0, y0), (x1, y1) in zip(self.points[:-1], self.points[1:])
            )
        )

    def reversed(self) -> "Stroke":
        return Stroke(
            points=list(reversed(self.points)),
            layer=self.layer,
            width_px=self.width_px,
            gain=self.gain,
            kind=self.kind,
            material=self.material,
        )


@dataclass
class StrokeSheet:
    strokes: List[Stroke]
    layer: int
    angle: float
    gain: float
    kind: str = "tone"
    material: str = "graphite"
    width_px: Optional[float] = None


@dataclass
class PatchPlan:
    seed: Point
    layer: int
    kind: str
    angle: float
    center_length_px: float
    stroke_count: int
    spacing_px: float
    support_radius_px: float
    curvature_gain: float
    curvature_budget_deg: float
    gain: float
    material: str = "graphite"


@dataclass
class ImageFeatures:
    target: np.ndarray
    base_cos2: np.ndarray
    base_sin2: np.ndarray
    coherence: np.ndarray
    edge_strength: np.ndarray


@dataclass
class DrawingState:
    target: np.ndarray
    graphite: np.ndarray
    history_cos2: np.ndarray
    history_sin2: np.ndarray
    history_mass: np.ndarray
    pass_count: np.ndarray
    strokes: List[Stroke] = field(default_factory=list)
    reports: List[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def initialize(cls, target: np.ndarray) -> "DrawingState":
        zeros = np.zeros_like(target, dtype=np.float32)
        return cls(
            target=target.astype(np.float32),
            graphite=zeros.copy(),
            history_cos2=zeros.copy(),
            history_sin2=zeros.copy(),
            history_mass=zeros.copy(),
            pass_count=zeros.copy(),
        )


@dataclass
class DrawingResult:
    strokes: List[Stroke]
    target_darkness: np.ndarray
    simulated_darkness: np.ndarray
    edge_strength: np.ndarray
    coherence: np.ndarray
    history_mass: np.ndarray
    pass_count: np.ndarray
    reports: List[dict[str, Any]]
    image_shape: Tuple[int, int]

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "target_darkness": self.target_darkness,
            "simulated_darkness": self.simulated_darkness,
            "edge_strength": self.edge_strength,
            "coherence": self.coherence,
            "history_mass": self.history_mass,
            "pass_count": self.pass_count,
            "reports": self.reports,
        }


@dataclass
class PassReport:
    name: str
    layer_kind: str
    pass_index: int = 0
    mean_residual_before: float = 0.0
    peak_residual_before: float = 0.0
    mean_residual_after: float = 0.0
    peak_residual_after: float = 0.0
    seeds: int = 0
    candidates: int = 0
    accepted_sheets: int = 0
    accepted_strokes: int = 0
    rejected_leakage: int = 0
    rejections: dict[str, int] = field(default_factory=dict)

    def add_rejection(self, reason: str) -> None:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        if reason == "leakage":
            self.rejected_leakage += 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AcceptResult:
    accepted: bool
    sheet: Optional[StrokeSheet]
    reason: str
    metrics: dict[str, float] = field(default_factory=dict)
