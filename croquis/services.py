"""
Shared services: graphite mass model, stroke rasterizer, acceptance policy.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import MaterialConfig
from .types import AcceptResult, BBox, DrawingState, Stroke, StrokeSheet


class GraphiteModel:
    """Maps graphite mass to rendered darkness via R = 1 - exp(-beta * G)."""

    def __init__(self, material: MaterialConfig):
        self.material = material

    @property
    def beta(self) -> float:
        return float(self.material.graphite_beta)

    def mass_to_darkness(self, mass: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - np.exp(-self.beta * mass), 0.0, 1.0).astype(np.float32)

    def darkness_to_required_mass(self, darkness: np.ndarray) -> np.ndarray:
        d = np.clip(darkness, 0.0, 0.9999)
        return (-np.log(1.0 - d) / max(self.beta, 1e-8)).astype(np.float32)

    def residual(self, target: np.ndarray, graphite: np.ndarray) -> np.ndarray:
        rendered = self.mass_to_darkness(graphite)
        return np.maximum(0.0, target - rendered).astype(np.float32)


class StrokeRenderer:
    """Rasterizes strokes to footprint images for graphite accumulation."""

    def __init__(self, material: MaterialConfig):
        self.material = material

    def strokes_bbox(
        self, strokes: Sequence[Stroke], shape: Tuple[int, int], padding: int
    ) -> Optional[BBox]:
        h, w = shape
        xs: List[float] = []
        ys: List[float] = []
        for stroke in strokes:
            for x, y in stroke.points:
                xs.append(x)
                ys.append(y)
        if not xs:
            return None
        x0 = max(0, int(math.floor(min(xs) - padding)))
        x1 = min(w, int(math.ceil(max(xs) + padding + 1)))
        y0 = max(0, int(math.floor(min(ys) - padding)))
        y1 = min(h, int(math.ceil(max(ys) + padding + 1)))
        if x1 <= x0 or y1 <= y0:
            return None
        return y0, y1, x0, x1

    def render_footprint(
        self,
        strokes: Sequence[Stroke],
        bbox: BBox,
        width_px: Optional[float] = None,
        blur_radius: float = 0.45,
    ) -> np.ndarray:
        y0, y1, x0, x1 = bbox
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        draw = ImageDraw.Draw(img)
        for stroke in strokes:
            pts = [(x - x0, y - y0) for x, y in stroke.points]
            if len(pts) >= 2:
                w = width_px if width_px is not None else stroke.width_px
                width = max(1, int(round(w)))
                draw.line(pts, fill=255, width=width, joint="curve")
        if blur_radius > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        return (np.asarray(img).astype(np.float32) / 255.0).astype(np.float32)


class StrokeAcceptor:
    """Renders a candidate sheet, evaluates loss, optionally commits it.

    Acceptance is based on asymmetric squared loss between rendered darkness
    and target darkness. The acceptor mutates ``DrawingState`` only when a
    sheet is accepted.

    The acceptor is also responsible for leakage rejection when a layer
    provides an ``allowed_mask``: candidate footprint is required to fit
    almost entirely inside the mask.
    """

    def __init__(
        self,
        graphite_model: GraphiteModel,
        renderer: StrokeRenderer,
        material: MaterialConfig,
        loss_padding_px: int = 4,
        accept_margin: float = 2.0e-5,
        min_sheet_utility: float = 0.006,
    ):
        self.graphite = graphite_model
        self.renderer = renderer
        self.material = material
        self.loss_padding_px = loss_padding_px
        self.accept_margin = accept_margin
        self.min_sheet_utility = min_sheet_utility

    # --- loss -----------------------------------------------------------

    def asymmetric_loss(self, rendered_dark: np.ndarray, target_dark: np.ndarray) -> float:
        diff = rendered_dark - target_dark
        over = np.maximum(0.0, diff)
        under = np.maximum(0.0, -diff)
        return float(
            self.material.overdark_penalty * np.mean(over * over)
            + self.material.underdark_penalty * np.mean(under * under)
        )

    # --- acceptance -----------------------------------------------------

    def accept(
        self,
        sheet: StrokeSheet,
        state: DrawingState,
        allow_single: bool = False,
        min_strokes: int = 2,
        allowed_mask: Optional[np.ndarray] = None,
        leakage_tolerance: float = 1.0,
        inside_ratio: float = 0.0,
        overfill_safety_margin: float = 1.0,
        overfill_limit: float = 1.0,
        hard_clip_to_allowed_mask: bool = True,
    ) -> AcceptResult:
        """Try to accept a sheet against the current drawing state.

        Returns an ``AcceptResult`` with either the accepted sheet or a
        rejection reason.

        Mass-fill passes pass an ``allowed_mask`` together with leakage
        tolerances and inside-ratio requirements; tone/detail passes
        leave those at permissive defaults.
        """
        strokes = sheet.strokes
        if not strokes:
            return AcceptResult(False, None, "empty")
        if not allow_single and len(strokes) < min_strokes:
            return AcceptResult(False, None, "too_few_strokes")

        bbox = self.renderer.strokes_bbox(strokes, state.target.shape, self.loss_padding_px)
        if bbox is None:
            return AcceptResult(False, None, "bad_bbox")
        y0, y1, x0, x1 = bbox

        width_px = sheet.width_px
        if width_px is None and strokes:
            width_px = float(np.median([s.width_px for s in strokes]))
        footprint = self.renderer.render_footprint(strokes, bbox, width_px=width_px)
        f_sum = float(footprint.sum())
        if f_sum <= 1e-8:
            return AcceptResult(False, None, "zero_footprint")

        # Leakage check (mass-fill primarily)
        if allowed_mask is not None:
            local_mask = allowed_mask[y0:y1, x0:x1].astype(np.float32)
            inside = float((footprint * local_mask).sum())
            ratio_inside = inside / (f_sum + 1e-8)
            light_leak = float((footprint * (1.0 - local_mask)).sum()) / (f_sum + 1e-8)
            if ratio_inside < inside_ratio:
                return AcceptResult(
                    False,
                    None,
                    "leakage",
                    {"inside_ratio": ratio_inside, "light_leak": light_leak},
                )
            if light_leak > leakage_tolerance:
                return AcceptResult(
                    False,
                    None,
                    "leakage",
                    {"inside_ratio": ratio_inside, "light_leak": light_leak},
                )
            if hard_clip_to_allowed_mask:
                footprint = footprint * local_mask
                f_sum = float(footprint.sum())
                if f_sum <= 1e-8:
                    return AcceptResult(False, None, "zero_footprint")

        target_local = state.target[y0:y1, x0:x1]
        before_mass = state.graphite[y0:y1, x0:x1]
        before_dark = self.graphite.mass_to_darkness(before_mass)

        after_mass = before_mass + footprint * sheet.gain
        after_dark = self.graphite.mass_to_darkness(after_mass)

        # Overfill risk check (mass-fill): evaluate the actual hypothetical
        # after-state instead of only proximity-to-target before drawing.
        if overfill_limit < 1.0 and allowed_mask is not None:
            overfill = (after_dark > target_local + overfill_safety_margin).astype(np.float32)
            risk = float((footprint * overfill).sum()) / (f_sum + 1e-8)
            if risk > overfill_limit:
                return AcceptResult(False, None, "overfill", {"overfill_risk": risk})

        before_loss = self.asymmetric_loss(before_dark, target_local)
        after_loss = self.asymmetric_loss(after_dark, target_local)

        residual = np.maximum(0.0, target_local - before_dark)
        utility = float((footprint * residual).sum()) / (f_sum + 1e-8)

        metrics = {
            "before_loss": before_loss,
            "after_loss": after_loss,
            "utility": utility,
        }
        if after_loss >= before_loss - self.accept_margin:
            return AcceptResult(False, None, "loss_not_improved", metrics)
        if utility < self.min_sheet_utility:
            return AcceptResult(False, None, "low_utility", metrics)

        state.graphite[y0:y1, x0:x1] = after_mass
        for s in strokes:
            s.gain = sheet.gain
        self._update_history(sheet, footprint, bbox, state)
        return AcceptResult(True, sheet, "accepted", metrics)

    # --- history --------------------------------------------------------

    def _update_history(
        self, sheet: StrokeSheet, footprint: np.ndarray, bbox: BBox, state: DrawingState
    ) -> None:
        y0, y1, x0, x1 = bbox
        angle = self._sheet_average_angle(sheet)
        c = math.cos(2.0 * angle)
        s = math.sin(2.0 * angle)
        state.history_cos2[y0:y1, x0:x1] += footprint * c
        state.history_sin2[y0:y1, x0:x1] += footprint * s
        state.history_mass[y0:y1, x0:x1] += footprint
        state.pass_count[y0:y1, x0:x1] += (footprint > 0.16).astype(np.float32)

    @staticmethod
    def _sheet_average_angle(sheet: StrokeSheet) -> float:
        if not sheet.strokes:
            return sheet.angle
        c = 0.0
        s = 0.0
        for stroke in sheet.strokes:
            if len(stroke.points) < 2:
                continue
            x0, y0 = stroke.points[0]
            x1, y1 = stroke.points[-1]
            a = math.atan2(y1 - y0, x1 - x0)
            c += math.cos(2.0 * a)
            s += math.sin(2.0 * a)
        return 0.5 * math.atan2(s, c)
