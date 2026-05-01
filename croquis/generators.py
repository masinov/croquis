"""
Patch planning and stroke family generators.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import numpy as np

from . import numerics
from .config import TonalModelingLayerConfig
from .tracing import PacketTracer, TraceParams
from .types import BBox, PatchPlan, Point, Stroke, StrokeSheet


# ---------------------------------------------------------------------------
# Local scale map
# ---------------------------------------------------------------------------


def build_local_scale_map(
    residual: np.ndarray, edge_strength: np.ndarray, cfg: TonalModelingLayerConfig
) -> np.ndarray:
    active = residual > (cfg.min_seed_residual * 0.65)
    thickness = numerics.distance_transform(active)
    thickness = numerics.gaussian(thickness, 1.0)

    r = np.clip(residual / 0.35, 0.0, 1.0)
    edge = np.clip(edge_strength, 0.0, 1.0)

    scale = cfg.min_patch_scale_px + 1.85 * thickness
    scale *= 1.0 + cfg.patch_scale_residual_boost * r
    scale *= 1.0 - cfg.patch_scale_edge_shorten * edge
    scale = np.clip(scale, cfg.min_patch_scale_px, cfg.max_patch_scale_px)
    scale[~active] = cfg.min_patch_scale_px
    return scale.astype(np.float32)


# ---------------------------------------------------------------------------
# Patch planner
# ---------------------------------------------------------------------------


class PatchPacketPlanner:
    """Plans a small hatch packet around a seed (the meso-scale primitive)."""

    def __init__(self, cfg: TonalModelingLayerConfig, rng: random.Random):
        self.cfg = cfg
        self.rng = rng

    def plan(
        self,
        seed: Point,
        residual: np.ndarray,
        local_scale_map: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
        layer: int,
        gain: float,
        pass_max_length_px: float,
        kind: str,
        material: str = "graphite",
    ) -> PatchPlan:
        cfg = self.cfg
        x, y = seed
        local_r = numerics.sample_scalar(residual, x, y)
        local_scale = numerics.sample_scalar(local_scale_map, x, y)
        local_edge = numerics.sample_scalar(edge_strength, x, y)

        angle = numerics.sample_angle(cos2_field, sin2_field, x, y)
        angle += math.radians(
            self.rng.uniform(-cfg.packet_angle_jitter_deg, cfg.packet_angle_jitter_deg)
        )

        center_length = cfg.patch_length_scale * local_scale
        center_length *= 0.82 + 0.55 * float(np.clip(local_r / 0.35, 0.0, 1.0))
        center_length *= 1.0 - 0.25 * local_edge
        center_length = float(
            np.clip(center_length, cfg.min_stroke_length_px, pass_max_length_px)
        )

        spacing_scale = (
            cfg.detail_spacing_scale if kind in {"detail", "structure"} else cfg.patch_spacing_scale
        )
        spacing = float(
            np.clip(
                spacing_scale * local_scale,
                cfg.min_sheet_spacing_px,
                cfg.max_sheet_spacing_px,
            )
        )

        count_f = cfg.min_packet_strokes + (local_scale / cfg.max_patch_scale_px) * (
            cfg.max_packet_strokes - cfg.min_packet_strokes
        )
        count_f += 3.0 * float(np.clip(local_r / 0.35, 0.0, 1.0))
        stroke_count = int(np.clip(round(count_f), cfg.min_packet_strokes, cfg.max_packet_strokes))

        support_radius = float(
            max(center_length * cfg.support_radius_factor, local_scale * 1.2)
        )

        if kind in {"detail", "structure"}:
            curvature_gain = cfg.detail_curvature_gain
            curvature_budget = cfg.detail_curvature_budget_deg
        else:
            curvature_gain = cfg.base_curvature_gain * (1.0 - 0.35 * local_edge)
            curvature_budget = cfg.curvature_budget_deg

        return PatchPlan(
            seed=(x, y),
            layer=layer,
            kind=kind,
            angle=angle,
            center_length_px=center_length,
            stroke_count=stroke_count,
            spacing_px=spacing,
            support_radius_px=support_radius,
            curvature_gain=float(np.clip(curvature_gain, 0.0, 1.0)),
            curvature_budget_deg=float(curvature_budget),
            gain=gain,
            material=material,
        )


# ---------------------------------------------------------------------------
# Natural support generator
# ---------------------------------------------------------------------------


class NaturalSupportGenerator:
    """Grow an irregular local support shape from residual + edges + orientation."""

    def __init__(self, cfg: TonalModelingLayerConfig, rng: random.Random):
        self.cfg = cfg
        self.rng = rng

    def grow_support(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, BBox]]:
        cfg = self.cfg
        h, w = residual.shape
        sx, sy = plan.seed
        if not numerics.in_bounds(residual, sx, sy):
            return None
        seed_r = numerics.sample_scalar(residual, sx, sy)
        if seed_r < cfg.min_seed_residual * 0.45:
            return None

        radius = max(
            plan.support_radius_px,
            plan.center_length_px * 0.9,
            plan.spacing_px * max(2.0, plan.stroke_count),
        )
        radius *= cfg.natural_support_radius_factor
        radius = float(np.clip(radius, cfg.min_patch_scale_px * 1.5, cfg.natural_support_max_radius_px))
        x0 = max(0, int(math.floor(sx - radius - 2)))
        x1 = min(w, int(math.ceil(sx + radius + 3)))
        y0 = max(0, int(math.floor(sy - radius - 2)))
        y1 = min(h, int(math.ceil(sy + radius + 3)))
        if x1 <= x0 or y1 <= y0:
            return None

        local_r = residual[y0:y1, x0:x1]
        local_edge = edge_strength[y0:y1, x0:x1]
        local_c = cos2_field[y0:y1, x0:x1]
        local_s = sin2_field[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = xx.astype(np.float32) - float(sx)
        dy = yy.astype(np.float32) - float(sy)
        dist = np.sqrt(dx * dx + dy * dy)
        dist_norm = dist / max(radius, 1e-6)

        c0 = math.cos(2.0 * plan.angle)
        s0 = math.sin(2.0 * plan.angle)
        align = 0.5 * (1.0 + local_c * c0 + local_s * s0)
        orient_cost = 1.0 - np.clip(align, 0.0, 1.0)
        value_scale = max(0.035, 0.38 * seed_r + 0.035)
        value_cost = np.abs(local_r - seed_r) / value_scale
        residual_floor = max(
            cfg.min_seed_residual * 0.45,
            seed_r * cfg.natural_support_residual_floor_fraction,
        )
        low_residual_cost = np.maximum(0.0, residual_floor - local_r) / max(residual_floor, 1e-6)

        cost = (
            cfg.natural_support_value_weight * value_cost
            + cfg.natural_support_edge_weight * local_edge
            + cfg.natural_support_orientation_weight * orient_cost
            + cfg.natural_support_distance_weight * (dist_norm ** 1.35)
            + 0.75 * low_residual_cost
        )
        candidate = (
            (dist <= radius)
            & (local_r >= residual_floor)
            & (cost <= cfg.natural_support_cost_threshold)
        )

        sy_l = int(round(sy)) - y0
        sx_l = int(round(sx)) - x0
        if sy_l < 0 or sx_l < 0 or sy_l >= candidate.shape[0] or sx_l >= candidate.shape[1]:
            return None
        if not candidate[sy_l, sx_l]:
            yy_c, xx_c = np.nonzero(candidate)
            if yy_c.size == 0:
                return None
            d2 = (yy_c - sy_l) ** 2 + (xx_c - sx_l) ** 2
            best = int(np.argmin(d2))
            if d2[best] > 9:
                return None
            sy_l = int(yy_c[best])
            sx_l = int(xx_c[best])

        connected = numerics.connected_from_seed(
            candidate, sx_l, sy_l, cfg.natural_support_max_area_px
        )
        area = int(connected.sum())
        if area < cfg.natural_support_min_area_px:
            return None
        ys, xs = np.nonzero(connected)
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        return connected[by0:by1, bx0:bx1].astype(bool), (y0 + by0, y0 + by1, x0 + bx0, x0 + bx1)

    def hatch_angle(
        self,
        mask: np.ndarray,
        bbox: BBox,
        plan: PatchPlan,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        residual: np.ndarray,
    ) -> float:
        y0, y1, x0, x1 = bbox
        weights = mask.astype(np.float32) * (0.15 + residual[y0:y1, x0:x1])
        wsum = float(weights.sum()) + 1e-8
        c = float((cos2_field[y0:y1, x0:x1] * weights).sum()) / wsum
        s = float((sin2_field[y0:y1, x0:x1] * weights).sum()) / wsum
        field_angle = 0.5 * math.atan2(s, c)

        ys, xs = np.nonzero(mask)
        if xs.size >= 3:
            x = xs.astype(np.float32) - float(xs.mean())
            y = ys.astype(np.float32) - float(ys.mean())
            cxx, cyy, cxy = float((x * x).mean()), float((y * y).mean()), float((x * y).mean())
            pca_angle = 0.5 * math.atan2(2.0 * cxy, cxx - cyy + 1e-12)
            elongation = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4 * cxy * cxy)) / (cxx + cyy + 1e-8)
        else:
            pca_angle, elongation = plan.angle, 0.0

        a = numerics.blend_unoriented_angle(field_angle, plan.angle, 0.70)
        if elongation > 0.25:
            a = numerics.blend_unoriented_angle(a, pca_angle, 0.72)
        a += math.radians(
            self.rng.uniform(
                -self.cfg.packet_angle_jitter_deg * 0.55,
                self.cfg.packet_angle_jitter_deg * 0.55,
            )
        )
        return a

    def hatch(self, mask: np.ndarray, bbox: BBox, plan: PatchPlan, angle: float) -> List[Stroke]:
        cfg = self.cfg
        y0, y1, x0, x1 = bbox
        h, w = mask.shape
        if h <= 1 or w <= 1:
            return []
        ux, uy = math.cos(angle), math.sin(angle)
        nx, ny = -uy, ux
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return []
        p = xs.astype(np.float32) * nx + ys.astype(np.float32) * ny
        p_min, p_max = float(p.min()), float(p.max())
        diag = math.hypot(w, h) + 2.0
        spacing = max(0.75, plan.spacing_px)
        line_p = p_min + self.rng.uniform(-0.35 * spacing, 0.35 * spacing)
        strokes: List[Stroke] = []
        max_lines = max(1, int(math.ceil((p_max - p_min + spacing) / max(spacing, 1e-6))) + 2)
        line_count = 0
        while line_p <= p_max + spacing and line_count < max_lines:
            if self.rng.random() > cfg.natural_support_fill_fraction:
                line_p += spacing
                line_count += 1
                continue
            cx, cy = nx * line_p, ny * line_p
            ax, ay = cx - ux * diag, cy - uy * diag
            bx, by = cx + ux * diag, cy + uy * diag
            n_samples = max(4, int(diag * 1.5))
            xs_line, ys_line = np.linspace(ax, bx, n_samples), np.linspace(ay, by, n_samples)
            xi, yi = np.rint(xs_line).astype(np.int32), np.rint(ys_line).astype(np.int32)
            valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            inside = np.zeros(n_samples, dtype=bool)
            inside[valid] = mask[yi[valid], xi[valid]]
            i = 0
            while i < n_samples:
                while i < n_samples and not inside[i]:
                    i += 1
                start = i
                while i < n_samples and inside[i]:
                    i += 1
                end = i - 1
                if end <= start:
                    continue
                p0, p1 = (float(xs_line[start]), float(ys_line[start])), (float(xs_line[end]), float(ys_line[end]))
                seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if seg_len < cfg.min_stroke_length_px * 0.65:
                    continue
                max_len = max(
                    cfg.min_stroke_length_px,
                    plan.center_length_px * self.rng.uniform(0.80, 1.25),
                )
                pieces = max(1, int(math.ceil(seg_len / max_len)))
                for piece in range(pieces):
                    t0, t1 = piece / pieces, (piece + 1) / pieces
                    gap = min(
                        seg_len * cfg.natural_support_gap_fraction / max(pieces, 1),
                        plan.spacing_px * 0.35,
                    )
                    shrink = gap / max(seg_len, 1e-8)
                    t0s, t1s = min(1.0, t0 + shrink), max(0.0, t1 - shrink)
                    if t1s <= t0s:
                        continue
                    q0 = (
                        p0[0] + (p1[0] - p0[0]) * t0s,
                        p0[1] + (p1[1] - p0[1]) * t0s,
                    )
                    q1 = (
                        p0[0] + (p1[0] - p0[0]) * t1s,
                        p0[1] + (p1[1] - p0[1]) * t1s,
                    )
                    q0 = (
                        q0[0] + ux * self.rng.uniform(-cfg.natural_support_line_jitter_px, cfg.natural_support_line_jitter_px),
                        q0[1] + uy * self.rng.uniform(-cfg.natural_support_line_jitter_px, cfg.natural_support_line_jitter_px),
                    )
                    q1 = (
                        q1[0] + ux * self.rng.uniform(-cfg.natural_support_line_jitter_px, cfg.natural_support_line_jitter_px),
                        q1[1] + uy * self.rng.uniform(-cfg.natural_support_line_jitter_px, cfg.natural_support_line_jitter_px),
                    )
                    length = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
                    if length < cfg.min_stroke_length_px:
                        continue
                    curve = self.rng.uniform(-0.18, 0.18) * plan.curvature_gain * length
                    mid = (
                        (q0[0] + q1[0]) * 0.5 + nx * curve,
                        (q0[1] + q1[1]) * 0.5 + ny * curve,
                    )
                    strokes.append(
                        Stroke(
                            points=[
                                (q0[0] + x0, q0[1] + y0),
                                (mid[0] + x0, mid[1] + y0),
                                (q1[0] + x0, q1[1] + y0),
                            ],
                            layer=plan.layer,
                            width_px=1.0,  # set by caller via material; placeholder
                            gain=plan.gain,
                            kind=plan.kind,
                            material=plan.material,
                        )
                    )
            line_p += spacing
            line_count += 1
        return strokes


# ---------------------------------------------------------------------------
# Patch packet generator
# ---------------------------------------------------------------------------


class PatchPacketGenerator:
    """Generate a sheet from a PatchPlan: tries natural support first, then a packet."""

    def __init__(
        self,
        cfg: TonalModelingLayerConfig,
        natural: NaturalSupportGenerator,
        packet_tracer: PacketTracer,
        rng: random.Random,
        stroke_width_px: float,
    ):
        self.cfg = cfg
        self.natural = natural
        self.packet_tracer = packet_tracer
        self.rng = rng
        self.stroke_width_px = stroke_width_px

    def generate(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> StrokeSheet:
        cfg = self.cfg
        if cfg.natural_support:
            sheet = self._generate_natural(plan, residual, cos2_field, sin2_field, edge_strength)
            if sheet.strokes:
                return sheet
        return self._generate_packet(plan, residual, cos2_field, sin2_field, edge_strength)

    def _generate_natural(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> StrokeSheet:
        support = self.natural.grow_support(plan, residual, cos2_field, sin2_field, edge_strength)
        if support is None:
            return StrokeSheet(strokes=[], layer=plan.layer, angle=plan.angle, gain=plan.gain, kind=plan.kind, material=plan.material)
        mask, bbox = support
        angle = self.natural.hatch_angle(mask, bbox, plan, cos2_field, sin2_field, residual)
        strokes = self.natural.hatch(mask, bbox, plan, angle)
        for s in strokes:
            s.width_px = self.stroke_width_px
        return StrokeSheet(strokes=strokes, layer=plan.layer, angle=angle, gain=plan.gain, kind=plan.kind, material=plan.material)

    def _generate_packet(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> StrokeSheet:
        cfg = self.cfg
        x, y = plan.seed
        nx = -math.sin(plan.angle)
        ny = math.cos(plan.angle)

        offsets = [
            (i - (plan.stroke_count - 1) / 2.0) * plan.spacing_px
            for i in range(plan.stroke_count)
        ]

        strokes: List[Stroke] = []
        for i, off in enumerate(offsets):
            sx = x + nx * off + self.rng.uniform(
                -cfg.seed_offset_jitter_px, cfg.seed_offset_jitter_px
            )
            sy = y + ny * off + self.rng.uniform(
                -cfg.seed_offset_jitter_px, cfg.seed_offset_jitter_px
            )
            if not numerics.in_bounds(residual, sx, sy):
                continue
            if numerics.sample_scalar(residual, sx, sy) < cfg.min_seed_residual * 0.60:
                continue

            distance_from_center = abs(i - (plan.stroke_count - 1) / 2.0)
            length = plan.center_length_px * (1.0 - cfg.packet_length_falloff * distance_from_center)
            length *= self.rng.uniform(0.88, 1.08)
            length = max(cfg.min_stroke_length_px, length)

            stroke = self.packet_tracer.trace(
                seed=(sx, sy),
                base_angle=plan.angle,
                residual=residual,
                cos2_field=cos2_field,
                sin2_field=sin2_field,
                edge_strength=edge_strength,
                layer=plan.layer,
                gain=plan.gain,
                intended_length_px=length,
                support_center=plan.seed,
                support_radius_px=plan.support_radius_px,
                curvature_gain=plan.curvature_gain,
                curvature_budget_deg=plan.curvature_budget_deg,
                kind=plan.kind,
                width_px=self.stroke_width_px,
                edge_stop_threshold=cfg.edge_stop_threshold,
                material=plan.material,
            )
            if stroke is not None:
                strokes.append(stroke)

        return StrokeSheet(strokes=strokes, layer=plan.layer, angle=plan.angle, gain=plan.gain, kind=plan.kind, material=plan.material)
