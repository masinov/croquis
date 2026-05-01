"""
MassHatchPrePass.

A coarse, leakage-safe graphite prefill that uses target-darkness tonal bands
and clipped hatch supports. Each darker band gets one additional hatch layer
on top of the lighter ones, which makes the system inherently safe against
"dark zone hatches leaking into lighter zones": darker masks are nested
strict subsets of lighter masks, so a hatch clipped to a band can only land
on pixels that are at least as dark as the band threshold.

The pass deposits only a controlled fraction of the *required* graphite mass:

    target_mass     = -log(1 - target_darkness) / beta
    desired_prefill = strength * target_mass
    prefill_residual_mass = max(0, desired_prefill - graphite)

Hatches are emitted only where ``prefill_residual_mass`` is meaningful, the
allowed mask is eroded by a safe margin, and the stroke acceptor enforces a
strict ``inside_ratio`` and ``leakage_tolerance``. Vector geometry is also
clipped to the eroded mask before submission so the final SVG does not
contain strokes visibly crossing a band boundary.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from . import numerics
from .config import MassHatchLayerConfig
from .passes_base import DrawingContext
from .types import DrawingState, PassReport, Point, Stroke, StrokeSheet


class MassHatchPrePass:
    name = "mass_fill"
    layer_kind = "mass_fill"
    base_layer = 0

    def __init__(self, cfg: MassHatchLayerConfig):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    # ------------------------------------------------------------------

    def run(self, ctx: DrawingContext, state: DrawingState) -> dict:
        cfg = self.cfg
        feats = ctx.features
        report = PassReport(name=self.name, layer_kind=self.layer_kind)
        residual_before = ctx.graphite_model.residual(state.target, state.graphite)
        report.mean_residual_before = float(residual_before.mean())
        report.peak_residual_before = float(residual_before.max())

        # 1. Compute required graphite mass and the prefill mass we want to lay.
        target_mass = ctx.graphite_model.darkness_to_required_mass(state.target)
        desired_prefill = cfg.strength * target_mass
        prefill_residual_mass = np.maximum(0.0, desired_prefill - state.graphite)

        # 2. Tonal thresholds. Each band darker than the previous; each band's
        # allowed mask is a strict subset of the previous, which prevents
        # leakage from dark hatches into lighter regions.
        thresholds = self._build_thresholds(cfg.band_min, cfg.band_max, cfg.band_count)

        h, w = state.target.shape
        # Estimate erosion in pixels from safe margin.
        erode_iters = max(0, int(round(cfg.safe_margin_px)))
        layers = ctx.layers.reserve(self.layer_kind, cfg.band_count)

        for band_idx, threshold in enumerate(thresholds):
            mass_threshold = max(cfg.min_mass_to_fill, 0.0)
            mask = (state.target >= threshold) & (prefill_residual_mass > mass_threshold)
            mask = numerics.remove_small_objects(mask, cfg.min_region_area_px)
            if erode_iters > 0:
                mask = numerics.binary_erode(mask, erode_iters)

            if not np.any(mask):
                continue

            angle_deg = cfg.angle_schedule_deg[band_idx % len(cfg.angle_schedule_deg)]
            mechanical_angle = math.radians(angle_deg)

            # 3. Connected components.
            labels, n = numerics.label_connected_components(mask)
            for label_id in range(1, n + 1):
                comp = labels == label_id
                area = int(comp.sum())
                if area < cfg.min_region_area_px:
                    continue
                if area > cfg.max_region_area_px:
                    # Subdivide oversized components by tiling the bbox.
                    self._hatch_oversized(
                        ctx, state, comp, mechanical_angle, layers[band_idx], threshold, report
                    )
                    continue
                self._hatch_component(
                    ctx, state, comp, mechanical_angle, layers[band_idx], threshold, report
                )

            # Refresh prefill_residual_mass after this band so subsequent darker
            # bands plan against the latest graphite state.
            prefill_residual_mass = np.maximum(0.0, desired_prefill - state.graphite)

        residual_after = ctx.graphite_model.residual(state.target, state.graphite)
        report.mean_residual_after = float(residual_after.mean())
        report.peak_residual_after = float(residual_after.max())
        d = report.as_dict()
        state.reports.append(d)
        return d

    # ------------------------------------------------------------------

    def _build_thresholds(self, lo: float, hi: float, count: int) -> List[float]:
        if count <= 1:
            return [lo]
        step = (hi - lo) / float(count - 1)
        return [lo + i * step for i in range(count)]

    def _hatch_component(
        self,
        ctx: DrawingContext,
        state: DrawingState,
        component: np.ndarray,
        mechanical_angle: float,
        layer: int,
        threshold: float,
        report: PassReport,
    ) -> None:
        cfg = self.cfg
        feats = ctx.features
        # Bounding box of the component.
        ys, xs = np.nonzero(component)
        if xs.size == 0:
            return
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1

        # Field-aware angle: blend mechanical with mean field orientation
        # weighted by coherence and residual. This makes the pre-pass quick
        # and organized, but not oblivious to contours.
        cos2_local = feats.base_cos2[by0:by1, bx0:bx1]
        sin2_local = feats.base_sin2[by0:by1, bx0:bx1]
        coh_local = feats.coherence[by0:by1, bx0:bx1]
        mask_local = component[by0:by1, bx0:bx1].astype(np.float32)
        weights = mask_local * (0.05 + coh_local)
        wsum = float(weights.sum()) + 1e-8
        c = float((cos2_local * weights).sum()) / wsum
        s = float((sin2_local * weights).sum()) / wsum
        field_angle = 0.5 * math.atan2(s, c)
        mean_coh = float((coh_local * mask_local).sum()) / (float(mask_local.sum()) + 1e-8)
        follow = float(np.clip(cfg.follow_field * mean_coh, 0.0, 1.0))
        angle = numerics.blend_unoriented_angle(mechanical_angle, field_angle, 1.0 - follow)

        # Generate hatch line segments inside the component.
        strokes = self._generate_hatch_strokes(
            mask=component[by0:by1, bx0:bx1].astype(bool),
            origin=(bx0, by0),
            angle=angle,
            spacing_px=cfg.hatch_spacing_px,
            min_length_px=cfg.min_stroke_length_px,
            max_length_px=cfg.max_stroke_length_px,
            end_gap_px=cfg.end_gap_px,
            stroke_width_px=ctx.config.material.stroke_width_px,
            gain=cfg.stroke_gain,
            layer=layer,
            material=cfg.material,
        )
        if not strokes:
            return

        for chunk in self._chunk_strokes(strokes, state.target.shape):
            sheet = StrokeSheet(
                strokes=chunk,
                layer=layer,
                angle=angle,
                gain=cfg.stroke_gain,
                kind=self.layer_kind,
                material=cfg.material,
                width_px=ctx.config.material.stroke_width_px,
            )
            report.candidates += 1
            result = ctx.acceptor.accept(
                sheet=sheet,
                state=state,
                allow_single=True,
                allowed_mask=component,
                leakage_tolerance=cfg.leakage_tolerance,
                inside_ratio=cfg.inside_ratio,
                overfill_safety_margin=cfg.overfill_safety_margin,
                overfill_limit=cfg.overfill_limit,
                hard_clip_to_allowed_mask=cfg.hard_clip_to_allowed_mask,
            )
            if result.accepted and result.sheet is not None:
                state.strokes.extend(result.sheet.strokes)
                report.accepted_sheets += 1
                report.accepted_strokes += len(result.sheet.strokes)
            else:
                report.add_rejection(result.reason)

    def _hatch_oversized(
        self,
        ctx: DrawingContext,
        state: DrawingState,
        component: np.ndarray,
        mechanical_angle: float,
        layer: int,
        threshold: float,
        report: PassReport,
    ) -> None:
        """Tile a large component into smaller sub-rectangles and hatch each."""
        ys, xs = np.nonzero(component)
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        # Estimate tile size from area target.
        area = int(component.sum())
        target_area = self.cfg.max_region_area_px
        tiles_needed = max(1, int(math.ceil(area / float(target_area))))
        # Use a roughly square tiling.
        tiles_per_axis = max(1, int(math.ceil(math.sqrt(float(tiles_needed)))))
        tile_h = max(1, (by1 - by0) // tiles_per_axis)
        tile_w = max(1, (bx1 - bx0) // tiles_per_axis)
        for ty in range(by0, by1, tile_h):
            for tx in range(bx0, bx1, tile_w):
                ty1 = min(by1, ty + tile_h)
                tx1 = min(bx1, tx + tile_w)
                sub = np.zeros_like(component)
                sub[ty:ty1, tx:tx1] = component[ty:ty1, tx:tx1]
                if int(sub.sum()) < self.cfg.min_region_area_px:
                    continue
                self._hatch_component(
                    ctx, state, sub, mechanical_angle, layer, threshold, report
                )

    def _chunk_strokes(self, strokes: List[Stroke], shape: Tuple[int, int]) -> List[List[Stroke]]:
        cfg = self.cfg
        chunks: List[List[Stroke]] = []
        current: List[Stroke] = []
        for stroke in strokes:
            trial = current + [stroke]
            if current and (
                len(trial) > cfg.max_strokes_per_mass_sheet
                or self._bbox_area(trial, shape) > cfg.max_mass_sheet_bbox_area_px
            ):
                chunks.append(current)
                current = [stroke]
            else:
                current = trial
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _bbox_area(strokes: List[Stroke], shape: Tuple[int, int]) -> int:
        h, w = shape
        xs: List[float] = []
        ys: List[float] = []
        for stroke in strokes:
            for x, y in stroke.points:
                xs.append(x)
                ys.append(y)
        if not xs:
            return 0
        x0 = max(0, int(math.floor(min(xs))))
        x1 = min(w, int(math.ceil(max(xs) + 1)))
        y0 = max(0, int(math.floor(min(ys))))
        y1 = min(h, int(math.ceil(max(ys) + 1)))
        return max(0, x1 - x0) * max(0, y1 - y0)

    # ------------------------------------------------------------------

    def _generate_hatch_strokes(
        self,
        mask: np.ndarray,
        origin: Tuple[int, int],
        angle: float,
        spacing_px: float,
        min_length_px: float,
        max_length_px: float,
        end_gap_px: float,
        stroke_width_px: float,
        gain: float,
        layer: int,
        material: str,
    ) -> List[Stroke]:
        """Generate parallel hatch line segments clipped to ``mask``.

        ``origin`` is the (x0, y0) absolute pixel location of mask[0, 0].
        Output strokes are in absolute image coordinates.
        """
        h, w = mask.shape
        if h == 0 or w == 0:
            return []
        ux, uy = math.cos(angle), math.sin(angle)
        nx, ny = -uy, ux  # normal direction in mask-local coords
        ox, oy = origin

        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return []
        # Project all mask pixels onto the normal axis.
        p = xs.astype(np.float32) * nx + ys.astype(np.float32) * ny
        p_min, p_max = float(p.min()), float(p.max())
        diag = math.hypot(w, h) + 2.0
        spacing = max(0.75, float(spacing_px))
        line_p = p_min

        strokes: List[Stroke] = []
        max_lines = max(1, int(math.ceil((p_max - p_min + spacing) / spacing)) + 2)
        line_count = 0
        while line_p <= p_max + spacing and line_count < max_lines:
            cx, cy = nx * line_p, ny * line_p
            ax, ay = cx - ux * diag, cy - uy * diag
            bx, by = cx + ux * diag, cy + uy * diag
            n_samples = max(4, int(diag * 1.5))
            xs_line = np.linspace(ax, bx, n_samples)
            ys_line = np.linspace(ay, by, n_samples)
            xi = np.rint(xs_line).astype(np.int32)
            yi = np.rint(ys_line).astype(np.int32)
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
                p0 = (float(xs_line[start]), float(ys_line[start]))
                p1 = (float(xs_line[end]), float(ys_line[end]))
                seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if seg_len < min_length_px:
                    continue
                # Apply end gap so strokes do not run all the way to the mask boundary.
                shrink = float(np.clip(end_gap_px / max(seg_len, 1e-8), 0.0, 0.45))
                t0s = shrink
                t1s = 1.0 - shrink
                # Subdivide if longer than max_length_px.
                effective_len = seg_len * (t1s - t0s)
                pieces = max(1, int(math.ceil(effective_len / max(max_length_px, 1e-6))))
                for piece in range(pieces):
                    pt0 = t0s + (t1s - t0s) * (piece / pieces)
                    pt1 = t0s + (t1s - t0s) * ((piece + 1) / pieces)
                    if pieces > 1:
                        # extra small inter-piece gap
                        gap_t = (end_gap_px * 0.5) / max(seg_len, 1e-8)
                        pt0 = min(1.0, pt0 + gap_t * (1 if piece > 0 else 0))
                        pt1 = max(0.0, pt1 - gap_t * (1 if piece < pieces - 1 else 0))
                    if pt1 <= pt0:
                        continue
                    q0 = (
                        p0[0] + (p1[0] - p0[0]) * pt0 + ox,
                        p0[1] + (p1[1] - p0[1]) * pt0 + oy,
                    )
                    q1 = (
                        p0[0] + (p1[0] - p0[0]) * pt1 + ox,
                        p0[1] + (p1[1] - p0[1]) * pt1 + oy,
                    )
                    length = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
                    if length < min_length_px:
                        continue
                    strokes.append(
                        Stroke(
                            points=[q0, q1],
                            layer=layer,
                            width_px=stroke_width_px,
                            gain=gain,
                            kind=self.layer_kind,
                            material=material,
                        )
                    )
            line_p += spacing
            line_count += 1
        return strokes
