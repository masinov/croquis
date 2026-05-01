#!/usr/bin/env python3
"""
residual_pencil_plotter_optimizer.py

Field-guided residual pencil path generator for plotters.

This version deliberately removes the previous connected-component hatch-fill
model. It does not fill blobs with clipped parallel lines. The drawing primitive
is now a small sheet of streamlines traced through a continuous orientation
field derived from the target image. Each pass updates the residual and traces
new sheets only where the drawing is still too light.

Core model
----------
Target darkness T in [0, 1]. Graphite mass G accumulates constructively.
Rendered darkness is

    R = 1 - exp(-beta * G)

Residual is

    E = max(0, T - R)

Each accepted stroke sheet adds positive graphite mass; no erasure or alpha
compositing is used.

Pipeline
--------
1. Convert image to calibrated darkness.
2. Compute a structure-tensor orientation field; strokes follow value contours.
3. Optionally add a sparse structural pass from strong image edges.
4. Repeat residual passes:
   - compute residual
   - compose a drawing field from image orientation, broad-pass direction in
     low-structure zones, and history/reinforcement
   - sample blue-noise-like seeds from the residual
   - generate local streamline sheets from neighboring seeds
   - accept a sheet only if it improves asymmetric constructive loss
5. Export SVG paths and optional graphite-model preview PNG.

Dependencies
------------
Required: numpy, pillow
Optional: scipy

Example
-------
python residual_pencil_plotter_optimizer.py input.jpg output.svg \
    --width-mm 180 --max-passes 20 --preview-png preview.png --debug-dir debug
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import random
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    from scipy.ndimage import gaussian_filter, sobel, distance_transform_edt
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


Point = Tuple[float, float]
BBox = Tuple[int, int, int, int]  # y0, y1, x0, x1


@dataclasses.dataclass
class Stroke:
    points: List[Point]
    layer: int
    width_px: float = 1.0
    gain: float = 0.06
    kind: str = "tone"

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
        )


@dataclasses.dataclass
class StrokeSheet:
    strokes: List[Stroke]
    layer: int
    angle: float
    gain: float
    kind: str = "tone"


@dataclasses.dataclass
class PatchPlan:
    """A local drawing decision: one small hatch packet around a seed.

    This is the meso-scale primitive missing from pure streamlines. A packet
    has an intended local scale, length, direction, support radius, and
    curvature budget. Strokes are generated as a small grouped gesture, not as
    free-flowing global vector-field hairs.
    """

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


@dataclasses.dataclass
class PencilConfig:
    # Output geometry
    width_mm: float = 180.0
    max_size_px: int = 720

    # Tone preparation
    gamma: float = 0.95
    auto_levels: bool = True
    white_percentile: float = 6.0
    black_percentile: float = 99.2
    target_blur_sigma: float = 0.55

    # Orientation field
    tensor_sigma: float = 2.2
    orientation_smooth_sigma: float = 2.0
    low_coherence_broad_angle_weight: float = 0.82
    broad_angles_deg: Tuple[float, ...] = (32.0, -24.0, 12.0, -54.0, 68.0)
    history_weight: float = 0.36
    reinforcement_angle_deg: float = 38.0
    strong_reinforcement_angle_deg: float = 58.0

    # Constructive passes
    max_passes: int = 18
    candidate_seeds_per_pass: int = 900
    max_sheets_per_pass: int = 120
    stop_mean_residual: float = 0.012
    stop_peak_residual: float = 0.055
    residual_seed_power: float = 1.35
    min_seed_residual: float = 0.024
    seed_suppression_px: float = 5.0

    # Streamline tracing
    trace_step_px: float = 1.35
    min_stroke_length_px: float = 5.0
    max_stroke_length_initial_px: float = 48.0
    max_stroke_length_final_px: float = 18.0
    max_turn_deg: float = 34.0
    low_residual_stop_fraction: float = 0.26
    low_residual_grace_steps: int = 3
    simplify_step_px: float = 2.4

    # Streamline sheet structure
    min_sheet_strokes: int = 2
    max_sheet_strokes: int = 7
    min_sheet_spacing_px: float = 2.4
    max_sheet_spacing_px: float = 7.2
    seed_offset_jitter_px: float = 0.42
    sheet_angle_jitter_deg: float = 4.0

    # Patch packet planning. These controls replace the visual behavior of
    # long free streamlines with small local hatch packets. The scale map is
    # derived from residual support thickness and edge/detail strength.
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

    # Natural local support. Instead of hatching repeated generic packet
    # footprints, grow an irregular local support from the current residual,
    # edge barriers, orientation consistency, and distance from the seed. The
    # hatch family is then clipped to that natural local shape.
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

    # Graphite model and acceptance
    stroke_width_px: float = 1.0
    graphite_beta: float = 1.10
    graphite_gain_initial: float = 0.050
    graphite_gain_final: float = 0.032
    structural_gain: float = 0.035
    overdark_penalty: float = 9.0
    underdark_penalty: float = 1.0
    accept_margin: float = 0.000020
    min_sheet_utility: float = 0.006
    loss_padding_px: int = 4

    # Structural and detail passes
    structural_pass: bool = True
    structural_seed_count: int = 420
    structural_edge_quantile: float = 0.90
    structural_max_length_px: float = 28.0
    detail_pass: bool = True
    detail_seed_count: int = 420
    detail_edge_quantile: float = 0.86
    detail_max_length_px: float = 18.0

    # Path ordering
    optimize_travel: bool = True
    preserve_layer_order: bool = True

    # Reproducibility
    seed: int = 4


class FieldGuidedPencilOptimizer:
    def __init__(self, config: Optional[PencilConfig] = None):
        self.config = config or PencilConfig()
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_image(self, image_path: str | Path) -> Tuple[List[Stroke], dict]:
        image = self._load_image(image_path)
        value = self._image_to_value(image)
        target = self._value_to_darkness(value)
        target = self._gaussian(target, self.config.target_blur_sigma)

        base_cos2, base_sin2, coherence = self._orientation_field(target)
        edge_strength = self._edge_strength(target)

        graphite = np.zeros_like(target, dtype=np.float32)
        history_cos2 = np.zeros_like(target, dtype=np.float32)
        history_sin2 = np.zeros_like(target, dtype=np.float32)
        history_mass = np.zeros_like(target, dtype=np.float32)
        pass_count = np.zeros_like(target, dtype=np.float32)

        strokes: List[Stroke] = []
        reports: List[dict] = []

        if self.config.structural_pass:
            structural = self._structural_pass(
                target=target,
                edge_strength=edge_strength,
                base_cos2=base_cos2,
                base_sin2=base_sin2,
                coherence=coherence,
                graphite=graphite,
                history_cos2=history_cos2,
                history_sin2=history_sin2,
                history_mass=history_mass,
                pass_count=pass_count,
            )
            strokes.extend(structural)

        for pass_index in range(self.config.max_passes):
            rendered = self._mass_to_darkness(graphite)
            residual = np.maximum(0.0, target - rendered).astype(np.float32)
            mean_residual = float(residual.mean())
            peak_residual = float(residual.max())
            if mean_residual <= self.config.stop_mean_residual and peak_residual <= self.config.stop_peak_residual:
                break

            draw_cos2, draw_sin2 = self._compose_pass_orientation(
                base_cos2=base_cos2,
                base_sin2=base_sin2,
                coherence=coherence,
                history_cos2=history_cos2,
                history_sin2=history_sin2,
                history_mass=history_mass,
                residual=residual,
                pass_index=pass_index,
            )

            progress = pass_index / max(1, self.config.max_passes - 1)
            max_len = self._lerp(
                self.config.max_stroke_length_initial_px,
                self.config.max_stroke_length_final_px,
                progress,
            )
            gain = self._lerp(self.config.graphite_gain_initial, self.config.graphite_gain_final, progress)

            seed_weights = self._seed_weights(residual, coherence, edge_strength, pass_index)
            local_scale_map = self._build_local_scale_map(residual, edge_strength)
            seeds = self._sample_seeds_blue_noise(
                weights=seed_weights,
                count=self.config.candidate_seeds_per_pass,
                suppression_px=self.config.seed_suppression_px,
            )

            accepted_sheets = 0
            accepted_strokes = 0
            for seed in seeds:
                if accepted_sheets >= self.config.max_sheets_per_pass:
                    break
                x, y = seed
                local_residual = self._sample_scalar(residual, x, y)
                if local_residual < self.config.min_seed_residual:
                    continue

                if self.config.patch_packets:
                    plan = self._plan_patch(
                        seed=seed,
                        residual=residual,
                        local_scale_map=local_scale_map,
                        cos2_field=draw_cos2,
                        sin2_field=draw_sin2,
                        edge_strength=edge_strength,
                        layer=pass_index + 1,
                        gain=gain,
                        pass_max_length_px=max_len,
                        kind="tone",
                    )
                    sheet = self._generate_packet_from_patch(
                        plan=plan,
                        residual=residual,
                        cos2_field=draw_cos2,
                        sin2_field=draw_sin2,
                        edge_strength=edge_strength,
                    )
                else:
                    sheet = self._generate_streamline_sheet(
                        seed=seed,
                        residual=residual,
                        cos2_field=draw_cos2,
                        sin2_field=draw_sin2,
                        edge_strength=edge_strength,
                        layer=pass_index + 1,
                        gain=gain,
                        max_length_px=max_len,
                        kind="tone",
                    )
                if len(sheet.strokes) < self.config.min_sheet_strokes:
                    continue

                accepted = self._accept_sheet(
                    sheet=sheet,
                    target=target,
                    graphite=graphite,
                    history_cos2=history_cos2,
                    history_sin2=history_sin2,
                    history_mass=history_mass,
                    pass_count=pass_count,
                )
                if accepted is not None:
                    strokes.extend(accepted.strokes)
                    accepted_sheets += 1
                    accepted_strokes += len(accepted.strokes)

            reports.append(
                {
                    "pass": pass_index,
                    "mean_residual": mean_residual,
                    "peak_residual": peak_residual,
                    "seeds": len(seeds),
                    "accepted_sheets": accepted_sheets,
                    "accepted_strokes": accepted_strokes,
                }
            )

            if accepted_sheets == 0 and pass_index > 2:
                break

        if self.config.detail_pass:
            detail = self._detail_pass(
                target=target,
                edge_strength=edge_strength,
                base_cos2=base_cos2,
                base_sin2=base_sin2,
                coherence=coherence,
                graphite=graphite,
                history_cos2=history_cos2,
                history_sin2=history_sin2,
                history_mass=history_mass,
                pass_count=pass_count,
                layer=self.config.max_passes + 2,
            )
            strokes.extend(detail)

        if self.config.optimize_travel:
            strokes = self._order_strokes(strokes)

        metadata = {
            "target_darkness": target,
            "simulated_darkness": self._mass_to_darkness(graphite),
            "edge_strength": edge_strength,
            "coherence": coherence,
            "history_mass": history_mass,
            "pass_count": pass_count,
            "reports": reports,
        }
        return strokes, metadata

    def export_svg(
        self,
        strokes: Sequence[Stroke],
        svg_path: str | Path,
        image_shape: Tuple[int, int],
        include_layer_groups: bool = True,
    ) -> None:
        h, w = image_shape
        width_mm = self.config.width_mm
        scale = width_mm / float(w)
        height_mm = h * scale

        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm:.3f}mm" '
            f'height="{height_mm:.3f}mm" viewBox="0 0 {width_mm:.3f} {height_mm:.3f}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g fill="none" stroke="black" stroke-linecap="round" stroke-linejoin="round">',
        ]

        if include_layer_groups:
            grouped: dict[int, List[Stroke]] = {}
            for s in strokes:
                grouped.setdefault(s.layer, []).append(s)
            for layer in sorted(grouped):
                lines.append(f'<g id="layer-{layer}">')
                for s in grouped[layer]:
                    p = self._stroke_to_svg_path(s, scale)
                    if p:
                        lines.append(p)
                lines.append('</g>')
        else:
            for s in strokes:
                p = self._stroke_to_svg_path(s, scale)
                if p:
                    lines.append(p)

        lines.extend(['</g>', '</svg>'])
        Path(svg_path).write_text("\n".join(lines), encoding="utf-8")

    def save_preview_png(self, strokes: Sequence[Stroke], image_shape: Tuple[int, int], png_path: str | Path) -> None:
        """Render a graphite-model preview, not a black-ink line preview."""
        h, w = image_shape
        graphite = np.zeros((h, w), dtype=np.float32)
        for stroke in strokes:
            bbox = self._strokes_bbox([stroke], (h, w), self.config.loss_padding_px)
            if bbox is None:
                continue
            footprint = self._render_strokes_footprint([stroke], bbox)
            y0, y1, x0, x1 = bbox
            graphite[y0:y1, x0:x1] += footprint * stroke.gain
        darkness = self._mass_to_darkness(graphite)
        img = Image.fromarray(((1.0 - np.clip(darkness, 0, 1)) * 255).astype(np.uint8), mode="L")
        img.save(png_path)

    def save_debug_images(self, metadata: dict, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for key in ["target_darkness", "simulated_darkness", "edge_strength", "coherence", "history_mass", "pass_count"]:
            self._save_map(metadata[key], out / f"{key}.png")
        reports = metadata.get("reports", [])
        if reports:
            rows = ["pass,mean_residual,peak_residual,seeds,accepted_sheets,accepted_strokes"]
            for r in reports:
                rows.append(
                    f"{r['pass']},{r['mean_residual']:.6f},{r['peak_residual']:.6f},"
                    f"{r['seeds']},{r['accepted_sheets']},{r['accepted_strokes']}"
                )
            (out / "pass_reports.csv").write_text("\n".join(rows), encoding="utf-8")

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _load_image(self, image_path: str | Path) -> Image.Image:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        max_dim = max(w, h)
        if max_dim > self.config.max_size_px:
            scale = self.config.max_size_px / max_dim
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return img

    @staticmethod
    def _image_to_value(img: Image.Image) -> np.ndarray:
        arr = np.asarray(img).astype(np.float32) / 255.0
        value = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        return np.clip(value, 0.0, 1.0).astype(np.float32)

    def _value_to_darkness(self, value: np.ndarray) -> np.ndarray:
        darkness = 1.0 - value
        if self.config.auto_levels:
            lo = float(np.percentile(darkness, self.config.white_percentile))
            hi = float(np.percentile(darkness, self.config.black_percentile))
            darkness = (darkness - lo) / max(1e-6, hi - lo)
        darkness = np.power(np.clip(darkness, 0.0, 1.0), self.config.gamma)
        return np.clip(darkness, 0.0, 1.0).astype(np.float32)

    def _gaussian(self, a: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0:
            return a.astype(np.float32)
        if SCIPY_AVAILABLE:
            return gaussian_filter(a, sigma=sigma).astype(np.float32)
        img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L")
        return (np.asarray(img.filter(ImageFilter.GaussianBlur(radius=sigma))).astype(np.float32) / 255.0).astype(np.float32)

    def _gradient(self, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if SCIPY_AVAILABLE:
            return sobel(a, axis=1).astype(np.float32), sobel(a, axis=0).astype(np.float32)
        p = np.pad(a, 1, mode="edge")
        gx = (
            -p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]
            + p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
        )
        gy = (
            -p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
            + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
        )
        return gx.astype(np.float32), gy.astype(np.float32)

    def _edge_strength(self, darkness: np.ndarray) -> np.ndarray:
        gx, gy = self._gradient(self._gaussian(darkness, 0.8))
        e = np.hypot(gx, gy)
        if float(e.max()) > 1e-8:
            e /= float(e.max())
        return np.clip(e, 0.0, 1.0).astype(np.float32)

    def _orientation_field(self, darkness: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        smoothed = self._gaussian(darkness, 0.8)
        gx, gy = self._gradient(smoothed)
        jxx = self._gaussian(gx * gx, self.config.tensor_sigma)
        jyy = self._gaussian(gy * gy, self.config.tensor_sigma)
        jxy = self._gaussian(gx * gy, self.config.tensor_sigma)

        grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy + 1e-12)
        tangent = grad_angle + math.pi / 2.0
        coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
        coherence = np.clip(coherence, 0.0, 1.0).astype(np.float32)

        cos2 = np.cos(2.0 * tangent).astype(np.float32)
        sin2 = np.sin(2.0 * tangent).astype(np.float32)
        # Smooth unoriented vector field. Weight by coherence so flat areas do not inject noise.
        wc = self._gaussian(cos2 * coherence, self.config.orientation_smooth_sigma)
        ws = self._gaussian(sin2 * coherence, self.config.orientation_smooth_sigma)
        norm = np.sqrt(wc * wc + ws * ws) + 1e-8
        cos2_s = (wc / norm).astype(np.float32)
        sin2_s = (ws / norm).astype(np.float32)
        coherence_s = np.clip(self._gaussian(coherence, self.config.orientation_smooth_sigma), 0.0, 1.0).astype(np.float32)
        return cos2_s, sin2_s, coherence_s

    # ------------------------------------------------------------------
    # Pass orientation and seeding
    # ------------------------------------------------------------------

    def _compose_pass_orientation(
        self,
        base_cos2: np.ndarray,
        base_sin2: np.ndarray,
        coherence: np.ndarray,
        history_cos2: np.ndarray,
        history_sin2: np.ndarray,
        history_mass: np.ndarray,
        residual: np.ndarray,
        pass_index: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        broad_angle = math.radians(self.config.broad_angles_deg[pass_index % len(self.config.broad_angles_deg)])
        broad_cos2 = math.cos(2.0 * broad_angle)
        broad_sin2 = math.sin(2.0 * broad_angle)

        struct_w = np.clip(coherence, 0.0, 1.0) ** 0.55
        broad_w = (1.0 - struct_w) * self.config.low_coherence_broad_angle_weight
        cos2 = struct_w * base_cos2 + broad_w * broad_cos2
        sin2 = struct_w * base_sin2 + broad_w * broad_sin2

        # History: continue or rotate previous local direction when a zone remains dark.
        hm = history_mass
        hnorm = np.sqrt(history_cos2 * history_cos2 + history_sin2 * history_sin2) + 1e-8
        hcos = history_cos2 / hnorm
        hsin = history_sin2 / hnorm

        residual_strength = np.clip(residual / 0.28, 0.0, 1.0)
        hist_w = np.clip(hm / (hm + 1.25), 0.0, 1.0) * self.config.history_weight
        hist_w *= residual_strength

        delta = math.radians(self.config.reinforcement_angle_deg)
        strong_delta = math.radians(self.config.strong_reinforcement_angle_deg)
        use_strong = residual > 0.34
        sign = 1.0 if pass_index % 2 == 0 else -1.0
        rot = np.where(use_strong, strong_delta, delta) * sign
        rcos = np.cos(2.0 * rot)
        rsin = np.sin(2.0 * rot)
        rotated_hcos = hcos * rcos - hsin * rsin
        rotated_hsin = hcos * rsin + hsin * rcos

        cos2 = (1.0 - hist_w) * cos2 + hist_w * rotated_hcos
        sin2 = (1.0 - hist_w) * sin2 + hist_w * rotated_hsin
        norm = np.sqrt(cos2 * cos2 + sin2 * sin2) + 1e-8
        return (cos2 / norm).astype(np.float32), (sin2 / norm).astype(np.float32)

    def _seed_weights(
        self,
        residual: np.ndarray,
        coherence: np.ndarray,
        edge_strength: np.ndarray,
        pass_index: int,
    ) -> np.ndarray:
        # Use a lightly smoothed residual for seed probability; tracing still stops on raw residual.
        sigma = self._lerp(1.4, 0.55, pass_index / max(1, self.config.max_passes - 1))
        r = self._gaussian(residual, sigma)
        w = np.power(np.clip(r, 0.0, 1.0), self.config.residual_seed_power)
        # Favor coherent zones, but do not exclude smooth tone areas.
        w *= 0.55 + 0.45 * coherence
        # Slight edge term helps preserve target structure without becoming an edge detector.
        w *= 0.85 + 0.25 * edge_strength
        w[r < self.config.min_seed_residual] = 0.0
        return w.astype(np.float32)

    def _sample_seeds_blue_noise(
        self,
        weights: np.ndarray,
        count: int,
        suppression_px: float,
    ) -> List[Point]:
        h, w = weights.shape
        flat = weights.ravel().astype(np.float64)
        total = float(flat.sum())
        if total <= 1e-12:
            return []
        p = flat / total
        # Oversample, then suppress locally. This is an inexpensive blue-noise approximation.
        candidate_count = min(flat.size, max(count * 5, count + 50))
        idx = np.random.choice(flat.size, size=candidate_count, replace=True, p=p)
        suppressed = np.zeros((h, w), dtype=bool)
        seeds: List[Point] = []
        r = max(1, int(round(suppression_px)))
        for k in idx:
            y, x = divmod(int(k), w)
            if weights[y, x] <= 0 or suppressed[y, x]:
                continue
            seeds.append((float(x) + random.uniform(-0.35, 0.35), float(y) + random.uniform(-0.35, 0.35)))
            y0, y1 = max(0, y - r), min(h, y + r + 1)
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            suppressed[y0:y1, x0:x1] = True
            if len(seeds) >= count:
                break
        return seeds

    # ------------------------------------------------------------------
    # Patch packet planning and generation
    # ------------------------------------------------------------------

    def _build_local_scale_map(self, residual: np.ndarray, edge_strength: np.ndarray) -> np.ndarray:
        """Estimate the local drawing scale at every pixel.

        Broad residual supports get a larger scale, while edges and fine
        structures get a smaller scale. The result drives packet length,
        support radius, spacing, and stroke count.
        """
        active = residual > (self.config.min_seed_residual * 0.65)
        if SCIPY_AVAILABLE:
            thickness = distance_transform_edt(active).astype(np.float32)
        else:
            thickness = self._fallback_distance_transform(active)

        # Smooth slightly so neighboring seeds inside one patch agree on scale.
        thickness = self._gaussian(thickness, 1.0)
        r = np.clip(residual / 0.35, 0.0, 1.0)
        edge = np.clip(edge_strength, 0.0, 1.0)

        scale = self.config.min_patch_scale_px + 1.85 * thickness
        scale *= 1.0 + self.config.patch_scale_residual_boost * r
        scale *= 1.0 - self.config.patch_scale_edge_shorten * edge
        scale = np.clip(scale, self.config.min_patch_scale_px, self.config.max_patch_scale_px)
        scale[~active] = self.config.min_patch_scale_px
        return scale.astype(np.float32)

    def _fallback_distance_transform(self, active: np.ndarray) -> np.ndarray:
        """Small dependency-free distance transform fallback."""
        work = active.astype(bool).copy()
        dist = np.zeros(active.shape, dtype=np.float32)
        depth = 0.0
        while np.any(work):
            depth += 1.0
            eroded = np.zeros_like(work)
            if work.shape[0] > 2 and work.shape[1] > 2:
                core = work[1:-1, 1:-1]
                eroded[1:-1, 1:-1] = (
                    core
                    & work[:-2, 1:-1]
                    & work[2:, 1:-1]
                    & work[1:-1, :-2]
                    & work[1:-1, 2:]
                    & work[:-2, :-2]
                    & work[:-2, 2:]
                    & work[2:, :-2]
                    & work[2:, 2:]
                )
            boundary = work & ~eroded
            dist[boundary] = depth
            work = eroded
        return dist

    def _plan_patch(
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
    ) -> PatchPlan:
        x, y = seed
        local_r = self._sample_scalar(residual, x, y)
        local_scale = self._sample_scalar(local_scale_map, x, y)
        local_edge = self._sample_scalar(edge_strength, x, y)

        angle = self._sample_angle(cos2_field, sin2_field, x, y)
        angle += math.radians(random.uniform(-self.config.packet_angle_jitter_deg, self.config.packet_angle_jitter_deg))

        # Scale-driven length, capped by the pass-level length. Fine patches get
        # short intended gestures; broad residual tone receives longer ones.
        center_length = self.config.patch_length_scale * local_scale
        center_length *= 0.82 + 0.55 * np.clip(local_r / 0.35, 0.0, 1.0)
        center_length *= 1.0 - 0.25 * local_edge
        center_length = float(np.clip(center_length, self.config.min_stroke_length_px, pass_max_length_px))

        spacing_scale = self.config.detail_spacing_scale if kind in {"detail", "structure"} else self.config.patch_spacing_scale
        spacing = float(np.clip(spacing_scale * local_scale, self.config.min_sheet_spacing_px, self.config.max_sheet_spacing_px))

        count_f = self.config.min_packet_strokes + (local_scale / self.config.max_patch_scale_px) * (
            self.config.max_packet_strokes - self.config.min_packet_strokes
        )
        count_f += 3.0 * np.clip(local_r / 0.35, 0.0, 1.0)
        stroke_count = int(np.clip(round(count_f), self.config.min_packet_strokes, self.config.max_packet_strokes))

        support_radius = float(max(center_length * self.config.support_radius_factor, local_scale * 1.2))

        if kind in {"detail", "structure"}:
            curvature_gain = self.config.detail_curvature_gain
            curvature_budget = self.config.detail_curvature_budget_deg
        else:
            curvature_gain = self.config.base_curvature_gain * (1.0 - 0.35 * local_edge)
            curvature_budget = self.config.curvature_budget_deg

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
        )

    def _generate_packet_from_patch(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> StrokeSheet:
        if self.config.natural_support:
            natural = self._generate_natural_support_sheet(
                plan=plan,
                residual=residual,
                cos2_field=cos2_field,
                sin2_field=sin2_field,
                edge_strength=edge_strength,
            )
            if natural.strokes:
                return natural

        x, y = plan.seed
        nx = -math.sin(plan.angle)
        ny = math.cos(plan.angle)

        offsets = [
            (i - (plan.stroke_count - 1) / 2.0) * plan.spacing_px
            for i in range(plan.stroke_count)
        ]

        strokes: List[Stroke] = []
        for i, off in enumerate(offsets):
            sx = x + nx * off + random.uniform(-self.config.seed_offset_jitter_px, self.config.seed_offset_jitter_px)
            sy = y + ny * off + random.uniform(-self.config.seed_offset_jitter_px, self.config.seed_offset_jitter_px)
            if not self._in_bounds(residual, sx, sy):
                continue
            if self._sample_scalar(residual, sx, sy) < self.config.min_seed_residual * 0.60:
                continue

            distance_from_center = abs(i - (plan.stroke_count - 1) / 2.0)
            length = plan.center_length_px * (1.0 - self.config.packet_length_falloff * distance_from_center)
            length *= random.uniform(0.88, 1.08)
            length = max(self.config.min_stroke_length_px, length)

            stroke = self._trace_packet_stroke(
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
            )
            if stroke is not None:
                strokes.append(stroke)

        return StrokeSheet(strokes=strokes, layer=plan.layer, angle=plan.angle, gain=plan.gain, kind=plan.kind)


    def _generate_natural_support_sheet(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> StrokeSheet:
        support = self._grow_natural_support(plan, residual, cos2_field, sin2_field, edge_strength)
        if support is None:
            return StrokeSheet(strokes=[], layer=plan.layer, angle=plan.angle, gain=plan.gain, kind=plan.kind)
        mask, bbox = support
        angle = self._support_hatch_angle(mask, bbox, plan, cos2_field, sin2_field, residual)
        strokes = self._hatch_natural_support(mask, bbox, plan, angle)
        return StrokeSheet(strokes=strokes, layer=plan.layer, angle=angle, gain=plan.gain, kind=plan.kind)

    def _grow_natural_support(
        self,
        plan: PatchPlan,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, BBox]]:
        """Grow a connected image-derived support shape around a seed."""
        h, w = residual.shape
        sx, sy = plan.seed
        if not self._in_bounds(residual, sx, sy):
            return None
        seed_r = self._sample_scalar(residual, sx, sy)
        if seed_r < self.config.min_seed_residual * 0.45:
            return None

        radius = max(plan.support_radius_px, plan.center_length_px * 0.9, plan.spacing_px * max(2.0, plan.stroke_count))
        radius *= self.config.natural_support_radius_factor
        radius = float(np.clip(radius, self.config.min_patch_scale_px * 1.5, self.config.natural_support_max_radius_px))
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
        residual_floor = max(self.config.min_seed_residual * 0.45, seed_r * self.config.natural_support_residual_floor_fraction)
        low_residual_cost = np.maximum(0.0, residual_floor - local_r) / max(residual_floor, 1e-6)

        cost = (
            self.config.natural_support_value_weight * value_cost
            + self.config.natural_support_edge_weight * local_edge
            + self.config.natural_support_orientation_weight * orient_cost
            + self.config.natural_support_distance_weight * (dist_norm ** 1.35)
            + 0.75 * low_residual_cost
        )
        candidate = (dist <= radius) & (local_r >= residual_floor) & (cost <= self.config.natural_support_cost_threshold)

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

        connected = self._connected_from_seed(candidate, sx_l, sy_l, self.config.natural_support_max_area_px)
        area = int(connected.sum())
        if area < self.config.natural_support_min_area_px:
            return None
        ys, xs = np.nonzero(connected)
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        return connected[by0:by1, bx0:bx1].astype(bool), (y0 + by0, y0 + by1, x0 + bx0, x0 + bx1)

    @staticmethod
    def _connected_from_seed(candidate: np.ndarray, seed_x: int, seed_y: int, max_area: int) -> np.ndarray:
        h, w = candidate.shape
        out = np.zeros((h, w), dtype=bool)
        if not (0 <= seed_x < w and 0 <= seed_y < h) or not candidate[seed_y, seed_x]:
            return out
        stack = [(seed_y, seed_x)]
        out[seed_y, seed_x] = True
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            if area >= max_area:
                break
            for ny in range(max(0, y - 1), min(h, y + 2)):
                for nx in range(max(0, x - 1), min(w, x + 2)):
                    if not out[ny, nx] and candidate[ny, nx]:
                        out[ny, nx] = True
                        stack.append((ny, nx))
        return out

    def _support_hatch_angle(self, mask: np.ndarray, bbox: BBox, plan: PatchPlan, cos2_field: np.ndarray, sin2_field: np.ndarray, residual: np.ndarray) -> float:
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
            cxx, cyy, cxy = float((x*x).mean()), float((y*y).mean()), float((x*y).mean())
            pca_angle = 0.5 * math.atan2(2.0 * cxy, cxx - cyy + 1e-12)
            elongation = math.sqrt(max(0.0, (cxx-cyy)**2 + 4*cxy*cxy)) / (cxx + cyy + 1e-8)
        else:
            pca_angle, elongation = plan.angle, 0.0

        a = self._blend_unoriented_angle(field_angle, plan.angle, 0.70)
        if elongation > 0.25:
            a = self._blend_unoriented_angle(a, pca_angle, 0.72)
        a += math.radians(random.uniform(-self.config.packet_angle_jitter_deg * 0.55, self.config.packet_angle_jitter_deg * 0.55))
        return a

    def _hatch_natural_support(self, mask: np.ndarray, bbox: BBox, plan: PatchPlan, angle: float) -> List[Stroke]:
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
        line_p = p_min + random.uniform(-0.35 * spacing, 0.35 * spacing)
        strokes: List[Stroke] = []
        max_lines = max(1, int(math.ceil((p_max - p_min + spacing) / max(spacing, 1e-6))) + 2)
        line_count = 0
        while line_p <= p_max + spacing and line_count < max_lines:
            if random.random() > self.config.natural_support_fill_fraction:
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
                seg_len = math.hypot(p1[0]-p0[0], p1[1]-p0[1])
                if seg_len < self.config.min_stroke_length_px * 0.65:
                    continue
                max_len = max(self.config.min_stroke_length_px, plan.center_length_px * random.uniform(0.80, 1.25))
                pieces = max(1, int(math.ceil(seg_len / max_len)))
                for piece in range(pieces):
                    t0, t1 = piece / pieces, (piece + 1) / pieces
                    gap = min(seg_len * self.config.natural_support_gap_fraction / max(pieces, 1), plan.spacing_px * 0.35)
                    shrink = gap / max(seg_len, 1e-8)
                    t0s, t1s = min(1.0, t0 + shrink), max(0.0, t1 - shrink)
                    if t1s <= t0s:
                        continue
                    q0 = (p0[0] + (p1[0]-p0[0]) * t0s, p0[1] + (p1[1]-p0[1]) * t0s)
                    q1 = (p0[0] + (p1[0]-p0[0]) * t1s, p0[1] + (p1[1]-p0[1]) * t1s)
                    q0 = (q0[0] + ux * random.uniform(-self.config.natural_support_line_jitter_px, self.config.natural_support_line_jitter_px),
                          q0[1] + uy * random.uniform(-self.config.natural_support_line_jitter_px, self.config.natural_support_line_jitter_px))
                    q1 = (q1[0] + ux * random.uniform(-self.config.natural_support_line_jitter_px, self.config.natural_support_line_jitter_px),
                          q1[1] + uy * random.uniform(-self.config.natural_support_line_jitter_px, self.config.natural_support_line_jitter_px))
                    length = math.hypot(q1[0]-q0[0], q1[1]-q0[1])
                    if length < self.config.min_stroke_length_px:
                        continue
                    curve = random.uniform(-0.18, 0.18) * plan.curvature_gain * length
                    mid = ((q0[0] + q1[0]) * 0.5 + nx * curve, (q0[1] + q1[1]) * 0.5 + ny * curve)
                    strokes.append(Stroke(
                        points=[(q0[0]+x0, q0[1]+y0), (mid[0]+x0, mid[1]+y0), (q1[0]+x0, q1[1]+y0)],
                        layer=plan.layer, width_px=self.config.stroke_width_px, gain=plan.gain, kind=plan.kind
                    ))
            line_p += spacing
            line_count += 1
        return strokes

    def _trace_packet_stroke(
        self,
        seed: Point,
        base_angle: float,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
        layer: int,
        gain: float,
        intended_length_px: float,
        support_center: Point,
        support_radius_px: float,
        curvature_gain: float,
        curvature_budget_deg: float,
        kind: str,
    ) -> Optional[Stroke]:
        local_r = self._sample_scalar(residual, seed[0], seed[1])
        stop_r = max(self.config.min_seed_residual * 0.55, local_r * self.config.low_residual_stop_fraction)
        half_len = max(self.config.min_stroke_length_px * 0.5, intended_length_px * 0.5)
        v0 = (math.cos(base_angle), math.sin(base_angle))

        forward = self._trace_packet_half(
            seed=seed,
            initial_dir=v0,
            base_angle=base_angle,
            residual=residual,
            cos2_field=cos2_field,
            sin2_field=sin2_field,
            edge_strength=edge_strength,
            max_length_px=half_len,
            stop_residual=stop_r,
            support_center=support_center,
            support_radius_px=support_radius_px,
            curvature_gain=curvature_gain,
            curvature_budget_deg=curvature_budget_deg,
        )
        backward = self._trace_packet_half(
            seed=seed,
            initial_dir=(-v0[0], -v0[1]),
            base_angle=base_angle + math.pi,
            residual=residual,
            cos2_field=cos2_field,
            sin2_field=sin2_field,
            edge_strength=edge_strength,
            max_length_px=half_len,
            stop_residual=stop_r,
            support_center=support_center,
            support_radius_px=support_radius_px,
            curvature_gain=curvature_gain,
            curvature_budget_deg=curvature_budget_deg,
        )
        points = list(reversed(backward[1:])) + forward
        points = self._simplify_polyline_spacing(points, self.config.simplify_step_px)
        if len(points) < 2:
            return None
        if self._polyline_length(points) < self.config.min_stroke_length_px:
            return None
        return Stroke(points=points, layer=layer, width_px=self.config.stroke_width_px, gain=gain, kind=kind)

    def _trace_packet_half(
        self,
        seed: Point,
        initial_dir: Point,
        base_angle: float,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
        max_length_px: float,
        stop_residual: float,
        support_center: Point,
        support_radius_px: float,
        curvature_gain: float,
        curvature_budget_deg: float,
    ) -> List[Point]:
        x, y = seed
        vx, vy = initial_dir
        points: List[Point] = [(x, y)]
        travelled = 0.0
        low_count = 0
        accumulated_turn = 0.0
        max_turn = math.radians(min(self.config.max_turn_deg, max(6.0, curvature_budget_deg)))
        curvature_budget = math.radians(curvature_budget_deg)

        while travelled < max_length_px:
            if not self._in_bounds(residual, x, y):
                break
            if math.hypot(x - support_center[0], y - support_center[1]) > support_radius_px:
                break

            r = self._sample_scalar(residual, x, y)
            if r < stop_residual:
                low_count += 1
                if low_count >= self.config.low_residual_grace_steps and travelled > self.config.min_stroke_length_px * 0.45:
                    break
            else:
                low_count = 0

            field_angle = self._sample_angle(cos2_field, sin2_field, x, y)
            # Packet strokes mostly preserve their planned gesture direction. The
            # vector field only bends them gently, preventing the flow-map/fur look.
            local_angle = self._blend_unoriented_angle(base_angle, field_angle, 1.0 - curvature_gain)
            nx, ny = math.cos(local_angle), math.sin(local_angle)
            if nx * vx + ny * vy < 0:
                nx, ny = -nx, -ny

            dot = max(-1.0, min(1.0, nx * vx + ny * vy))
            turn = math.acos(dot)
            if turn > max_turn and travelled > self.config.min_stroke_length_px * 0.5:
                break
            accumulated_turn += turn
            if accumulated_turn > curvature_budget and travelled > self.config.min_stroke_length_px * 0.5:
                break

            blend = 0.86 - 0.28 * curvature_gain
            vx = blend * vx + (1.0 - blend) * nx
            vy = blend * vy + (1.0 - blend) * ny
            norm = math.hypot(vx, vy) + 1e-8
            vx, vy = vx / norm, vy / norm

            step = self.config.trace_step_px
            x_next = x + vx * step
            y_next = y + vy * step
            if not self._in_bounds(residual, x_next, y_next):
                break

            e_here = self._sample_scalar(edge_strength, x, y)
            e_next = self._sample_scalar(edge_strength, x_next, y_next)
            if max(e_here, e_next) > self.config.edge_stop_threshold and travelled > self.config.min_stroke_length_px * 0.4:
                r_next = self._sample_scalar(residual, x_next, y_next)
                if r_next < max(stop_residual * 1.2, r * 0.62):
                    break

            x, y = x_next, y_next
            travelled += step
            points.append((x, y))

        return points

    @staticmethod
    def _blend_unoriented_angle(a: float, b: float, wa: float) -> float:
        wa = float(np.clip(wa, 0.0, 1.0))
        za = complex(math.cos(2.0 * a), math.sin(2.0 * a))
        zb = complex(math.cos(2.0 * b), math.sin(2.0 * b))
        z = wa * za + (1.0 - wa) * zb
        if abs(z) < 1e-8:
            return a
        return 0.5 * math.atan2(z.imag, z.real)

    # ------------------------------------------------------------------
    # Streamline sheets
    # ------------------------------------------------------------------

    def _generate_streamline_sheet(
        self,
        seed: Point,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
        layer: int,
        gain: float,
        max_length_px: float,
        kind: str,
    ) -> StrokeSheet:
        x, y = seed
        local_r = self._sample_scalar(residual, x, y)
        angle = self._sample_angle(cos2_field, sin2_field, x, y)
        angle += math.radians(random.uniform(-self.config.sheet_angle_jitter_deg, self.config.sheet_angle_jitter_deg))
        nx = -math.sin(angle)
        ny = math.cos(angle)

        spacing = self._spacing_from_residual(local_r)
        n_strokes = self._sheet_stroke_count(local_r)
        offsets = [(i - (n_strokes - 1) / 2.0) * spacing for i in range(n_strokes)]

        strokes: List[Stroke] = []
        for off in offsets:
            sx = x + nx * off + random.uniform(-self.config.seed_offset_jitter_px, self.config.seed_offset_jitter_px)
            sy = y + ny * off + random.uniform(-self.config.seed_offset_jitter_px, self.config.seed_offset_jitter_px)
            if not self._in_bounds(residual, sx, sy):
                continue
            if self._sample_scalar(residual, sx, sy) < self.config.min_seed_residual * 0.65:
                continue
            stroke = self._trace_streamline(
                seed=(sx, sy),
                residual=residual,
                cos2_field=cos2_field,
                sin2_field=sin2_field,
                edge_strength=edge_strength,
                layer=layer,
                gain=gain,
                max_length_px=max_length_px,
                kind=kind,
            )
            if stroke is not None:
                strokes.append(stroke)

        return StrokeSheet(strokes=strokes, layer=layer, angle=angle, gain=gain, kind=kind)

    def _trace_streamline(
        self,
        seed: Point,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
        layer: int,
        gain: float,
        max_length_px: float,
        kind: str,
    ) -> Optional[Stroke]:
        x, y = seed
        local_r = self._sample_scalar(residual, x, y)
        stop_r = max(self.config.min_seed_residual * 0.55, local_r * self.config.low_residual_stop_fraction)
        half_len = max_length_px * 0.5

        angle0 = self._sample_angle(cos2_field, sin2_field, x, y)
        v0 = (math.cos(angle0), math.sin(angle0))

        forward = self._trace_half(
            seed=seed,
            initial_dir=v0,
            residual=residual,
            cos2_field=cos2_field,
            sin2_field=sin2_field,
            edge_strength=edge_strength,
            max_length_px=half_len,
            stop_residual=stop_r,
        )
        backward = self._trace_half(
            seed=seed,
            initial_dir=(-v0[0], -v0[1]),
            residual=residual,
            cos2_field=cos2_field,
            sin2_field=sin2_field,
            edge_strength=edge_strength,
            max_length_px=half_len,
            stop_residual=stop_r,
        )
        points = list(reversed(backward[1:])) + forward
        points = self._simplify_polyline_spacing(points, self.config.simplify_step_px)
        if len(points) < 2:
            return None
        length = self._polyline_length(points)
        if length < self.config.min_stroke_length_px:
            return None
        return Stroke(points=points, layer=layer, width_px=self.config.stroke_width_px, gain=gain, kind=kind)

    def _trace_half(
        self,
        seed: Point,
        initial_dir: Point,
        residual: np.ndarray,
        cos2_field: np.ndarray,
        sin2_field: np.ndarray,
        edge_strength: np.ndarray,
        max_length_px: float,
        stop_residual: float,
    ) -> List[Point]:
        x, y = seed
        vx, vy = initial_dir
        points: List[Point] = [(x, y)]
        travelled = 0.0
        low_count = 0
        max_turn = math.radians(self.config.max_turn_deg)

        while travelled < max_length_px:
            if not self._in_bounds(residual, x, y):
                break
            r = self._sample_scalar(residual, x, y)
            if r < stop_residual:
                low_count += 1
                if low_count >= self.config.low_residual_grace_steps and travelled > self.config.min_stroke_length_px * 0.5:
                    break
            else:
                low_count = 0

            angle = self._sample_angle(cos2_field, sin2_field, x, y)
            nx, ny = math.cos(angle), math.sin(angle)
            if nx * vx + ny * vy < 0:
                nx, ny = -nx, -ny

            # Smooth direction update and stop if field turns too sharply.
            dot = max(-1.0, min(1.0, nx * vx + ny * vy))
            turn = math.acos(dot)
            if turn > max_turn and travelled > self.config.min_stroke_length_px:
                break
            blend = 0.70 if turn < max_turn else 0.45
            vx = blend * vx + (1.0 - blend) * nx
            vy = blend * vy + (1.0 - blend) * ny
            norm = math.hypot(vx, vy) + 1e-8
            vx, vy = vx / norm, vy / norm

            step = self.config.trace_step_px
            x_next = x + vx * step
            y_next = y + vy * step
            if not self._in_bounds(residual, x_next, y_next):
                break

            # Strong edge handling: do not blindly cross major boundaries unless
            # residual is high on both sides. This preserves silhouettes/features.
            e_here = self._sample_scalar(edge_strength, x, y)
            e_next = self._sample_scalar(edge_strength, x_next, y_next)
            if max(e_here, e_next) > 0.72 and travelled > self.config.min_stroke_length_px:
                r_next = self._sample_scalar(residual, x_next, y_next)
                if r_next < max(stop_residual * 1.4, r * 0.55):
                    break

            x, y = x_next, y_next
            travelled += step
            points.append((x, y))

        return points

    def _spacing_from_residual(self, residual_value: float) -> float:
        r = float(np.clip(residual_value / 0.34, 0.0, 1.0))
        spacing = self.config.max_sheet_spacing_px - (r ** 0.72) * (
            self.config.max_sheet_spacing_px - self.config.min_sheet_spacing_px
        )
        return float(np.clip(spacing, self.config.min_sheet_spacing_px, self.config.max_sheet_spacing_px))

    def _sheet_stroke_count(self, residual_value: float) -> int:
        r = float(np.clip(residual_value / 0.36, 0.0, 1.0))
        n = int(round(self.config.min_sheet_strokes + r * (self.config.max_sheet_strokes - self.config.min_sheet_strokes)))
        return int(np.clip(n, self.config.min_sheet_strokes, self.config.max_sheet_strokes))

    # ------------------------------------------------------------------
    # Structural/detail passes
    # ------------------------------------------------------------------

    def _structural_pass(
        self,
        target: np.ndarray,
        edge_strength: np.ndarray,
        base_cos2: np.ndarray,
        base_sin2: np.ndarray,
        coherence: np.ndarray,
        graphite: np.ndarray,
        history_cos2: np.ndarray,
        history_sin2: np.ndarray,
        history_mass: np.ndarray,
        pass_count: np.ndarray,
    ) -> List[Stroke]:
        cutoff = float(np.quantile(edge_strength, self.config.structural_edge_quantile))
        weights = edge_strength * (0.15 + 0.85 * target) * (edge_strength >= cutoff)
        seeds = self._sample_seeds_blue_noise(weights, self.config.structural_seed_count, suppression_px=4.0)
        residual = target.copy()
        strokes: List[Stroke] = []
        for seed in seeds:
            stroke = self._trace_streamline(
                seed=seed,
                residual=residual,
                cos2_field=base_cos2,
                sin2_field=base_sin2,
                edge_strength=edge_strength,
                layer=0,
                gain=self.config.structural_gain,
                max_length_px=self.config.structural_max_length_px,
                kind="structure",
            )
            if stroke is None:
                continue
            sheet = StrokeSheet(strokes=[stroke], layer=0, angle=self._stroke_angle(stroke), gain=self.config.structural_gain, kind="structure")
            accepted = self._accept_sheet(sheet, target, graphite, history_cos2, history_sin2, history_mass, pass_count, allow_single=True)
            if accepted is not None:
                strokes.extend(accepted.strokes)
        return strokes

    def _detail_pass(
        self,
        target: np.ndarray,
        edge_strength: np.ndarray,
        base_cos2: np.ndarray,
        base_sin2: np.ndarray,
        coherence: np.ndarray,
        graphite: np.ndarray,
        history_cos2: np.ndarray,
        history_sin2: np.ndarray,
        history_mass: np.ndarray,
        pass_count: np.ndarray,
        layer: int,
    ) -> List[Stroke]:
        rendered = self._mass_to_darkness(graphite)
        residual = np.maximum(0.0, target - rendered).astype(np.float32)
        cutoff = float(np.quantile(edge_strength, self.config.detail_edge_quantile))
        weights = edge_strength * residual * (edge_strength >= cutoff)
        seeds = self._sample_seeds_blue_noise(weights, self.config.detail_seed_count, suppression_px=3.0)
        strokes: List[Stroke] = []
        for seed in seeds:
            sheet = self._generate_streamline_sheet(
                seed=seed,
                residual=residual,
                cos2_field=base_cos2,
                sin2_field=base_sin2,
                edge_strength=edge_strength,
                layer=layer,
                gain=self.config.graphite_gain_final * 0.70,
                max_length_px=self.config.detail_max_length_px,
                kind="detail",
            )
            if not sheet.strokes:
                continue
            # Details can be single strokes, but still accepted through residual loss.
            accepted = self._accept_sheet(sheet, target, graphite, history_cos2, history_sin2, history_mass, pass_count, allow_single=True)
            if accepted is not None:
                strokes.extend(accepted.strokes)
        return strokes

    # ------------------------------------------------------------------
    # Acceptance/rendering
    # ------------------------------------------------------------------

    def _accept_sheet(
        self,
        sheet: StrokeSheet,
        target: np.ndarray,
        graphite: np.ndarray,
        history_cos2: np.ndarray,
        history_sin2: np.ndarray,
        history_mass: np.ndarray,
        pass_count: np.ndarray,
        allow_single: bool = False,
    ) -> Optional[StrokeSheet]:
        if not allow_single and len(sheet.strokes) < self.config.min_sheet_strokes:
            return None
        bbox = self._strokes_bbox(sheet.strokes, target.shape, self.config.loss_padding_px)
        if bbox is None:
            return None
        y0, y1, x0, x1 = bbox
        footprint = self._render_strokes_footprint(sheet.strokes, bbox)
        if float(footprint.sum()) <= 1e-8:
            return None

        before_mass = graphite[y0:y1, x0:x1]
        target_local = target[y0:y1, x0:x1]
        before_dark = self._mass_to_darkness(before_mass)
        before_loss = self._asymmetric_loss(before_dark, target_local)
        after_mass = before_mass + footprint * sheet.gain
        after_dark = self._mass_to_darkness(after_mass)
        after_loss = self._asymmetric_loss(after_dark, target_local)

        residual = np.maximum(0.0, target_local - before_dark)
        utility = float((footprint * residual).sum()) / (float(footprint.sum()) + 1e-8)

        if after_loss < before_loss - self.config.accept_margin and utility >= self.config.min_sheet_utility:
            graphite[y0:y1, x0:x1] = after_mass
            for s in sheet.strokes:
                s.gain = sheet.gain
            self._update_history(sheet, footprint, bbox, history_cos2, history_sin2, history_mass, pass_count)
            return sheet
        return None

    def _asymmetric_loss(self, rendered_dark: np.ndarray, target_dark: np.ndarray) -> float:
        diff = rendered_dark - target_dark
        over = np.maximum(0.0, diff)
        under = np.maximum(0.0, -diff)
        return float(
            self.config.overdark_penalty * np.mean(over * over)
            + self.config.underdark_penalty * np.mean(under * under)
        )

    def _mass_to_darkness(self, mass: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - np.exp(-self.config.graphite_beta * mass), 0.0, 1.0).astype(np.float32)

    def _render_strokes_footprint(self, strokes: Sequence[Stroke], bbox: BBox) -> np.ndarray:
        y0, y1, x0, x1 = bbox
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        draw = ImageDraw.Draw(img)
        width = max(1, int(round(self.config.stroke_width_px)))
        for stroke in strokes:
            pts = [(x - x0, y - y0) for x, y in stroke.points]
            if len(pts) >= 2:
                draw.line(pts, fill=255, width=width, joint="curve")
        img = img.filter(ImageFilter.GaussianBlur(radius=0.45))
        return (np.asarray(img).astype(np.float32) / 255.0).astype(np.float32)

    @staticmethod
    def _strokes_bbox(strokes: Sequence[Stroke], shape: Tuple[int, int], padding: int) -> Optional[BBox]:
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

    def _update_history(
        self,
        sheet: StrokeSheet,
        footprint: np.ndarray,
        bbox: BBox,
        history_cos2: np.ndarray,
        history_sin2: np.ndarray,
        history_mass: np.ndarray,
        pass_count: np.ndarray,
    ) -> None:
        y0, y1, x0, x1 = bbox
        angle = self._sheet_average_angle(sheet)
        c = math.cos(2.0 * angle)
        s = math.sin(2.0 * angle)
        history_cos2[y0:y1, x0:x1] += footprint * c
        history_sin2[y0:y1, x0:x1] += footprint * s
        history_mass[y0:y1, x0:x1] += footprint
        pass_count[y0:y1, x0:x1] += (footprint > 0.16).astype(np.float32)

    # ------------------------------------------------------------------
    # Geometry/utilities
    # ------------------------------------------------------------------

    def _sample_scalar(self, a: np.ndarray, x: float, y: float) -> float:
        h, w = a.shape
        if x < 0 or y < 0 or x > w - 1 or y > h - 1:
            return 0.0
        x0 = int(math.floor(x)); x1 = min(w - 1, x0 + 1)
        y0 = int(math.floor(y)); y1 = min(h - 1, y0 + 1)
        tx = x - x0; ty = y - y0
        v00 = float(a[y0, x0]); v10 = float(a[y0, x1])
        v01 = float(a[y1, x0]); v11 = float(a[y1, x1])
        return (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11

    def _sample_angle(self, cos2_field: np.ndarray, sin2_field: np.ndarray, x: float, y: float) -> float:
        c = self._sample_scalar(cos2_field, x, y)
        s = self._sample_scalar(sin2_field, x, y)
        return 0.5 * math.atan2(s, c)

    @staticmethod
    def _in_bounds(a: np.ndarray, x: float, y: float) -> bool:
        h, w = a.shape
        return 0.0 <= x < w - 1 and 0.0 <= y < h - 1

    @staticmethod
    def _polyline_length(points: Sequence[Point]) -> float:
        if len(points) < 2:
            return 0.0
        return float(sum(math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(points[:-1], points[1:])))

    @staticmethod
    def _simplify_polyline_spacing(points: Sequence[Point], spacing: float) -> List[Point]:
        if len(points) <= 2:
            return list(points)
        out = [points[0]]
        last = points[0]
        accum = 0.0
        for p in points[1:-1]:
            d = math.hypot(p[0] - last[0], p[1] - last[1])
            accum += d
            if accum >= spacing:
                out.append(p)
                last = p
                accum = 0.0
        out.append(points[-1])
        return out

    @staticmethod
    def _stroke_angle(stroke: Stroke) -> float:
        if len(stroke.points) < 2:
            return 0.0
        x0, y0 = stroke.points[0]
        x1, y1 = stroke.points[-1]
        return math.atan2(y1 - y0, x1 - x0)

    def _sheet_average_angle(self, sheet: StrokeSheet) -> float:
        if not sheet.strokes:
            return sheet.angle
        c = 0.0
        s = 0.0
        for stroke in sheet.strokes:
            a = self._stroke_angle(stroke)
            c += math.cos(2.0 * a)
            s += math.sin(2.0 * a)
        return 0.5 * math.atan2(s, c)

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        t = float(np.clip(t, 0.0, 1.0))
        return a * (1.0 - t) + b * t

    def _order_strokes(self, strokes: Sequence[Stroke]) -> List[Stroke]:
        if not strokes:
            return []
        if self.config.preserve_layer_order:
            grouped: dict[int, List[Stroke]] = {}
            for stroke in strokes:
                grouped.setdefault(stroke.layer, []).append(stroke)
            ordered: List[Stroke] = []
            current = (0.0, 0.0)
            for layer in sorted(grouped):
                local, current = self._nearest_neighbor_order(grouped[layer], current)
                ordered.extend(local)
            return ordered
        ordered, _ = self._nearest_neighbor_order(strokes, (0.0, 0.0))
        return ordered

    @staticmethod
    def _nearest_neighbor_order(strokes: Sequence[Stroke], start: Point) -> Tuple[List[Stroke], Point]:
        remaining = list(strokes)
        ordered: List[Stroke] = []
        current = start
        while remaining:
            cx, cy = current
            best_i = 0
            best_reverse = False
            best_d = float("inf")
            for i, stroke in enumerate(remaining):
                ds = math.hypot(stroke.start[0] - cx, stroke.start[1] - cy)
                de = math.hypot(stroke.end[0] - cx, stroke.end[1] - cy)
                if ds < best_d:
                    best_i, best_reverse, best_d = i, False, ds
                if de < best_d:
                    best_i, best_reverse, best_d = i, True, de
            chosen = remaining.pop(best_i)
            if best_reverse:
                chosen = chosen.reversed()
            ordered.append(chosen)
            current = chosen.end
        return ordered, current

    @staticmethod
    def _stroke_to_svg_path(stroke: Stroke, scale: float) -> str:
        if len(stroke.points) < 2:
            return ""
        pts = [(x * scale, y * scale) for x, y in stroke.points]
        d = [f"M {pts[0][0]:.3f} {pts[0][1]:.3f}"]
        for x, y in pts[1:]:
            d.append(f"L {x:.3f} {y:.3f}")
        stroke_width_mm = max(0.045, stroke.width_px * scale)
        return f'<path d="{" ".join(d)}" stroke-width="{stroke_width_mm:.3f}"/>'

    @staticmethod
    def _save_map(a: np.ndarray, path: Path) -> None:
        arr = np.asarray(a, dtype=np.float32)
        if float(arr.max()) > float(arr.min()):
            arr = (arr - arr.min()) / (arr.max() - arr.min())
        arr = np.clip(arr, 0.0, 1.0)
        Image.fromarray((arr * 255).astype(np.uint8), mode="L").save(path)


# Backward-compatible alias
PencilPathOptimizer = FieldGuidedPencilOptimizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Field-guided residual pencil path generator for plotters.")
    p.add_argument("input", type=str)
    p.add_argument("output", type=str)

    p.add_argument("--width-mm", type=float, default=PencilConfig.width_mm)
    p.add_argument("--max-size-px", type=int, default=PencilConfig.max_size_px)
    p.add_argument("--gamma", type=float, default=PencilConfig.gamma)
    p.add_argument("--no-auto-levels", action="store_true")
    p.add_argument("--white-percentile", type=float, default=PencilConfig.white_percentile)
    p.add_argument("--black-percentile", type=float, default=PencilConfig.black_percentile)

    p.add_argument("--max-passes", type=int, default=PencilConfig.max_passes)
    p.add_argument("--candidate-seeds-per-pass", type=int, default=PencilConfig.candidate_seeds_per_pass)
    p.add_argument("--max-sheets-per-pass", type=int, default=PencilConfig.max_sheets_per_pass)
    p.add_argument("--min-seed-residual", type=float, default=PencilConfig.min_seed_residual)

    p.add_argument("--min-stroke-length-px", type=float, default=PencilConfig.min_stroke_length_px)
    p.add_argument("--max-stroke-length-initial-px", type=float, default=PencilConfig.max_stroke_length_initial_px)
    p.add_argument("--max-stroke-length-final-px", type=float, default=PencilConfig.max_stroke_length_final_px)
    p.add_argument("--min-sheet-spacing-px", type=float, default=PencilConfig.min_sheet_spacing_px)
    p.add_argument("--max-sheet-spacing-px", type=float, default=PencilConfig.max_sheet_spacing_px)
    p.add_argument("--max-sheet-strokes", type=int, default=PencilConfig.max_sheet_strokes)
    p.add_argument("--no-patch-packets", action="store_true")
    p.add_argument("--min-patch-scale-px", type=float, default=PencilConfig.min_patch_scale_px)
    p.add_argument("--max-patch-scale-px", type=float, default=PencilConfig.max_patch_scale_px)
    p.add_argument("--patch-length-scale", type=float, default=PencilConfig.patch_length_scale)
    p.add_argument("--patch-spacing-scale", type=float, default=PencilConfig.patch_spacing_scale)
    p.add_argument("--support-radius-factor", type=float, default=PencilConfig.support_radius_factor)
    p.add_argument("--min-packet-strokes", type=int, default=PencilConfig.min_packet_strokes)
    p.add_argument("--max-packet-strokes", type=int, default=PencilConfig.max_packet_strokes)
    p.add_argument("--base-curvature-gain", type=float, default=PencilConfig.base_curvature_gain)
    p.add_argument("--detail-curvature-gain", type=float, default=PencilConfig.detail_curvature_gain)
    p.add_argument("--curvature-budget-deg", type=float, default=PencilConfig.curvature_budget_deg)
    p.add_argument("--detail-curvature-budget-deg", type=float, default=PencilConfig.detail_curvature_budget_deg)
    p.add_argument("--edge-stop-threshold", type=float, default=PencilConfig.edge_stop_threshold)
    p.add_argument("--no-natural-support", action="store_true")
    p.add_argument("--natural-support-radius-factor", type=float, default=PencilConfig.natural_support_radius_factor)
    p.add_argument("--natural-support-max-radius-px", type=float, default=PencilConfig.natural_support_max_radius_px)
    p.add_argument("--natural-support-min-area-px", type=int, default=PencilConfig.natural_support_min_area_px)
    p.add_argument("--natural-support-max-area-px", type=int, default=PencilConfig.natural_support_max_area_px)
    p.add_argument("--natural-support-cost-threshold", type=float, default=PencilConfig.natural_support_cost_threshold)
    p.add_argument("--natural-support-fill-fraction", type=float, default=PencilConfig.natural_support_fill_fraction)

    p.add_argument("--stroke-width-px", type=float, default=PencilConfig.stroke_width_px)
    p.add_argument("--graphite-beta", type=float, default=PencilConfig.graphite_beta)
    p.add_argument("--graphite-gain-initial", type=float, default=PencilConfig.graphite_gain_initial)
    p.add_argument("--graphite-gain-final", type=float, default=PencilConfig.graphite_gain_final)
    p.add_argument("--overdark-penalty", type=float, default=PencilConfig.overdark_penalty)

    p.add_argument("--no-structural-pass", action="store_true")
    p.add_argument("--structural-seed-count", type=int, default=PencilConfig.structural_seed_count)
    p.add_argument("--no-detail-pass", action="store_true")
    p.add_argument("--detail-seed-count", type=int, default=PencilConfig.detail_seed_count)
    p.add_argument("--no-travel-opt", action="store_true")

    p.add_argument("--preview-png", type=str, default=None)
    p.add_argument("--debug-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=PencilConfig.seed)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PencilConfig(
        width_mm=args.width_mm,
        max_size_px=args.max_size_px,
        gamma=args.gamma,
        auto_levels=not args.no_auto_levels,
        white_percentile=args.white_percentile,
        black_percentile=args.black_percentile,
        max_passes=args.max_passes,
        candidate_seeds_per_pass=args.candidate_seeds_per_pass,
        max_sheets_per_pass=args.max_sheets_per_pass,
        min_seed_residual=args.min_seed_residual,
        min_stroke_length_px=args.min_stroke_length_px,
        max_stroke_length_initial_px=args.max_stroke_length_initial_px,
        max_stroke_length_final_px=args.max_stroke_length_final_px,
        min_sheet_spacing_px=args.min_sheet_spacing_px,
        max_sheet_spacing_px=args.max_sheet_spacing_px,
        max_sheet_strokes=args.max_sheet_strokes,
        patch_packets=not args.no_patch_packets,
        min_patch_scale_px=args.min_patch_scale_px,
        max_patch_scale_px=args.max_patch_scale_px,
        patch_length_scale=args.patch_length_scale,
        patch_spacing_scale=args.patch_spacing_scale,
        support_radius_factor=args.support_radius_factor,
        min_packet_strokes=args.min_packet_strokes,
        max_packet_strokes=args.max_packet_strokes,
        base_curvature_gain=args.base_curvature_gain,
        detail_curvature_gain=args.detail_curvature_gain,
        curvature_budget_deg=args.curvature_budget_deg,
        detail_curvature_budget_deg=args.detail_curvature_budget_deg,
        edge_stop_threshold=args.edge_stop_threshold,
        natural_support=not args.no_natural_support,
        natural_support_radius_factor=args.natural_support_radius_factor,
        natural_support_max_radius_px=args.natural_support_max_radius_px,
        natural_support_min_area_px=args.natural_support_min_area_px,
        natural_support_max_area_px=args.natural_support_max_area_px,
        natural_support_cost_threshold=args.natural_support_cost_threshold,
        natural_support_fill_fraction=args.natural_support_fill_fraction,
        stroke_width_px=args.stroke_width_px,
        graphite_beta=args.graphite_beta,
        graphite_gain_initial=args.graphite_gain_initial,
        graphite_gain_final=args.graphite_gain_final,
        overdark_penalty=args.overdark_penalty,
        structural_pass=not args.no_structural_pass,
        structural_seed_count=args.structural_seed_count,
        detail_pass=not args.no_detail_pass,
        detail_seed_count=args.detail_seed_count,
        optimize_travel=not args.no_travel_opt,
        seed=args.seed,
    )
    optimizer = FieldGuidedPencilOptimizer(cfg)
    strokes, metadata = optimizer.process_image(args.input)
    shape = metadata["target_darkness"].shape
    optimizer.export_svg(strokes, args.output, shape)
    if args.preview_png:
        optimizer.save_preview_png(strokes, shape, args.preview_png)
    if args.debug_dir:
        optimizer.save_debug_images(metadata, args.debug_dir)
    print(f"Wrote {len(strokes)} strokes to {args.output}")
    if args.preview_png:
        print(f"Wrote graphite preview to {args.preview_png}")
    if args.debug_dir:
        print(f"Wrote debug outputs to {args.debug_dir}")


if __name__ == "__main__":
    main()
