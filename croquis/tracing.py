"""Stroke tracing helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from . import numerics
from .config import TonalModelingLayerConfig
from .types import Point, Stroke


@dataclass
class TraceParams:
    trace_step_px: float
    min_stroke_length_px: float
    max_turn_deg: float
    low_residual_stop_fraction: float
    low_residual_grace_steps: int
    simplify_step_px: float

    @classmethod
    def from_config(cls, cfg: TonalModelingLayerConfig) -> "TraceParams":
        return cls(
            trace_step_px=cfg.trace_step_px,
            min_stroke_length_px=cfg.min_stroke_length_px,
            max_turn_deg=cfg.max_turn_deg,
            low_residual_stop_fraction=cfg.low_residual_stop_fraction,
            low_residual_grace_steps=cfg.low_residual_grace_steps,
            simplify_step_px=cfg.simplify_step_px,
        )


class PacketTracer:
    def __init__(self, params: TraceParams):
        self.params = params

    def trace(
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
        width_px: float,
        edge_stop_threshold: float,
        material: str = "graphite",
    ) -> Optional[Stroke]:
        p = self.params
        local_r = numerics.sample_scalar(residual, seed[0], seed[1])
        stop_r = max(0.55 * 0.024, local_r * p.low_residual_stop_fraction)
        half_len = max(p.min_stroke_length_px * 0.5, intended_length_px * 0.5)
        v0 = (math.cos(base_angle), math.sin(base_angle))
        forward = self._trace_half(
            seed, v0, base_angle, residual, cos2_field, sin2_field, edge_strength, half_len,
            stop_r, support_center, support_radius_px, curvature_gain, curvature_budget_deg,
            edge_stop_threshold,
        )
        backward = self._trace_half(
            seed, (-v0[0], -v0[1]), base_angle + math.pi, residual, cos2_field, sin2_field,
            edge_strength, half_len, stop_r, support_center, support_radius_px, curvature_gain,
            curvature_budget_deg, edge_stop_threshold,
        )
        points = list(reversed(backward[1:])) + forward
        points = numerics.simplify_polyline_spacing(points, p.simplify_step_px)
        if len(points) < 2 or numerics.polyline_length(points) < p.min_stroke_length_px:
            return None
        return Stroke(points=points, layer=layer, width_px=width_px, gain=gain, kind=kind, material=material)

    def _trace_half(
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
        edge_stop_threshold: float,
    ) -> List[Point]:
        p = self.params
        x, y = seed
        vx, vy = initial_dir
        points: List[Point] = [(x, y)]
        travelled = 0.0
        low_count = 0
        accumulated_turn = 0.0
        max_turn = math.radians(min(p.max_turn_deg, max(6.0, curvature_budget_deg)))
        curvature_budget = math.radians(curvature_budget_deg)
        while travelled < max_length_px:
            if not numerics.in_bounds(residual, x, y):
                break
            if math.hypot(x - support_center[0], y - support_center[1]) > support_radius_px:
                break
            r = numerics.sample_scalar(residual, x, y)
            if r < stop_residual:
                low_count += 1
                if low_count >= p.low_residual_grace_steps and travelled > p.min_stroke_length_px * 0.45:
                    break
            else:
                low_count = 0
            field_angle = numerics.sample_angle(cos2_field, sin2_field, x, y)
            local_angle = numerics.blend_unoriented_angle(base_angle, field_angle, 1.0 - curvature_gain)
            nx, ny = math.cos(local_angle), math.sin(local_angle)
            if nx * vx + ny * vy < 0:
                nx, ny = -nx, -ny
            dot = max(-1.0, min(1.0, nx * vx + ny * vy))
            turn = math.acos(dot)
            if turn > max_turn and travelled > p.min_stroke_length_px * 0.5:
                break
            accumulated_turn += turn
            if accumulated_turn > curvature_budget and travelled > p.min_stroke_length_px * 0.5:
                break
            blend = 0.86 - 0.28 * curvature_gain
            vx = blend * vx + (1.0 - blend) * nx
            vy = blend * vy + (1.0 - blend) * ny
            norm = math.hypot(vx, vy) + 1e-8
            vx, vy = vx / norm, vy / norm
            x_next = x + vx * p.trace_step_px
            y_next = y + vy * p.trace_step_px
            if not numerics.in_bounds(residual, x_next, y_next):
                break
            e_here = numerics.sample_scalar(edge_strength, x, y)
            e_next = numerics.sample_scalar(edge_strength, x_next, y_next)
            if max(e_here, e_next) > edge_stop_threshold and travelled > p.min_stroke_length_px * 0.4:
                r_next = numerics.sample_scalar(residual, x_next, y_next)
                if r_next < max(stop_residual * 1.2, r * 0.62):
                    break
            x, y = x_next, y_next
            travelled += p.trace_step_px
            points.append((x, y))
        return points


class StreamlineTracer:
    def __init__(self, params: TraceParams):
        self.params = params

    def trace(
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
        width_px: float,
        material: str = "graphite",
    ) -> Optional[Stroke]:
        p = self.params
        x, y = seed
        local_r = numerics.sample_scalar(residual, x, y)
        stop_r = max(0.55 * 0.024, local_r * p.low_residual_stop_fraction)
        angle0 = numerics.sample_angle(cos2_field, sin2_field, x, y)
        v0 = (math.cos(angle0), math.sin(angle0))
        forward = self._trace_half(seed, v0, residual, cos2_field, sin2_field, edge_strength, max_length_px * 0.5, stop_r)
        backward = self._trace_half(seed, (-v0[0], -v0[1]), residual, cos2_field, sin2_field, edge_strength, max_length_px * 0.5, stop_r)
        points = list(reversed(backward[1:])) + forward
        points = numerics.simplify_polyline_spacing(points, p.simplify_step_px)
        if len(points) < 2 or numerics.polyline_length(points) < p.min_stroke_length_px:
            return None
        return Stroke(points=points, layer=layer, width_px=width_px, gain=gain, kind=kind, material=material)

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
        p = self.params
        x, y = seed
        vx, vy = initial_dir
        points: List[Point] = [(x, y)]
        travelled = 0.0
        low_count = 0
        max_turn = math.radians(p.max_turn_deg)
        while travelled < max_length_px:
            if not numerics.in_bounds(residual, x, y):
                break
            r = numerics.sample_scalar(residual, x, y)
            if r < stop_residual:
                low_count += 1
                if low_count >= p.low_residual_grace_steps and travelled > p.min_stroke_length_px * 0.5:
                    break
            else:
                low_count = 0
            angle = numerics.sample_angle(cos2_field, sin2_field, x, y)
            nx, ny = math.cos(angle), math.sin(angle)
            if nx * vx + ny * vy < 0:
                nx, ny = -nx, -ny
            dot = max(-1.0, min(1.0, nx * vx + ny * vy))
            turn = math.acos(dot)
            if turn > max_turn and travelled > p.min_stroke_length_px:
                break
            blend = 0.70 if turn < max_turn else 0.45
            vx = blend * vx + (1.0 - blend) * nx
            vy = blend * vy + (1.0 - blend) * ny
            norm = math.hypot(vx, vy) + 1e-8
            vx, vy = vx / norm, vy / norm
            x_next = x + vx * p.trace_step_px
            y_next = y + vy * p.trace_step_px
            if not numerics.in_bounds(residual, x_next, y_next):
                break
            e_here = numerics.sample_scalar(edge_strength, x, y)
            e_next = numerics.sample_scalar(edge_strength, x_next, y_next)
            if max(e_here, e_next) > 0.72 and travelled > p.min_stroke_length_px:
                r_next = numerics.sample_scalar(residual, x_next, y_next)
                if r_next < max(stop_residual * 1.4, r * 0.55):
                    break
            x, y = x_next, y_next
            travelled += p.trace_step_px
            points.append((x, y))
        return points
