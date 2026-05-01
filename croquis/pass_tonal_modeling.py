"""Residual packet tone pass."""

from __future__ import annotations

import math

import numpy as np

from . import numerics
from .config import TonalModelingLayerConfig
from .generators import build_local_scale_map
from .passes_base import DrawingContext
from .types import DrawingState, PassReport


class ResidualPacketTonePass:
    name = "tonal_modeling"
    layer_kind = "tone"
    base_layer = 0

    def __init__(self, cfg: TonalModelingLayerConfig):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def run(self, ctx: DrawingContext, state: DrawingState) -> dict:
        cfg = self.cfg
        layers = ctx.layers.reserve(self.layer_kind, max(1, cfg.max_passes))
        final_report = {}
        for pass_index in range(cfg.max_passes):
            residual = ctx.graphite_model.residual(state.target, state.graphite)
            report = PassReport(
                name=self.name,
                layer_kind=self.layer_kind,
                pass_index=pass_index,
                mean_residual_before=float(residual.mean()),
                peak_residual_before=float(residual.max()),
            )
            if (
                report.mean_residual_before <= cfg.stop_mean_residual
                and report.peak_residual_before <= cfg.stop_peak_residual
            ):
                final_report = report.as_dict()
                state.reports.append(final_report)
                break

            draw_cos2, draw_sin2 = self._compose_pass_orientation(ctx, state, residual, pass_index)
            progress = pass_index / max(1, cfg.max_passes - 1)
            max_len = numerics.lerp(
                cfg.max_stroke_length_initial_px,
                cfg.max_stroke_length_final_px,
                progress,
            )
            gain = numerics.lerp(
                ctx.config.material.graphite_gain_initial,
                ctx.config.material.graphite_gain_final,
                progress,
            )
            seed_weights = self._seed_weights(ctx, residual, pass_index)
            local_scale_map = build_local_scale_map(residual, ctx.features.edge_strength, cfg)
            seeds = ctx.sampler.sample(seed_weights, cfg.candidate_seeds_per_pass, cfg.seed_suppression_px)
            report.seeds = len(seeds)

            for seed in seeds:
                if report.accepted_sheets >= cfg.max_sheets_per_pass:
                    break
                if numerics.sample_scalar(residual, seed[0], seed[1]) < cfg.min_seed_residual:
                    continue
                plan = ctx.patch_planner.plan(
                    seed=seed,
                    residual=residual,
                    local_scale_map=local_scale_map,
                    cos2_field=draw_cos2,
                    sin2_field=draw_sin2,
                    edge_strength=ctx.features.edge_strength,
                    layer=layers[pass_index],
                    gain=gain,
                    pass_max_length_px=max_len,
                    kind="tone",
                    material=cfg.material,
                )
                sheet = ctx.packet_generator.generate(
                    plan,
                    residual,
                    draw_cos2,
                    draw_sin2,
                    ctx.features.edge_strength,
                )
                report.candidates += 1
                result = ctx.acceptor.accept(
                    sheet,
                    state,
                    min_strokes=cfg.min_sheet_strokes,
                )
                if result.accepted and result.sheet is not None:
                    state.strokes.extend(result.sheet.strokes)
                    report.accepted_sheets += 1
                    report.accepted_strokes += len(result.sheet.strokes)
                else:
                    report.add_rejection(result.reason)

            residual_after = ctx.graphite_model.residual(state.target, state.graphite)
            report.mean_residual_after = float(residual_after.mean())
            report.peak_residual_after = float(residual_after.max())
            final_report = report.as_dict()
            state.reports.append(final_report)
            if report.accepted_sheets == 0 and pass_index > 2:
                break
        return final_report

    def _compose_pass_orientation(
        self,
        ctx: DrawingContext,
        state: DrawingState,
        residual: np.ndarray,
        pass_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        feats = ctx.features
        broad_angle = math.radians(cfg.broad_angles_deg[pass_index % len(cfg.broad_angles_deg)])
        broad_cos2 = math.cos(2.0 * broad_angle)
        broad_sin2 = math.sin(2.0 * broad_angle)
        struct_w = np.clip(feats.coherence, 0.0, 1.0) ** 0.55
        broad_w = (1.0 - struct_w) * cfg.low_coherence_broad_angle_weight
        cos2 = struct_w * feats.base_cos2 + broad_w * broad_cos2
        sin2 = struct_w * feats.base_sin2 + broad_w * broad_sin2

        hnorm = np.sqrt(state.history_cos2 * state.history_cos2 + state.history_sin2 * state.history_sin2) + 1e-8
        hcos = state.history_cos2 / hnorm
        hsin = state.history_sin2 / hnorm
        residual_strength = np.clip(residual / 0.28, 0.0, 1.0)
        hist_w = np.clip(state.history_mass / (state.history_mass + 1.25), 0.0, 1.0)
        hist_w *= cfg.history_weight * residual_strength
        delta = math.radians(cfg.reinforcement_angle_deg)
        strong_delta = math.radians(cfg.strong_reinforcement_angle_deg)
        rot = np.where(residual > 0.34, strong_delta, delta) * (1.0 if pass_index % 2 == 0 else -1.0)
        rcos = np.cos(2.0 * rot)
        rsin = np.sin(2.0 * rot)
        rotated_hcos = hcos * rcos - hsin * rsin
        rotated_hsin = hcos * rsin + hsin * rcos
        cos2 = (1.0 - hist_w) * cos2 + hist_w * rotated_hcos
        sin2 = (1.0 - hist_w) * sin2 + hist_w * rotated_hsin
        norm = np.sqrt(cos2 * cos2 + sin2 * sin2) + 1e-8
        return (cos2 / norm).astype(np.float32), (sin2 / norm).astype(np.float32)

    def _seed_weights(self, ctx: DrawingContext, residual: np.ndarray, pass_index: int) -> np.ndarray:
        cfg = self.cfg
        progress = pass_index / max(1, cfg.max_passes - 1)
        r = numerics.gaussian(residual, numerics.lerp(1.4, 0.55, progress))
        w = np.power(np.clip(r, 0.0, 1.0), cfg.residual_seed_power)
        w *= 0.55 + 0.45 * ctx.features.coherence
        w *= 0.85 + 0.25 * ctx.features.edge_strength
        w[r < cfg.min_seed_residual] = 0.0
        return w.astype(np.float32)
