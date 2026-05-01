"""Detail accent pass."""

from __future__ import annotations

import numpy as np

from . import numerics
from .config import DetailLayerConfig
from .passes_base import DrawingContext
from .types import DrawingState, PassReport


class DetailAccentPass:
    name = "detail_accent"
    layer_kind = "detail"
    base_layer = 0

    def __init__(self, cfg: DetailLayerConfig):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def run(self, ctx: DrawingContext, state: DrawingState) -> dict:
        cfg = self.cfg
        report = PassReport(name=self.name, layer_kind=self.layer_kind)
        layer = ctx.layers.reserve(self.layer_kind, 1)[0]
        residual = ctx.graphite_model.residual(state.target, state.graphite)
        report.mean_residual_before = float(residual.mean())
        report.peak_residual_before = float(residual.max())

        interest = self._detail_interest(ctx, state, residual)
        cutoff = float(np.quantile(ctx.features.edge_strength, cfg.edge_quantile))
        interest *= 0.25 + 0.75 * (ctx.features.edge_strength >= cutoff)
        seeds = ctx.sampler.sample(interest.astype(np.float32), cfg.seed_count, cfg.suppression_px)
        report.seeds = len(seeds)
        gain = ctx.config.material.graphite_gain_final * cfg.gain_scale
        for seed in seeds:
            sheet = self._make_sheet(ctx, residual, seed, layer, gain)
            if not sheet.strokes:
                continue
            report.candidates += 1
            result = ctx.acceptor.accept(sheet, state, allow_single=True)
            if result.accepted and result.sheet is not None:
                state.strokes.extend(result.sheet.strokes)
                report.accepted_sheets += 1
                report.accepted_strokes += len(result.sheet.strokes)
            else:
                report.add_rejection(result.reason)
        residual_after = ctx.graphite_model.residual(state.target, state.graphite)
        report.mean_residual_after = float(residual_after.mean())
        report.peak_residual_after = float(residual_after.max())
        d = report.as_dict()
        state.reports.append(d)
        return d

    def _detail_interest(
        self, ctx: DrawingContext, state: DrawingState, residual: np.ndarray
    ) -> np.ndarray:
        gx, gy = numerics.gradient(state.target)
        lap = np.abs(numerics.gradient(gx)[0] + numerics.gradient(gy)[1])
        if float(lap.max()) > 1e-8:
            lap = lap / float(lap.max())
        local_mean = numerics.gaussian(state.target, 2.0)
        local_var = numerics.gaussian((state.target - local_mean) ** 2, 2.0)
        if float(local_var.max()) > 1e-8:
            local_var = local_var / float(local_var.max())
        rendered = ctx.graphite_model.mass_to_darkness(state.graphite)
        under_contrast = np.maximum(0.0, numerics.gaussian(state.target, 1.2) - numerics.gaussian(rendered, 1.2))
        interest = (
            1.00 * residual
            + 0.65 * ctx.features.edge_strength
            + 0.45 * local_var
            + 0.35 * lap
            + 0.60 * under_contrast
        )
        interest[residual < ctx.config.tonal.min_seed_residual * 0.45] *= 0.25
        return np.clip(interest, 0.0, None).astype(np.float32)

    def _make_sheet(self, ctx: DrawingContext, residual: np.ndarray, seed, layer: int, gain: float):
        plan = ctx.patch_planner.plan(
            seed=seed,
            residual=residual,
            local_scale_map=np.full_like(residual, ctx.config.tonal.min_patch_scale_px),
            cos2_field=ctx.features.base_cos2,
            sin2_field=ctx.features.base_sin2,
            edge_strength=ctx.features.edge_strength,
            layer=layer,
            gain=gain,
            pass_max_length_px=self.cfg.max_length_px,
            kind="detail",
            material=self.cfg.material,
        )
        return ctx.packet_generator.generate(
            plan,
            residual,
            ctx.features.base_cos2,
            ctx.features.base_sin2,
            ctx.features.edge_strength,
        )
