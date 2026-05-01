"""Sparse structural edge pass."""

from __future__ import annotations

import math

import numpy as np

from .config import StructuralLayerConfig
from .passes_base import DrawingContext
from .types import DrawingState, PassReport, StrokeSheet


class StructuralEdgePass:
    name = "structure"
    layer_kind = "structure"
    base_layer = 0

    def __init__(self, cfg: StructuralLayerConfig):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def run(self, ctx: DrawingContext, state: DrawingState) -> dict:
        cfg = self.cfg
        report = PassReport(name=self.name, layer_kind=self.layer_kind)
        layer = ctx.layers.reserve(self.layer_kind, 1)[0]
        cutoff = float(np.quantile(ctx.features.edge_strength, cfg.edge_quantile))
        weights = ctx.features.edge_strength * (0.15 + 0.85 * state.target)
        weights *= ctx.features.edge_strength >= cutoff
        seeds = ctx.sampler.sample(weights.astype(np.float32), cfg.seed_count, cfg.suppression_px)
        report.seeds = len(seeds)
        residual = state.target.copy()
        for seed in seeds:
            stroke = ctx.streamline_tracer.trace(
                seed=seed,
                residual=residual,
                cos2_field=ctx.features.base_cos2,
                sin2_field=ctx.features.base_sin2,
                edge_strength=ctx.features.edge_strength,
                layer=layer,
                gain=ctx.config.material.structural_gain,
                max_length_px=cfg.max_length_px,
                kind=self.layer_kind,
                width_px=ctx.config.material.stroke_width_px,
                material=cfg.material,
            )
            if stroke is None:
                continue
            angle = math.atan2(stroke.end[1] - stroke.start[1], stroke.end[0] - stroke.start[0])
            sheet = StrokeSheet([stroke], layer, angle, ctx.config.material.structural_gain, self.layer_kind, cfg.material)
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
