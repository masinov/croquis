"""Top-level pencil backend pipeline."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

import numpy as np

from .config import PencilAppConfig
from .generators import NaturalSupportGenerator, PatchPacketGenerator, PatchPacketPlanner
from .pass_detail_accent import DetailAccentPass
from .pass_mass_fill import MassHatchPrePass
from .pass_structure import StructuralEdgePass
from .pass_tonal_modeling import ResidualPacketTonePass
from .passes_base import DrawingContext, LayerAllocator, PassStrategy
from .preprocessing import FeatureExtractor, ImagePreprocessor
from .sampling import SeedSampler
from .services import GraphiteModel, StrokeAcceptor, StrokeRenderer
from .tracing import PacketTracer, StreamlineTracer, TraceParams
from .travel import TravelOptimizer
from .types import DrawingResult, DrawingState


class PipelineBuilder:
    def __init__(self, config: PencilAppConfig):
        self.config = config.validate()

    def build_passes(self) -> List[PassStrategy]:
        return [
            StructuralEdgePass(self.config.structure),
            MassHatchPrePass(self.config.mass_fill),
            ResidualPacketTonePass(self.config.tonal),
            DetailAccentPass(self.config.detail),
        ]

    def build_context(self, features) -> DrawingContext:
        rng = random.Random(self.config.seed)
        np_rng = np.random.default_rng(self.config.seed)
        graphite = GraphiteModel(self.config.material)
        renderer = StrokeRenderer(self.config.material)
        acceptor = StrokeAcceptor(
            graphite,
            renderer,
            self.config.material,
            loss_padding_px=self.config.acceptance.loss_padding_px,
            accept_margin=self.config.acceptance.accept_margin,
            min_sheet_utility=self.config.acceptance.min_sheet_utility,
        )
        sampler = SeedSampler(rng, np_rng)
        trace_params = TraceParams.from_config(self.config.tonal)
        packet_tracer = PacketTracer(trace_params)
        streamline_tracer = StreamlineTracer(trace_params)
        planner = PatchPacketPlanner(self.config.tonal, rng)
        natural = NaturalSupportGenerator(self.config.tonal, rng)
        generator = PatchPacketGenerator(
            self.config.tonal,
            natural,
            packet_tracer,
            rng,
            self.config.material.stroke_width_px,
        )
        return DrawingContext(
            config=self.config,
            features=features,
            graphite_model=graphite,
            renderer=renderer,
            acceptor=acceptor,
            sampler=sampler,
            streamline_tracer=streamline_tracer,
            packet_tracer=packet_tracer,
            patch_planner=planner,
            natural_support=natural,
            packet_generator=generator,
            rng=rng,
            np_rng=np_rng,
            layers=LayerAllocator(0),
        )


class PencilPipeline:
    def __init__(self, config: PencilAppConfig | None = None):
        self.config = (config or PencilAppConfig()).validate()

    def run(self, image_path: str | Path, config: PencilAppConfig | None = None) -> DrawingResult:
        cfg = (config or self.config).validate()
        preprocessor = ImagePreprocessor(cfg.document, cfg.input_tone)
        image = preprocessor.load(image_path)
        target = preprocessor.to_target_darkness(image)
        features = FeatureExtractor(cfg.analysis).extract(target)
        state = DrawingState.initialize(target)
        builder = PipelineBuilder(cfg)
        ctx = builder.build_context(features)
        for stage in builder.build_passes():
            if stage.enabled:
                stage.run(ctx, state)
        if cfg.output.optimize_travel:
            state.strokes = TravelOptimizer().order(
                state.strokes,
                preserve_layer_order=cfg.output.preserve_layer_order,
            )
        simulated = ctx.graphite_model.mass_to_darkness(state.graphite)
        return DrawingResult(
            strokes=state.strokes,
            target_darkness=state.target,
            simulated_darkness=simulated,
            edge_strength=features.edge_strength,
            coherence=features.coherence,
            history_mass=state.history_mass,
            pass_count=state.pass_count,
            reports=state.reports,
            image_shape=state.target.shape,
        )
