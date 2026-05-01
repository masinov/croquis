"""
Pass strategy protocol and shared drawing context.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .config import PencilAppConfig
from .generators import (
    NaturalSupportGenerator,
    PatchPacketGenerator,
    PatchPacketPlanner,
)
from .sampling import SeedSampler
from .services import GraphiteModel, StrokeAcceptor, StrokeRenderer
from .tracing import PacketTracer, StreamlineTracer
from .types import DrawingState, ImageFeatures


@dataclass
class DrawingContext:
    """Bundle of services and config shared across passes."""

    config: PencilAppConfig
    features: ImageFeatures
    graphite_model: GraphiteModel
    renderer: StrokeRenderer
    acceptor: StrokeAcceptor
    sampler: SeedSampler
    streamline_tracer: StreamlineTracer
    packet_tracer: PacketTracer
    patch_planner: PatchPacketPlanner
    natural_support: NaturalSupportGenerator
    packet_generator: PatchPacketGenerator
    rng: random.Random
    np_rng: np.random.Generator
    layers: "LayerAllocator" = field(default_factory=lambda: LayerAllocator())


class LayerAllocator:
    """Allocates non-overlapping numeric layer ranges for drawing passes."""

    def __init__(self, start: int = 0):
        self._next = start
        self.registry: dict[str, range] = {}

    def reserve(self, layer_kind: str, count: int = 1) -> range:
        count = max(1, int(count))
        allocated = range(self._next, self._next + count)
        self.registry[layer_kind] = allocated
        self._next += count
        return allocated


class PassStrategy(Protocol):
    """Interface for any drawing pass."""

    name: str
    layer_kind: str
    base_layer: int

    def run(self, ctx: DrawingContext, state: DrawingState) -> dict:
        """Mutate ``state`` and return a report dict."""
        ...

    @property
    def enabled(self) -> bool:
        ...
