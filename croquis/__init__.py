"""Croquis pencil plotting backend."""

from .config import PencilAppConfig
from .types import DrawingResult, DrawingState, Stroke, StrokeSheet

__all__ = [
    "DrawingResult",
    "DrawingState",
    "PencilAppConfig",
    "PencilPipeline",
    "Stroke",
    "StrokeSheet",
]


def __getattr__(name: str):
    if name == "PencilPipeline":
        from .pipeline import PencilPipeline

        return PencilPipeline
    raise AttributeError(name)
