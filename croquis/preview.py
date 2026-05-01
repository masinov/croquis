"""Preview rendering helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image

from .config import MaterialConfig
from .services import GraphiteModel, StrokeRenderer
from .types import Stroke


class PreviewRenderer:
    def __init__(self, material: MaterialConfig):
        self.material = material
        self.graphite = GraphiteModel(material)
        self.renderer = StrokeRenderer(material)

    def render_darkness(self, strokes: Sequence[Stroke], image_shape: Tuple[int, int]) -> np.ndarray:
        h, w = image_shape
        graphite = np.zeros((h, w), dtype=np.float32)
        for stroke in strokes:
            bbox = self.renderer.strokes_bbox([stroke], (h, w), 4)
            if bbox is None:
                continue
            y0, y1, x0, x1 = bbox
            footprint = self.renderer.render_footprint([stroke], bbox, width_px=stroke.width_px)
            graphite[y0:y1, x0:x1] += footprint * stroke.gain
        return self.graphite.mass_to_darkness(graphite)

    def save_png(self, strokes: Sequence[Stroke], image_shape: Tuple[int, int], png_path: str | Path) -> None:
        darkness = self.render_darkness(strokes, image_shape)
        img = Image.fromarray(((1.0 - np.clip(darkness, 0, 1)) * 255).astype(np.uint8), mode="L")
        img.save(png_path)
