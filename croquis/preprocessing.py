"""
Image loading, tone calibration and feature extraction.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from . import numerics
from .config import AnalysisConfig, DocumentConfig, InputToneConfig
from .types import ImageFeatures


class ImagePreprocessor:
    """Loads an image and converts it to calibrated darkness."""

    def __init__(self, document: DocumentConfig, tone: InputToneConfig):
        self.document = document
        self.tone = tone

    def load(self, image_path: str | Path) -> Image.Image:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        max_dim = max(w, h)
        if max_dim > self.document.max_size_px:
            scale = self.document.max_size_px / max_dim
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return img

    def to_target_darkness(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img).astype(np.float32) / 255.0
        value = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        value = np.clip(value, 0.0, 1.0).astype(np.float32)
        darkness = 1.0 - value
        if self.tone.auto_levels:
            lo = float(np.percentile(darkness, self.tone.white_percentile))
            hi = float(np.percentile(darkness, self.tone.black_percentile))
            darkness = (darkness - lo) / max(1e-6, hi - lo)
        darkness = np.power(np.clip(darkness, 0.0, 1.0), self.tone.gamma)
        target = np.clip(darkness, 0.0, 1.0).astype(np.float32)
        return numerics.gaussian(target, self.tone.target_blur_sigma)


class FeatureExtractor:
    """Computes orientation field, coherence, and edge strength."""

    def __init__(self, analysis: AnalysisConfig):
        self.analysis = analysis

    def extract(self, target: np.ndarray) -> ImageFeatures:
        cos2, sin2, coherence = self._orientation_field(target)
        edge_strength = self._edge_strength(target)
        return ImageFeatures(
            target=target,
            base_cos2=cos2,
            base_sin2=sin2,
            coherence=coherence,
            edge_strength=edge_strength,
        )

    def _edge_strength(self, darkness: np.ndarray) -> np.ndarray:
        gx, gy = numerics.gradient(numerics.gaussian(darkness, 0.8))
        e = np.hypot(gx, gy)
        if float(e.max()) > 1e-8:
            e /= float(e.max())
        e = np.clip(e * self.analysis.edge_sensitivity, 0.0, 1.0)
        return e.astype(np.float32)

    def _orientation_field(
        self, darkness: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        smoothed = numerics.gaussian(darkness, 0.8)
        gx, gy = numerics.gradient(smoothed)
        sigma = self.analysis.tensor_sigma
        jxx = numerics.gaussian(gx * gx, sigma)
        jyy = numerics.gaussian(gy * gy, sigma)
        jxy = numerics.gaussian(gx * gy, sigma)

        grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy + 1e-12)
        tangent = grad_angle + math.pi / 2.0
        coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
        coherence = np.clip(coherence, 0.0, 1.0).astype(np.float32)

        cos2 = np.cos(2.0 * tangent).astype(np.float32)
        sin2 = np.sin(2.0 * tangent).astype(np.float32)
        wc = numerics.gaussian(cos2 * coherence, self.analysis.orientation_smooth_sigma)
        ws = numerics.gaussian(sin2 * coherence, self.analysis.orientation_smooth_sigma)
        norm = np.sqrt(wc * wc + ws * ws) + 1e-8
        cos2_s = (wc / norm).astype(np.float32)
        sin2_s = (ws / norm).astype(np.float32)
        coherence_s = np.clip(
            numerics.gaussian(coherence, self.analysis.orientation_smooth_sigma), 0.0, 1.0
        ).astype(np.float32)
        return cos2_s, sin2_s, coherence_s
