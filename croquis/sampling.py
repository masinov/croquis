"""
Blue-noise-like weighted seed sampler.
"""

from __future__ import annotations

import random
from typing import List, Tuple

import numpy as np


Point = Tuple[float, float]


class SeedSampler:
    """Stateless helper to draw weighted blue-noise-like seeds from a map."""

    def __init__(self, rng: random.Random, np_rng: np.random.Generator):
        self.rng = rng
        self.np_rng = np_rng

    def sample(
        self,
        weights: np.ndarray,
        count: int,
        suppression_px: float,
    ) -> List[Point]:
        h, w = weights.shape
        flat = weights.ravel().astype(np.float64)
        total = float(flat.sum())
        if total <= 1e-12 or count <= 0:
            return []
        p = flat / total
        candidate_count = min(flat.size, max(count * 5, count + 50))
        idx = self.np_rng.choice(flat.size, size=candidate_count, replace=True, p=p)
        suppressed = np.zeros((h, w), dtype=bool)
        seeds: List[Point] = []
        r = max(1, int(round(suppression_px)))
        for k in idx:
            y, x = divmod(int(k), w)
            if weights[y, x] <= 0 or suppressed[y, x]:
                continue
            jitter_x = self.rng.uniform(-0.35, 0.35)
            jitter_y = self.rng.uniform(-0.35, 0.35)
            seeds.append((float(x) + jitter_x, float(y) + jitter_y))
            y0, y1 = max(0, y - r), min(h, y + r + 1)
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            suppressed[y0:y1, x0:x1] = True
            if len(seeds) >= count:
                break
        return seeds
