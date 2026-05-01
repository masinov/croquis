"""Final stroke travel optimization."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .types import Point, Stroke


class TravelOptimizer:
    def order(self, strokes: Sequence[Stroke], preserve_layer_order: bool = True) -> List[Stroke]:
        if not strokes:
            return []
        if preserve_layer_order:
            grouped: dict[int, List[Stroke]] = {}
            for stroke in strokes:
                grouped.setdefault(stroke.layer, []).append(stroke)
            ordered: List[Stroke] = []
            current = (0.0, 0.0)
            for layer in sorted(grouped):
                local, current = self._nearest_neighbor_order(grouped[layer], current)
                ordered.extend(local)
            return ordered
        ordered, _ = self._nearest_neighbor_order(strokes, (0.0, 0.0))
        return ordered

    @staticmethod
    def _nearest_neighbor_order(strokes: Sequence[Stroke], start: Point) -> Tuple[List[Stroke], Point]:
        remaining = list(strokes)
        ordered: List[Stroke] = []
        current = start
        while remaining:
            cx, cy = current
            best_i = 0
            best_reverse = False
            best_d = float("inf")
            for i, stroke in enumerate(remaining):
                ds = math.hypot(stroke.start[0] - cx, stroke.start[1] - cy)
                de = math.hypot(stroke.end[0] - cx, stroke.end[1] - cy)
                if ds < best_d:
                    best_i, best_reverse, best_d = i, False, ds
                if de < best_d:
                    best_i, best_reverse, best_d = i, True, de
            chosen = remaining.pop(best_i)
            if best_reverse:
                chosen = chosen.reversed()
            ordered.append(chosen)
            current = chosen.end
        return ordered, current
