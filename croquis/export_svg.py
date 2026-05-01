"""SVG export for backend strokes."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

from .config import DocumentConfig
from .types import Stroke


class SvgExporter:
    def __init__(self, document: DocumentConfig):
        self.document = document

    def export(
        self,
        strokes: Sequence[Stroke],
        svg_path: str | Path,
        image_shape: Tuple[int, int],
        include_layer_groups: bool = True,
    ) -> None:
        h, w = image_shape
        width_mm = self.document.width_mm
        scale = width_mm / float(w)
        height_mm = h * scale
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm:.3f}mm" '
            f'height="{height_mm:.3f}mm" viewBox="0 0 {width_mm:.3f} {height_mm:.3f}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g fill="none" stroke="black" stroke-linecap="round" stroke-linejoin="round">',
        ]
        if include_layer_groups:
            grouped: dict[int, list[Stroke]] = {}
            for stroke in strokes:
                grouped.setdefault(stroke.layer, []).append(stroke)
            for layer in sorted(grouped):
                lines.append(f'<g id="layer-{layer}">')
                for stroke in grouped[layer]:
                    path = self._stroke_to_svg_path(stroke, scale)
                    if path:
                        lines.append(path)
                lines.append("</g>")
        else:
            for stroke in strokes:
                path = self._stroke_to_svg_path(stroke, scale)
                if path:
                    lines.append(path)
        lines.extend(["</g>", "</svg>"])
        Path(svg_path).write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _stroke_to_svg_path(stroke: Stroke, scale: float) -> str:
        if len(stroke.points) < 2:
            return ""
        pts = [(x * scale, y * scale) for x, y in stroke.points]
        d = [f"M {pts[0][0]:.3f} {pts[0][1]:.3f}"]
        for x, y in pts[1:]:
            d.append(f"L {x:.3f} {y:.3f}")
        stroke_width_mm = max(0.045, stroke.width_px * scale)
        return f'<path d="{" ".join(d)}" stroke-width="{stroke_width_mm:.3f}"/>'
