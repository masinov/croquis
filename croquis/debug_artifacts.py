"""Debug artifact writer."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image


class DebugArtifactWriter:
    def write(self, metadata: Mapping[str, object], out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for key in [
            "target_darkness",
            "simulated_darkness",
            "edge_strength",
            "coherence",
            "history_mass",
            "pass_count",
        ]:
            value = metadata.get(key)
            if isinstance(value, np.ndarray):
                self._save_map(value, out / f"{key}.png")
        reports = metadata.get("reports")
        if isinstance(reports, list) and reports:
            keys = sorted({k for row in reports if isinstance(row, dict) for k in row.keys()})
            rows = [",".join(keys)]
            for row in reports:
                if isinstance(row, dict):
                    rows.append(",".join(str(row.get(k, "")) for k in keys))
            (out / "pass_reports.csv").write_text("\n".join(rows), encoding="utf-8")

    @staticmethod
    def _save_map(a: np.ndarray, path: Path) -> None:
        arr = np.asarray(a, dtype=np.float32)
        if float(arr.max()) > float(arr.min()):
            arr = (arr - arr.min()) / (arr.max() - arr.min())
        arr = np.clip(arr, 0.0, 1.0)
        Image.fromarray((arr * 255).astype(np.uint8), mode="L").save(path)
