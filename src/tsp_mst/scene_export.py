"""Serialization layer for benchmark reports and Three.js scene_data.json.

Produces two clean JSON artifacts:
1. `results/benchmark_summary.json` — full statistical tables for the IEEE ICASSP
   LaTeX report and matplotlib figure generation.
2. `results/scene_data.json` — compact, browser-ready payload consumed directly by
   the standalone Three.js `viz/index.html` live demo (no backend required at defense):
   - Scene 1: Classical TSP factorial explosion vs. MST 2-approx tour (2D/3D coords,
     exact OPT tour, MST edges, 2-approx tour, 1,000-graph ratio histogram).
   - Scene 2: Metric Space Geometry on S^2 (45-45-90 counterexample vectors +
     Cosine violation counts vs. Chordal/Geodesic 0% violations).
   - Scene 3: Anchor-Protected Chordal MST Corpus Compression (PCA S^2 nodes,
     anchor flags, MST edges, epsilon slider snapshots, token savings).
   - Scene 4: Speculative Decoding Token Tree MST Pruning (hierarchical tree
     nodes, real model tokens & log-probs, per-depth MST edges, pruned/kept state).
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import json
import numpy as np


SCENE_SCHEMA_VERSION = "1.0.0"


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder supporting NumPy scalars/arrays, Path objects, and dataclasses."""

    def default(self, obj: Any) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def build_scene_payload(
    *,
    hardware_info: dict[str, Any],
    classical_scene: dict[str, Any],
    metric_scene: dict[str, Any],
    corpus_scene: dict[str, Any],
    token_tree_scene: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the versioned Three.js scene_data.json payload."""
    return {
        "schema_version": SCENE_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "title": (
                "Metric Graph Optimization in Language Models: From Factorial TSP and "
                "Minimum Spanning Trees to Corpus Compression and Token Pruning"
            ),
            "author": "Sobhan Bahrami",
            "course": "UFAR M1 Advanced Algorithms (Topic 9)",
        },
        "hardware": hardware_info,
        "scenes": {
            "classical_tsp_mst": classical_scene,
            "metric_space_audit": metric_scene,
            "corpus_compression": corpus_scene,
            "speculative_token_tree": token_tree_scene,
        },
    }


def save_json(payload: dict[str, Any], output_path: Path) -> Path:
    """Write a JSON artifact with deterministic formatting and UTF-8 encoding."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, cls=NumpyJSONEncoder, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path
