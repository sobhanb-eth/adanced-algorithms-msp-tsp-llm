"""Smoke tests verifying the Phase 1 package structure, imports, and JSON exporter."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np

import tsp_mst
from tsp_mst import classical, corpus_compression, graphs, metrics, scene_export, token_pruning


def test_public_modules_importable() -> None:
    for mod in (graphs, classical, metrics, corpus_compression, token_pruning, scene_export):
        assert mod is not None
    assert tsp_mst.__version__ == "0.1.0"


def test_scene_payload_serialization(tmp_path: Path) -> None:
    payload = scene_export.build_scene_payload(
        hardware_info={"accelerator": "cpu", "device_name": "test"},
        classical_scene={"sample_points": np.zeros((3, 2))},
        metric_scene={"cosine_violations": np.int64(42)},
        corpus_scene={"compression_ratio": np.float64(0.45)},
        token_tree_scene=None,
    )
    out = scene_export.save_json(payload, tmp_path / "scene_data.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == scene_export.SCENE_SCHEMA_VERSION
    assert loaded["scenes"]["metric_space_audit"]["cosine_violations"] == 42
    assert loaded["scenes"]["corpus_compression"]["compression_ratio"] == 0.45
