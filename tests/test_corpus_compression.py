"""Unit tests for Anchor-Protected Chordal MST Corpus Compression (offline, fast)."""

from __future__ import annotations

import numpy as np

from tsp_mst.corpus_compression import MSTCorpusCompressor, load_sample_corpus
from tsp_mst.metrics import l2_normalize


def _make_clustered_embeddings(n: int = 16, d: int = 16, seed: int = 42) -> np.ndarray:
    """Create 4 tight semantic clusters of 4 near-duplicate segments each on S^{d-1}."""
    rng = np.random.default_rng(seed)
    centers = l2_normalize(rng.normal(size=(4, d)))
    rows = []
    for c_idx in range(4):
        for _ in range(n // 4):
            noise = rng.normal(scale=0.05, size=d)
            rows.append(centers[c_idx] + noise)
    return l2_normalize(np.asarray(rows, dtype=np.float64))


def test_anchor_protection_and_monotonic_compression() -> None:
    segments = [f"Cluster {i // 4} technical sentence variant {i} about metric MST." for i in range(16)]
    emb = _make_clustered_embeddings(16, 16, seed=99)
    q_emb = emb[5].copy()

    compressor = MSTCorpusCompressor()
    res_tight = compressor.compress(
        segments=segments,
        epsilon=0.05,
        anchor_fraction=0.25,
        precomputed_embeddings=emb,
        precomputed_query_emb=q_emb,
    )
    res_mid = compressor.compress(
        segments=segments,
        epsilon=0.45,
        anchor_fraction=0.25,
        precomputed_embeddings=emb,
        precomputed_query_emb=q_emb,
    )
    res_agg = compressor.compress(
        segments=segments,
        epsilon=1.20,
        anchor_fraction=0.25,
        precomputed_embeddings=emb,
        precomputed_query_emb=q_emb,
    )

    # All anchors must be preserved regardless of epsilon
    for res in (res_tight, res_mid, res_agg):
        assert set(res.anchor_indices).issubset(set(res.kept_indices))
        assert 0 in res.anchor_indices
        assert (len(segments) - 1) in res.anchor_indices
        assert len(res.mst_edges) == len(segments) - 1
        assert 0.0 <= res.token_compression_ratio <= 1.0

    # Higher epsilon should keep <= as many segments as smaller epsilon
    assert res_tight.num_segments_kept >= res_mid.num_segments_kept >= res_agg.num_segments_kept
    # With 4 tight clusters, mid epsilon should compress noticeably while retaining high fidelity
    assert res_mid.token_compression_ratio > 0.35
    assert res_mid.semantic_cosine_fidelity > 0.90


def test_project_to_s2_unit_norm_and_sample_corpus() -> None:
    segments, query = load_sample_corpus()
    assert len(segments) >= 20
    assert len(query) > 10

    emb = _make_clustered_embeddings(12, 24, seed=7)
    s2 = MSTCorpusCompressor.project_to_s2(emb)
    assert s2.shape == (12, 3)
    norms = np.linalg.norm(s2, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-9)
