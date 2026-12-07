"""Unit tests for Cosine non-metricity vs. Chordal & Geodesic metricity on S^{d-1}."""

from __future__ import annotations

import math

import numpy as np

from tsp_mst.metrics import (
    _test_2approx_breakdown_on_arc,
    audit_triangle_inequality,
    canonical_45_45_90_counterexample,
    compare_embedding_metrics,
    l2_normalize,
    pairwise_chordal_distance,
    pairwise_cosine_distance,
    pairwise_cosine_similarity,
    pairwise_geodesic_distance,
)


def test_45_45_90_counterexample_exact_values() -> None:
    ce = canonical_45_45_90_counterexample()
    metrics = ce["metrics"]
    assert metrics["cosine"]["violates_triangle_inequality"] is True
    assert metrics["chordal"]["violates_triangle_inequality"] is False
    assert metrics["geodesic"]["violates_triangle_inequality"] is False

    cos = metrics["cosine"]
    expected_excess = 1.0 - 2.0 * (1.0 - math.sqrt(2.0) / 2.0)
    assert math.isclose(
        float(cos["excess_d_uw_minus_sum"]), expected_excess, rel_tol=1e-5
    )
    assert float(cos["excess_d_uw_minus_sum"]) > 0.41


def test_chordal_and_geodesic_zero_triangle_violations() -> None:
    rng = np.random.default_rng(77)
    raw = rng.normal(size=(40, 32))
    unit = l2_normalize(raw)

    d_chord = pairwise_chordal_distance(unit)
    d_geo = pairwise_geodesic_distance(unit)
    sim = pairwise_cosine_similarity(unit)

    assert np.all(np.isfinite(d_chord))
    assert np.allclose(d_chord, d_chord.T, atol=1e-10)
    assert np.allclose(np.diag(d_chord), 0.0, atol=1e-10)
    assert np.all(sim >= -1.0 - 1e-9) and np.all(sim <= 1.0 + 1e-9)

    audit_chord = audit_triangle_inequality(d_chord)
    audit_geo = audit_triangle_inequality(d_geo)
    assert audit_chord["violations"] == 0
    assert audit_geo["violations"] == 0


def test_cosine_distance_violates_triangle_inequality_on_cluster() -> None:
    # Build vectors along a 90-degree arc on S^1 embedded in R^4
    angles = np.linspace(0.0, math.pi / 2.0, 12)
    vecs = np.zeros((12, 4), dtype=np.float64)
    vecs[:, 0] = np.cos(angles)
    vecs[:, 1] = np.sin(angles)

    d_cos = pairwise_cosine_distance(vecs)
    d_chord = pairwise_chordal_distance(vecs)

    audit_cos = audit_triangle_inequality(d_cos)
    audit_chord = audit_triangle_inequality(d_chord)
    assert int(audit_cos["violations"]) > 0
    assert int(audit_chord["violations"]) == 0


def test_compare_embedding_metrics_synthetic() -> None:
    res = compare_embedding_metrics(
        embeddings=None,
        num_points=35,
        dim=32,
        max_triples=50_000,
        seed=42,
    )
    audits = res["audits"]
    assert int(audits["cosine"]["violations"]) > 0
    assert int(audits["chordal"]["violations"]) == 0
    assert int(audits["geodesic"]["violations"]) == 0

    stress = res["semicircle_bound_stress_test"]["results"]
    assert stress["cosine"]["breaks_2x_mst_bound"] is True
    assert stress["chordal"]["breaks_2x_mst_bound"] is False
    assert stress["geodesic"]["breaks_2x_mst_bound"] is False


def test_semicircle_cosine_breaks_2opt_at_n18() -> None:
    res = _test_2approx_breakdown_on_arc(num_nodes=18)["results"]
    assert res["cosine"]["breaks_2x_mst_bound"] is True
    assert res["cosine"]["breaks_2x_opt_bound"] is True
    assert float(res["cosine"]["approx_to_opt_ratio"]) > 2.0

    assert res["chordal"]["breaks_2x_mst_bound"] is False
    assert res["chordal"]["breaks_2x_opt_bound"] is False
    assert math.isclose(float(res["chordal"]["approx_to_opt_ratio"]), 1.0, abs_tol=1e-6)

    assert res["geodesic"]["breaks_2x_mst_bound"] is False
    assert res["geodesic"]["breaks_2x_opt_bound"] is False
    assert math.isclose(float(res["geodesic"]["approx_to_opt_ratio"]), 1.0, abs_tol=1e-6)
