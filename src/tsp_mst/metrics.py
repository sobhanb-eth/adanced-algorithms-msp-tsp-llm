"""Metric space geometry on the unit hypersphere S^{d-1}.

Demonstrates analytically and empirically why raw cosine distance
d_cos(u, v) = 1 - u . v violates the Triangle Inequality (breaking MST 2-approx
guarantees), whereas Chordal distance d_chord(u, v) = sqrt(2(1 - u . v)) = ||u - v||_2
and Geodesic angular distance d_geo(u, v) = arccos(u . v) / pi are true metrics.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from tsp_mst.classical import tsp_held_karp, tsp_mst_2approx
from tsp_mst.graphs import AdjacencyMatrixGraph


def l2_normalize(vectors: NDArray[np.float64], eps: float = 1e-12) -> NDArray[np.float64]:
    """Project row vectors onto the unit hypersphere S^{d-1}."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        norm = max(float(np.linalg.norm(arr)), eps)
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms


def pairwise_cosine_similarity(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute clipped pairwise cosine similarity matrix in [-1, 1]."""
    u = l2_normalize(vectors)
    sim = u @ u.T
    sim = 0.5 * (sim + sim.T)
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def pairwise_cosine_distance(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute raw cosine distance d_cos(u, v) = 1 - cos(theta) (NON-METRIC)."""
    sim = pairwise_cosine_similarity(vectors)
    dist = np.maximum(0.0, 1.0 - sim)
    np.fill_diagonal(dist, 0.0)
    return dist


def pairwise_chordal_distance(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute Chordal distance d_chord(u, v) = sqrt(2(1 - cos(theta))) = ||u - v||_2 (METRIC)."""
    sim = pairwise_cosine_similarity(vectors)
    dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - sim)))
    np.fill_diagonal(dist, 0.0)
    return dist


def pairwise_geodesic_distance(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute normalized Geodesic angular distance arccos(u . v) / pi in [0, 1] (METRIC)."""
    sim = pairwise_cosine_similarity(vectors)
    dist = np.arccos(np.clip(sim, -1.0, 1.0)) / math.pi
    np.fill_diagonal(dist, 0.0)
    return dist


def canonical_45_45_90_counterexample() -> dict[str, object]:
    """Exact 45-45-90 triangle on S^1 proving Cosine violates Triangle Inequality."""
    u = np.array([1.0, 0.0], dtype=np.float64)
    v = np.array([math.sqrt(0.5), math.sqrt(0.5)], dtype=np.float64)
    w = np.array([0.0, 1.0], dtype=np.float64)
    pts = np.vstack([u, v, w])

    summary: dict[str, object] = {
        "vectors": {"u": u.tolist(), "v": v.tolist(), "w": w.tolist()},
        "angles_deg": {"u_v": 45.0, "v_w": 45.0, "u_w": 90.0},
        "metrics": {},
    }

    for name, fn in [
        ("cosine", pairwise_cosine_distance),
        ("chordal", pairwise_chordal_distance),
        ("geodesic", pairwise_geodesic_distance),
    ]:
        d = fn(pts)
        d_uv = float(d[0, 1])
        d_vw = float(d[1, 2])
        d_uw = float(d[0, 2])
        rhs = d_uv + d_vw
        excess = d_uw - rhs
        summary["metrics"][name] = {
            "d_uv": round(d_uv, 6),
            "d_vw": round(d_vw, 6),
            "d_uw": round(d_uw, 6),
            "d_uv_plus_d_vw": round(rhs, 6),
            "excess_d_uw_minus_sum": round(excess, 6),
            "stretch_ratio": round(d_uw / max(rhs, 1e-12), 6),
            "violates_triangle_inequality": bool(excess > 1e-9),
        }

    return summary


def audit_triangle_inequality(
    dist_matrix: NDArray[np.float64],
    max_triples: int = 200_000,
    tol: float = 1e-9,
    seed: int = 42,
) -> dict[str, object]:
    """Audit Triangle Inequality d(i, k) <= d(i, j) + d(j, k) exhaustively or by sampling."""
    d = np.asarray(dist_matrix, dtype=np.float64)
    n = int(d.shape[0])
    if n < 3:
        return {
            "num_points": n,
            "triples_checked": 0,
            "exhaustive": True,
            "violations": 0,
            "violation_rate": 0.0,
            "max_excess": 0.0,
            "max_stretch_ratio": 1.0,
            "worst_triple": None,
        }

    total_possible = n * (n - 1) * (n - 2)
    if n <= 80 and total_possible <= max_triples:
        lhs = d[:, None, :]
        rhs = d[:, :, None] + d[None, :, :]
        idx = np.arange(n)
        distinct = (
            (idx[:, None, None] != idx[None, :, None])
            & (idx[:, None, None] != idx[None, None, :])
            & (idx[None, :, None] != idx[None, None, :])
        )
        excess = np.where(distinct, lhs - rhs, -np.inf)
        viol_mask = (excess > tol) & distinct
        violations = int(np.sum(viol_mask))
        max_exc = float(np.max(excess))
        max_exc_pos = max(0.0, max_exc)

        safe_rhs = np.where(distinct & (rhs > 1e-12), rhs, np.inf)
        ratios = np.where(distinct, lhs / safe_rhs, 0.0)
        max_ratio = float(np.max(ratios))

        worst_triple = None
        if violations > 0:
            wi, wj, wk = np.unravel_index(int(np.argmax(excess)), excess.shape)
            worst_triple = {
                "i": int(wi),
                "j": int(wj),
                "k": int(wk),
                "d_ij": round(float(d[wi, wj]), 6),
                "d_jk": round(float(d[wj, wk]), 6),
                "d_ik": round(float(d[wi, wk]), 6),
                "excess": round(float(d[wi, wk] - d[wi, wj] - d[wj, wk]), 6),
            }

        return {
            "num_points": n,
            "triples_checked": int(total_possible),
            "exhaustive": True,
            "violations": violations,
            "violation_rate": round(violations / max(total_possible, 1), 6),
            "max_excess": round(max_exc_pos, 6),
            "max_stretch_ratio": round(max(1.0, max_ratio), 6),
            "worst_triple": worst_triple,
        }

    # Random sampling of distinct triples (i, j, k)
    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, n, size=max_triples)
    j_idx = rng.integers(0, n, size=max_triples)
    k_idx = rng.integers(0, n, size=max_triples)
    valid = (i_idx != j_idx) & (j_idx != k_idx) & (i_idx != k_idx)
    i_idx, j_idx, k_idx = i_idx[valid], j_idx[valid], k_idx[valid]
    checked = int(len(i_idx))

    d_ij = d[i_idx, j_idx]
    d_jk = d[j_idx, k_idx]
    d_ik = d[i_idx, k_idx]
    rhs = d_ij + d_jk
    excess = d_ik - rhs
    viol_mask = excess > tol
    violations = int(np.sum(viol_mask))
    max_exc = float(np.max(excess)) if checked > 0 else 0.0
    ratios = np.where(rhs > 1e-12, d_ik / np.maximum(rhs, 1e-12), 1.0)
    max_ratio = float(np.max(ratios)) if checked > 0 else 1.0

    worst_triple = None
    if violations > 0:
        pos = int(np.argmax(excess))
        worst_triple = {
            "i": int(i_idx[pos]),
            "j": int(j_idx[pos]),
            "k": int(k_idx[pos]),
            "d_ij": round(float(d_ij[pos]), 6),
            "d_jk": round(float(d_jk[pos]), 6),
            "d_ik": round(float(d_ik[pos]), 6),
            "excess": round(float(excess[pos]), 6),
        }

    return {
        "num_points": n,
        "triples_checked": checked,
        "exhaustive": False,
        "violations": violations,
        "violation_rate": round(violations / max(checked, 1), 6),
        "max_excess": round(max(0.0, max_exc), 6),
        "max_stretch_ratio": round(max(1.0, max_ratio), 6),
        "worst_triple": worst_triple,
    }


def _generate_realistic_hypersphere_embeddings(
    num_points: int = 120,
    dim: int = 384,
    num_clusters: int = 6,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Generate anisotropic clustered + bridge unit-hypersphere vectors mimicking LLM embeddings.

    Uses dimension-invariant noise scaling (1 / sqrt(dim)) around a shared anisotropic cone axis
    plus inter-cluster bridge vectors, matching the narrow-cone geometry observed in real
    transformer representations (Ethayarajh, 2019).
    """
    rng = np.random.default_rng(seed)
    cone_axis = l2_normalize(rng.normal(size=(1, dim)))[0]
    raw_dirs = l2_normalize(rng.normal(size=(num_clusters, dim)))
    centers = l2_normalize(0.72 * cone_axis[None, :] + 0.69 * raw_dirs)

    noise_scale = 0.22 / math.sqrt(float(dim))
    pts = []
    for i in range(num_points):
        if i % 3 == 2 and num_clusters >= 2:
            # Semantic bridge point between two topic clusters (like overlapping RAG passages)
            c_a = centers[i % num_clusters]
            c_b = centers[(i + 1) % num_clusters]
            alpha = float(rng.uniform(0.35, 0.65))
            base = (1.0 - alpha) * c_a + alpha * c_b
        else:
            base = centers[i % num_clusters]
        noise = rng.normal(scale=noise_scale, size=(dim,))
        pts.append(base + noise)
    return l2_normalize(np.asarray(pts, dtype=np.float64))


def _test_2approx_breakdown_on_arc(num_nodes: int = 10) -> dict[str, object]:
    """Construct points along a semicircular arc on S^1 where Cosine breaks 2-approx."""
    angles = np.linspace(0.0, math.pi, num_nodes)
    pts = np.column_stack([np.cos(angles), np.sin(angles)])

    out: dict[str, object] = {"num_nodes": num_nodes, "results": {}}
    for name, fn in [
        ("cosine", pairwise_cosine_distance),
        ("chordal", pairwise_chordal_distance),
        ("geodesic", pairwise_geodesic_distance),
    ]:
        g = AdjacencyMatrixGraph.from_distance_matrix(fn(pts), coords=pts)
        opt = tsp_held_karp(g)
        approx = tsp_mst_2approx(g, mst_algo="prim_dense", start=0)
        ratio = approx.cost / max(opt.cost, 1e-12)
        mst_w = approx.mst_weight or 0.0
        out["results"][name] = {
            "mst_weight": round(mst_w, 6),
            "opt_cost": round(opt.cost, 6),
            "approx_cost": round(approx.cost, 6),
            "approx_to_mst_ratio": round(approx.cost / max(mst_w, 1e-12), 6),
            "approx_to_opt_ratio": round(ratio, 6),
            "breaks_2x_mst_bound": bool(approx.cost > 2.0 * mst_w + 1e-7),
            "breaks_2x_opt_bound": bool(approx.cost > 2.0 * opt.cost + 1e-7),
        }
    return out


def compare_embedding_metrics(
    embeddings: NDArray[np.float64] | None = None,
    num_points: int = 120,
    dim: int = 384,
    seed: int = 42,
    max_triples: int = 200_000,
) -> dict[str, object]:
    """Compare Cosine vs. Chordal vs. Geodesic triangle inequality compliance & TSP bounds."""
    source = "real_embeddings" if embeddings is not None else "synthetic_hypersphere"
    vecs = (
        l2_normalize(embeddings)
        if embeddings is not None
        else _generate_realistic_hypersphere_embeddings(num_points, dim, seed=seed)
    )

    audits: dict[str, object] = {}
    for name, fn in [
        ("cosine", pairwise_cosine_distance),
        ("chordal", pairwise_chordal_distance),
        ("geodesic", pairwise_geodesic_distance),
    ]:
        dist = fn(vecs)
        audits[name] = audit_triangle_inequality(
            dist, max_triples=max_triples, seed=seed
        )

    return {
        "source": source,
        "num_points": int(vecs.shape[0]),
        "embedding_dim": int(vecs.shape[1]),
        "counterexample_45_45_90": canonical_45_45_90_counterexample(),
        "semicircle_bound_stress_test": _test_2approx_breakdown_on_arc(num_nodes=10),
        "audits": audits,
    }
