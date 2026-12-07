"""Unit tests for exact TSP, MST algorithms, and the MST 2-approximation bound."""

from __future__ import annotations

import math

import pytest

from tsp_mst.classical import (
    DisjointSetUnion,
    mst_kruskal,
    mst_prim_dense,
    mst_prim_heap,
    run_1000_graph_bound_verification,
    run_complexity_scaling_benchmark,
    tour_cost,
    tsp_brute_force,
    tsp_held_karp,
    tsp_mst_2approx,
    verify_triangle_inequality_graph,
)
from tsp_mst.graphs import generate_random_euclidean_graph


def test_disjoint_set_union_basic() -> None:
    dsu = DisjointSetUnion(5)
    assert dsu.union(0, 1)
    assert dsu.union(1, 2)
    assert not dsu.union(0, 2)
    assert dsu.find(0) == dsu.find(2)
    assert dsu.find(3) != dsu.find(0)


def test_kruskal_prim_dense_and_heap_agree() -> None:
    for seed in range(5):
        g = generate_random_euclidean_graph(14, dim=2, seed=100 + seed)
        m_k = mst_kruskal(g)
        m_pd = mst_prim_dense(g, start=0)
        m_ph = mst_prim_heap(g.to_adjacency_list(), start=0)

        assert len(m_k.edges) == 13
        assert len(m_pd.edges) == 13
        assert len(m_ph.edges) == 13
        assert math.isclose(m_k.total_weight, m_pd.total_weight, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(m_k.total_weight, m_ph.total_weight, rel_tol=1e-9, abs_tol=1e-9)


def test_brute_force_and_held_karp_match_exact_opt() -> None:
    for n in (4, 6, 8):
        g = generate_random_euclidean_graph(n, dim=2, seed=200 + n)
        bf = tsp_brute_force(g)
        hk = tsp_held_karp(g)
        assert len(bf.tour) == n + 1
        assert bf.tour[0] == bf.tour[-1] == 0
        assert len(set(bf.tour[:-1])) == n
        assert math.isclose(bf.cost, hk.cost, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(tour_cost(g, hk.tour), hk.cost, rel_tol=1e-9, abs_tol=1e-9)


def test_brute_force_reversal_symmetry_halves_search() -> None:
    n = 7
    g = generate_random_euclidean_graph(n, dim=2, seed=777)
    bf = tsp_brute_force(g)
    hk = tsp_held_karp(g)
    assert bf.states_evaluated == math.factorial(n - 1) // 2
    assert math.isclose(bf.cost, hk.cost, rel_tol=1e-9, abs_tol=1e-9)


def test_brute_force_guard_raises_on_large_n() -> None:
    g = generate_random_euclidean_graph(12, dim=2, seed=1)
    with pytest.raises(ValueError):
        tsp_brute_force(g, max_n=11)


def test_mst_2approx_theoretical_bounds() -> None:
    for seed in range(15):
        g = generate_random_euclidean_graph(9, dim=2, seed=300 + seed)
        violations, checked = verify_triangle_inequality_graph(g)
        assert violations == 0
        assert checked > 0

        opt = tsp_held_karp(g)
        approx = tsp_mst_2approx(g, mst_algo="prim_dense")
        assert approx.mst_weight is not None
        assert approx.mst_weight <= opt.cost + 1e-8
        assert opt.cost <= approx.cost + 1e-8
        assert approx.cost <= 2.0 * opt.cost + 1e-8


def test_bound_verification_and_scaling_smoke() -> None:
    bound = run_1000_graph_bound_verification(num_graphs=20, n_vertices=8, seed=42)
    assert bound["triangle_inequality_violations"] == 0
    assert bound["bound_violations"] == 0
    assert bound["kruskal_prim_mismatches"] == 0
    assert 1.0 <= float(bound["ratio_mean"]) <= 2.0

    scale = run_complexity_scaling_benchmark(
        brute_force_ns=[4, 6],
        held_karp_ns=[4, 6, 8],
        mst_ns=[10, 20],
        seed=42,
    )
    records = scale["records"]
    assert sum(1 for r in records if r["algorithm"] == "brute_force") == 2
    assert sum(1 for r in records if r["algorithm"] == "held_karp") == 3
    assert sum(1 for r in records if r["algorithm"] == "mst_2approx") == 2
    assert len(scale["brute_force_extrapolations"]) == 4
    for row in scale["brute_force_extrapolations"]:
        assert row["permutations"] == math.factorial(int(row["n"]) - 1) // 2
