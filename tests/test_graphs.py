"""Unit tests for dense/sparse graph representations and Euclidean generator."""

from __future__ import annotations

import numpy as np

from tsp_mst.graphs import (
    AdjacencyListGraph,
    AdjacencyMatrixGraph,
    benchmark_graph_representations,
    generate_random_euclidean_graph,
)


def test_euclidean_graph_symmetry_and_zero_diagonal() -> None:
    g = generate_random_euclidean_graph(12, dim=2, seed=7)
    assert g.num_vertices == 12
    assert g.coords is not None
    assert g.coords.shape == (12, 2)
    assert np.allclose(g.weights, g.weights.T)
    assert np.allclose(np.diag(g.weights), 0.0)
    assert len(g.edges()) == 12 * 11 // 2


def test_matrix_and_list_conversion_equivalence() -> None:
    g_mat = generate_random_euclidean_graph(10, dim=3, seed=13)
    g_list: AdjacencyListGraph = g_mat.to_adjacency_list()
    assert g_list.num_vertices == g_mat.num_vertices
    assert len(g_list.edges()) == len(g_mat.edges())

    for u in range(g_mat.num_vertices):
        for v in range(g_mat.num_vertices):
            assert abs(g_mat.edge_weight(u, v) - g_list.edge_weight(u, v)) < 1e-12

    assert g_mat.memory_bytes() > 0
    assert g_list.memory_bytes() > 0


def test_from_distance_matrix_rejects_non_square() -> None:
    bad = np.zeros((3, 4), dtype=np.float64)
    try:
        AdjacencyMatrixGraph.from_distance_matrix(bad)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for non-square distance matrix")


def test_benchmark_graph_representations_smoke() -> None:
    res = benchmark_graph_representations(
        sizes=[20, 40],
        densities=[0.1, 1.0],
        seed=42,
        lookup_queries=200,
    )
    records = res["records"]
    assert isinstance(records, list)
    assert len(records) == 4
    for rec in records:
        assert rec["checksum_diff"] < 1e-6
