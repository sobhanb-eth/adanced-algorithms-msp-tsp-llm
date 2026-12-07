"""Graph representations and metric graph generators.

Implements both dense (AdjacencyMatrixGraph) and sparse (AdjacencyListGraph)
representations to directly benchmark memory footprint, edge lookup time, and
algorithmic trade-offs (Prim O(V^2) on dense vs. Kruskal O(E log E) / Prim
binary-heap O(E log V) on sparse).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import time
from typing import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist


@dataclass
class AdjacencyMatrixGraph:
    """Dense undirected weighted graph backed by a NumPy float64 matrix."""

    num_vertices: int
    weights: NDArray[np.float64]
    coords: NDArray[np.float64] | None = None

    @classmethod
    def from_euclidean_points(cls, coords: NDArray[np.float64]) -> AdjacencyMatrixGraph:
        """Build a complete metric graph from (V, D) Euclidean coordinates."""
        pts = np.asarray(coords, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 1:
            raise ValueError(f"coords must be a 2D array of shape (V, D); got {pts.shape}.")
        dist = cdist(pts, pts, metric="euclidean")
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        return cls(num_vertices=int(pts.shape[0]), weights=dist, coords=pts.copy())

    @classmethod
    def from_distance_matrix(
        cls,
        matrix: NDArray[np.float64],
        coords: NDArray[np.float64] | None = None,
    ) -> AdjacencyMatrixGraph:
        """Wrap an existing symmetric pairwise distance matrix."""
        mat = np.asarray(matrix, dtype=np.float64).copy()
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"matrix must be square (V, V); got {mat.shape}.")
        finite_mask = np.isfinite(mat) & np.isfinite(mat.T)
        if np.any(finite_mask):
            asym = float(np.max(np.abs(mat[finite_mask] - mat.T[finite_mask])))
            if asym > 1e-6:
                raise ValueError(f"Distance matrix is not symmetric (max diff={asym:.3e}).")
        mat = np.where(finite_mask, 0.5 * (mat + mat.T), np.inf)
        np.fill_diagonal(mat, 0.0)
        pts = None if coords is None else np.asarray(coords, dtype=np.float64).copy()
        return cls(num_vertices=int(mat.shape[0]), weights=mat, coords=pts)

    def edge_weight(self, u: int, v: int) -> float:
        """Return weight of edge (u, v) in O(1)."""
        return float(self.weights[u, v])

    def edges(self) -> list[tuple[int, int, float]]:
        """Return all undirected edges (u, v, w) with u < v and finite weight."""
        tri_u, tri_v = np.triu_indices(self.num_vertices, k=1)
        w = self.weights[tri_u, tri_v]
        valid = np.isfinite(w)
        return [
            (int(u), int(v), float(weight))
            for u, v, weight in zip(tri_u[valid], tri_v[valid], w[valid], strict=False)
        ]

    def memory_bytes(self) -> int:
        """Return exact NumPy buffer footprint in bytes for representation profiling."""
        return int(self.weights.nbytes)

    def to_adjacency_list(self) -> AdjacencyListGraph:
        """Convert dense representation into sparse adjacency list."""
        adj: list[list[tuple[int, float]]] = [[] for _ in range(self.num_vertices)]
        for u in range(self.num_vertices):
            row = self.weights[u]
            neighbors_idx = np.flatnonzero(np.isfinite(row))
            adj[u] = [(int(v), float(row[v])) for v in neighbors_idx if int(v) != u]
        return AdjacencyListGraph(
            num_vertices=self.num_vertices,
            adj=adj,
            coords=None if self.coords is None else self.coords.copy(),
        )


@dataclass
class AdjacencyListGraph:
    """Sparse undirected weighted graph backed by per-vertex neighbor lists."""

    num_vertices: int
    adj: list[list[tuple[int, float]]] = field(default_factory=list)
    coords: NDArray[np.float64] | None = None

    @classmethod
    def from_edges(
        cls,
        num_vertices: int,
        edges: list[tuple[int, int, float]],
        coords: NDArray[np.float64] | None = None,
    ) -> AdjacencyListGraph:
        """Construct an undirected adjacency list from an edge list."""
        adj: list[list[tuple[int, float]]] = [[] for _ in range(num_vertices)]
        for u, v, w in edges:
            if u == v:
                continue
            wf = float(w)
            adj[u].append((int(v), wf))
            adj[v].append((int(u), wf))
        pts = None if coords is None else np.asarray(coords, dtype=np.float64).copy()
        return cls(num_vertices=num_vertices, adj=adj, coords=pts)

    def neighbors(self, u: int) -> Iterator[tuple[int, float]]:
        """Yield (v, weight) neighbors of u in O(deg(u))."""
        yield from self.adj[u]

    def edge_weight(self, u: int, v: int) -> float:
        """Look up edge (u, v) in O(deg(u)); returns np.inf if absent."""
        if u == v:
            return 0.0
        for nbr, w in self.adj[u]:
            if nbr == v:
                return w
        return float("inf")

    def edges(self) -> list[tuple[int, int, float]]:
        """Return deduplicated undirected edges (u, v, w) with u < v."""
        result: list[tuple[int, int, float]] = []
        for u in range(self.num_vertices):
            for v, w in self.adj[u]:
                if u < v:
                    result.append((u, v, w))
        return result

    def memory_bytes(self) -> int:
        """Estimate Python container + tuple + primitive footprint in bytes via sys.getsizeof."""
        total = sys.getsizeof(self.adj)
        # Account for each per-vertex list plus each (int, float) entry tuple & payloads
        tuple_unit = sys.getsizeof((0, 0.0)) + sys.getsizeof(0) + sys.getsizeof(0.0)
        for nbrs in self.adj:
            total += sys.getsizeof(nbrs) + len(nbrs) * tuple_unit
        return int(total)


def generate_random_euclidean_graph(
    num_vertices: int,
    dim: int = 2,
    seed: int | None = None,
    scale: float = 100.0,
) -> AdjacencyMatrixGraph:
    """Generate a uniform random metric graph in [0, scale]^dim."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, scale, size=(num_vertices, dim))
    return AdjacencyMatrixGraph.from_euclidean_points(coords)


def _sparsify_matrix_graph(
    graph: AdjacencyMatrixGraph,
    density: float,
    rng: np.random.Generator,
) -> AdjacencyMatrixGraph:
    """Keep a connected spanning backbone plus random edges to match target density."""
    v = graph.num_vertices
    if density >= 0.999:
        return graph
    mat = np.full((v, v), np.inf, dtype=np.float64)
    np.fill_diagonal(mat, 0.0)
    # Spanning chain guarantees connectivity
    for i in range(v - 1):
        w = graph.weights[i, i + 1]
        mat[i, i + 1] = w
        mat[i + 1, i] = w
    tri_u, tri_v = np.triu_indices(v, k=1)
    keep = rng.random(len(tri_u)) < density
    u_sel = tri_u[keep]
    v_sel = tri_v[keep]
    mat[u_sel, v_sel] = graph.weights[u_sel, v_sel]
    mat[v_sel, u_sel] = graph.weights[u_sel, v_sel]
    return AdjacencyMatrixGraph(num_vertices=v, weights=mat, coords=graph.coords)


def benchmark_graph_representations(
    sizes: list[int],
    densities: list[float] | None = None,
    seed: int = 42,
    lookup_queries: int = 2000,
) -> dict[str, object]:
    """Profile memory (bytes), build time, and edge-lookup / neighbor-scan latency.

    Build time is the median of 5 repetitions materializing each representation
    from the same weighted graph (dense array copy vs. neighbor-list construction).
    """
    if densities is None:
        densities = [0.05, 0.25, 1.0]
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []

    for v in sizes:
        base = generate_random_euclidean_graph(v, seed=int(rng.integers(0, 1_000_000)))
        q_u = rng.integers(0, v, size=lookup_queries)
        q_v = rng.integers(0, v, size=lookup_queries)

        for density in densities:
            mat_graph = _sparsify_matrix_graph(base, density, rng)
            list_graph = mat_graph.to_adjacency_list()
            num_edges = len(list_graph.edges())

            # Build cost: materialize each representation from the same weighted
            # graph (dense array copy vs. neighbor-list construction), median of 5.
            mat_build_samples: list[float] = []
            list_build_samples: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                _ = mat_graph.weights.copy()
                mat_build_samples.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                _ = mat_graph.to_adjacency_list()
                list_build_samples.append((time.perf_counter() - t0) * 1000.0)
            mat_build_ms = float(np.median(mat_build_samples))
            list_build_ms = float(np.median(list_build_samples))

            # Edge lookup latency
            t0 = time.perf_counter()
            acc_m = 0.0
            for u, w in zip(q_u, q_v, strict=False):
                val = mat_graph.edge_weight(int(u), int(w))
                if val < 1e9:
                    acc_m += val
            mat_lookup_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            acc_l = 0.0
            for u, w in zip(q_u, q_v, strict=False):
                val = list_graph.edge_weight(int(u), int(w))
                if val < 1e9:
                    acc_l += val
            list_lookup_ms = (time.perf_counter() - t0) * 1000.0

            # Full neighbor scan latency
            t0 = time.perf_counter()
            _ = float(np.sum(mat_graph.weights[np.isfinite(mat_graph.weights)]))
            mat_scan_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            total_l = 0.0
            for u in range(v):
                for _, wt in list_graph.neighbors(u):
                    total_l += wt
            list_scan_ms = (time.perf_counter() - t0) * 1000.0

            mat_mem = mat_graph.memory_bytes()
            list_mem = list_graph.memory_bytes()

            records.append(
                {
                    "num_vertices": v,
                    "target_density": density,
                    "num_edges": num_edges,
                    "matrix_build_ms": round(mat_build_ms, 4),
                    "list_build_ms": round(list_build_ms, 4),
                    "matrix_bytes": mat_mem,
                    "list_bytes": list_mem,
                    "list_to_matrix_mem_ratio": round(list_mem / max(mat_mem, 1), 4),
                    "matrix_lookup_ms": round(mat_lookup_ms, 4),
                    "list_lookup_ms": round(list_lookup_ms, 4),
                    "matrix_scan_ms": round(mat_scan_ms, 4),
                    "list_scan_ms": round(list_scan_ms, 4),
                    "checksum_diff": abs(acc_m - acc_l),
                }
            )

    return {
        "sizes": sizes,
        "densities": densities,
        "lookup_queries": lookup_queries,
        "records": records,
    }
