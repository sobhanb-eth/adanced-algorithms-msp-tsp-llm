"""Classical exact TSP, Minimum Spanning Tree algorithms, and 2-approximation verification.

Implements:
- DisjointSetUnion (path compression + union by rank)
- Brute-force exact TSP: O(N!)
- Held-Karp dynamic programming exact TSP: O(N^2 * 2^N)
- Kruskal's MST: O(E log E)
- Prim's MST (dense array): O(V^2)
- Prim's MST (binary heap): O(E log V)
- Metric TSP 2-Approximation via MST + DFS preorder shortcutting
- 1,000-graph metric bound verification & complexity scaling benchmarks
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import itertools
import math
import time

import numpy as np

from tsp_mst.graphs import (
    AdjacencyListGraph,
    AdjacencyMatrixGraph,
    generate_random_euclidean_graph,
)


@dataclass
class TSPResult:
    """Result container for exact or approximate TSP solvers."""

    tour: list[int]
    cost: float
    runtime_ms: float
    states_evaluated: int
    algorithm: str
    mst_weight: float | None = None
    mst_edges: list[tuple[int, int, float]] = field(default_factory=list)


@dataclass
class MSTResult:
    """Result container for Minimum Spanning Tree solvers."""

    edges: list[tuple[int, int, float]]
    total_weight: float
    runtime_ms: float
    algorithm: str


class DisjointSetUnion:
    """Union-Find with path compression and union by rank (O(alpha(V)) amortized)."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def tour_cost(graph: AdjacencyMatrixGraph, tour: list[int]) -> float:
    """Compute total weight of a closed tour [v0, v1, ..., v0]."""
    if len(tour) < 2:
        return 0.0
    w = graph.weights
    total = 0.0
    for i in range(len(tour) - 1):
        total += float(w[tour[i], tour[i + 1]])
    return total


def tsp_brute_force(graph: AdjacencyMatrixGraph, max_n: int = 11) -> TSPResult:
    """Exact TSP by permutation search with vertex 0 fixed and reversal symmetry: (N-1)!/2 tours."""
    n = graph.num_vertices
    if n > max_n:
        raise ValueError(
            f"Brute-force TSP refuses N={n} > max_n={max_n} due to O(N!) explosion."
        )
    t0 = time.perf_counter()
    if n <= 1:
        return TSPResult([0, 0] if n == 1 else [], 0.0, 0.0, 1, "brute_force")
    if n == 2:
        c = float(graph.weights[0, 1] + graph.weights[1, 0])
        ms = (time.perf_counter() - t0) * 1000.0
        return TSPResult([0, 1, 0], c, ms, 1, "brute_force")

    w = graph.weights.tolist()
    best_cost = math.inf
    best_perm: tuple[int, ...] = ()
    evaluated = 0

    for perm in itertools.permutations(range(1, n)):
        # Reversal symmetry: tour 0->p->0 costs the same as 0->reverse(p)->0
        if perm[0] > perm[-1]:
            continue
        evaluated += 1
        cost = w[0][perm[0]]
        prev = perm[0]
        for node in perm[1:]:
            cost += w[prev][node]
            prev = node
            if cost >= best_cost:
                break
        else:
            cost += w[prev][0]
            if cost < best_cost:
                best_cost = cost
                best_perm = perm

    tour = [0, *best_perm, 0]
    ms = (time.perf_counter() - t0) * 1000.0
    return TSPResult(tour, float(best_cost), ms, evaluated, "brute_force")


def tsp_held_karp(graph: AdjacencyMatrixGraph, max_n: int = 18) -> TSPResult:
    """Exact TSP via Held-Karp bitmask dynamic programming: O(N^2 * 2^N)."""
    n = graph.num_vertices
    if n > max_n:
        raise ValueError(
            f"Held-Karp TSP refuses N={n} > max_n={max_n} due to O(N^2 2^N) memory/time."
        )
    t0 = time.perf_counter()
    if n <= 1:
        return TSPResult([0, 0] if n == 1 else [], 0.0, 0.0, 1, "held_karp")
    if n == 2:
        c = float(graph.weights[0, 1] + graph.weights[1, 0])
        ms = (time.perf_counter() - t0) * 1000.0
        return TSPResult([0, 1, 0], c, ms, 2, "held_karp")

    m = n - 1
    num_masks = 1 << m
    w = graph.weights.tolist()
    inf = math.inf

    dp: list[list[float]] = [[inf] * m for _ in range(num_masks)]
    parent: list[list[int]] = [[-1] * m for _ in range(num_masks)]

    for k in range(m):
        dp[1 << k][k] = w[0][k + 1]

    states = m
    for mask in range(1, num_masks):
        dp_mask = dp[mask]
        # Iterate over set bits in mask
        rem_bits = mask
        while rem_bits:
            lsb = rem_bits & -rem_bits
            last = lsb.bit_length() - 1
            rem_bits ^= lsb
            cur_cost = dp_mask[last]
            if cur_cost == inf:
                continue
            w_last = w[last + 1]
            # Iterate over unset bits in mask
            unset = (~mask) & (num_masks - 1)
            while unset:
                n_lsb = unset & -unset
                nxt = n_lsb.bit_length() - 1
                unset ^= n_lsb
                new_mask = mask | n_lsb
                cand = cur_cost + w_last[nxt + 1]
                states += 1
                if cand < dp[new_mask][nxt]:
                    dp[new_mask][nxt] = cand
                    parent[new_mask][nxt] = last

    full_mask = num_masks - 1
    best_cost = inf
    best_last = -1
    for last in range(m):
        cand = dp[full_mask][last] + w[last + 1][0]
        if cand < best_cost:
            best_cost = cand
            best_last = last

    # Reconstruct optimal tour
    rev_path: list[int] = []
    cur_mask = full_mask
    cur_last = best_last
    while cur_last != -1:
        rev_path.append(cur_last + 1)
        prev_last = parent[cur_mask][cur_last]
        cur_mask ^= 1 << cur_last
        cur_last = prev_last
    rev_path.reverse()
    tour = [0, *rev_path, 0]

    ms = (time.perf_counter() - t0) * 1000.0
    return TSPResult(tour, float(best_cost), ms, states, "held_karp")


def mst_kruskal(graph: AdjacencyMatrixGraph | AdjacencyListGraph) -> MSTResult:
    """Compute Minimum Spanning Tree via Kruskal's algorithm: O(E log E)."""
    t0 = time.perf_counter()
    v = graph.num_vertices
    if v <= 1:
        return MSTResult([], 0.0, 0.0, "kruskal")

    edges = graph.edges()
    edges.sort(key=lambda e: e[2])
    dsu = DisjointSetUnion(v)

    mst_edges: list[tuple[int, int, float]] = []
    total = 0.0
    target = v - 1
    for u, w_node, weight in edges:
        if dsu.union(u, w_node):
            mst_edges.append((u, w_node, weight))
            total += weight
            if len(mst_edges) == target:
                break

    ms = (time.perf_counter() - t0) * 1000.0
    return MSTResult(mst_edges, float(total), ms, "kruskal")


def mst_prim_dense(graph: AdjacencyMatrixGraph, start: int = 0) -> MSTResult:
    """Compute MST via dense array Prim's algorithm: O(V^2), optimal for complete graphs."""
    t0 = time.perf_counter()
    v = graph.num_vertices
    if v <= 1:
        return MSTResult([], 0.0, 0.0, "prim_dense")

    w = graph.weights
    in_mst = np.zeros(v, dtype=bool)
    min_key = np.full(v, np.inf, dtype=np.float64)
    parent = np.full(v, -1, dtype=np.int64)
    min_key[start] = 0.0

    mst_edges: list[tuple[int, int, float]] = []
    total = 0.0

    for _ in range(v):
        # Select unvisited vertex with smallest key
        masked = np.where(in_mst, np.inf, min_key)
        u = int(np.argmin(masked))
        key_u = float(masked[u])
        if not math.isfinite(key_u):
            break
        in_mst[u] = True
        p = int(parent[u])
        if p != -1:
            mst_edges.append((min(p, u), max(p, u), key_u))
            total += key_u

        row = w[u]
        better = (~in_mst) & (row < min_key)
        min_key[better] = row[better]
        parent[better] = u

    ms = (time.perf_counter() - t0) * 1000.0
    return MSTResult(mst_edges, float(total), ms, "prim_dense")


def mst_prim_heap(
    graph: AdjacencyListGraph | AdjacencyMatrixGraph,
    start: int = 0,
) -> MSTResult:
    """Compute MST via binary-heap Prim's algorithm: O(E log V), ideal for sparse graphs."""
    t0 = time.perf_counter()
    v = graph.num_vertices
    if v <= 1:
        return MSTResult([], 0.0, 0.0, "prim_heap")

    adj_graph = (
        graph if isinstance(graph, AdjacencyListGraph) else graph.to_adjacency_list()
    )
    in_mst = [False] * v
    min_key = [math.inf] * v
    min_key[start] = 0.0
    heap: list[tuple[float, int, int]] = [(0.0, start, -1)]

    mst_edges: list[tuple[int, int, float]] = []
    total = 0.0

    while heap and len(mst_edges) < v - 1:
        weight, u, parent = heapq.heappop(heap)
        if in_mst[u]:
            continue
        in_mst[u] = True
        if parent != -1:
            mst_edges.append((min(parent, u), max(parent, u), weight))
            total += weight
        for nbr, edge_w in adj_graph.neighbors(u):
            if not in_mst[nbr] and edge_w < min_key[nbr]:
                min_key[nbr] = edge_w
                heapq.heappush(heap, (edge_w, nbr, u))

    ms = (time.perf_counter() - t0) * 1000.0
    return MSTResult(mst_edges, float(total), ms, "prim_heap")


def tsp_mst_2approx(
    graph: AdjacencyMatrixGraph,
    mst_algo: str = "prim_dense",
    start: int = 0,
) -> TSPResult:
    """Metric TSP 2-Approximation: MST + DFS preorder walk + Triangle Inequality shortcutting."""
    t0 = time.perf_counter()
    v = graph.num_vertices
    if v <= 1:
        return TSPResult([0, 0] if v == 1 else [], 0.0, 0.0, v, "mst_2approx", 0.0, [])

    if mst_algo == "kruskal":
        mst = mst_kruskal(graph)
    elif mst_algo == "prim_heap":
        mst = mst_prim_heap(graph, start=start)
    else:
        mst = mst_prim_dense(graph, start=start)

    tree_adj: list[list[int]] = [[] for _ in range(v)]
    for a, b, _ in mst.edges:
        tree_adj[a].append(b)
        tree_adj[b].append(a)
    for nbrs in tree_adj:
        nbrs.sort()

    visited = [False] * v
    preorder: list[int] = []
    stack = [start]
    while stack:
        node = stack.pop()
        if visited[node]:
            continue
        visited[node] = True
        preorder.append(node)
        for nbr in reversed(tree_adj[node]):
            if not visited[nbr]:
                stack.append(nbr)

    tour = [*preorder, start]
    cost = tour_cost(graph, tour)
    ms = (time.perf_counter() - t0) * 1000.0
    return TSPResult(
        tour=tour,
        cost=cost,
        runtime_ms=ms,
        states_evaluated=v,
        algorithm=f"mst_2approx_{mst_algo}",
        mst_weight=mst.total_weight,
        mst_edges=mst.edges,
    )


def verify_triangle_inequality_graph(
    graph: AdjacencyMatrixGraph,
    tol: float = 1e-9,
) -> tuple[int, int]:
    """Exhaustively check Triangle Inequality d(i, k) <= d(i, j) + d(j, k) on small graphs."""
    d = graph.weights
    v = graph.num_vertices
    if v < 3:
        return (0, 0)
    # Broadcast: lhs[i, j, k] = d[i, k], rhs[i, j, k] = d[i, j] + d[j, k]
    lhs = d[:, None, :]
    rhs = d[:, :, None] + d[None, :, :]
    idx = np.arange(v)
    distinct = (idx[:, None, None] != idx[None, :, None]) & (
        idx[:, None, None] != idx[None, None, :]
    ) & (idx[None, :, None] != idx[None, None, :])
    violations = int(np.sum((lhs > rhs + tol) & distinct))
    total_triples = int(v * (v - 1) * (v - 2))
    return violations, total_triples


def run_1000_graph_bound_verification(
    num_graphs: int = 1000,
    n_vertices: int = 10,
    seed: int = 42,
) -> dict[str, object]:
    """Validate MST <= OPT <= 2-Approx <= 2*OPT with 0% metric violations across N graphs."""
    rng = np.random.default_rng(seed)
    ratios: list[float] = []
    mst_to_opt: list[float] = []
    tri_violations = 0
    tri_checked = 0
    bound_violations = 0
    kruskal_prim_mismatches = 0
    sample_graph_payload: dict[str, object] | None = None

    t0 = time.perf_counter()
    for i in range(num_graphs):
        g = generate_random_euclidean_graph(
            n_vertices, dim=2, seed=int(rng.integers(0, 2**31 - 1))
        )
        v_cnt, t_cnt = verify_triangle_inequality_graph(g)
        tri_violations += v_cnt
        tri_checked += t_cnt

        opt = tsp_held_karp(g)
        approx = tsp_mst_2approx(g, mst_algo="prim_dense", start=0)

        mst_k = mst_kruskal(g)
        if abs(mst_k.total_weight - (approx.mst_weight or 0.0)) > 1e-7:
            kruskal_prim_mismatches += 1

        ratio = approx.cost / max(opt.cost, 1e-12)
        ratios.append(ratio)
        mst_w = approx.mst_weight or 0.0
        mst_to_opt.append(mst_w / max(opt.cost, 1e-12))

        if (
            mst_w > opt.cost + 1e-7
            or approx.cost < opt.cost - 1e-7
            or approx.cost > 2.0 * opt.cost + 1e-7
        ):
            bound_violations += 1

        if i == 0 and g.coords is not None:
            sample_graph_payload = {
                "n_vertices": n_vertices,
                "coords": np.round(g.coords, 4).tolist(),
                "opt_tour": opt.tour,
                "opt_cost": round(opt.cost, 4),
                "approx_tour": approx.tour,
                "approx_cost": round(approx.cost, 4),
                "mst_weight": round(mst_w, 4),
                "mst_edges": [
                    [u, w_node, round(wt, 4)] for u, w_node, wt in approx.mst_edges
                ],
                "approx_ratio": round(ratio, 5),
            }

    elapsed_s = time.perf_counter() - t0
    arr = np.array(ratios, dtype=np.float64)
    m_arr = np.array(mst_to_opt, dtype=np.float64)

    return {
        "num_graphs": num_graphs,
        "n_vertices": n_vertices,
        "elapsed_seconds": round(elapsed_s, 3),
        "triangle_inequality_triples_checked": tri_checked,
        "triangle_inequality_violations": tri_violations,
        "kruskal_prim_mismatches": kruskal_prim_mismatches,
        "bound_violations": bound_violations,
        "ratio_mean": round(float(np.mean(arr)), 5),
        "ratio_std": round(float(np.std(arr)), 5),
        "ratio_min": round(float(np.min(arr)), 5),
        "ratio_median": round(float(np.median(arr)), 5),
        "ratio_p95": round(float(np.percentile(arr, 95)), 5),
        "ratio_max": round(float(np.max(arr)), 5),
        "mst_to_opt_mean": round(float(np.mean(m_arr)), 5),
        "ratios": [round(float(x), 5) for x in arr],
        "sample_graph": sample_graph_payload,
    }


def run_complexity_scaling_benchmark(
    brute_force_ns: list[int] | None = None,
    held_karp_ns: list[int] | None = None,
    mst_ns: list[int] | None = None,
    repeats: int = 3,
    seed: int = 42,
) -> dict[str, object]:
    """Benchmark empirical runtimes across O(N!), O(N^2 2^N), O(V^2), and O(E log E)."""
    if brute_force_ns is None:
        brute_force_ns = [4, 5, 6, 7, 8, 9, 10]
    if held_karp_ns is None:
        held_karp_ns = [4, 6, 8, 10, 12, 14, 15]
    if mst_ns is None:
        mst_ns = [10, 25, 50, 100, 250, 500]

    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []

    def _median_ms(fn) -> tuple[float, float]:
        times = []
        last_cost = 0.0
        for _ in range(repeats):
            res = fn()
            times.append(res.runtime_ms)
            last_cost = getattr(res, "cost", getattr(res, "total_weight", 0.0))
        return float(np.median(times)), float(last_cost)

    for n in brute_force_ns:
        g = generate_random_euclidean_graph(n, seed=int(rng.integers(0, 1_000_000)))
        ms, cost = _median_ms(lambda g=g: tsp_brute_force(g))
        records.append(
            {
                "algorithm": "brute_force",
                "n": n,
                "median_ms": round(ms, 4),
                "cost": round(cost, 4),
            }
        )

    for n in held_karp_ns:
        g = generate_random_euclidean_graph(n, seed=int(rng.integers(0, 1_000_000)))
        ms, cost = _median_ms(lambda g=g: tsp_held_karp(g))
        records.append(
            {
                "algorithm": "held_karp",
                "n": n,
                "median_ms": round(ms, 4),
                "cost": round(cost, 4),
            }
        )

    for n in mst_ns:
        g = generate_random_euclidean_graph(n, seed=int(rng.integers(0, 1_000_000)))
        g_list = g.to_adjacency_list()
        for algo_name, fn in [
            ("prim_dense", lambda g=g: mst_prim_dense(g)),
            ("kruskal", lambda g=g: mst_kruskal(g)),
            ("prim_heap", lambda gl=g_list: mst_prim_heap(gl)),
            ("mst_2approx", lambda g=g: tsp_mst_2approx(g, mst_algo="prim_dense")),
        ]:
            ms, cost = _median_ms(fn)
            records.append(
                {
                    "algorithm": algo_name,
                    "n": n,
                    "median_ms": round(ms, 4),
                    "cost": round(cost, 4),
                }
            )

    # Analytical extrapolation using reversal-symmetry tour count (N-1)!/2
    bf_recs = [r for r in records if r["algorithm"] == "brute_force"]
    extrapolations: list[dict[str, object]] = []
    if bf_recs:
        ref = bf_recs[-1]
        ref_n = int(ref["n"])
        ref_ms = max(float(ref["median_ms"]), 1e-6)
        sec_per_perm = (ref_ms / 1000.0) / (math.factorial(ref_n - 1) // 2)
        for target_n in [12, 15, 20, 25]:
            perms = math.factorial(target_n - 1) // 2
            est_sec = sec_per_perm * perms
            extrapolations.append(
                {
                    "n": target_n,
                    "permutations": perms,
                    "estimated_seconds": est_sec,
                    "estimated_years": est_sec / (365.25 * 86400.0),
                }
            )

    return {
        "records": records,
        "brute_force_extrapolations": extrapolations,
    }
