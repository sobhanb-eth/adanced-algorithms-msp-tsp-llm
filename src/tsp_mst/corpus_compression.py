"""Tier 1 (Offline): Anchor-Protected MST Corpus & Prompt Compression.

Pipeline:
1. Segment document into semantic chunks (sentences / passages).
2. Embed segments with `sentence-transformers` (all-MiniLM-L6-v2) and L2-normalize onto S^{d-1}.
3. Compute exact metric Chordal distance matrix d_chord(u, v) = sqrt(2(1 - u . v)).
4. Identify protected Anchor segments (query-relevant or high-centrality / boundary anchors).
5. Build MST over the Chordal metric graph via Prim's O(V^2) algorithm.
6. Perform Anchor-Protected epsilon-shortcutting:
   - Traverse the MST in DFS preorder starting from a protected anchor.
   - A non-anchor segment is merged into its NEAREST already-retained representative
     (any kept node, not only its DFS parent) when their Chordal distance is <= eps;
     otherwise it is retained and becomes a new representative. Anchors are never pruned.
7. Measure real token compression (tiktoken), semantic fidelity (cosine similarity of
   mean-pooled document embedding + mean nearest-segment cosine + query-centroid cosine),
   and project embeddings to S^2 (3D unit sphere) for Three.js visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from tsp_mst.classical import mst_prim_dense
from tsp_mst.graphs import AdjacencyMatrixGraph
from tsp_mst.metrics import (
    l2_normalize,
    pairwise_chordal_distance,
    pairwise_cosine_similarity,
)


DEFAULT_SAMPLE_CORPUS: list[str] = [
    "The Traveling Salesperson Problem seeks a minimum-cost closed route that visits every vertex exactly once.",
    "A TSP solution is a Hamiltonian cycle with the smallest total edge cost.",
    "Traveling salesperson optimization minimizes the length of a tour through all vertices and back to its starting point.",
    "Held-Karp dynamic programming solves TSP in O(n^2 2^n) time by storing optimal paths over vertex subsets.",
    "Subset dynamic programming gives an exact TSP algorithm with O(n^2 2^n) running time.",
    "The Held-Karp recurrence reuses optimal partial tours indexed by a visited subset and a final vertex.",
    "A minimum spanning tree connects every vertex without cycles and minimizes total edge weight.",
    "An MST is a minimum-weight connected acyclic spanning subgraph.",
    "For a connected graph with n vertices, a minimum spanning tree contains n minus one edges.",
    "Dense Prim selects the cheapest vertex connection at each step and runs in O(n^2) time.",
    "On an adjacency matrix, Prim constructs a minimum spanning tree using quadratic time.",
    "Prim grows a spanning tree by repeatedly adding a minimum-weight edge across the visited-unvisited cut.",
    "Kruskal sorts edges by weight and accepts an edge when its endpoints belong to different components.",
    "Kruskal's minimum spanning tree algorithm uses a disjoint-set structure to reject edges that would create cycles.",
    "Sorting m edges dominates Kruskal's O(m log m) running time.",
    "For a complete nonnegative symmetric metric graph, the MST preorder tour costs at most twice the optimal TSP tour.",
    "Doubling an MST gives a closed walk, and triangle inequality allows repeated vertices to be shortcut without increasing cost.",
    "The metric TSP two-approximation follows from the inequalities MST weight at most OPT and preorder-tour cost at most twice MST weight.",
    "Cosine dissimilarity between unit vectors is one minus their dot product and can violate triangle inequality.",
    "At angles zero, forty-five and ninety degrees, cosine dissimilarity has a two-hop sum of about 0.586 and direct distance one.",
    "Cosine dissimilarity equals half the squared Euclidean distance between normalized vectors, so it need not be a metric.",
    "Chordal distance between normalized vectors equals their Euclidean distance and satisfies triangle inequality.",
    "For unit vectors, chordal distance is the square root of twice cosine dissimilarity.",
    "Taking the square root of twice cosine dissimilarity preserves neighbor ranking while yielding chordal metric geometry.",
    "Extractive prompt compression retains selected portions of input text before a language model processes the prompt.",
    "Removing repeated input passages can reduce the number of prompt tokens without changing the tokenizer vocabulary.",
    "A segment-selection compressor changes the text supplied to a fixed tokenizer rather than retraining its vocabulary.",
    "Speculative decoding proposes candidate tokens and verifies them with a target language model.",
    "Acceptance and correction are essential to preserving the target distribution in exact speculative sampling.",
    "Draft-token verification can evaluate several candidate positions in parallel before committing accepted tokens.",
    "An autoregressive path probability is the product of conditional next-token probabilities along that path.",
    "A candidate token has a probability conditioned on its preceding token history.",
    "The same token can have different next-token probabilities after different prefixes.",
    "Token count and downstream task performance are different evaluation quantities.",
    "Reducing the number of input tokens alone does not establish that downstream answer quality is preserved.",
    "A useful compression evaluation measures both the retained token budget and performance on the downstream task."
]

DEFAULT_QUERY = "How can minimum spanning trees organize normalized embeddings to reduce redundant prompt segments and token candidates?"


@dataclass
class CompressionResult:
    """Output of a single epsilon run of Anchor-Protected MST Corpus Compression."""

    epsilon: float
    num_segments_total: int
    num_segments_kept: int
    num_anchors: int
    original_tokens: int
    compressed_tokens: int
    token_compression_ratio: float
    segment_retention_ratio: float
    semantic_cosine_fidelity: float
    segment_coverage_fidelity: float
    query_relevance_before: float
    query_relevance_after: float
    kept_indices: list[int]
    pruned_indices: list[int]
    anchor_indices: list[int]
    merge_map: dict[int, int]
    mst_edges: list[tuple[int, int, float]]
    runtime_ms: float
    compressed_text: str


def load_sample_corpus() -> tuple[list[str], str]:
    """Return the curated domain corpus and benchmark query."""
    return list(DEFAULT_SAMPLE_CORPUS), DEFAULT_QUERY


class MSTCorpusCompressor:
    """Anchor-Protected Chordal MST Compressor for LLM corpora and RAG contexts."""

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        tokenizer_name: str = "cl100k_base",
        device: str | None = None,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.tokenizer_name = tokenizer_name
        self.device = device
        self._embedder: Any = None
        self._tiktoken_enc: Any = None

    def load_models(self) -> None:
        """Lazily load sentence-transformers embedder and tiktoken encoder."""
        if self._embedder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._embedder = SentenceTransformer(self.embedding_model_name, device=dev)
        if self._tiktoken_enc is None:
            import tiktoken

            self._tiktoken_enc = tiktoken.get_encoding(self.tokenizer_name)

    def _ensure_tokenizer(self) -> None:
        """Lazily load only the tiktoken encoder without triggering neural model load."""
        if self._tiktoken_enc is None:
            try:
                import tiktoken

                self._tiktoken_enc = tiktoken.get_encoding(self.tokenizer_name)
            except Exception:
                self._tiktoken_enc = None

    def count_tokens(self, text: str) -> int:
        """Exact BPE token count via tiktoken (falls back to whitespace if unavailable)."""
        self._ensure_tokenizer()
        if self._tiktoken_enc is not None:
            return len(self._tiktoken_enc.encode(text))
        return len(text.split())

    def embed_segments(self, segments: list[str]) -> NDArray[np.float64]:
        """Embed text segments into L2-normalized float64 vectors on S^{d-1}."""
        if self._embedder is None:
            self.load_models()
        vecs = self._embedder.encode(
            segments,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize(np.asarray(vecs, dtype=np.float64))

    def select_anchors(
        self,
        embeddings: NDArray[np.float64],
        query_embedding: NDArray[np.float64] | None = None,
        anchor_fraction: float = 0.2,
    ) -> list[int]:
        """Select protected anchor indices: query-relevant top-k + structural boundary anchors."""
        n = int(embeddings.shape[0])
        if n == 0:
            return []
        k = max(1, min(n, int(math.ceil(n * anchor_fraction))))
        anchors: set[int] = {0}
        if n > 1:
            anchors.add(n - 1)

        if query_embedding is not None:
            q = l2_normalize(query_embedding).reshape(-1)
            scores = embeddings @ q
        else:
            # Centrality to corpus centroid
            centroid = l2_normalize(np.mean(embeddings, axis=0))
            scores = embeddings @ centroid

        ranked = np.argsort(-scores)
        for idx in ranked:
            if len(anchors) >= k:
                break
            anchors.add(int(idx))
        return sorted(anchors)

    @staticmethod
    def project_to_s2(embeddings: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project high-D unit vectors to 3D unit sphere S^2 via PCA + L2 normalization."""
        n, d = embeddings.shape
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if d <= 3:
            padded = np.zeros((n, 3), dtype=np.float64)
            padded[:, :d] = embeddings
            return l2_normalize(padded)
        n_comp = min(3, n, d)
        pca = PCA(n_components=n_comp, random_state=42)
        proj = pca.fit_transform(embeddings)
        if n_comp < 3:
            padded = np.zeros((n, 3), dtype=np.float64)
            padded[:, :n_comp] = proj
            proj = padded
        return l2_normalize(proj)

    def compress(
        self,
        segments: list[str],
        epsilon: float = 0.75,
        query: str | None = None,
        anchor_fraction: float = 0.2,
        precomputed_embeddings: NDArray[np.float64] | None = None,
        precomputed_query_emb: NDArray[np.float64] | None = None,
    ) -> CompressionResult:
        """Run Anchor-Protected Chordal MST compression at threshold epsilon."""
        t0 = time.perf_counter()
        n = len(segments)
        if n == 0:
            return CompressionResult(
                epsilon=epsilon,
                num_segments_total=0,
                num_segments_kept=0,
                num_anchors=0,
                original_tokens=0,
                compressed_tokens=0,
                token_compression_ratio=0.0,
                segment_retention_ratio=1.0,
                semantic_cosine_fidelity=1.0,
                segment_coverage_fidelity=1.0,
                query_relevance_before=0.0,
                query_relevance_after=0.0,
                kept_indices=[],
                pruned_indices=[],
                anchor_indices=[],
                merge_map={},
                mst_edges=[],
                runtime_ms=0.0,
                compressed_text="",
            )

        emb = (
            l2_normalize(precomputed_embeddings)
            if precomputed_embeddings is not None
            else self.embed_segments(segments)
        )
        q_emb = precomputed_query_emb
        if q_emb is None and query is not None:
            q_emb = self.embed_segments([query])[0]

        dist = pairwise_chordal_distance(emb)
        graph = AdjacencyMatrixGraph.from_distance_matrix(dist)
        mst = mst_prim_dense(graph, start=0)

        anchors = self.select_anchors(emb, q_emb, anchor_fraction=anchor_fraction)
        anchor_set = set(anchors)

        # Build MST adjacency and run DFS preorder traversal starting from the first protected document index
        tree_adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for u, v, w in mst.edges:
            tree_adj[u].append((v, w))
            tree_adj[v].append((u, w))
        for nbrs in tree_adj:
            nbrs.sort(key=lambda item: item[1])

        start_node = anchors[0]
        visited = [False] * n
        preorder: list[int] = []
        stack = [start_node]
        while stack:
            cur = stack.pop()
            if visited[cur]:
                continue
            visited[cur] = True
            preorder.append(cur)
            for nbr, _ in reversed(tree_adj[cur]):
                if not visited[nbr]:
                    stack.append(nbr)

        # Anchor-protected epsilon-shortcutting along MST metric neighborhoods:
        # Anchors are always retained; a non-anchor is merged into its nearest kept
        # representative if its Chordal distance is <= epsilon.
        kept: list[int] = list(anchors)
        kept_set: set[int] = set(anchors)
        merge_map: dict[int, int] = {}

        for node in preorder:
            if node in kept_set:
                continue
            # Check Chordal distance to all currently kept representatives
            nearest_rep = min(kept, key=lambda r: float(dist[node, r]))
            if float(dist[node, nearest_rep]) <= epsilon:
                merge_map[node] = nearest_rep
            else:
                kept.append(node)
                kept_set.add(node)

        kept_sorted = sorted(kept_set)
        pruned_sorted = [i for i in range(n) if i not in kept_set]

        orig_text = " ".join(segments)
        comp_text = " ".join(segments[i] for i in kept_sorted)
        orig_tokens = self.count_tokens(orig_text)
        comp_tokens = self.count_tokens(comp_text)
        compression_ratio = 1.0 - (comp_tokens / max(orig_tokens, 1))

        # Semantic fidelity:
        # 1) Document-level cosine similarity between centroid embeddings
        doc_orig = l2_normalize(np.mean(emb, axis=0))
        doc_comp = l2_normalize(np.mean(emb[kept_sorted], axis=0))
        sem_cos = float(np.clip(np.dot(doc_orig, doc_comp), -1.0, 1.0))

        # 2) Segment-level semantic coverage (mean max-cosine similarity of every original segment to kept set)
        sim_mat = pairwise_cosine_similarity(emb)
        max_sim_to_kept = np.max(sim_mat[:, kept_sorted], axis=1)
        seg_coverage = float(np.mean(max_sim_to_kept))

        # 3) Query relevance preservation
        q_before = 0.0
        q_after = 0.0
        if q_emb is not None:
            qv = l2_normalize(q_emb).reshape(-1)
            q_before = float(np.dot(doc_orig, qv))
            q_after = float(np.dot(doc_comp, qv))

        ms = (time.perf_counter() - t0) * 1000.0
        return CompressionResult(
            epsilon=round(epsilon, 4),
            num_segments_total=n,
            num_segments_kept=len(kept_sorted),
            num_anchors=len(anchors),
            original_tokens=orig_tokens,
            compressed_tokens=comp_tokens,
            token_compression_ratio=round(compression_ratio, 5),
            segment_retention_ratio=round(len(kept_sorted) / max(n, 1), 5),
            semantic_cosine_fidelity=round(sem_cos, 5),
            segment_coverage_fidelity=round(seg_coverage, 5),
            query_relevance_before=round(q_before, 5),
            query_relevance_after=round(q_after, 5),
            kept_indices=kept_sorted,
            pruned_indices=pruned_sorted,
            anchor_indices=anchors,
            merge_map={int(k): int(v) for k, v in merge_map.items()},
            mst_edges=[(int(u), int(v), round(float(w), 5)) for u, v, w in mst.edges],
            runtime_ms=round(ms, 4),
            compressed_text=comp_text,
        )

    def sweep_epsilon(
        self,
        segments: list[str],
        epsilons: list[float] | None = None,
        query: str | None = None,
        anchor_fraction: float = 0.2,
    ) -> dict[str, object]:
        """Run a full epsilon-frontier sweep and export 3D S^2 coordinates for Three.js."""
        if epsilons is None:
            epsilons = [0.0, 0.45, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10]

        self.load_models()
        t_emb0 = time.perf_counter()
        emb = self.embed_segments(segments)
        q_emb = self.embed_segments([query])[0] if query is not None else None
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        s2_coords = self.project_to_s2(emb)
        sweep_records: list[dict[str, object]] = []
        best_result: CompressionResult | None = None

        for eps in epsilons:
            res = self.compress(
                segments=segments,
                epsilon=eps,
                query=query,
                anchor_fraction=anchor_fraction,
                precomputed_embeddings=emb,
                precomputed_query_emb=q_emb,
            )
            sweep_records.append(
                {
                    "epsilon": res.epsilon,
                    "num_segments_total": res.num_segments_total,
                    "num_segments_kept": res.num_segments_kept,
                    "num_anchors": res.num_anchors,
                    "original_tokens": res.original_tokens,
                    "compressed_tokens": res.compressed_tokens,
                    "token_compression_ratio": res.token_compression_ratio,
                    "segment_retention_ratio": res.segment_retention_ratio,
                    "semantic_cosine_fidelity": res.semantic_cosine_fidelity,
                    "segment_coverage_fidelity": res.segment_coverage_fidelity,
                    "query_relevance_before": res.query_relevance_before,
                    "query_relevance_after": res.query_relevance_after,
                    "kept_indices": res.kept_indices,
                    "pruned_indices": res.pruned_indices,
                    "anchor_indices": res.anchor_indices,
                    "merge_map": res.merge_map,
                    "runtime_ms": res.runtime_ms,
                }
            )
            if best_result is None or (
                res.semantic_cosine_fidelity >= 0.92
                and res.token_compression_ratio > best_result.token_compression_ratio
            ):
                best_result = res

        # Select operating point near ~40% compression with highest fidelity
        operating = max(
            (r for r in sweep_records if float(r["semantic_cosine_fidelity"]) >= 0.92),
            key=lambda r: float(r["token_compression_ratio"]),
            default=sweep_records[len(sweep_records) // 2],
        )

        # Also return mst_edges from baseline epsilon=0.0
        base_res = self.compress(
            segments=segments,
            epsilon=float(operating["epsilon"]),
            query=query,
            anchor_fraction=anchor_fraction,
            precomputed_embeddings=emb,
            precomputed_query_emb=q_emb,
        )

        return {
            "embedding_model": self.embedding_model_name,
            "tokenizer": self.tokenizer_name,
            "num_segments": len(segments),
            "embedding_dim": int(emb.shape[1]),
            "embed_runtime_ms": round(embed_ms, 3),
            "query": query,
            "anchor_fraction": anchor_fraction,
            "sweep": sweep_records,
            "recommended_operating_point": operating,
            "viz_payload": {
                "segments": segments,
                "s2_coords": np.round(s2_coords, 5).tolist(),
                "mst_edges": base_res.mst_edges,
                "anchor_indices": base_res.anchor_indices,
                "kept_indices": base_res.kept_indices,
                "pruned_indices": base_res.pruned_indices,
                "merge_map": base_res.merge_map,
                "operating_epsilon": base_res.epsilon,
            },
            "embeddings_for_metric_audit": emb,
        }
