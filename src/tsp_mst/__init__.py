"""Metric Graph Optimization in Language Models (UFAR M1 Advanced Algorithms, Topic 9).

Modules:
    graphs: Adjacency matrix & adjacency list graph representations + metric generators.
    classical: Exact TSP (brute-force, Held-Karp DP), MST (Kruskal, Prim), MST 2-approx.
    metrics: Cosine vs. Chordal vs. Geodesic distances and Triangle Inequality auditing.
    corpus_compression: Anchor-Protected Chordal MST corpus compression and S^2 PCA layout.
    token_pruning: Speculative decoding token tree MST pruning (Qwen2.5-0.5B / gpt2) & BPE fertility.
    scene_export: Serialization layer for benchmark summaries and Three.js scene_data.json.
"""

__all__ = [
    "graphs",
    "classical",
    "metrics",
    "corpus_compression",
    "token_pruning",
    "scene_export",
]
__version__ = "0.1.0"
