"""Unit tests for Speculative Decoding Token Tree MST Pruning & BPE fertility."""

from __future__ import annotations

import numpy as np

from tsp_mst.token_pruning import (
    DraftNode,
    SpeculativeTreeMSTPruner,
    compare_bpe_fertility_before_after,
    compute_bpe_fertility,
)


def _build_synthetic_tree_and_embeddings() -> tuple[list[DraftNode], np.ndarray]:
    """Construct a depth-2 draft tree where siblings share near-identical embeddings."""
    # Vocabulary of 10 tokens in R^8
    emb = np.zeros((10, 8), dtype=np.float32)
    emb[0] = [1, 0, 0, 0, 0, 0, 0, 0]  # root
    # Depth 1: tokens 1 & 2 are near-synonyms; token 3 is orthogonal
    emb[1] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    emb[2] = [0.0, 0.995, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]
    emb[3] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    # Depth 2 children
    emb[4] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    emb[5] = [0.0, 0.0, 0.0, 0.0, 0.99, 0.12, 0.0, 0.0]
    emb[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    emb[7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    nodes = [
        DraftNode(0, None, 0, 0, "root", 1.0, 1.0, children=[1, 2, 3]),
        DraftNode(1, 0, 1, 1, " fast", 0.50, 0.50, children=[4, 5]),
        DraftNode(2, 0, 1, 2, " quick", 0.30, 0.30, children=[6]),
        DraftNode(3, 0, 1, 3, " metric", 0.20, 0.20, children=[7]),
        DraftNode(4, 1, 2, 4, " algorithm", 0.60, 0.30),
        DraftNode(5, 1, 2, 5, " method", 0.40, 0.20),
        DraftNode(6, 2, 2, 6, " graph", 0.90, 0.27),
        DraftNode(7, 3, 2, 7, " bound", 0.80, 0.16),
    ]
    return nodes, emb


def test_prune_tree_mst_merges_redundant_and_cascades_children() -> None:
    nodes, emb = _build_synthetic_tree_and_embeddings()
    pruner = SpeculativeTreeMSTPruner(model_name="synthetic-test")
    pruner._embed_weight_np = emb

    res = pruner.prune_tree_mst(nodes, epsilon_prune=0.25)
    by_id = {n["id"]: n for n in res["nodes"]}

    # Top-probability node 1 must survive; near-duplicate node 2 must be merged into 1
    assert by_id[1]["pruned"] is False
    assert by_id[2]["pruned"] is True
    assert by_id[2]["merged_into"] == 1
    # Orthogonal node 3 must survive
    assert by_id[3]["pruned"] is False

    # Child 6 of pruned node 2 must be cascade-pruned
    assert by_id[6]["pruned"] is True
    # Node 5 is near-duplicate of higher-prob node 4 at depth 2 -> merged into 4
    assert by_id[4]["pruned"] is False
    assert by_id[5]["pruned"] is True
    assert by_id[5]["merged_into"] == 4
    # Orthogonal leaf 7 survives
    assert by_id[7]["pruned"] is False

    assert int(res["pruned_candidates"]) == 3
    assert int(res["kept_candidates"]) == 4
    assert float(res["estimated_verify_speedup"]) > 1.5

    # Verification sequence extraction reflects pruned vs. full candidate leaf paths
    full_seqs = pruner._extract_verification_sequences([99], nodes, pruned_nodes=None)
    pruned_seqs = pruner._extract_verification_sequences([99], nodes, pruned_nodes=res["nodes"])
    assert len(full_seqs) == 4
    assert len(pruned_seqs) == 2
    assert all(seq[0] == 99 for seq in pruned_seqs)


def test_audit_token_embedding_geometry_on_synthetic_vocab() -> None:
    # Build an anisotropic arc of token embeddings so Cosine exhibits violations while Chordal has 0
    angles = np.linspace(0.0, np.pi / 2.0, 20)
    emb = np.zeros((20, 8), dtype=np.float32)
    emb[:, 0] = np.cos(angles)
    emb[:, 1] = np.sin(angles)

    pruner = SpeculativeTreeMSTPruner(model_name="synthetic-arc")
    pruner._embed_weight_np = emb
    audit = pruner.audit_token_embedding_geometry(
        active_token_ids=[0, 5, 10, 15, 19],
        num_vocab_samples=16,
        max_triples=20_000,
        seed=42,
    )
    vocab_audits = audit["vocab_sample"]["audits"]
    assert int(vocab_audits["cosine"]["violations"]) > 0
    assert int(vocab_audits["chordal"]["violations"]) == 0
    assert int(vocab_audits["geodesic"]["violations"]) == 0
    assert float(audit["vocab_sample"]["anisotropy"]["mean_pairwise_cosine"]) > 0.5
    assert "active_draft_tokens" in audit
    assert int(audit["active_draft_tokens"]["audits"]["chordal"]["violations"]) == 0


def test_bpe_fertility_metrics() -> None:
    orig = (
        "Minimum Spanning Trees yield a provable 2-approximation for Metric TSP. "
        "Minimum Spanning Trees yield a provable 2-approximation for Metric TSP."
    )
    comp = "Minimum Spanning Trees yield a provable 2-approximation for Metric TSP."

    f = compute_bpe_fertility(orig)
    assert int(f["num_tokens"]) >= int(f["num_words"])
    assert float(f["fertility_tokens_per_word"]) >= 1.0

    cmp = compare_bpe_fertility_before_after(orig, comp)
    assert 0.45 <= float(cmp["token_reduction_ratio"]) <= 0.55


def test_mst_cycle_property_partition_matches_global_epsilon_net() -> None:
    rng = np.random.default_rng(123)
    n_tokens = 40
    emb = rng.normal(size=(n_tokens + 1, 16)).astype(np.float32)
    nodes = [DraftNode(0, None, 0, 0, "root", 1.0, 1.0, children=list(range(1, n_tokens + 1)))]
    probs = rng.dirichlet(np.ones(n_tokens))
    for i in range(1, n_tokens + 1):
        p = float(probs[i - 1])
        nodes.append(DraftNode(i, 0, 1, i, f"t{i}", p, p))

    pruner = SpeculativeTreeMSTPruner(model_name="synthetic-cycle-lemma")
    pruner._embed_weight_np = emb

    vecs = emb[1:].astype(np.float64)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - np.clip(vecs @ vecs.T, -1.0, 1.0))))
    order = sorted(range(n_tokens), key=lambda i: -nodes[i + 1].cum_prob)

    for eps in (0.6, 0.9, 1.1, 1.3):
        res = pruner.prune_tree_mst(nodes, epsilon_prune=eps)
        mst_pruned = {n["id"] for n in res["nodes"] if n["depth"] == 1 and n["pruned"]}

        kept: list[int] = []
        ref_pruned: set[int] = set()
        for idx in order:
            if kept and min(float(dist[idx, k]) for k in kept) <= eps:
                ref_pruned.add(idx + 1)
            else:
                kept.append(idx)

        assert mst_pruned == ref_pruned
