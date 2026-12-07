"""Tier 2 (Online): Speculative Decoding Token Tree MST Pruning & BPE Fertility Analysis.

Uses real HuggingFace causal language models (e.g., openai-community/gpt2,
Qwen/Qwen2.5-0.5B) on GPU/CPU to:
1. Generate a multi-depth speculative draft token tree from real top-k next-token logits.
2. Extract real input-embedding vectors for candidate tokens at each depth and normalize onto S^{d-1}.
3. Build a per-depth Chordal MST over sibling/level candidate tokens.
4. Prune semantically redundant branches whose Chordal distance to a higher-probability
   kept token along the MST is <= epsilon_prune. Retained leaf probability mass is
   measured and reported (not redistributed onto anchors).
5. Quantify candidate-branch reduction, probability mass retained, and MST pruning overhead (ms).
6. Compute BPE fertility (average subword tokens per word) before vs. after corpus compression.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any

import numpy as np

from tsp_mst.classical import DisjointSetUnion, mst_prim_dense
from tsp_mst.graphs import AdjacencyMatrixGraph
from tsp_mst.metrics import (
    compare_embedding_metrics,
    l2_normalize,
    pairwise_chordal_distance,
    pairwise_cosine_similarity,
)


DEFAULT_PROMPTS: list[str] = [
    "In graph theory, a Minimum Spanning Tree guarantees a 2-approximation for metric TSP because",
    "Large language models accelerate autoregressive decoding using speculative token trees that",
    "When comparing embedding geometries on the unit hypersphere, chordal distance is preferred over cosine distance because",
]


@dataclass
class DraftNode:
    """Single node inside a speculative decoding draft token tree."""

    node_id: int
    parent_id: int | None
    depth: int
    token_id: int
    token_str: str
    prob: float
    cum_prob: float
    pruned: bool = False
    merged_into: int | None = None
    children: list[int] = field(default_factory=list)


class SpeculativeTreeMSTPruner:
    """Real-LLM speculative token tree builder and per-depth Chordal MST pruner."""

    def __init__(
        self,
        model_name: str = "openai-community/gpt2",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._embed_weight_np: Any = None

    def load_model(self) -> None:
        """Load HF AutoTokenizer and AutoModelForCausalLM onto CUDA (if available) or CPU."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if dev == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=dtype,
        ).to(dev)
        self._model.eval()

        # Cache normalized token embedding matrix on CPU float32 for fast lookup
        with torch.no_grad():
            emb_w = self._model.get_input_embeddings().weight.detach().float().cpu().numpy()
        self._embed_weight_np = emb_w

    def build_draft_tree(
        self,
        prompt: str,
        depth: int = 3,
        top_k: int = 4,
    ) -> tuple[list[DraftNode], float]:
        """Expand a real top-k speculative draft tree up to `depth` using model logits."""
        import torch

        self.load_model()
        t0 = time.perf_counter()

        input_ids = self._tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        root_token_id = int(input_ids[0, -1].item())
        root_token_str = self._tokenizer.decode([root_token_id])
        nodes: list[DraftNode] = [
            DraftNode(
                node_id=0,
                parent_id=None,
                depth=0,
                token_id=root_token_id,
                token_str=root_token_str,
                prob=1.0,
                cum_prob=1.0,
            )
        ]

        # Frontier holds tuples of (node_id, token_sequence_tensor)
        frontier: list[tuple[int, Any]] = [(0, input_ids)]

        with torch.no_grad():
            for d in range(1, depth + 1):
                if not frontier:
                    break
                # Batch all frontier sequences of identical length
                batch_ids = torch.cat([seq for _, seq in frontier], dim=0)
                outputs = self._model(input_ids=batch_ids)
                next_logits = outputs.logits[:, -1, :].float()
                probs = torch.softmax(next_logits, dim=-1)
                top_probs, top_indices = torch.topk(probs, k=top_k, dim=-1)

                next_frontier: list[tuple[int, Any]] = []
                for row_idx, (parent_id, seq) in enumerate(frontier):
                    parent_cum = nodes[parent_id].cum_prob
                    for k_i in range(top_k):
                        tok_id = int(top_indices[row_idx, k_i].item())
                        tok_prob = float(top_probs[row_idx, k_i].item())
                        tok_str = self._tokenizer.decode([tok_id])
                        nid = len(nodes)
                        node = DraftNode(
                            node_id=nid,
                            parent_id=parent_id,
                            depth=d,
                            token_id=tok_id,
                            token_str=tok_str,
                            prob=tok_prob,
                            cum_prob=parent_cum * tok_prob,
                        )
                        nodes.append(node)
                        nodes[parent_id].children.append(nid)
                        if d < depth:
                            tok_tensor = torch.tensor(
                                [[tok_id]], dtype=seq.dtype, device=self.device
                            )
                            next_frontier.append((nid, torch.cat([seq, tok_tensor], dim=1)))
                frontier = next_frontier

        draft_ms = (time.perf_counter() - t0) * 1000.0
        return nodes, draft_ms

    def prune_tree_mst(
        self,
        nodes: list[DraftNode],
        epsilon_prune: float = 0.85,
    ) -> dict[str, object]:
        """Prune redundant draft branches per depth level using Chordal MST over token embeddings."""
        t0 = time.perf_counter()
        # Deep-copy mutable state
        work = [
            DraftNode(
                node_id=n.node_id,
                parent_id=n.parent_id,
                depth=n.depth,
                token_id=n.token_id,
                token_str=n.token_str,
                prob=n.prob,
                cum_prob=n.cum_prob,
                pruned=False,
                merged_into=None,
                children=list(n.children),
            )
            for n in nodes
        ]

        max_depth = max((n.depth for n in work), default=0)
        per_depth_mst_edges: dict[int, list[tuple[int, int, float]]] = {}
        pruned_set: set[int] = set()

        for d in range(1, max_depth + 1):
            # Nodes whose parent was already pruned are cascaded-pruned
            active = []
            for n in work:
                if n.depth != d:
                    continue
                if n.parent_id in pruned_set:
                    n.pruned = True
                    n.merged_into = work[n.parent_id].merged_into
                    pruned_set.add(n.node_id)
                else:
                    active.append(n)

            if len(active) <= 1:
                per_depth_mst_edges[d] = []
                continue

            tok_ids = [n.token_id for n in active]
            vecs = l2_normalize(self._embed_weight_np[tok_ids].astype(np.float64))
            dist = pairwise_chordal_distance(vecs)
            graph = AdjacencyMatrixGraph.from_distance_matrix(dist)
            mst = mst_prim_dense(graph, start=0)

            per_depth_mst_edges[d] = [
                (active[u].node_id, active[v].node_id, round(float(w), 5))
                for u, v, w in mst.edges
            ]

            dsu = DisjointSetUnion(len(active))
            for u, v, w in mst.edges:
                if w <= epsilon_prune + 1e-12:
                    dsu.union(u, v)

            components: dict[int, list[int]] = {}
            for i in range(len(active)):
                components.setdefault(dsu.find(i), []).append(i)

            for comp in components.values():
                if len(comp) == 1:
                    continue
                comp.sort(key=lambda i: -active[i].cum_prob)
                kept_local: list[int] = []
                for idx in comp:
                    if not kept_local:
                        kept_local.append(idx)
                        continue
                    nearest = min(kept_local, key=lambda k_i: float(dist[idx, k_i]))
                    if float(dist[idx, nearest]) <= epsilon_prune:
                        active[idx].pruned = True
                        active[idx].merged_into = active[nearest].node_id
                        pruned_set.add(active[idx].node_id)
                    else:
                        kept_local.append(idx)

        prune_ms = (time.perf_counter() - t0) * 1000.0

        candidate_nodes = [n for n in work if n.depth >= 1]
        kept_candidates = [n for n in candidate_nodes if not n.pruned]
        pruned_candidates = [n for n in candidate_nodes if n.pruned]

        total_cand = len(candidate_nodes)
        kept_cand = len(kept_candidates)
        pruned_cand = len(pruned_candidates)
        pruning_ratio = pruned_cand / max(total_cand, 1)

        # Direct probability mass retained among leaf nodes
        leaves = [n for n in work if n.depth == max_depth]
        leaf_mass_total = sum(n.cum_prob for n in leaves)
        leaf_mass_kept = sum(n.cum_prob for n in leaves if not n.pruned)
        direct_mass_retained = leaf_mass_kept / max(leaf_mass_total, 1e-12)

        # Effective verification speedup estimate proportional to surviving tree tokens
        verify_speedup_est = total_cand / max(kept_cand, 1)

        return {
            "epsilon_prune": round(epsilon_prune, 4),
            "total_candidates": total_cand,
            "kept_candidates": kept_cand,
            "pruned_candidates": pruned_cand,
            "pruning_ratio": round(pruning_ratio, 5),
            "direct_leaf_mass_retained": round(direct_mass_retained, 5),
            "estimated_verify_speedup": round(verify_speedup_est, 4),
            "mst_prune_overhead_ms": round(prune_ms, 4),
            "per_depth_mst_edges": {str(k): v for k, v in per_depth_mst_edges.items()},
            "nodes": [
                {
                    "id": n.node_id,
                    "parent_id": n.parent_id,
                    "depth": n.depth,
                    "token_id": n.token_id,
                    "token": n.token_str,
                    "prob": round(n.prob, 5),
                    "cum_prob": round(n.cum_prob, 6),
                    "pruned": n.pruned,
                    "merged_into": n.merged_into,
                }
                for n in work
            ],
        }

    def audit_token_embedding_geometry(
        self,
        active_token_ids: list[int] | None = None,
        num_vocab_samples: int = 150,
        max_triples: int = 200_000,
        seed: int = 42,
    ) -> dict[str, object]:
        """Audit Cosine vs. Chordal vs. Geodesic metricity and anisotropy on LLM token embeddings."""
        if self._embed_weight_np is None:
            self.load_model()

        emb_all = np.asarray(self._embed_weight_np, dtype=np.float64)
        norms = np.linalg.norm(emb_all, axis=1)
        valid_ids = np.flatnonzero(norms > 1e-8)

        def _audit_subset(token_ids: np.ndarray, subset_label: str) -> dict[str, object]:
            vecs = l2_normalize(emb_all[token_ids])
            cos_sim = pairwise_cosine_similarity(vecs)
            chord = pairwise_chordal_distance(vecs)
            n = vecs.shape[0]
            if n >= 2:
                iu = np.triu_indices(n, k=1)
                off_cos = cos_sim[iu]
                off_chord = chord[iu]
                anisotropy = {
                    "mean_pairwise_cosine": round(float(np.mean(off_cos)), 5),
                    "std_pairwise_cosine": round(float(np.std(off_cos)), 5),
                    "min_pairwise_cosine": round(float(np.min(off_cos)), 5),
                    "max_pairwise_cosine": round(float(np.max(off_cos)), 5),
                    "mean_pairwise_chordal": round(float(np.mean(off_chord)), 5),
                }
            else:
                anisotropy = {
                    "mean_pairwise_cosine": 0.0,
                    "std_pairwise_cosine": 0.0,
                    "min_pairwise_cosine": 0.0,
                    "max_pairwise_cosine": 0.0,
                    "mean_pairwise_chordal": 0.0,
                }
            metrics_res = compare_embedding_metrics(
                embeddings=vecs,
                seed=seed,
                max_triples=max_triples,
            )
            return {
                "subset": subset_label,
                "num_tokens": int(n),
                "embedding_dim": int(vecs.shape[1]),
                "anisotropy": anisotropy,
                "audits": metrics_res["audits"],
            }

        rng = np.random.default_rng(seed)
        sample_k = min(num_vocab_samples, len(valid_ids))
        vocab_ids = np.sort(rng.choice(valid_ids, size=sample_k, replace=False))
        result: dict[str, object] = {
            "model_name": self.model_name,
            "vocab_size": int(emb_all.shape[0]),
            "vocab_sample": _audit_subset(vocab_ids, f"vocab_sample_{sample_k}"),
        }

        if active_token_ids:
            uniq_active = np.array(
                sorted({int(t) for t in active_token_ids if 0 <= int(t) < emb_all.shape[0] and norms[int(t)] > 1e-8}),
                dtype=np.int64,
            )
            if len(uniq_active) >= 3:
                result["active_draft_tokens"] = _audit_subset(
                    uniq_active, f"active_draft_tokens_{len(uniq_active)}"
                )
        return result

    def _extract_verification_sequences(
        self,
        prompt_ids: list[int],
        nodes: list[DraftNode],
        pruned_nodes: list[dict[str, object]] | None = None,
    ) -> list[list[int]]:
        """Reconstruct root-to-leaf (or maximal surviving) token sequences for target verification."""
        if pruned_nodes is None:
            max_depth = max((n.depth for n in nodes), default=0)
            target_ids = [n.node_id for n in nodes if n.depth == max_depth]
            parent_map = {n.node_id: n.parent_id for n in nodes}
            tok_map = {n.node_id: n.token_id for n in nodes}
        else:
            parent_map = {int(n["id"]): n["parent_id"] for n in pruned_nodes}
            tok_map = {int(n["id"]): int(n["token_id"]) for n in pruned_nodes}
            kept_ids = {
                int(n["id"])
                for n in pruned_nodes
                if (not bool(n["pruned"])) and int(n["depth"]) >= 1
            }
            parents_with_kept_child = {
                int(parent_map[nid])
                for nid in kept_ids
                if parent_map[nid] is not None
            }
            target_ids = sorted(kept_ids - parents_with_kept_child)
            if not target_ids and kept_ids:
                target_ids = [max(kept_ids)]

        sequences: list[list[int]] = []
        for nid in target_ids:
            suffix: list[int] = []
            cur: int | None = nid
            while cur is not None and parent_map.get(cur) is not None:
                suffix.append(tok_map[cur])
                cur = parent_map[cur]
            suffix.reverse()
            sequences.append(prompt_ids + suffix)
        return sequences

    def measure_verification_latency_ms(
        self,
        sequences: list[list[int]],
        n_runs: int = 5,
        warmup: int = 1,
    ) -> float:
        """Time actual batched target-model forward pass over candidate verification paths."""
        import torch

        if not sequences:
            return 0.0
        self.load_model()

        pad_id = (
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else (
                self._tokenizer.eos_token_id
                if self._tokenizer.eos_token_id is not None
                else 0
            )
        )
        max_len = max(len(seq) for seq in sequences)
        batch_size = len(sequences)

        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        for i, seq in enumerate(sequences):
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, :seq_len] = 1

        input_ids = input_ids.to(self.device)
        attn_mask = attn_mask.to(self.device)
        use_cuda = bool(
            self.device is not None
            and str(self.device).startswith("cuda")
            and torch.cuda.is_available()
        )

        with torch.no_grad():
            for _ in range(warmup):
                _ = self._model(input_ids=input_ids, attention_mask=attn_mask)
            if use_cuda:
                torch.cuda.synchronize()

            timings_ms: list[float] = []
            for _ in range(max(n_runs, 1)):
                if use_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = self._model(input_ids=input_ids, attention_mask=attn_mask)
                if use_cuda:
                    torch.cuda.synchronize()
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

        return float(np.median(timings_ms))

    def run_experiment(
        self,
        prompts: list[str] | None = None,
        depth: int = 3,
        top_k: int = 4,
        epsilons: list[float] | None = None,
        timing_runs: int | None = None,
        seed: int = 42,
    ) -> dict[str, object]:
        """Run multi-prompt speculative draft tree MST pruning benchmark with real forward-pass timing."""
        if prompts is None:
            prompts = DEFAULT_PROMPTS
        if epsilons is None:
            epsilons = [0.75, 0.90, 1.05, 1.15, 1.25]

        self.load_model()
        if timing_runs is None:
            timing_runs = 5 if (self.device and str(self.device).startswith("cuda")) else 2
        warmup_runs = 2 if (self.device and str(self.device).startswith("cuda")) else 1

        prompt_runs: list[dict[str, object]] = []
        all_active_token_ids: list[int] = []

        for p_idx, prompt in enumerate(prompts):
            prompt_ids = [int(t) for t in self._tokenizer.encode(prompt)]
            nodes, draft_ms = self.build_draft_tree(prompt, depth=depth, top_k=top_k)
            all_active_token_ids.extend(n.token_id for n in nodes if n.depth >= 1)

            # Time real batched target-model verification on the full unpruned draft tree
            full_seqs = self._extract_verification_sequences(prompt_ids, nodes, pruned_nodes=None)
            verify_full_ms = self.measure_verification_latency_ms(
                full_seqs, n_runs=timing_runs, warmup=warmup_runs
            )

            eps_results = []
            for eps in epsilons:
                res = self.prune_tree_mst(nodes, epsilon_prune=eps)
                pruned_seqs = self._extract_verification_sequences(
                    prompt_ids, nodes, pruned_nodes=res["nodes"]  # type: ignore[arg-type]
                )
                verify_pruned_ms = self.measure_verification_latency_ms(
                    pruned_seqs, n_runs=timing_runs, warmup=1
                )
                mst_ms = float(res["mst_prune_overhead_ms"])  # type: ignore[arg-type]
                measured_speedup = verify_full_ms / max(verify_pruned_ms, 1e-6)
                net_speedup = verify_full_ms / max(verify_pruned_ms + mst_ms, 1e-6)
                res["full_verify_paths"] = len(full_seqs)
                res["kept_verify_paths"] = len(pruned_seqs)
                res["verify_full_ms"] = round(verify_full_ms, 4)
                res["verify_pruned_ms"] = round(verify_pruned_ms, 4)
                res["measured_verify_speedup"] = round(measured_speedup, 4)
                res["net_verify_speedup"] = round(net_speedup, 4)
                eps_results.append(res)

            # Pick recommended operating epsilon for default viz_tree (closest to 50% pruning with >=50% mass)
            feasible = [
                r
                for r in eps_results
                if float(r["direct_leaf_mass_retained"]) >= 0.50  # type: ignore[arg-type]
            ]
            if feasible:
                best_viz = min(
                    feasible,
                    key=lambda r: abs(float(r["pruning_ratio"]) - 0.50),  # type: ignore[arg-type]
                )
            else:
                best_viz = eps_results[len(eps_results) // 2]

            prompt_runs.append(
                {
                    "prompt_index": p_idx,
                    "prompt": prompt,
                    "draft_forward_ms": round(draft_ms, 3),
                    "verify_full_ms": round(verify_full_ms, 4),
                    "full_verify_paths": len(full_seqs),
                    "total_tree_nodes": len(nodes),
                    "epsilon_sweep": [
                        {k: v for k, v in r.items() if k != "nodes"}
                        for r in eps_results
                    ],
                    # Keep full node trees on prompt 0 for interactive Three.js epsilon scrubbing
                    "viz_tree": best_viz if p_idx == 0 else None,
                    "viz_trees_by_epsilon": (
                        {f"{float(r['epsilon_prune']):.2f}": r for r in eps_results}
                        if p_idx == 0
                        else None
                    ),
                }
            )

        # Audit real LLM token embedding geometry (vocab sample + active draft tokens)
        token_embedding_audit = self.audit_token_embedding_geometry(
            active_token_ids=all_active_token_ids,
            num_vocab_samples=150,
            max_triples=200_000,
            seed=seed,
        )

        # Aggregate averages per epsilon across prompts
        aggregate_by_epsilon: list[dict[str, object]] = []
        for e_i, eps in enumerate(epsilons):
            prune_ratios = [
                float(r["epsilon_sweep"][e_i]["pruning_ratio"]) for r in prompt_runs
            ]
            mass_ret = [
                float(r["epsilon_sweep"][e_i]["direct_leaf_mass_retained"])
                for r in prompt_runs
            ]
            est_speedups = [
                float(r["epsilon_sweep"][e_i]["estimated_verify_speedup"])
                for r in prompt_runs
            ]
            full_ms_list = [
                float(r["epsilon_sweep"][e_i]["verify_full_ms"]) for r in prompt_runs
            ]
            pruned_ms_list = [
                float(r["epsilon_sweep"][e_i]["verify_pruned_ms"]) for r in prompt_runs
            ]
            meas_speedups = [
                float(r["epsilon_sweep"][e_i]["measured_verify_speedup"])
                for r in prompt_runs
            ]
            net_speedups = [
                float(r["epsilon_sweep"][e_i]["net_verify_speedup"])
                for r in prompt_runs
            ]
            overheads = [
                float(r["epsilon_sweep"][e_i]["mst_prune_overhead_ms"])
                for r in prompt_runs
            ]
            kept_paths_list = [
                float(r["epsilon_sweep"][e_i]["kept_verify_paths"])
                for r in prompt_runs
            ]
            full_paths_list = [
                float(r["epsilon_sweep"][e_i]["full_verify_paths"])
                for r in prompt_runs
            ]
            aggregate_by_epsilon.append(
                {
                    "epsilon_prune": eps,
                    "mean_pruning_ratio": round(float(np.mean(prune_ratios)), 5),
                    "mean_leaf_mass_retained": round(float(np.mean(mass_ret)), 5),
                    "mean_verify_speedup": round(float(np.mean(est_speedups)), 4),
                    "mean_verify_full_ms": round(float(np.mean(full_ms_list)), 4),
                    "mean_verify_pruned_ms": round(float(np.mean(pruned_ms_list)), 4),
                    "mean_measured_verify_speedup": round(float(np.mean(meas_speedups)), 4),
                    "mean_net_verify_speedup": round(float(np.mean(net_speedups)), 4),
                    "mean_mst_overhead_ms": round(float(np.mean(overheads)), 4),
                    "mean_kept_verify_paths": round(float(np.mean(kept_paths_list)), 2),
                    "mean_full_verify_paths": round(float(np.mean(full_paths_list)), 2),
                }
            )

        return {
            "model_name": self.model_name,
            "device": self.device,
            "depth": depth,
            "top_k": top_k,
            "num_prompts": len(prompts),
            "timing_runs_per_point": timing_runs,
            "token_embedding_audit": token_embedding_audit,
            "aggregate_by_epsilon": aggregate_by_epsilon,
            "prompt_runs": prompt_runs,
        }


def compute_bpe_fertility(
    text: str,
    tokenizer_name: str = "cl100k_base",
) -> dict[str, object]:
    """Compute BPE fertility = total BPE tokens / total whitespace words."""
    import tiktoken

    enc = tiktoken.get_encoding(tokenizer_name)
    words = re.findall(r"\S+", text)
    tokens = enc.encode(text)
    num_words = len(words)
    num_tokens = len(tokens)
    fertility = num_tokens / max(num_words, 1)
    chars_per_token = len(text) / max(num_tokens, 1)
    unique_token_ratio = len(set(tokens)) / max(num_tokens, 1)

    return {
        "tokenizer": tokenizer_name,
        "num_words": num_words,
        "num_tokens": num_tokens,
        "fertility_tokens_per_word": round(fertility, 5),
        "chars_per_token": round(chars_per_token, 5),
        "unique_token_ratio": round(unique_token_ratio, 5),
    }


def compare_bpe_fertility_before_after(
    original_text: str,
    compressed_text: str,
    tokenizer_name: str = "cl100k_base",
) -> dict[str, object]:
    """Compare BPE fertility and vocabulary density before vs. after MST corpus compression."""
    before = compute_bpe_fertility(original_text, tokenizer_name=tokenizer_name)
    after = compute_bpe_fertility(compressed_text, tokenizer_name=tokenizer_name)
    token_savings = 1.0 - (int(after["num_tokens"]) / max(int(before["num_tokens"]), 1))
    word_savings = 1.0 - (int(after["num_words"]) / max(int(before["num_words"]), 1))
    fertility_delta = float(after["fertility_tokens_per_word"]) - float(
        before["fertility_tokens_per_word"]
    )
    return {
        "tokenizer": tokenizer_name,
        "before": before,
        "after": after,
        "token_reduction_ratio": round(token_savings, 5),
        "word_reduction_ratio": round(word_savings, 5),
        "fertility_delta": round(fertility_delta, 5),
    }
