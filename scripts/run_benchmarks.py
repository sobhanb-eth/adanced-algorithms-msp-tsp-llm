"""Master benchmark runner for Metric Graph Optimization in Language Models.

Executes all five experimental stages and writes structured JSON artifacts to `results/`:
  1. Graph representations (Adjacency Matrix vs. Adjacency List memory & latency)
  2. Classical TSP & MST (1,000-graph 2-approx verification + factorial/DP/MST scaling)
  3. Metric space geometry (45-45-90 proof, semicircle breakdown, Cosine vs Chordal vs Geodesic)
  4. Tier 1 Offline: Anchor-Protected MST Corpus Compression + BPE fertility analysis
  5. Tier 2 Online: Real-LLM Speculative Decoding Token Tree MST Pruning

Also exports `results/scene_data.json` for the live Three.js oral-defense visualization.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tsp_mst.classical import (
    run_1000_graph_bound_verification,
    run_complexity_scaling_benchmark,
)
from tsp_mst.corpus_compression import MSTCorpusCompressor, load_sample_corpus
from tsp_mst.graphs import benchmark_graph_representations
from tsp_mst.metrics import compare_embedding_metrics
from tsp_mst.token_pruning import (
    DEFAULT_PROMPTS,
    SpeculativeTreeMSTPruner,
    compare_bpe_fertility_before_after,
)

console = Console()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default),
        encoding="utf-8",
        newline="\n",
    )


def _hardware_metadata() -> dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda if cuda_ok else None,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_ok
            else None
        ),
    }


def _print_classical_summary(bound_res: dict[str, Any], scale_res: dict[str, Any]) -> None:
    table = Table(title="Stage 2: Classical 2-Approximation Verification", show_lines=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Graphs Verified", str(bound_res["num_graphs"]))
    table.add_row("Vertices per Graph (N)", str(bound_res["n_vertices"]))
    table.add_row(
        "Triangle Inequality Violations",
        f"{bound_res['triangle_inequality_violations']} / {bound_res['triangle_inequality_triples_checked']}",
    )
    table.add_row("Kruskal vs Prim Mismatches", str(bound_res["kruskal_prim_mismatches"]))
    table.add_row("2-Approx Bound Violations", str(bound_res["bound_violations"]))
    table.add_row(
        "Approx Ratio (Mean +/- Std)",
        f"{bound_res['ratio_mean']:.4f} +/- {bound_res['ratio_std']:.4f}",
    )
    table.add_row(
        "Approx Ratio (Min / Median / P95 / Max)",
        f"{bound_res['ratio_min']:.4f} / {bound_res['ratio_median']:.4f} / "
        f"{bound_res['ratio_p95']:.4f} / {bound_res['ratio_max']:.4f}",
    )
    table.add_row("Mean MST / OPT Ratio", f"{bound_res['mst_to_opt_mean']:.4f}")
    console.print(table)

    extrap = scale_res.get("brute_force_extrapolations", [])
    if extrap:
        t2 = Table(title="Brute-Force Factorial Extrapolation O((N-1)!/2)", show_lines=False)
        t2.add_column("N", justify="right", style="cyan")
        t2.add_column("(N-1)!/2 Tours", justify="right")
        t2.add_column("Estimated Time", justify="right", style="yellow")
        for row in extrap:
            sec = float(row["estimated_seconds"])
            yrs = float(row["estimated_years"])
            human = f"{yrs:.3e} yrs" if yrs >= 1.0 else f"{sec:.2f} s"
            t2.add_row(str(row["n"]), f"{int(row['permutations']):,}", human)
        console.print(t2)


def _print_metrics_summary(metrics_res: dict[str, Any], label: str) -> None:
    table = Table(title=f"Stage 3: Metric Space Audit ({label})", show_lines=False)
    table.add_column("Distance", style="cyan")
    table.add_column("Triples Checked", justify="right")
    table.add_column("Violations", justify="right")
    table.add_column("Violation Rate", justify="right")
    table.add_column("Max Stretch", justify="right")
    audits = metrics_res["audits"]
    for name in ("cosine", "chordal", "geodesic"):
        a = audits[name]
        viol = int(a["violations"])
        style = "red" if viol > 0 else "green"
        table.add_row(
            name.capitalize(),
            f"{int(a['triples_checked']):,}",
            f"[{style}]{viol:,}[/{style}]",
            f"[{style}]{100.0 * float(a['violation_rate']):.3f}%[/{style}]",
            f"{float(a['max_stretch_ratio']):.4f}x",
        )
    console.print(table)


def _print_corpus_summary(comp_res: dict[str, Any]) -> None:
    table = Table(title="Stage 4: Anchor-Protected MST Corpus Compression", show_lines=False)
    table.add_column("Epsilon", justify="right", style="cyan")
    table.add_column("Kept Segs", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Token Savings", justify="right", style="green")
    table.add_column("Doc Cosine Fid.", justify="right")
    table.add_column("Query Rel (After)", justify="right")
    table.add_column("Runtime (ms)", justify="right")
    for r in comp_res["sweep"]:
        table.add_row(
            f"{float(r['epsilon']):.2f}",
            f"{r['num_segments_kept']}/{r['num_segments_total']}",
            f"{r['compressed_tokens']}/{r['original_tokens']}",
            f"{100.0 * float(r['token_compression_ratio']):.1f}%",
            f"{float(r['semantic_cosine_fidelity']):.4f}",
            f"{float(r['query_relevance_after']):.4f}",
            f"{float(r['runtime_ms']):.2f}",
        )
    console.print(table)


def _print_pruning_summary(model_name: str, res: dict[str, Any]) -> None:
    audit = res.get("token_embedding_audit")
    if isinstance(audit, dict):
        vocab_sub = audit.get("vocab_sample")
        if isinstance(vocab_sub, dict) and "audits" in vocab_sub:
            aniso = vocab_sub.get("anisotropy", {})
            lbl = (
                f"{model_name} Vocab Sample "
                f"(mean cos={aniso.get('mean_pairwise_cosine', 0.0):.3f})"
            )
            _print_metrics_summary({"audits": vocab_sub["audits"]}, lbl)
        active_sub = audit.get("active_draft_tokens")
        if isinstance(active_sub, dict) and "audits" in active_sub:
            aniso = active_sub.get("anisotropy", {})
            lbl = (
                f"{model_name} Active Draft Tokens "
                f"(mean cos={aniso.get('mean_pairwise_cosine', 0.0):.3f})"
            )
            _print_metrics_summary({"audits": active_sub["audits"]}, lbl)

    table = Table(
        title=f"Stage 5: Speculative Token Tree MST Pruning ({model_name})",
        show_lines=False,
    )
    table.add_column("Epsilon", justify="right", style="cyan")
    table.add_column("Pruned", justify="right", style="green")
    table.add_column("Leaf Mass", justify="right")
    table.add_column("Paths", justify="right")
    table.add_column("Verify Full/Pruned (ms)", justify="right")
    table.add_column("Meas. / Net Speedup", justify="right", style="yellow")
    table.add_column("MST (ms)", justify="right")
    for row in res["aggregate_by_epsilon"]:
        table.add_row(
            f"{float(row['epsilon_prune']):.2f}",
            f"{100.0 * float(row['mean_pruning_ratio']):.1f}%",
            f"{100.0 * float(row['mean_leaf_mass_retained']):.1f}%",
            f"{float(row['mean_kept_verify_paths']):.1f}/{float(row['mean_full_verify_paths']):.0f}",
            f"{float(row['mean_verify_full_ms']):.2f} / {float(row['mean_verify_pruned_ms']):.2f}",
            f"{float(row['mean_measured_verify_speedup']):.2f}x / {float(row['mean_net_verify_speedup']):.2f}x",
            f"{float(row['mean_mst_overhead_ms']):.3f}",
        )
    console.print(table)


def run_all_benchmarks(
    output_dir: Path,
    quick: bool = False,
    skip_llm: bool = False,
    skip_embeddings: bool = False,
    models: list[str] | None = None,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    num_graphs: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full experimental suite and persist JSON outputs."""
    t_total = time.perf_counter()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = _hardware_metadata()

    if models is None:
        models = ["openai-community/gpt2", "Qwen/Qwen2.5-0.5B"]
    if quick:
        num_graphs = min(num_graphs, 100)

    console.print(
        Panel.fit(
            f"[bold cyan]Metric Graph Optimization in Language Models[/bold cyan]\n"
            f"Device: {meta['gpu_name'] or 'CPU'} | Torch {meta['torch_version']} | "
            f"Mode: {'QUICK' if quick else 'FULL'} | Output: {output_dir}",
            border_style="cyan",
        )
    )

    # ------------------------------------------------------------------
    # Stage 1: Graph Representations
    # ------------------------------------------------------------------
    console.rule("[bold]Stage 1: Graph Representations (Matrix vs. List)")
    graph_sizes = [25, 100, 250] if quick else [25, 100, 250, 500, 1000]
    graphs_res = benchmark_graph_representations(
        sizes=graph_sizes,
        densities=[0.05, 0.25, 1.0],
        seed=seed,
        lookup_queries=1000 if quick else 3000,
    )
    _write_json(output_dir / "benchmark_graphs.json", graphs_res)
    console.print(
        f"[green]Saved[/green] benchmark_graphs.json ({len(graphs_res['records'])} configs)"
    )

    # ------------------------------------------------------------------
    # Stage 2: Classical TSP & MST Verification + Scaling
    # ------------------------------------------------------------------
    console.rule("[bold]Stage 2: Classical TSP & MST Benchmarks")
    bound_res = run_1000_graph_bound_verification(
        num_graphs=num_graphs,
        n_vertices=10,
        seed=seed,
    )
    scale_res = run_complexity_scaling_benchmark(
        brute_force_ns=[4, 5, 6, 7, 8] if quick else [4, 5, 6, 7, 8, 9, 10],
        held_karp_ns=[4, 6, 8, 10, 12] if quick else [4, 6, 8, 10, 12, 14, 15],
        mst_ns=[10, 50, 150] if quick else [10, 25, 50, 100, 250, 500],
        repeats=2 if quick else 3,
        seed=seed,
    )
    classical_payload = {
        "bound_verification": bound_res,
        "complexity_scaling": scale_res,
    }
    _write_json(output_dir / "benchmark_classical.json", classical_payload)
    _print_classical_summary(bound_res, scale_res)

    # ------------------------------------------------------------------
    # Stage 4 (run before Stage 3 real-embedding audit so we reuse embeddings)
    # ------------------------------------------------------------------
    corpus_payload: dict[str, Any] | None = None
    real_embeddings: np.ndarray | None = None

    if not skip_embeddings:
        console.rule("[bold]Stage 4: Tier 1 Offline — Anchor-Protected MST Corpus Compression")
        segments, query = load_sample_corpus()
        compressor = MSTCorpusCompressor(embedding_model_name=embedding_model)
        comp_raw = compressor.sweep_epsilon(
            segments=segments,
            epsilons=[0.0, 0.55, 0.70, 0.85, 0.95, 1.05, 1.15],
            query=query,
            anchor_fraction=0.25,
        )
        real_embeddings = comp_raw.pop("embeddings_for_metric_audit", None)

        # BPE fertility comparison at the recommended operating point
        op_kept = comp_raw["viz_payload"]["kept_indices"]
        original_text = " ".join(segments)
        compressed_text = " ".join(segments[i] for i in op_kept)
        comp_raw["bpe_fertility_comparison"] = compare_bpe_fertility_before_after(
            original_text=original_text,
            compressed_text=compressed_text,
            tokenizer_name="cl100k_base",
        )
        corpus_payload = comp_raw
        _write_json(output_dir / "benchmark_corpus_compression.json", corpus_payload)
        _print_corpus_summary(corpus_payload)
    else:
        console.print("[yellow]Skipping Stage 4 (--skip-embeddings enabled).[/yellow]")

    # ------------------------------------------------------------------
    # Stage 3: Metric Space Geometry (Synthetic + Real Embeddings)
    # ------------------------------------------------------------------
    console.rule("[bold]Stage 3: Metric Space Geometry (Cosine vs. Chordal vs. Geodesic)")
    synthetic_metrics = compare_embedding_metrics(
        embeddings=None,
        num_points=80 if quick else 150,
        dim=384,
        seed=seed,
        max_triples=100_000 if quick else 300_000,
    )
    _print_metrics_summary(synthetic_metrics, "Synthetic Clustered S^383")

    real_metrics: dict[str, Any] | None = None
    if real_embeddings is not None:
        real_metrics = compare_embedding_metrics(
            embeddings=real_embeddings,
            seed=seed,
            max_triples=200_000,
        )
        _print_metrics_summary(real_metrics, f"Real {embedding_model}")

    metrics_payload = {
        "synthetic_hypersphere": synthetic_metrics,
        "real_corpus_embeddings": real_metrics,
    }
    _write_json(output_dir / "benchmark_metrics.json", metrics_payload)

    # ------------------------------------------------------------------
    # Stage 5: Tier 2 Online — Real-LLM Speculative Token Tree Pruning
    # ------------------------------------------------------------------
    token_pruning_payload: dict[str, Any] = {"skipped": skip_llm, "models": {}}
    if not skip_llm:
        console.rule("[bold]Stage 5: Tier 2 Online — Speculative Token Tree MST Pruning")
        prompts = DEFAULT_PROMPTS[:2] if quick else DEFAULT_PROMPTS
        depth = 2 if quick else 3
        top_k = 3 if quick else 4
        for model_name in models:
            console.print(f"Loading and evaluating [cyan]{model_name}[/cyan] ...")
            pruner = SpeculativeTreeMSTPruner(model_name=model_name)
            res = pruner.run_experiment(
                prompts=prompts,
                depth=depth,
                top_k=top_k,
                epsilons=[0.75, 0.90, 1.05, 1.15, 1.25],
                timing_runs=2 if quick else 5,
                seed=seed,
            )
            token_pruning_payload["models"][model_name] = res
            _print_pruning_summary(model_name, res)
            # Release VRAM cleanly between models
            del pruner
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        console.print("[yellow]Skipping Stage 5 (--skip-llm enabled).[/yellow]")

    _write_json(output_dir / "benchmark_token_pruning.json", token_pruning_payload)

    # ------------------------------------------------------------------
    # Export unified summary & Three.js scene_data.json
    # ------------------------------------------------------------------
    total_elapsed = round(time.perf_counter() - t_total, 2)
    summary = {
        "metadata": meta,
        "total_elapsed_seconds": total_elapsed,
        "classical_headline": {
            "num_graphs": bound_res["num_graphs"],
            "triangle_inequality_violations": bound_res["triangle_inequality_violations"],
            "bound_violations": bound_res["bound_violations"],
            "ratio_mean": bound_res["ratio_mean"],
            "ratio_max": bound_res["ratio_max"],
        },
        "metrics_headline": {
            "counterexample_cosine_excess": synthetic_metrics["counterexample_45_45_90"][
                "metrics"
            ]["cosine"]["excess_d_uw_minus_sum"],
            "synthetic_cosine_violation_rate": synthetic_metrics["audits"]["cosine"][
                "violation_rate"
            ],
            "synthetic_chordal_violations": synthetic_metrics["audits"]["chordal"][
                "violations"
            ],
            "real_cosine_violation_rate": (
                real_metrics["audits"]["cosine"]["violation_rate"]
                if real_metrics is not None
                else None
            ),
            "real_chordal_violations": (
                real_metrics["audits"]["chordal"]["violations"]
                if real_metrics is not None
                else None
            ),
        },
        "corpus_headline": (
            corpus_payload["recommended_operating_point"]
            if corpus_payload is not None
            else None
        ),
        "token_pruning_models": list(token_pruning_payload["models"].keys()),
        "llm_token_embedding_audits": {
            m_name: m_res.get("token_embedding_audit")
            for m_name, m_res in token_pruning_payload["models"].items()
        },
    }
    _write_json(output_dir / "benchmark_summary.json", summary)

    # Export prompt-0 viz trees (plus per-epsilon scrubbing) for all evaluated LLMs
    viz_token_tree = None
    viz_token_trees_by_model: dict[str, Any] = {}
    for m_name, m_res in token_pruning_payload["models"].items():
        if m_res["prompt_runs"] and m_res["prompt_runs"][0].get("viz_tree"):
            entry = {
                "model_name": m_name,
                "prompt": m_res["prompt_runs"][0]["prompt"],
                "tree": m_res["prompt_runs"][0]["viz_tree"],
                "trees_by_epsilon": m_res["prompt_runs"][0].get("viz_trees_by_epsilon"),
                "aggregate_by_epsilon": m_res["aggregate_by_epsilon"],
                "token_embedding_audit": m_res.get("token_embedding_audit"),
            }
            viz_token_trees_by_model[m_name] = entry
            if viz_token_tree is None:
                viz_token_tree = entry

    scene_data = {
        "metadata": meta,
        "classical_sample_graph": bound_res["sample_graph"],
        "classical_ratio_stats": {
            "mean": bound_res["ratio_mean"],
            "std": bound_res["ratio_std"],
            "min": bound_res["ratio_min"],
            "max": bound_res["ratio_max"],
            "bound_violations": bound_res["bound_violations"],
            "num_graphs": bound_res["num_graphs"],
        },
        "complexity_scaling": scale_res,
        "metric_counterexample": synthetic_metrics["counterexample_45_45_90"],
        "metric_semicircle_stress": synthetic_metrics["semicircle_bound_stress_test"],
        "metric_audits": {
            "synthetic": synthetic_metrics["audits"],
            "real": real_metrics["audits"] if real_metrics is not None else None,
            "llm_token_embeddings": {
                m_name: m_res.get("token_embedding_audit")
                for m_name, m_res in token_pruning_payload["models"].items()
            },
        },
        "corpus_compression": (
            {
                "sweep": corpus_payload["sweep"],
                "recommended_operating_point": corpus_payload[
                    "recommended_operating_point"
                ],
                "bpe_fertility_comparison": corpus_payload["bpe_fertility_comparison"],
                "viz_payload": corpus_payload["viz_payload"],
            }
            if corpus_payload is not None
            else None
        ),
        "speculative_token_tree": viz_token_tree,
        "speculative_token_trees_by_model": viz_token_trees_by_model,
    }
    _write_json(output_dir / "scene_data.json", scene_data)

    console.print(
        Panel.fit(
            f"[bold green]All benchmarks completed in {total_elapsed:.2f}s[/bold green]\n"
            f"Artifacts written to: {output_dir}\n"
            f"Three.js payload ready: {output_dir / 'scene_data.json'}",
            border_style="green",
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Metric Graph Optimization (TSP/MST -> LLM) benchmark suite."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write JSON benchmark artifacts (default: results).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced sizes for a fast end-to-end smoke test.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip Stage 5 HuggingFace causal LM speculative tree experiments.",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip Stage 4 sentence-transformers corpus compression.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openai-community/gpt2", "Qwen/Qwen2.5-0.5B"],
        help="HuggingFace causal LM model IDs for Stage 5.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformers model ID for Stage 4.",
    )
    parser.add_argument(
        "--num-graphs",
        type=int,
        default=1000,
        help="Number of random Euclidean graphs for Stage 2 verification (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master RNG seed (default: 42).",
    )
    args = parser.parse_args()

    run_all_benchmarks(
        output_dir=args.output_dir,
        quick=args.quick,
        skip_llm=args.skip_llm,
        skip_embeddings=args.skip_embeddings,
        models=args.models,
        embedding_model=args.embedding_model,
        num_graphs=args.num_graphs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
