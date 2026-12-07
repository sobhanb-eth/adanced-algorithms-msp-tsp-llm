#!/usr/bin/env python3
"""Generate all paper/report figures (PDF + PNG) from benchmark JSON artifacts.

Usage:
    uv run python scripts/make_figures.py [--results-dir results] [--output-dir paper/figures]

Reads:
    benchmark_classical.json          -> fig0_graph_and_metric, fig1_complexity_scaling, fig2_1000_graphs_ratio
    benchmark_metrics.json            -> fig0_graph_and_metric
    benchmark_corpus_compression.json -> fig3_compression_pareto
    benchmark_token_pruning.json      -> fig4_pruning_speedup
    scene_data.json                   -> fig_corpus_mst_map, fig_token_tree_visual
    tsp_mst.metrics                   -> fig_semicircle_scaling

Writes fig*.pdf / fig*.png into the output directory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from tsp_mst.metrics import _test_2approx_breakdown_on_arc

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    }
)

C_BF = "#d62728"
C_HK = "#1f77b4"
C_MST = "#2ca02c"
C_TEAL = "#0f766e"
C_SLATE = "#475569"
C_GOLD = "#d97706"
C_EPS = "#9467bd"


def _load(results_dir: Path, name: str) -> dict:
    with (results_dir / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig: plt.Figure, results_dir: Path, stem: str) -> None:
    fig.savefig(results_dir / f"{stem}.pdf")
    fig.savefig(results_dir / f"{stem}.png")
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


def fig0_graph_and_metric(classical: dict, metrics: dict, results_dir: Path) -> None:
    """Two-panel visual: (a) 10-vertex reference Euclidean MST/OPT/2-Approx graph,
    (b) 45-45-90 unit-circle Cosine vs. Chordal triangle-inequality audit.
    """
    sg = classical["bound_verification"]["sample_graph"]
    coords = np.asarray(sg["coords"], dtype=float)
    mst_edges = sg["mst_edges"]
    opt_tour = sg["opt_tour"]
    approx_tour = sg["approx_tour"]

    ce = metrics["synthetic_hypersphere"]["counterexample_45_45_90"]["metrics"]
    cos_m = ce["cosine"]
    ch_m = ce["chordal"]

    fig, (ax_g, ax_m) = plt.subplots(1, 2, figsize=(6.5, 3.35))
    fig.subplots_adjust(bottom=0.27, top=0.89, wspace=0.26)

    # --- Panel (a): Reference 10-vertex Euclidean Graph ---
    opt_pts = coords[opt_tour]
    ax_g.plot(
        opt_pts[:, 0],
        opt_pts[:, 1],
        linestyle="--",
        color=C_SLATE,
        linewidth=1.25,
        zorder=2,
        label=f"Exact OPT ({sg['opt_cost']:.2f})",
    )

    approx_pts = coords[approx_tour]
    ax_g.plot(
        approx_pts[:, 0],
        approx_pts[:, 1],
        linestyle=":",
        color=C_BF,
        linewidth=1.55,
        zorder=3,
        label=f"MST 2-Approx ({sg['approx_cost']:.2f}, {sg['approx_ratio']:.2f}×)",
    )

    for idx_e, (u, v, _w) in enumerate(mst_edges):
        ax_g.plot(
            [coords[u, 0], coords[v, 0]],
            [coords[u, 1], coords[v, 1]],
            linestyle="-",
            color=C_TEAL,
            linewidth=2.1,
            zorder=4,
            label=f"Prim/Kruskal MST ({sg['mst_weight']:.2f})" if idx_e == 0 else None,
        )

    # Nodes (highlight root 0 in gold)
    non_root = np.arange(len(coords)) != 0
    ax_g.scatter(
        coords[non_root, 0],
        coords[non_root, 1],
        s=36,
        facecolor="white",
        edgecolor="#0f172a",
        linewidth=1.0,
        zorder=5,
    )
    ax_g.scatter(
        [coords[0, 0]],
        [coords[0, 1]],
        s=52,
        facecolor=C_GOLD,
        edgecolor="#0f172a",
        linewidth=1.1,
        zorder=6,
    )

    offsets = {
        0: (-9, -9),
        1: (5, 2),
        2: (5, -3),
        3: (-10, 2),
        4: (4, 3),
        5: (5, -2),
        6: (-2, -12),
        7: (-10, -4),
        8: (-10, 3),
        9: (5, 1),
    }
    for i, (x, y) in enumerate(coords):
        dx, dy = offsets.get(i, (4, 4))
        ax_g.annotate(
            str(i),
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7,
            fontweight="bold" if i == 0 else "normal",
            color="#0f172a",
            zorder=7,
        )

    ax_g.set_xlim(-6, 99)
    ax_g.set_ylim(-5, 108)
    ax_g.set_xlabel("$x$ coordinate")
    ax_g.set_ylabel("$y$ coordinate")
    ax_g.set_title("(a) Reference Euclidean Graph ($N = 10$)", fontsize=8.5)
    ax_g.grid(True, linestyle=":", alpha=0.5)
    ax_g.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=1,
        fontsize=6.6,
        frameon=True,
        framealpha=0.95,
    )

    # --- Panel (b): Unit-Circle 45-45-90 Triangle Inequality Audit ---
    theta = np.linspace(0.0, math.pi / 2.0, 160)
    ax_m.plot(np.cos(theta), np.sin(theta), color="#94a3b8", linewidth=1.1, linestyle="-", zorder=1)
    ax_m.axhline(0.0, color="#cbd5e1", linewidth=0.7, zorder=0)
    ax_m.axvline(0.0, color="#cbd5e1", linewidth=0.7, zorder=0)

    u = np.array([1.0, 0.0])
    v = np.array([math.sqrt(0.5), math.sqrt(0.5)])
    w = np.array([0.0, 1.0])

    ax_m.plot([0.0, u[0]], [0.0, u[1]], color="#cbd5e1", linewidth=0.7, linestyle="--", zorder=1)
    ax_m.plot([0.0, v[0]], [0.0, v[1]], color="#cbd5e1", linewidth=0.7, linestyle="--", zorder=1)
    ax_m.plot([0.0, w[0]], [0.0, w[1]], color="#cbd5e1", linewidth=0.7, linestyle="--", zorder=1)

    ax_m.plot(
        [u[0], v[0], w[0]],
        [u[1], v[1], w[1]],
        color=C_TEAL,
        linewidth=1.9,
        zorder=3,
        label="Two-hop path ($u \\to v \\to w$)",
    )
    ax_m.plot(
        [u[0], w[0]],
        [u[1], w[1]],
        color=C_BF,
        linestyle="--",
        linewidth=1.8,
        zorder=3,
        label="Direct shortcut ($u \\to w$)",
    )

    pts = np.vstack([u, v, w])
    ax_m.scatter(
        pts[:, 0],
        pts[:, 1],
        s=44,
        facecolor=["#0f766e", C_GOLD, "#0f766e"],
        edgecolor="#0f172a",
        linewidth=1.0,
        zorder=5,
    )
    ax_m.annotate("$u\\;(0^\\circ)$", (u[0], u[1]), textcoords="offset points", xytext=(3, 5), fontsize=7.2)
    ax_m.annotate("$v\\;(45^\\circ)$", (v[0], v[1]), textcoords="offset points", xytext=(5, 3), fontsize=7.2)
    ax_m.annotate("$w\\;(90^\\circ)$", (w[0], w[1]), textcoords="offset points", xytext=(5, 2), fontsize=7.2)

    callout = (
        f"Cosine: ${cos_m['d_uv']:.3f}+{cos_m['d_vw']:.3f}={cos_m['d_uv_plus_d_vw']:.3f} < {cos_m['d_uw']:.2f}$ (FAIL)\n"
        f"Chordal: ${ch_m['d_uv']:.3f}+{ch_m['d_vw']:.3f}={ch_m['d_uv_plus_d_vw']:.3f} \\geq {ch_m['d_uw']:.2f}$ (PASS)"
    )
    ax_m.text(
        0.50,
        0.04,
        callout,
        transform=ax_m.transAxes,
        fontsize=5.4,
        horizontalalignment="center",
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=0.7),
        zorder=6,
    )

    ax_m.set_aspect("equal", adjustable="box")
    ax_m.set_xlim(-0.14, 1.24)
    ax_m.set_ylim(-0.36, 1.15)
    ax_m.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_m.set_xlabel("Unit-sphere axis 1")
    ax_m.set_ylabel("Unit-sphere axis 2")
    ax_m.set_title("(b) Unit-Sphere Triangle Inequality Test", fontsize=8.5)
    ax_m.grid(True, linestyle=":", alpha=0.45)
    ax_m.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=1,
        fontsize=6.6,
        frameon=True,
        framealpha=0.95,
    )

    _save(fig, results_dir, "fig0_graph_and_metric")


def fig1_complexity_scaling(classical: dict, results_dir: Path) -> None:
    records = classical["complexity_scaling"]["records"]
    series = {
        "brute_force": ("Brute Force $O(N!)$", C_BF, "o-"),
        "held_karp": ("Held-Karp $O(N^2 2^N)$", C_HK, "s--"),
        "mst_2approx": ("MST 2-Approx $O(V^2)$", C_MST, "^-"),
    }
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for algo, (label, color, style) in series.items():
        rows = sorted((r for r in records if r["algorithm"] == algo), key=lambda r: r["n"])
        if rows:
            ax.loglog(
                [r["n"] for r in rows],
                [r["median_ms"] for r in rows],
                style,
                color=color,
                label=label,
                linewidth=1.5,
                markersize=4.0,
            )
    ax.set_xlim(3.2, 650)
    ax.set_ylim(1.5e-3, 3.5e2)
    ax.set_xlabel("Number of vertices $N$ (log scale)")
    ax.set_ylabel("Median runtime (ms, log scale)")
    ax.set_title("Exact vs. approximate TSP runtime scaling")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.95)
    _save(fig, results_dir, "fig1_complexity_scaling")


def fig2_ratio_histogram(classical: dict, results_dir: Path) -> None:
    bv = classical["bound_verification"]
    ratios = bv["ratios"]
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.hist(ratios, bins=30, color="#4c72b0", edgecolor="black", linewidth=0.3, alpha=0.85)
    ax.axvline(2.0, color=C_BF, linestyle="--", linewidth=1.5, label="Theoretical bound 2.0")
    ax.axvline(
        bv["ratio_mean"],
        color=C_MST,
        linestyle="-.",
        linewidth=1.5,
        label=f"Mean {bv['ratio_mean']:.3f}",
    )
    ax.set_xlim(0.96, 2.08)
    ax.set_xlabel("Approximation ratio Cost(Approx) / Cost(OPT)")
    ax.set_ylabel("Number of graphs")
    ax.set_title(
        f"{bv['num_graphs']} random Euclidean graphs ($N={bv['n_vertices']}$): "
        f"max {bv['ratio_max']:.3f}, {bv['bound_violations']} violations"
    )
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.5)
    _save(fig, results_dir, "fig2_1000_graphs_ratio")


def fig3_compression_pareto(corpus: dict, results_dir: Path) -> None:
    sweep = corpus["sweep"]
    xs = [100.0 * r["token_compression_ratio"] for r in sweep]
    ys = [r["semantic_cosine_fidelity"] for r in sweep]
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.plot(xs, ys, "o-", color=C_EPS, linewidth=1.5, markersize=4.2)

    custom_offsets = {
        0.70: (5, 4),
        0.85: (5, 4),
        0.95: (5, 4),
        1.05: (-42, -2),
        1.15: (-40, -3),
    }
    zero_labelled = False
    for r in sweep:
        x = 100.0 * r["token_compression_ratio"]
        y = r["semantic_cosine_fidelity"]
        eps_val = round(float(r["epsilon"]), 2)
        if x == 0.0:
            if zero_labelled:
                continue
            zero_labelled = True
            max_zero_epsilon = max(
                r0["epsilon"] for r0 in sweep if r0["token_compression_ratio"] == 0.0
            )
            text = f"$\\epsilon\\leq {max_zero_epsilon:.2f}$"
            offset = (-4, -14)
        else:
            text = f"$\\epsilon$={eps_val:.2f}"
            offset = custom_offsets.get(eps_val, (5, 4))
        ax.annotate(
            text,
            (x, y),
            textcoords="offset points",
            xytext=offset,
            fontsize=6.8,
        )
    op = corpus.get("recommended_operating_point")
    if op:
        ax.plot(
            [100.0 * op["token_compression_ratio"]],
            [op["semantic_cosine_fidelity"]],
            marker="*",
            markersize=11,
            color=C_MST,
            linestyle="none",
            zorder=5,
            label=f"Operating point ($\\epsilon$={op['epsilon']:.2f})",
        )
        ax.legend(loc="lower left", framealpha=0.95)
    ax.set_xlim(-5, 76)
    ax.set_ylim(0.895, 1.018)
    ax.set_xlabel("BPE token reduction (%)")
    ax.set_ylabel("Centroid cosine")
    ax.set_title("Corpus compression across covering radii")
    ax.grid(True, linestyle=":", alpha=0.6)
    _save(fig, results_dir, "fig3_compression_pareto")


def fig4_pruning_speedup(pruning: dict, results_dir: Path) -> None:
    models = list(pruning.get("models", {}).values())
    short_names = {
        "openai-community/gpt2": "GPT-2 (124M)",
        "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B",
    }
    fig, axes = plt.subplots(1, len(models), figsize=(6.2, 3.1), sharey=True)
    fig.subplots_adjust(bottom=0.22, top=0.84, wspace=0.18)
    if len(models) == 1:
        axes = [axes]
    last_idx = len(models) - 1
    for idx, (ax, model) in enumerate(zip(axes, models)):
        rows = model["aggregate_by_epsilon"]
        eps = [r["epsilon_prune"] for r in rows]
        net = [r["mean_net_verify_speedup"] for r in rows]
        pruned = [100.0 * r["mean_pruning_ratio"] for r in rows]
        mass = [100.0 * r["mean_leaf_mass_retained"] for r in rows]
        ax.plot(eps, net, "o-", color=C_MST, linewidth=1.5, markersize=3.8, label="Net verify speedup")
        ax.set_xlabel("Pruning threshold $\\epsilon$")
        ax.set_title(short_names.get(model["model_name"], model["model_name"]), fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax2 = ax.twinx()
        ax2.plot(eps, pruned, "s--", color=C_BF, linewidth=1.1, markersize=3.2, label="Branches pruned (%)")
        ax2.plot(eps, mass, "^:", color=C_HK, linewidth=1.1, markersize=3.2, label="Leaf mass kept (%)")
        ax2.set_ylim(0, 105)
        if idx == last_idx:
            ax2.set_ylabel("Percent (%)", fontsize=8)
            ax2.tick_params(labelsize=7)
        else:
            ax2.tick_params(right=True, labelright=False)
    axes[0].set_ylabel("Net verification speedup (×)")
    legend_handles = [
        plt.Line2D([], [], color=C_MST, linestyle="-", marker="o", markersize=3.8, label="Net verify speedup"),
        plt.Line2D([], [], color=C_BF, linestyle="--", marker="s", markersize=3.2, label="Branches pruned (%)"),
        plt.Line2D([], [], color=C_HK, linestyle=":", marker="^", markersize=3.2, label="Leaf mass kept (%)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        fontsize=7.0,
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
    )
    fig.suptitle("Speculative tree pruning: measured GPU verification", fontsize=9.2, y=0.96)
    _save(fig, results_dir, "fig4_pruning_speedup")


def fig_architecture_pipeline(results_dir: Path) -> None:
    """Clean vector architecture diagram linking Classical Topic 9 -> Chordal Repair -> Tier 1 & Tier 2."""
    fig, ax = plt.subplots(figsize=(7.6, 3.25))
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 4.9)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, lines: list[str], fc: str, ec: str, title_color: str) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.25,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2.0,
            y + h - 0.22,
            title,
            ha="center",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        body = "\n".join(lines)
        ax.text(
            x + w / 2.0,
            y + h - 0.56,
            body,
            ha="center",
            va="top",
            fontsize=6.1,
            color="#1e293b",
            linespacing=1.42,
            zorder=3,
        )

    # Left: Classical Topic 9 Core
    draw_box(
        0.18,
        1.15,
        3.25,
        2.55,
        "1. Classical Foundation",
        [
            "Complete metric graph $G=(V,E)$",
            "Exact TSP: $O(n!)$ & HK $O(n^2 2^n)$",
            "Prim $O(n^2)$ & Kruskal $O(m\\log m)$",
            "DFS preorder: $H \\leq 2T \\leq 2\\,\\mathrm{OPT}$",
            "1,000 graphs: max 1.505×, 0 fails",
        ],
        fc="#f8fafc",
        ec="#475569",
        title_color="#0f172a",
    )

    # Center: Chordal Metric Repair
    draw_box(
        4.28,
        1.15,
        3.30,
        2.55,
        "2. Chordal Metric Repair",
        [
            "Unit hypersphere $\\mathbb{S}^{d-1}$ embeddings",
            "Raw cosine breaks $\\Delta$-inequality",
            "(semicircle $H/\\mathrm{OPT} = 2.054 > 2$)",
            "$d_{\\mathrm{ch}}(u,v)=\\|u-v\\|_2=\\sqrt{2(1-u\\cdot v)}$",
            "Strict metric; exact MST order",
        ],
        fc="#fffbeb",
        ec=C_GOLD,
        title_color="#92400e",
    )

    # Top-Right: Tier 1 Corpus Compression
    draw_box(
        8.52,
        2.68,
        3.48,
        1.95,
        "3a. Corpus Compression",
        [
            "Anchor-protected MST preorder cover",
            "36 segments → 15 kept (9 anchors)",
            "673 → 265 BPE tokens (−60.62%)",
            "Max cover $d_{\\mathrm{ch}} = 1.025 \\leq 1.05$",
        ],
        fc="#f0fdfa",
        ec=C_TEAL,
        title_color="#115e59",
    )

    # Bottom-Right: Tier 2 Token Pruning
    draw_box(
        8.52,
        0.24,
        3.48,
        1.95,
        "3b. Token-Tree Pruning",
        [
            "Per-depth threshold forest $F_\\ell(\\epsilon)$",
            "64 draft paths → DSU components",
            "Exact component partition",
            "Up to 3.19× GPT-2 / 2.66× Qwen2.5",
        ],
        fc="#f5f3ff",
        ec=C_EPS,
        title_color="#5b21b6",
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", linewidth=1.25, color="#334155", zorder=4)
    ax.annotate("", xy=(4.15, 2.42), xytext=(3.55, 2.42), arrowprops=arrow_kw)
    ax.text(3.85, 2.60, "Metric\nrepair", ha="center", va="bottom", fontsize=5.8, color="#475569")

    ax.annotate(
        "",
        xy=(8.38, 3.62),
        xytext=(7.70, 2.82),
        arrowprops=dict(connectionstyle="arc3,rad=-0.12", **arrow_kw),
    )
    ax.text(7.98, 3.55, "DFS\norder", ha="center", va="bottom", fontsize=5.8, color="#115e59")

    ax.annotate(
        "",
        xy=(8.38, 1.24),
        xytext=(7.70, 2.02),
        arrowprops=dict(connectionstyle="arc3,rad=0.12", **arrow_kw),
    )
    ax.text(7.98, 1.08, "Cut\n$w \\leq \\epsilon$", ha="center", va="top", fontsize=5.8, color="#5b21b6")

    ax.set_title("End-to-End Metric Graph Optimization Pipeline", fontsize=9.4, fontweight="bold", pad=4)
    _save(fig, results_dir, "fig_architecture_pipeline")


def fig_semicircle_scaling(results_dir: Path) -> None:
    """Two-panel semicircle scaling visual for n = 4..18 showing Cosine breaking H<=2T and H<=2 OPT."""
    n_vals = [4, 6, 8, 10, 12, 14, 16, 18]
    ht: dict[str, list[float]] = {"cosine": [], "chordal": [], "geodesic": []}
    hopt: dict[str, list[float]] = {"cosine": [], "chordal": [], "geodesic": []}

    for n in n_vals:
        res = _test_2approx_breakdown_on_arc(num_nodes=n)["results"]
        for m in ("cosine", "chordal", "geodesic"):
            ht[m].append(float(res[m]["approx_to_mst_ratio"]))
            hopt[m].append(float(res[m]["approx_to_opt_ratio"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.85))
    fig.subplots_adjust(bottom=0.26, top=0.85, wspace=0.26)

    styles = [
        ("cosine", "Raw Cosine $(1 - u\\cdot v)$", C_BF, "o-"),
        ("chordal", "Chordal $\\|u - v\\|_2$", C_TEAL, "^-"),
        ("geodesic", "Geodesic $\\arccos(u\\cdot v)/\\pi$", C_SLATE, "s--"),
    ]

    for key, label, col, sty in styles:
        ax1.plot(n_vals, ht[key], sty, color=col, linewidth=1.45, markersize=3.8, label=label)
        ax2.plot(n_vals, hopt[key], sty, color=col, linewidth=1.45, markersize=3.8, label=label)

    ax1.axhline(2.0, color="#0f172a", linestyle=":", linewidth=1.25, label="Theoretical ceiling (2.0)")
    ax2.axhline(2.0, color="#0f172a", linestyle=":", linewidth=1.25)

    # Panel (a) annotations
    idx10 = n_vals.index(10)
    idx18 = n_vals.index(18)
    ax1.annotate(
        f"$n=10$: {ht['cosine'][idx10]:.2f}×",
        xy=(10, ht["cosine"][idx10]),
        xytext=(5.2, 6.2),
        fontsize=6.5,
        color=C_BF,
        arrowprops=dict(arrowstyle="->", color=C_BF, lw=0.8),
    )
    ax1.annotate(
        f"$n=18$: {ht['cosine'][idx18]:.2f}×",
        xy=(18, ht["cosine"][idx18]),
        xytext=(11.3, 8.05),
        fontsize=6.5,
        fontweight="bold",
        color=C_BF,
        arrowprops=dict(arrowstyle="->", color=C_BF, lw=0.8),
    )
    ax1.set_ylim(0.8, 9.0)
    ax1.set_xticks(n_vals)
    ax1.set_xlabel("Vertices $n$ on semicircle")
    ax1.set_ylabel("Tree-doubling ratio $H / T$")
    ax1.set_title("(a) Shortcutting Step ($H \\leq 2T$)", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.55)

    # Panel (b) annotations
    ax2.annotate(
        f"$n=10$: {hopt['cosine'][idx10]:.2f}×\n(still $< 2.0$)",
        xy=(10, hopt["cosine"][idx10]),
        xytext=(4.6, 1.56),
        fontsize=6.2,
        color=C_SLATE,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.8),
    )
    ax2.annotate(
        f"$n=18$: {hopt['cosine'][idx18]:.4f}× $> 2.0$ (FAIL)",
        xy=(18, hopt["cosine"][idx18]),
        xytext=(7.6, 2.18),
        fontsize=6.3,
        fontweight="bold",
        color=C_BF,
        arrowprops=dict(arrowstyle="->", color=C_BF, lw=0.8),
    )
    ax2.set_ylim(0.85, 2.38)
    ax2.set_xticks(n_vals)
    ax2.set_xlabel("Vertices $n$ on semicircle")
    ax2.set_ylabel("Approximation ratio $H / \\mathrm{OPT}$")
    ax2.set_title("(b) Exact Optimality Bound ($H \\leq 2\\,\\mathrm{OPT}$)", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.55)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.7, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Adversarial Semicircle Scaling: Cosine Divergence vs. Metric Repair", fontsize=9.0, y=0.97)
    _save(fig, results_dir, "fig_semicircle_scaling")


def fig_corpus_mst_map(scene: dict, results_dir: Path) -> None:
    """2D PCA map of the 36-segment Chordal MST and anchor-protected cover at eps = 1.05."""
    vp = scene["corpus_compression"]["viz_payload"]
    coords = np.asarray(vp["s2_coords"], dtype=float)
    mst_edges = vp["mst_edges"]
    anchors = set(int(i) for i in vp["anchor_indices"])
    kept = set(int(i) for i in vp["kept_indices"])
    extra_kept = sorted(kept - anchors)
    pruned = sorted(int(i) for i in vp["pruned_indices"])
    merge_map = {int(k): int(v) for k, v in vp["merge_map"].items()}
    eps = float(vp["operating_epsilon"])

    fig, ax = plt.subplots(figsize=(5.8, 3.45))
    fig.subplots_adjust(bottom=0.24, top=0.89)

    # MST backbone edges
    for idx_e, (u, v, _w) in enumerate(mst_edges):
        ax.plot(
            [coords[u, 0], coords[v, 0]],
            [coords[u, 1], coords[v, 1]],
            color="#94a3b8",
            linewidth=0.85,
            alpha=0.6,
            zorder=1,
            label="Chordal MST backbone (35 edges)" if idx_e == 0 else None,
        )

    # Pruned-to-representative cover assignments
    for idx_p, u in enumerate(pruned):
        rep = merge_map[u]
        ax.annotate(
            "",
            xy=(coords[rep, 0], coords[rep, 1]),
            xytext=(coords[u, 0], coords[u, 1]),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.3,head_width=0.16",
                color=C_BF,
                linestyle="--",
                linewidth=0.75,
                alpha=0.55,
                shrinkA=3.5,
                shrinkB=5.0,
            ),
            zorder=2,
        )
    # Proxy legend entry for cover arrows
    ax.plot([], [], color=C_BF, linestyle="--", linewidth=0.9, alpha=0.75, label=f"Assigned cover ($d_{{\\mathrm{{ch}}}} \\leq {eps:.2f}$)")

    # Nodes
    ax.scatter(
        coords[pruned, 0],
        coords[pruned, 1],
        s=28,
        facecolor="#f1f5f9",
        edgecolor="#64748b",
        linewidth=0.85,
        zorder=3,
        label=f"Pruned segments ({len(pruned)})",
    )
    ax.scatter(
        coords[extra_kept, 0],
        coords[extra_kept, 1],
        s=46,
        facecolor=C_TEAL,
        edgecolor="#0f172a",
        linewidth=0.9,
        zorder=4,
        label=f"Additional kept reps ({len(extra_kept)})",
    )
    anchor_list = sorted(anchors)
    ax.scatter(
        coords[anchor_list, 0],
        coords[anchor_list, 1],
        s=115,
        marker="*",
        facecolor=C_GOLD,
        edgecolor="#0f172a",
        linewidth=0.75,
        zorder=5,
        label=f"Protected anchors ({len(anchor_list)})",
    )

    # Annotate boundary anchors 0 (first) and 35 (last) in open whitespace
    for idx_a, tag, dx, dy in [(0, "Seg 0 (start)", 22, 30), (35, "Seg 35 (end)", -62, -26)]:
        ax.annotate(
            tag,
            (coords[idx_a, 0], coords[idx_a, 1]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=6.4,
            fontweight="bold",
            color="#92400e",
            arrowprops=dict(arrowstyle="->", color="#92400e", lw=0.8),
            zorder=6,
        )

    pad_x = 0.12 * (coords[:, 0].max() - coords[:, 0].min())
    pad_y = 0.14 * (coords[:, 1].max() - coords[:, 1].min())
    ax.set_xlim(coords[:, 0].min() - pad_x, coords[:, 0].max() + pad_x)
    ax.set_ylim(coords[:, 1].min() - pad_y, coords[:, 1].max() + pad_y)
    ax.set_xlabel("PCA axis 1 (2D display of 384-D unit-sphere embeddings)")
    ax.set_ylabel("PCA axis 2")
    ax.set_title(
        f"Controlled 36-Segment Corpus: MST & Anchor Cover at $\\epsilon = {eps:.2f}$ (673 → 265 BPE tokens)",
        fontsize=8.3,
    )
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.6, frameon=True, framealpha=0.95)
    _save(fig, results_dir, "fig_corpus_mst_map")


def fig_token_tree_visual(scene: dict, results_dir: Path) -> None:
    """Layered tree diagram of real Prompt-0 GPT-2 depth-3 candidate tree at eps = 0.90."""
    model_data = scene["speculative_token_trees_by_model"]["openai-community/gpt2"]
    tree = model_data["trees_by_epsilon"]["0.90"]
    nodes = tree["nodes"]
    by_id = {int(n["id"]): n for n in nodes}
    children: dict[int, list[int]] = {int(n["id"]): [] for n in nodes}
    for n in nodes:
        if n["parent_id"] is not None:
            children[int(n["parent_id"])].append(int(n["id"]))
    for cid_list in children.values():
        cid_list.sort()

    # Non-crossing leaf-ordered x coordinates
    x_pos: dict[int, float] = {}
    leaf_counter = 0

    def assign_x(nid: int) -> float:
        nonlocal leaf_counter
        ch = children[nid]
        if not ch:
            x_pos[nid] = float(leaf_counter)
            leaf_counter += 1
            return x_pos[nid]
        xs = [assign_x(c) for c in ch]
        x_pos[nid] = float(np.mean(xs))
        return x_pos[nid]

    assign_x(0)
    y_map = {0: 3.0, 1: 2.0, 2: 1.0, 3: 0.0}

    fig, ax = plt.subplots(figsize=(6.4, 3.25))
    fig.subplots_adjust(bottom=0.18, top=0.86, left=0.11, right=0.98)

    # Edges
    kept_edge_labeled = False
    pruned_edge_labeled = False
    for n in nodes:
        pid = n["parent_id"]
        if pid is None:
            continue
        u, v = int(pid), int(n["id"])
        yu, yv = y_map[int(by_id[u]["depth"])], y_map[int(n["depth"])]
        if not n["pruned"]:
            ax.plot(
                [x_pos[u], x_pos[v]],
                [yu, yv],
                color=C_TEAL,
                linewidth=1.35,
                zorder=3,
                label="Surviving path edge" if not kept_edge_labeled else None,
            )
            kept_edge_labeled = True
        else:
            ax.plot(
                [x_pos[u], x_pos[v]],
                [yu, yv],
                color=C_BF,
                linestyle="--",
                linewidth=0.65,
                alpha=0.28,
                zorder=1,
                label="Pruned / cascade-pruned edge" if not pruned_edge_labeled else None,
            )
            pruned_edge_labeled = True

    # Nodes
    pruned_xs = [x_pos[int(n["id"])] for n in nodes if n["depth"] > 0 and n["pruned"]]
    pruned_ys = [y_map[int(n["depth"])] for n in nodes if n["depth"] > 0 and n["pruned"]]
    kept_xs = [x_pos[int(n["id"])] for n in nodes if n["depth"] > 0 and not n["pruned"]]
    kept_ys = [y_map[int(n["depth"])] for n in nodes if n["depth"] > 0 and not n["pruned"]]

    ax.scatter(pruned_xs, pruned_ys, s=11, facecolor="#fee2e2", edgecolor=C_BF, linewidth=0.45, alpha=0.55, zorder=2, label="Pruned node")
    ax.scatter(kept_xs, kept_ys, s=26, facecolor=C_TEAL, edgecolor="#0f172a", linewidth=0.7, zorder=4, label="Surviving node")
    ax.scatter([x_pos[0]], [y_map[0]], s=54, facecolor=C_GOLD, edgecolor="#0f172a", linewidth=0.9, zorder=5, label="Prompt root")

    # Token annotations on root and depth 1
    root_tok = str(by_id[0]["token"]).strip()
    ax.annotate(
        f'"{root_tok}" (root)',
        (x_pos[0], y_map[0]),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=6.8,
        fontweight="bold",
        color="#92400e",
        zorder=6,
    )
    for n in [n for n in nodes if n["depth"] == 1]:
        nid = int(n["id"])
        tok = str(n["token"]).strip()
        status = "kept" if not n["pruned"] else "pruned"
        col = "#115e59" if not n["pruned"] else "#b91c1c"
        dx = -16 if nid == 1 else (18 if nid == 3 else 0)
        ax.annotate(
            f'"{tok}" ({status})',
            (x_pos[nid], y_map[1]),
            textcoords="offset points",
            xytext=(dx, 7),
            ha="center",
            fontsize=6.5,
            fontweight="bold" if not n["pruned"] else "normal",
            color=col,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            zorder=6,
        )

    # Annotate kept depth-2 tokens neatly
    kept_d2 = sorted([n for n in nodes if n["depth"] == 2 and not n["pruned"]], key=lambda r: x_pos[int(r["id"])])
    for idx_k, n in enumerate(kept_d2):
        nid = int(n["id"])
        tok = str(n["token"]).strip().replace("\n", "\\n")
        dy = 7 if idx_k % 2 == 0 else -12
        ax.annotate(
            f'"{tok}"',
            (x_pos[nid], y_map[2]),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=5.8,
            color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
            zorder=6,
        )

    ax.set_xlim(-2.0, 65.0)
    ax.set_ylim(-0.35, 3.45)
    ax.set_xticks([])
    ax.set_yticks([3.0, 2.0, 1.0, 0.0])
    ax.set_yticklabels(["Depth 0\n(root)", "Depth 1\n(4 nodes)", "Depth 2\n(16 nodes)", "Depth 3\n(64 leaves)"], fontsize=6.7)
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)

    kept_c = int(tree["kept_candidates"])
    tot_c = int(tree["total_candidates"])
    pruned_c = int(tree["pruned_candidates"])
    kept_paths = int(tree["kept_verify_paths"])
    mass_pct = 100.0 * float(tree["direct_leaf_mass_retained"])
    ax.set_title(
        f"GPT-2 Prompt-0 Candidate Tree at $\\epsilon = 0.90$: "
        f"{kept_c}/{tot_c} nodes kept ({pruned_c} pruned), {kept_paths}/64 paths, {mass_pct:.1f}% leaf mass",
        fontsize=8.0,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=5, fontsize=6.2, frameon=False, columnspacing=1.0, handletextpad=0.4)
    _save(fig, results_dir, "fig_token_tree_visual")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write figures here while reading the original JSON directory.",
    )
    args = parser.parse_args()
    rd: Path = args.results_dir
    out: Path = args.output_dir or rd
    out.mkdir(parents=True, exist_ok=True)

    print("Generating paper figures from benchmark artifacts ...")
    classical = _load(rd, "benchmark_classical.json")
    metrics = _load(rd, "benchmark_metrics.json")
    corpus = _load(rd, "benchmark_corpus_compression.json")
    pruning = _load(rd, "benchmark_token_pruning.json")
    scene = _load(rd, "scene_data.json")

    fig_architecture_pipeline(out)
    fig0_graph_and_metric(classical, metrics, out)
    fig1_complexity_scaling(classical, out)
    fig2_ratio_histogram(classical, out)
    fig_semicircle_scaling(out)
    fig3_compression_pareto(corpus, out)
    fig_corpus_mst_map(scene, out)
    fig_token_tree_visual(scene, out)
    fig4_pruning_speedup(pruning, out)
    print("Done. Figures are in", out)


if __name__ == "__main__":
    main()
