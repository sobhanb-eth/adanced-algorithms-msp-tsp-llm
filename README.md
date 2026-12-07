# Metric Graph Optimization in Language Models

**Sobhan Bahrami** · UFAR / Université de Toulouse  
M1 Advanced Algorithms (Topic 9: TSP Factorial Complexity & MST) · Academic Year 2026–2027 · Instructor: Prof. Mamikon Mirzoyan

This repository is my M1 Advanced Algorithms project connecting classical Traveling Salesperson Problem (TSP) and Minimum Spanning Tree (MST) algorithms to two language-model efficiency problems: offline prompt corpus compression above a fixed BPE tokenizer, and online pruning of speculative token candidate trees.

**[Read the Course Report (PDF)](paper/course_report/AA_M1_SobhanBahrami.pdf)** · **[Interactive Visualization](https://ufar-tsp-mst-llm.pages.dev)** · **[Watch the Visual Explainer](https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/metric_graph_explainer.mp4)**

## Visual Explainer

[![Visual explainer preview](https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/explainer_preview.gif)](https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/metric_graph_explainer.mp4)

[Watch the visual explainer](https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/metric_graph_explainer.mp4) · Walkthrough of BPE tokenization, TSP factorial scaling, the `n = 18` cosine breakdown (`2.054x -> 1.000x`), corpus MST compression (`-60.62%` BPE), and GPT-2 / Qwen2.5 token-tree pruning (`3.19x` / `2.66x`).

## The Core Idea

Most NLP pipelines measure distance between normalized embeddings with raw cosine dissimilarity, `1 - u · v`. The problem is that raw cosine distance is proportional to squared Euclidean distance and violates the triangle inequality. Without the triangle inequality, MST-based shortcutting loses its 2-approximation guarantee. On evenly spaced points along a semicircle, raw cosine breaks the intermediate tree-doubling bound (`H <= 2T`) at `n = 10` (`4.68x`) and breaks the actual optimality bound (`H <= 2 OPT`) at `n = 18` (`2.0543 > 2.0`, confirmed with Held-Karp DP).

Replacing raw cosine with **Chordal distance**, `d_ch(u, v) = ||u - v||_2 = sqrt(2 * (1 - u · v))`, restores Euclidean metric properties on the unit hypersphere while keeping the exact same nearest-neighbor and MST edge orderings. Using Chordal MSTs, the project implements and benchmarks two training-free selection procedures:

1. **Corpus compression (offline, above fixed BPE):** Embed input segments with `all-MiniLM-L6-v2`, build a Chordal MST with dense Prim, protect boundary and query-ranked anchors, and drop non-anchor segments covered within radius `ε` of an already-kept representative. Every omitted segment keeps an explicit geometric covering guarantee.
2. **Candidate-tree pruning (online, per decoding depth):** Build depth-3 top-4 draft trees (`64` leaf paths) from real `GPT-2` and `Qwen2.5-0.5B` logits, form a per-depth Chordal MST, cut edges heavier than `ε` with Union-Find, and prune inside each component by decreasing cumulative path probability. By the MST Cycle Property, forest-partitioned pruning returns the exact same set as all-pairs radius pruning under the same ordering.

## Reference Results

Benchmarks were recorded on Windows 11 (AMD Ryzen AI 9 HX 370, NVIDIA RTX 4070 Laptop GPU 8 GB, Python 3.12.8, PyTorch 2.14.1+cu126). The controlled 36-segment corpus study (`data/controlled_corpus.json`) and its real-embedding metric check were run independently with `all-MiniLM-L6-v2` and `cl100k_base`.

| Stage | Key measurements |
| :--- | :--- |
| **1. Graph representations** | At `n = 1,000`, dense `float64` matrix takes `7.63 MiB` at every density. Python adjacency lists use `3.66x` more memory at density `0.25` (`27.92 MiB`) due to per-object overhead and only win below ~`0.07` density (`0.76x` at `0.05`). Matrix lookups are faster at every tested density. |
| **2. Classical TSP & MST** | Verified across `1,000` random 10-vertex Euclidean graphs (`720,000` ordered triples): `0` triangle violations, `0` Prim/Kruskal disagreements, `0` bound violations. MST preorder ratio mean `1.1768`, max `1.5053 <= 2.0`. Dense Prim runs `n = 500` in `2.75 ms` (MST tour `2.78 ms`); brute-force extrapolation hits `3.07 x 10^9` years at `n = 25`. |
| **3. Metric checks** | `45°-45°-90°` cosine excess `0.4142`; synthetic 384-D hypersphere has `977` cosine violations (`0.33%`) vs. `0` for Chordal and Geodesic. Adversarial semicircle breaks `H <= 2 OPT` at `n = 18` (`2.0543 > 2.0`) under cosine, while Chordal and Geodesic stay at `1.0000`. |
| **4. Corpus compression** | Controlled 36-segment corpus (12 topic families, 9 anchors) at `ε = 1.05`: `673 -> 265` BPE tokens (`-60.62%`), centroid cosine `0.9267`, independent `bert-base-uncased` BERTScore F1 `0.9043` (`+3.12` pts over matched query top-`k` at `0.8731`), `10/12` topics covered, `0.65 ms` selection with precomputed embeddings. |
| **5. Token-tree pruning** | Peak net GPU verification-stage speedups (including CPU MST pruning overhead of `0.52-1.71 ms`): `3.19x` on `GPT-2` and `2.66x` on `Qwen2.5-0.5B`. `GPT-2` prunes harder at the same `ε` because its active draft embeddings are more anisotropic (mean cosine `0.265` vs. `0.035`). |

**Scope note:** Stage 5 benchmarks batched candidate scoring and retained conditional leaf probability mass. Integrating a full speculative rejection-sampling loop (measuring accepted tokens per second) and evaluating corpus compression on open retrieval QA benchmarks are the natural next steps.

## Repository Layout

```text
.
├── pyproject.toml                       # uv project config (CUDA 12.6 on Win/Linux, CPU/MPS on macOS)
├── uv.lock
├── data/
│   └── controlled_corpus.json           # 36-segment, 12-topic-family curated corpus dataset
├── src/tsp_mst/
│   ├── graphs.py                        # Dense matrix & adjacency list graphs + profiling
│   ├── classical.py                     # Brute-force TSP, Held-Karp DP, Kruskal, dense/heap Prim, 2-approx
│   ├── metrics.py                       # Cosine, Chordal, Geodesic distances + triangle/semicircle audits
│   ├── corpus_compression.py            # Anchor-protected Chordal MST corpus compressor
│   ├── token_pruning.py                 # Per-depth thresholded MST forest token-tree pruner
│   └── scene_export.py                  # Benchmark and browser-scene JSON serialization
├── scripts/
│   ├── verify_env.py                    # Python, PyTorch, and CUDA/MPS environment check
│   ├── run_benchmarks.py                # 5-stage benchmark runner (writes results/*.json)
│   ├── verify_alignment.py              # 1,000-graph brute-force vs. Held-Karp + corpus invariant checks
│   ├── make_figures.py                  # Generates all 9 course-report figures in paper/figures/
│   ├── build_course_report_data.py      # Generates LaTeX result tables + SHA-256 evidence manifest
│   ├── build_documents.py               # Compiles the course report PDF with Tectonic (checks Overfulls)
│   └── export_*.py / revise_*.py        # Offline snapshot, viz lesson, and corpus-control helpers
├── tests/                               # 24 Python pytest tests + 10 Node.js visualization tests
├── results/                             # Reference benchmark JSONs, alignment report, and viz payloads
├── viz/                                 # Interactive browser visualization (runs offline)
└── paper/
    ├── course_report/
    │   ├── AA_M1_SobhanBahrami.tex      # UFAR / Université de Toulouse course report (uses all 9 figures)
    │   └── AA_M1_SobhanBahrami.pdf      # Compiled 34-page course report (DFJ MILP + BERTScore)
    ├── figures/                         # 9 vector PDF figures generated by scripts/make_figures.py
    ├── refs.bib                         # Bibliography (classical TSP/MST + recent LLM literature)
    ├── IEEEbib.bst                      # Bibliography style used by the report
    └── README.md                        # LaTeX build notes
```

## Quickstart

Requires Python 3.12 managed with [`uv`](https://docs.astral.sh/uv/). A GPU is optional; everything runs on CPU (only Stage 5 LLM timings are slower without CUDA).

```bash
# 1. Install dependencies from the lockfile
uv sync --locked

# 2. Check Python, PyTorch, and GPU availability
uv run verify-env

# 3. Run all automated tests (24 Python + 10 Node.js)
uv run pytest -q
node --test tests/test_viz_data.mjs

# 4. Run independent 1,000-graph brute-force/Held-Karp and corpus checks
uv run python scripts/verify_alignment.py
```

### Running Benchmarks

To avoid overwriting the reference files in `results/`, pass `--output-dir`:

```bash
# Fast offline smoke test (no HuggingFace downloads)
uv run run-benchmarks --quick --skip-llm --skip-embeddings --output-dir results/smoke

# Full 5-stage suite (downloads all-MiniLM-L6-v2, gpt2, and Qwen2.5-0.5B on first run)
uv run run-benchmarks --output-dir results/new_run
```

| Flag | Purpose |
| :--- | :--- |
| `--quick` | Smaller grids: 100 graphs, depth-2 / top-3 draft trees |
| `--skip-llm` | Skip Stage 5 (`GPT-2` and `Qwen2.5-0.5B` candidate pruning) |
| `--skip-embeddings` | Skip Stage 4 corpus compression and real-embedding metric checks |
| `--models M [M ...]` | Causal LM IDs for Stage 5 (default: `openai-community/gpt2 Qwen/Qwen2.5-0.5B`) |
| `--embedding-model ID` | Sentence embedder for Stage 4 (default: `sentence-transformers/all-MiniLM-L6-v2`) |
| `--num-graphs N` | Number of graphs in Stage 2 bound verification (default: `1000`) |
| `--seed N` | Master RNG seed (default: `42`) |
| `--output-dir PATH` | Destination folder for JSON outputs (default: `results`) |

## Report and Interactive Visualization

- **Course report:** [`paper/course_report/AA_M1_SobhanBahrami.pdf`](paper/course_report/AA_M1_SobhanBahrami.pdf) (single-column A4 in Times New Roman 12 pt, UFAR / Université de Toulouse layout, with all 9 vector figures, 3 formal algorithms, Kruskal/Prim source excerpts, and reproduction commands).
- **Interactive visualization:** Open the [live interactive visualization](https://ufar-tsp-mst-llm.pages.dev) (or open [`viz/index.html`](viz/index.html) locally in any modern browser) for live TSP/MST solvers, interactive Cosine vs. Chordal geometry, corpus compression, token-tree pruning, benchmark plots, and the [visual explainer](https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/metric_graph_explainer.mp4).

To rebuild all figures and the course report PDF (requires [Tectonic](https://tectonic-typesetting.github.io/)) from the frozen reference JSONs:

```bash
uv run python scripts/build_documents.py
```

See [`paper/README.md`](paper/README.md) and [`viz/README.md`](viz/README.md) for component-level build notes.
