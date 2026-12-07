# Interactive Visualization (`viz/`)

Open [`index.html`](index.html) in any modern browser to explore the live solvers and benchmark replays offline (no server or internet connection required). Drag any 3D diagram to rotate; if WebGL is unavailable, views automatically fall back to 2D canvas.

## Views

| View | What it shows |
| :--- | :--- |
| **01 Overview** | 1:1 Euclidean view of the report's 10-city Prim MST, exact Held-Karp OPT, and 2-approx shortcut tour alongside the 3-stage roadmap. |
| **02 TSP & MST** | Factorial scaling plot plus a 1:1 live in-browser solver (`Complete graph`, `Prim MST`, `Shortcut tour` with distinct tree vs. shortcut edges, exact OPT overlay, and `Random 10 cities`). |
| **03 Distance** | Interactive `3-point triangle` (`15°`–`90°`) and `n-point TSP breakdown` (`n = 4…18` semicircle showing raw cosine crossing `2.0×` at `n = 18` while Chordal stays at `1.000×`). |
| **04 Compression** | 5-stage replay of the 36-segment controlled corpus keeping the full 35-edge Prim MST and dashed cover assignments live while scrubbing `ε`. |
| **05 Pruning** | Prompt-0 depth-3 candidate tree for `GPT-2` and `Qwen2.5-0.5B` with the real per-depth Prim MST forest (`w ≤ ε` cluster edges vs. `w > ε` cut edges) and DSU summary overlaid live. |
| **06 Evidence** | 3-pillar summary plus modal benchmark plots (including semicircle scaling and `bert-base-uncased` BERTScore F1), data tables, and links to reference JSONs and Python modules. |
| **07 Story Film** | 84-second 1080p 60fps blended Manim + Remotion explainer video (plays local `assets/metric_graph_explainer.mp4` first when present offline, with automatic fallback to Cloudflare R2 at `pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev`) in a fullscreen-capable player with plain-English demonstrations, MathML equations, 6 act jumps, and synced captions. |

## Rebuilding & Tests

From the repository root:

```bash
# Refresh offline browser data after any benchmark update
uv run python scripts/export_viz_lesson.py
uv run python scripts/export_reference_snapshot.py

# Run visualization unit tests (10 tests)
node --test tests/test_viz_data.mjs
```
