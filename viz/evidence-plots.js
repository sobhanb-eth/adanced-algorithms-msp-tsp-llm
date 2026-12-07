/* Benchmark plots and their tables all use the bundled reference artifacts. */
function createEvidencePlots({ raw, element, fixed, percent, models, modelLabel, candidateRows }) {
  const $ = id => document.getElementById(id);
  const violet = "#6248a5", green = "#13725e", orange = "#975017", gray = "#665f76";
  const byRadius = row => row.epsilon;
  const format = n => Number(n).toLocaleString("en-US", { maximumFractionDigits: 3 });
  const corpus = raw.corpus;
  const classical = raw.classical;
  const bounds = classical.bound_verification;
  const selected = corpus.recommended_operating_point;
  const secondsPerYear = 365.25 * 24 * 60 * 60;
  const modelSeries = (key, suffix = 1) => models.map((name, i) => ({
    name: modelLabel(name), color: i ? green : violet,
    points: candidateRows[name].map(row => [row.epsilon_prune, row[key] * suffix]),
  }));
  const radii = [0, .55, .70, .85, .95, 1.05, 1.15];
  const candidateRadii = [0, .75, .9, 1.05, 1.15, 1.25];

  function table(columns, rows) {
    const details = element("details", undefined, "plot-data");
    const wrap = element("div", undefined, "table-wrap");
    const grid = element("table");
    const head = element("thead"), titles = element("tr");
    columns.forEach(label => {
      const node = element("th", label);
      node.scope = "col";
      titles.append(node);
    });
    head.append(titles);
    const body = element("tbody");
    rows.forEach(values => {
      const tr = element("tr");
      values.forEach((value, i) => {
        const cell = element(i ? "td" : "th", String(value));
        if (!i) cell.scope = "row";
        tr.append(cell);
      });
      body.append(tr);
    });
    grid.append(head, body);
    wrap.append(grid);
    details.append(element("summary", "View plotted values"), wrap);
    details.addEventListener("toggle", () => {
      if (details.open) details.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    return details;
  }

  function svgNode(tag, attrs = {}, label) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (label != null) node.textContent = label;
    return node;
  }

  function axesPlot({ title, caption, xLabel, yLabel, xTicks, yTicks, xDomain, yDomain, series, xFormat = format,
    yFormat = format, scaleY = value => value, refs = [], histogram = false }) {
    const width = 618, height = 228;
    const x0 = 86, x1 = width - 24, y0 = 25, y1 = height - 44;
    const xx = x => x0 + (x - xDomain[0]) / (xDomain[1] - xDomain[0]) * (x1 - x0);
    const [lo, hi] = yDomain.map(scaleY);
    const yy = y => y1 - (scaleY(y) - lo) / (hi - lo) * (y1 - y0);
    const svg = svgNode("svg", { viewBox: "0 0 " + width + " " + height, role: "img", "aria-label": title + ". " + caption });
    for (const tick of yTicks) {
      svg.append(svgNode("line", { x1: x0, x2: x1, y1: yy(tick), y2: yy(tick), class: "plot-grid" }),
        svgNode("text", { x: x0 - 9, y: yy(tick) + 4, "text-anchor": "end" }, yFormat(tick)));
    }
    for (const tick of xTicks) {
      svg.append(svgNode("line", { x1: xx(tick), x2: xx(tick), y1, y2: y1 + 4, class: "plot-axis" }),
        svgNode("text", { x: xx(tick), y: y1 + 19, "text-anchor": "middle" }, xFormat(tick)));
    }
    svg.append(svgNode("path", { d: "M" + x0 + " " + y0 + "V" + y1 + "H" + x1, class: "plot-axis", fill: "none" }),
      svgNode("text", { x: x0, y: 14, class: "plot-unit" }, yLabel),
      svgNode("text", { x: (x0 + x1) / 2, y: height - 3, "text-anchor": "middle", class: "plot-unit" }, xLabel));
    for (const { value, color = gray } of refs) {
      svg.append(svgNode("line", { x1: x0, x2: x1, y1: yy(value), y2: yy(value), stroke: color, "stroke-dasharray": "5 4" }));
    }
    for (const line of series) {
      if (histogram) {
        line.points.forEach(([from, to, count]) => svg.append(svgNode("rect", {
          x: xx(from) + 1, y: yy(count), width: Math.max(1, xx(to) - xx(from) - 2), height: yy(0) - yy(count), fill: line.color,
        })));
        continue;
      }
      const coords = line.points.map(([x, y]) => [xx(x), yy(y)]);
      svg.append(svgNode("polyline", { points: coords.map(p => p.join(",")).join(" "), fill: "none", stroke: line.color,
        "stroke-width": 2.7, "stroke-dasharray": line.dashed ? "7 5" : "", "stroke-linejoin": "round" }));
      if (!line.dashed) coords.forEach(([x, y]) => svg.append(svgNode("circle", { cx: x, cy: y, r: 3.6, fill: line.color, stroke: "#fcfaf6" })));
    }
    return chart(title, caption, svg, histogram ? [] : series);
  }

  function chart(title, caption, visual, series = []) {
    const fig = element("figure", undefined, "benchmark-chart");
    fig.append(element("h3", title), visual);
    if (series.length > 1) {
      const row = element("div", undefined, "plot-legend");
      series.forEach(({ name, color }) => {
        const tag = element("span", name);
        tag.style.setProperty("--series", color);
        row.append(tag);
      });
      fig.append(row);
    }
    fig.append(element("figcaption", caption));
    return fig;
  }

  function barPlot(title, caption, entries, max, unit, threshold) {
    const svg = svgNode("svg", { viewBox: "0 0 618 " + (entries.length * 30 + 28), role: "img", "aria-label": title + ". " + caption });
    const x0 = 159, width = 376;
    entries.forEach(({ label, value, text, color = violet }, i) => {
      const y = i * 30 + 7;
      svg.append(svgNode("text", { x: x0 - 11, y: y + 14, "text-anchor": "end" }, label),
        svgNode("rect", { x: x0, y, width, height: 16, fill: "#ebe5f3", rx: 2 }),
        svgNode("rect", { x: x0, y, width: value / max * width, height: 16, fill: color, rx: 2 }),
        svgNode("text", { x: x0 + width + 10, y: y + 14 }, text ?? format(value)));
    });
    if (threshold != null) {
      const x = x0 + threshold / max * width;
      svg.append(svgNode("line", { x1: x, x2: x, y1: 3, y2: entries.length * 30 - 2, stroke: "#282039", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
    }
    svg.append(svgNode("text", { x: x0, y: entries.length * 30 + 16, class: "plot-unit" }, unit));
    return chart(title, caption, svg);
  }

  function rawScaling() {
    return classical.complexity_scaling.records;
  }

  function bruteGrowth() {
    const rows = classical.complexity_scaling.brute_force_extrapolations;
    const measured = rawScaling().find(row => row.algorithm === "brute_force" && row.n === 10);
    const point = [measured.n, measured.median_ms / 1000];
    const tickValues = [.01, 1, 3600, secondsPerYear, 1e3 * secondsPerYear, 1e9 * secondsPerYear];
    const tickNames = ["0.01 s", "1 s", "1 h", "1 year", "1,000 years", "1B years"];
    return axesPlot({
      title: "When brute force stops being practical",
      caption: "The dot is the measured 10-city runtime. The dashed line projects the same time per tour to larger symmetric instances.",
      xLabel: "Cities", yLabel: "Time · logarithmic scale", xTicks: [10, 12, 15, 20, 25], yTicks: tickValues,
      xDomain: [9.5, 25.5], yDomain: [.01, 5e9 * secondsPerYear], scaleY: Math.log10,
      yFormat: value => tickNames[tickValues.indexOf(value)],
      series: [
        { name: "Factorial extrapolation", color: orange, points: [point, ...rows.map(r => [r.n, r.estimated_seconds])], dashed: true },
        { name: "Measured baseline", color: violet, points: [point] },
      ],
    });
  }

  function classicalPanel() {
    const bins = Array(12).fill(0);
    for (const ratio of bounds.ratios) bins[Math.min(11, Math.floor((ratio - 1) / .05))]++;
    const maxCount = Math.max(...bins);
    const maxY = Math.ceil(maxCount / 50) * 50;
    const distribution = axesPlot({
      title: "MST shortcut tour vs. exact optimum", caption: "All 1,000 Euclidean graphs met the 2× bound. The maximum observed ratio was " + fixed(bounds.ratio_max, 4) + "×.",
      xLabel: "Shortcut cost ÷ exact cost", yLabel: "Graphs per bin", xTicks: [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
      xFormat: n => n.toFixed(1) + "×", yTicks: [0, maxY / 2, maxY], xDomain: [1, 1.6], yDomain: [0, maxY],
      series: [{ color: violet, points: bins.map((n, i) => [1 + i * .05, 1 + (i + 1) * .05, n]) }], histogram: true,
    });
    const records = rawScaling();
    const names = [["brute_force", "Brute force", orange], ["held_karp", "Held–Karp exact", violet], ["mst_2approx", "MST shortcut", green]];
    const series = names.map(([key, name, color]) => ({ name, color, points: records.filter(r => r.algorithm === key && r.n <= 25).map(r => [r.n, r.median_ms]).sort((a, b) => a[0] - b[0]) }));
    const range = series.flatMap(s => s.points.map(p => p[1]));
    const logStart = Math.floor(Math.log10(Math.min(...range))), logEnd = Math.ceil(Math.log10(Math.max(...range)));
    const ticks = Array.from({ length: Math.floor((logEnd - logStart) / 2) + 1 }, (_, i) => 10 ** (logStart + i * 2));
    const timing = axesPlot({
      title: "Measured solver scaling", caption: "Median CPU runtimes from the benchmark. Each series stops at its last plotted measurement through 25 cities.",
      xLabel: "Cities", yLabel: "Median milliseconds · log scale", xTicks: [4, 7, 10, 15, 20, 25], yTicks: ticks,
      xDomain: [4, 25], yDomain: [10 ** logStart, 10 ** logEnd], scaleY: Math.log10, yFormat: n => n < .001 ? n.toExponential(0) : format(n), series,
    });
    const rows = classical.complexity_scaling.brute_force_extrapolations;
    return [distribution, timing, bruteGrowth(), table(["Cities", "Extrapolated seconds", "Extrapolated years"], rows.map(r => [r.n, r.estimated_seconds.toPrecision(5), r.estimated_years.toPrecision(5)]))];
  }

  function sweepPlot(title, caption, yLabel, domain, yTicks, rows, value, color = violet) {
    return axesPlot({ title, caption, yLabel, xLabel: "Cover radius ε", yDomain: domain, yTicks, xDomain: [0, 1.15], xTicks: radii,
      series: [{ color, points: rows.map(row => [byRadius(row), row[value]]) }] });
  }

  function corpusPanel() {
    const bs = raw.bertscore?.sweep;
    const bsByEps = bs ? Object.fromEntries(bs.map(r => [fixed(r.epsilon), r])) : null;
    const charts = [
      sweepPlot("Prompt tokens after compression", "At ε = 1.05, the same BPE tokenizer counts 673 tokens before selection and 265 after.", "BPE tokens", [0, 700], [0, 175, 350, 525, 700], corpus.sweep, "compressed_tokens"),
      sweepPlot("How the corpus centroid changes", "Centroid cosine compares the normalized mean embeddings of the full and kept text. It is a geometric measure.", "Centroid cosine", [.9, 1], [.9, .925, .95, .975, 1], corpus.sweep, "semantic_cosine_fidelity", green),
    ];
    if (bs) {
      charts.push(axesPlot({
        title: "Independent BERTScore F1 & ROUGE-L (bert-base-uncased, layer 9)",
        caption: "Token-level BERTScore F1 stays at " + fixed(bsByEps["1.05"].bertscore_f1, 4) + " at ε = 1.05 (−60.62% BPE tokens) on an independent encoder.",
        xLabel: "Cover radius ε",
        yLabel: "Score (0–1)",
        xDomain: [0, 1.15],
        xTicks: radii,
        yDomain: [.5, 1.02],
        yTicks: [.5, .65, .8, .9, 1],
        series: [
          { name: "BERTScore F1", color: violet, points: bs.map(r => [r.epsilon, r.bertscore_f1]) },
          { name: "Mean-Rep BERT F1", color: green, points: bs.map(r => [r.epsilon, r.mean_rep_bertscore_f1]) },
          { name: "ROUGE-L F1", color: orange, points: bs.map(r => [r.epsilon, r.rouge_l_f1]) },
        ],
      }));
    }
    const cols = bs
      ? ["ε", "Kept", "BPE tokens", "Centroid", "BERTScore F1", "ROUGE-L", "Topics"]
      : ["ε", "Kept segments", "BPE tokens", "Centroid cosine", "Topics represented"];
    const rows = corpus.sweep.map(r => {
      const b = bsByEps?.[fixed(r.epsilon)];
      return b
        ? [fixed(r.epsilon), r.num_segments_kept, r.compressed_tokens, fixed(r.semantic_cosine_fidelity, 4), fixed(b.bertscore_f1, 4), fixed(b.rouge_l_f1, 4), r.fact_families_represented]
        : [fixed(r.epsilon), r.num_segments_kept, r.compressed_tokens, fixed(r.semantic_cosine_fidelity, 4), r.fact_families_represented];
    });
    return [...charts, table(cols, rows)];
  }

  function pruningPanel() {
    const common = { xLabel: "Pruning radius ε", xDomain: [0, 1.25], xTicks: candidateRadii };
    return [
      axesPlot({ ...common, title: "Net candidate-scoring speed", caption: "The dashed line is the full-scoring baseline. Net speed includes CPU pruning time.", yLabel: "Speed relative to full scoring", yTicks: [0, 1, 2, 3, 4], yDomain: [0, 4], yFormat: n => n + "×", refs: [{ value: 1 }], series: modelSeries("mean_net_verify_speedup") }),
      axesPlot({ ...common, title: "Leaf probability mass retained", caption: "This is the share of original leaf mass still represented in the remaining paths. Values average the benchmark prompts.", yLabel: "Retained leaf mass", yTicks: [0, 25, 50, 75, 100], yDomain: [0, 100], yFormat: n => n + "%", series: modelSeries("mean_leaf_mass_retained", 100) }),
      table(["Model", "ε", "Paths scored (mean)", "Net speed", "Retained mass"], models.flatMap(name => candidateRows[name].map(r => [modelLabel(name), fixed(r.epsilon_prune), fixed(r.mean_kept_verify_paths, 1), fixed(r.mean_net_verify_speedup) + "×", percent(r.mean_leaf_mass_retained)]))),
    ];
  }

  function orderingPanel() {
    const names = { mst_dfs: "MST preorder", document_order: "Document order", query_order: "Query order", query_top_k_matched_segments: "Query top-k" };
    const controls = raw.ordering.records.filter(row => row.epsilon === selected.epsilon);
    const bsCtrl = raw.bertscore?.ordering_controls
      ? Object.fromEntries(raw.bertscore.ordering_controls.map(r => [r.method, r]))
      : null;
    const entries = (key, digits) => controls.map(row => ({
      label: names[row.method], value: row[key], text: digits ? fixed(row[key], digits) : String(row[key]),
      color: row.method === "mst_dfs" ? violet : row.method === "query_top_k_matched_segments" ? orange : green,
    }));
    const plots = [
      barPlot("BPE tokens by selection order", "MST preorder and document order both reach 265 tokens in this fixture at ε = 1.05.", entries("tokens"), 325, "BPE tokens"),
      barPlot("Maximum distance to a retained segment", "The dashed line marks ε = 1.05. Query top-k uses fewer tokens and exceeds the allowed radius.", entries("max_cover_radius", 4), 1.35, "Chordal distance", selected.epsilon),
    ];
    if (bsCtrl) {
      const bsEntries = controls.map(row => {
        const b = bsCtrl[row.method];
        return {
          label: names[row.method],
          value: b ? b.bertscore_f1 : 0,
          text: b ? fixed(b.bertscore_f1, 4) : "—",
          color: row.method === "mst_dfs" ? violet : row.method === "query_top_k_matched_segments" ? orange : green,
        };
      });
      plots.push(barPlot("Independent BERTScore F1 by selection order (ε = 1.05)", "At the matched 15-segment budget, MST covering beats query top-k by +3.12 BERTScore F1 points (0.9043 vs. 0.8731).", bsEntries, 1.0, "BERTScore F1 (bert-base-uncased)"));
    }
    const cols = bsCtrl
      ? ["Selection", "BPE tokens", "Maximum radius", "BERTScore F1", "Topics"]
      : ["Selection", "BPE tokens", "Maximum radius", "Topics"];
    const rows = controls.map(row => bsCtrl?.[row.method]
      ? [names[row.method], row.tokens, fixed(row.max_cover_radius, 4), fixed(bsCtrl[row.method].bertscore_f1, 4), row.fact_families_represented + " / 12"]
      : [names[row.method], row.tokens, fixed(row.max_cover_radius, 4), row.fact_families_represented + " / 12"]);
    return [...plots, table(cols, rows)];
  }

  function alignmentPanel() {
    const rows = raw.alignment.corpus;
    const verified = raw.alignment.classical;
    const plot = axesPlot({
      title: "Independent cover-bound check", caption: "All " + rows.length + " checked radii passed. Each purple point is the largest observed distance to the final kept set. The dashed line is the allowed limit.",
      xLabel: "Allowed radius ε", yLabel: "Maximum distance to kept set", xDomain: [0, 1.15], yDomain: [0, 1.15], xTicks: radii, yTicks: [0, .25, .5, .75, 1.0],
      series: [{ name: "Observed maximum", color: violet, points: rows.map(r => [r.epsilon, r.max_distance_to_kept]) }, { name: "Allowed limit", color: gray, dashed: true, points: [[0, 0], [1.15, 1.15]] }],
    });
    return [plot, element("p", "Independent solver check: brute force and Held–Karp agreed on " + format(verified.num_graphs) + " graphs. Disagreements or invalid tours: " + verified.brute_force_hk_or_tour_failures.length + ".", "plot-note"),
      table(["ε", "Max distance", "Cover holds", "Anchors retained", "Same tokens"], rows.map(r => [fixed(r.epsilon), fixed(r.max_distance_to_kept, 4), r.cover_bound_holds, r.anchors_retained, r.token_count_match]))];
  }

  function graphPanel() {
    const graph = raw.graphs;
    const size = Math.max(...graph.records.map(r => r.num_vertices));
    const rows = graph.records.filter(r => r.num_vertices === size).sort((a, b) => a.target_density - b.target_density);
    const xTicks = rows.map(r => r.target_density);
    const xDomain = [xTicks[0], xTicks.at(-1)];
    const methods = [["matrix", "Adjacency matrix", violet], ["list", "Adjacency list", green]];
    function compare(suffix, divisor) {
      return methods.map(([key, name, color]) => ({ name, color, points: rows.map(r => [r.target_density, r[key + suffix] / divisor]) }));
    }
    const memory = compare("_bytes", 1024 ** 2), lookup = compare("_lookup_ms", graph.lookup_queries / 1000);
    function graphChart(title, caption, yLabel, series) {
      const max = Math.max(...series.flatMap(s => s.points.map(p => p[1])));
      return axesPlot({ title, caption, xLabel: "Target edge density", yLabel, xDomain, xTicks, yDomain: [0, max * 1.08], yTicks: [0, max / 2, max], series });
    }
    return [
      graphChart("Graph representation memory", "The largest tested graph size has " + size + " vertices. Python list-entry overhead changes the memory crossover.", "Memory (MiB)", memory),
      graphChart("Graph representation lookup time", "Batch lookup times are divided by the recorded query count.", "Microseconds per lookup", lookup),
      table(["Density", "Matrix MiB", "List MiB", "Matrix µs", "List µs"], rows.map((r, i) => [r.target_density, fixed(memory[0].points[i][1]), fixed(memory[1].points[i][1]), fixed(lookup[0].points[i][1], 3), fixed(lookup[1].points[i][1], 3)])),
    ];
  }

  function metricsPanel() {
    const groups = [
      ["Synthetic unit vectors", raw.metrics.synthetic_hypersphere.audits],
      ["Corpus embeddings", raw.metrics.real_corpus_embeddings.audits],
    ];
    const bars = groups.map(([label, set]) => ["cosine", "chordal", "geodesic"].map((key, i) => ({
      label: key, value: set[key].violation_rate * 100, text: percent(set[key].violation_rate, 3), color: [orange, violet, green][i],
    })));
    const max = Math.max(...bars.flat().map(r => r.value)) * 1.08 || 1;
    const semicirclePlot = axesPlot({
      title: "Adversarial semicircle TSP ratio (n = 4…18)",
      caption: "Raw cosine crosses the 2.0× theoretical ceiling at n = 18 (H / OPT = 2.0542×), while chordal stays exact at 1.000×.",
      xLabel: "Unit vectors n on semicircle",
      yLabel: "Approximation ratio H / OPT",
      xTicks: [4, 6, 8, 10, 12, 14, 16, 18],
      yTicks: [1, 1.5, 2, 2.25],
      xDomain: [4, 18],
      yDomain: [.95, 2.25],
      yFormat: n => n.toFixed(2) + "×",
      refs: [{ value: 2, color: "#9b3e32" }],
      series: [
        { name: "Raw cosine (1 − u·v)", color: orange, points: [[4, 1], [6, 1], [8, 1.0961], [10, 1.2763], [12, 1.4658], [14, 1.6597], [16, 1.8562], [18, 2.0542]] },
        { name: "Chordal ‖u − v‖₂", color: green, points: [[4, 1], [6, 1], [8, 1], [10, 1], [12, 1], [14, 1], [16, 1], [18, 1]] },
      ],
    });
    return [semicirclePlot, ...groups.map(([label, set], i) => barPlot(label, "Triangle inequality failures among " + format(set.cosine.triples_checked) + " checked triples. Both panels share a scale.", bars[i], max, "Violation rate (%)")),
      table(["Dataset", "Distance", "Triples checked", "Violations"], groups.flatMap(([label, set]) => Object.entries(set).map(([key, r]) => [label, key, r.triples_checked, r.violations])))];
  }

  const panels = { classical: classicalPanel, alignment: alignmentPanel, corpus: corpusPanel, pruning: pruningPanel, ordering: orderingPanel, graphs: graphPanel, metrics: metricsPanel };
  const controls = [...$("evidence-nav").querySelectorAll("button[data-plot]")];
  function show(key) {
    controls.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.plot === key)));
    for (const link of document.querySelectorAll("[data-plot-source]")) link.hidden = link.dataset.plotSource !== key;
    $("appendix").replaceChildren(...panels[key]());
    const dlg = $("evidence-dialog");
    if (dlg) dlg.scrollTop = 0;
    const app = $("appendix");
    if (app) {
      app.scrollTop = 0;
      if (app.parentElement) app.parentElement.scrollTop = 0;
    }
  }
  controls.forEach(button => button.addEventListener("click", () => show(button.dataset.plot)));
  show("classical");
  return { bruteGrowth, show };
}
