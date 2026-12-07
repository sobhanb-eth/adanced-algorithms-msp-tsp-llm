function dist2D(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return Math.hypot(dx, dy);
}

function computePrimMST(pts) {
  const n = pts.length;
  const inMST = new Array(n).fill(false);
  const minEdge = new Array(n).fill(Infinity);
  const parent = new Array(n).fill(-1);
  minEdge[0] = 0;

  const edges = [];
  const adj = Array.from({ length: n }, () => []);
  let totalCost = 0;

  for (let step = 0; step < n; step++) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      if (!inMST[i] && minEdge[i] < best) {
        best = minEdge[i];
        u = i;
      }
    }
    if (u === -1) break;
    inMST[u] = true;
    if (parent[u] !== -1) {
      edges.push([parent[u], u, best]);
      adj[parent[u]].push([u, best]);
      adj[u].push([parent[u], best]);
      totalCost += best;
    }
    for (let v = 0; v < n; v++) {
      if (!inMST[v]) {
        const d = dist2D(pts[u], pts[v]);
        if (d < minEdge[v]) {
          minEdge[v] = d;
          parent[v] = u;
        }
      }
    }
  }
  // Match the backend’s ascending-vertex preorder.
  for (const list of adj) list.sort((a, b) => a[0] - b[0]);
  return { edges, adj, cost: totalCost };
}

function computeApproxTour(pts, adj) {
  const n = pts.length;
  const visited = new Array(n).fill(false);
  const tour = [];
  function dfs(u) {
    visited[u] = true;
    tour.push(u);
    for (const [v] of adj[u]) {
      if (!visited[v]) dfs(v);
    }
  }
  dfs(0);
  let cost = 0;
  for (let i = 0; i < n; i++) {
    cost += dist2D(pts[tour[i]], pts[tour[(i + 1) % n]]);
  }
  return { tour, cost };
}

function computeHeldKarpOPT(pts) {
  const n = pts.length;
  if (n <= 1) return { tour: [0], cost: 0 };
  const D = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => dist2D(pts[i], pts[j]))
  );
  const size = 1 << n;
  const dp = new Float64Array(size * n).fill(Infinity);
  const prev = new Int8Array(size * n).fill(-1);
  dp[1 * n + 0] = 0;

  for (let mask = 1; mask < size; mask += 2) {
    for (let u = 0; u < n; u++) {
      const cur = dp[mask * n + u];
      if (!Number.isFinite(cur)) continue;
      for (let v = 1; v < n; v++) {
        if (mask & (1 << v)) continue;
        const nmask = mask | (1 << v);
        const cand = cur + D[u][v];
        const idx = nmask * n + v;
        if (cand < dp[idx]) {
          dp[idx] = cand;
          prev[idx] = u;
        }
      }
    }
  }

  const full = size - 1;
  let bestCost = Infinity;
  let last = 0;
  for (let u = 1; u < n; u++) {
    const cand = dp[full * n + u] + D[u][0];
    if (cand < bestCost) {
      bestCost = cand;
      last = u;
    }
  }

  const tour = new Array(n);
  let mask = full;
  let cur = last;
  for (let i = n - 1; i >= 1; i--) {
    tour[i] = cur;
    const p = prev[mask * n + cur];
    mask ^= (1 << cur);
    cur = p;
  }
  tour[0] = 0;
  return { tour, cost: bestCost };
}

/* The talk and the benchmark replay share one set of chapter states. */
function getRecordedDefenseTree(raw, modelName, epsilon) {
  const prompt = raw?.models?.[modelName]?.prompt_runs?.[0];
  if (!prompt) return null;
  if (epsilon === 0) {
    const source = prompt.viz_tree || Object.values(prompt.viz_trees_by_epsilon || {})[0];
    return source ? {
      nodes: source.nodes.map(node => ({ ...node, pruned: false, merged_into: null })),
      per_depth_mst_edges: source.per_depth_mst_edges || {},
    } : null;
  }
  return prompt.viz_trees_by_epsilon?.[epsilon.toFixed(2)] || null;
}

function metricExample(degrees, metric) {
  const radians = degrees * Math.PI / 180;
  const distance = angle => metric === "cosine" ? 2 * Math.sin(angle / 2) ** 2 : 2 * Math.sin(angle / 2);
  const hops = 2 * distance(radians);
  const direct = distance(2 * radians);
  return { hops, direct, satisfies: direct <= hops + 1e-12 };
}

function semicircleBreakdown(n, metric) {
  const exactCosineOpt = {
    4: 3.5, 6: 2.954915, 8: 2.457054, 10: 1.992259,
    12: 1.668478, 14: 1.432631, 16: 1.254090, 18: 1.114502,
  };
  const step = Math.PI / (n - 1);
  const pts = Array.from({ length: n }, (_, i) => [Math.cos(i * step), Math.sin(i * step)]);
  const dist = (a, b) => metric === "cosine"
    ? Math.max(0, 1 - (a[0] * b[0] + a[1] * b[1]))
    : Math.hypot(a[0] - b[0], a[1] - b[1]);
  const mst = (n - 1) * dist(pts[0], pts[1]);
  const approx = mst + dist(pts[n - 1], pts[0]);
  const zigZag = [];
  for (let i = 0; i < n; i += 2) zigZag.push(i);
  for (let i = (n % 2 === 0 ? n - 1 : n - 2); i >= 1; i -= 2) zigZag.push(i);
  const optTour = metric === "cosine" && n >= 8 ? zigZag : Array.from({ length: n }, (_, i) => i);
  const zigCost = optTour.reduce((sum, u, i) => sum + dist(pts[u], pts[optTour[(i + 1) % n]]), 0);
  const opt = metric === "cosine" ? (exactCosineOpt[n] ?? zigCost) : approx;
  const ratioMst = approx / mst;
  const ratioOpt = approx / opt;
  return {
    n, metric, pts, mst, approx, opt, ratioMst, ratioOpt,
    breaksMst: approx > 2 * mst + 1e-9,
    breaksOpt: approx > 2 * opt + 1e-9,
    optTour,
  };
}

function recordedCandidateRows(model) {
  const prompts = model.prompt_runs;
  const mean = field => prompts.reduce((sum, row) => sum + row[field], 0) / prompts.length;
  const paths = mean("full_verify_paths");
  const time = mean("verify_full_ms");
  return [{
    epsilon_prune: 0, mean_leaf_mass_retained: 1, mean_net_verify_speedup: 1,
    mean_kept_verify_paths: paths, mean_full_verify_paths: paths, mean_verify_full_ms: time,
    mean_verify_pruned_ms: time, mean_mst_overhead_ms: 0,
  }, ...model.aggregate_by_epsilon];
}

(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const raw = window.TSP_REFERENCE_SNAPSHOT;
  if (!raw?.lesson) {
    $("visual-area").textContent = "Benchmark data could not load. Keep the files in viz together and reopen this page.";
    return;
  }

  const chapters = ["intro", "tour", "distance", "corpus", "pruning", "evidence", "story"];
  const chapterLinks = [...document.querySelectorAll(".chapters a")];
  const colors = {
    purple: "#573d9c", green: "#137b66", red: "#ad4938", gold: "#a36710",
    amber: "#c45814", slate: "#3b3556", blue: "#285ea2", faint: "#a7a0b2", grid: "#b1a4c0", ink: "#343048",
  };
  const study = raw.corpus;
  const operating = study.recommended_operating_point;
  const classical = raw.classical.bound_verification;
  const pruning = raw.pruning;
  const models = Object.keys(pruning.models);
  const candidateRows = Object.fromEntries(models.map(key => [key, recordedCandidateRows(pruning.models[key])]));
  const modelLabel = key => key === "openai-community/gpt2" ? "GPT-2" : "Qwen 0.5B";
  const fixed = (value, digits = 2) => Number(value).toFixed(digits);
  const percent = (value, digits = 1) => fixed(value * 100, digits) + "%";
  const radio = name => document.querySelector('input[name="' + name + '"]:checked').value;
  const diagram = $("diagram");
  const reportCoords = raw.scene.classical_sample_graph.coords.map(p => [...p]);
  let activeCoords = reportCoords.map(p => [...p]);
  let activeTree, activeTour, activeOpt, isCustomGraph = false;
  function loadGraph(coords, custom) {
    activeCoords = coords.map(p => [...p]);
    activeTree = computePrimMST(activeCoords);
    activeTour = computeApproxTour(activeCoords, activeTree.adj);
    activeOpt = computeHeldKarpOPT(activeCoords);
    isCustomGraph = custom;
    $("reset-cities").hidden = !custom;
  }
  loadGraph(reportCoords, false);
  let current = 0;
  const stage = createGraphStage($("scene"));

  $("prune-radius").max = candidateRows[models[0]].length - 1;
  $("prune-radius").value = candidateRows[models[0]].findIndex(row => row.epsilon_prune === .9);

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function figure(title, source, caption, legend, measurements, chart = false) {
    $("figure-title").textContent = title;
    $("figure-source").textContent = source;
    $("caption").textContent = caption;
    $("legend").replaceChildren(...legend.map(([name, color, line]) => {
      const entry = element("span", undefined, line ? "line" : "");
      const dot = element("i");
      dot.setAttribute("aria-hidden", "true");
      dot.style.setProperty("--dot", color);
      entry.append(dot, document.createTextNode(name));
      return entry;
    }));
    $("measurements").replaceChildren(...measurements.map(([value, label]) => {
      const cell = element("div", undefined, "measurement");
      cell.append(element("strong", value), element("span", label));
      return cell;
    }));
    $("scene").hidden = chart;
    diagram.hidden = !chart;
  }

  function wire(from, to, color, width, alpha, dashed = false) {
    return { from, to, color, width, alpha, dashed };
  }

  function grid2D(span = 1.28) {
    const lines = [];
    for (let i = 0; i <= 4; i++) {
      const v = -span + (2 * span * i) / 4;
      lines.push({ points: [[v, -span, 0], [v, span, 0]], color: colors.grid, alpha: .20 });
      lines.push({ points: [[-span, v, 0], [span, v, 0]], color: colors.grid, alpha: .20 });
    }
    return lines;
  }

  function randomEuclideanPoints(count = 10) {
    const pts = [];
    let guard = 0;
    while (pts.length < count && guard < 2000) {
      guard++;
      const x = 7 + Math.random() * 86;
      const y = 7 + Math.random() * 86;
      if (pts.every(([px, py]) => Math.hypot(px - x, py - y) >= 13)) pts.push([x, y]);
    }
    while (pts.length < count) pts.push([8 + Math.random() * 84, 8 + Math.random() * 84]);
    return pts;
  }

  function cities(reset, animate = false) {
    const intro = chapters[current] === "intro";
    const step = intro ? "intro" : radio("tour-step");
    $("tour-actions").hidden = intro || step === "scaling";
    if (step === "scaling") {
      const extrapolated = raw.classical.complexity_scaling.brute_force_extrapolations.at(-1);
      const baseline = raw.classical.complexity_scaling.records.find(row => row.algorithm === "brute_force" && row.n === 10);
      diagram.replaceChildren(evidencePlots.bruteGrowth());
      diagram.classList.add("scaling-panel");
      figure("Why approximate TSP?", "(n − 1)! / 2 symmetric tours", "The 10-city baseline took " + fixed(baseline.median_ms, 1) + " ms. The dashed line projects the same time per tour.", [],
        [[fixed(extrapolated.estimated_years / 1e9) + " billion years", "brute-force estimate at 25 cities"],
         [fixed(classical.ratio_max, 4) + "×", "largest shortcut / exact ratio in 1,000 tests"]], true);
      $("tour-result").textContent = "Step through Complete graph → Prim MST → Shortcut tour to compare live with exact Held–Karp OPT.";
      return;
    }
    diagram.classList.remove("scaling-panel");
    const isTour = step === "tour" || step === "intro";
    const isTree = step === "tree";
    const showOpt = intro || $("show-opt").checked;
    const scale = 2.55 / 100;
    const nodes = activeCoords.map(([x, y], id) => ({
      id, x: (x - 50) * scale, y: (y - 50) * scale, z: 0,
      radius: id === 0 ? .086 : .064,
      color: id === 0 ? colors.gold : colors.purple,
      label: String(id),
      emphasis: id === 0,
    }));
    const edgeKey = (u, v) => Math.min(u, v) + "-" + Math.max(u, v);
    const mstKeys = new Set(activeTree.edges.map(([u, v]) => edgeKey(u, v)));
    const treeLinks = activeTree.edges.map(([u, v]) => wire(u, v, colors.purple, isTour ? .012 : .020, isTour ? .26 : 1));
    const completeLinks = [];
    if (step === "points") {
      for (let i = 0; i < activeCoords.length; i++) {
        for (let j = i + 1; j < activeCoords.length; j++) {
          completeLinks.push(wire(i, j, colors.grid, .005, .18));
        }
      }
    }
    const optLinks = showOpt && isTour
      ? activeOpt.tour.map((id, i, tour) => wire(id, tour[(i + 1) % tour.length], colors.slate, .014, .88, true))
      : [];
    let shortcutCount = 0;
    const tourLinks = activeTour.tour.map((id, i, tour) => {
      const next = tour[(i + 1) % tour.length];
      const inMst = mstKeys.has(edgeKey(id, next));
      if (!inMst) shortcutCount++;
      return wire(id, next, inMst ? colors.green : colors.amber, inMst ? .021 : .024);
    });
    const links = isTour ? [...treeLinks, ...optLinks, ...tourLinks] : isTree ? treeLinks : completeLinks;
    const ratio = activeTour.cost / activeOpt.cost;
    const measurements = intro
      ? [[fixed(activeTree.cost), "Prim MST weight"], [fixed(activeOpt.cost), "exact Held–Karp OPT"], [fixed(ratio) + "×", "2-approx ratio (≤ 2×)"]]
      : isTour
        ? [[fixed(activeTour.cost), "shortcut tour H"], [fixed(activeOpt.cost), "exact OPT"], [fixed(ratio) + "×", "H / OPT (≤ 2×)"], [fixed(activeTree.cost), "Prim MST T"]]
        : isTree
          ? [[fixed(activeTree.cost), "Prim MST weight"], [String(activeTree.edges.length), "selected edges"], [fixed(activeOpt.cost), "exact OPT (≥ MST)"]]
          : [[String(nodes.length), "Euclidean cities"], [String(nodes.length * (nodes.length - 1) / 2), "complete-graph edges"], ["1:1", "true Euclidean scale"]];
    const legend = isTour
      ? [["Tree edge in tour", colors.green, true], ["Shortcut hop", colors.amber, true], ...(showOpt ? [["Exact OPT (dashed)", colors.slate, true]] : []), ["Prim MST", colors.purple, true]]
      : isTree
        ? [["Prim MST edge", colors.purple, true], ["Root vertex 0", colors.gold]]
        : [["Complete graph K₁₀", colors.grid, true], ["Root vertex 0", colors.gold]];
    const sourceLabel = isCustomGraph ? "Live random 10-city graph · 1:1 scale" : "Report Fig. 2a reference graph · 1:1 scale";
    const figTitle = intro ? "Metric TSP & Prim’s MST on 10 cities"
      : isTour ? "MST preorder shortcut tour vs. exact OPT"
      : isTree ? "Prim’s minimum spanning tree (O(V²))"
      : "Complete weighted Euclidean graph K₁₀";
    const caption = isTour
      ? "1:1 true Euclidean proportions. Orange edges are triangle-inequality shortcuts skipping repeated MST vertices."
      : isTree
        ? "1:1 true Euclidean proportions. Prim adds the lightest cut edge at each step without forming cycles."
        : "1:1 true Euclidean proportions. All 45 pairwise distances satisfy the triangle inequality.";
    figure(figTitle, sourceLabel, caption, legend, measurements);
    stage.setFrame({
      nodes, links, guides: grid2D(1.28), flat: true, width: 3.15, height: 3.0,
    }, { reset, animate, startAt: isTour ? treeLinks.length + optLinks.length : 0 });
    $("tour-result").textContent = isTour
      ? fixed(activeTree.cost) + " (MST) ≤ " + fixed(activeOpt.cost) + " (OPT) ≤ " + fixed(activeTour.cost) + " (Tour) ≤ " + fixed(2 * activeTree.cost) + " (2·MST). " + shortcutCount + " shortcut hops."
      : isTree
        ? "Prim’s MST connects all " + nodes.length + " cities in " + activeTree.edges.length + " edges with total weight " + fixed(activeTree.cost) + " ≤ OPT (" + fixed(activeOpt.cost) + ")."
        : "Every pair of cities has a direct Euclidean edge. Toggle Random 10 cities to test a fresh graph live.";
  }

  function sphereGuides(radius) {
    const circle = fn => Array.from({ length: 65 }, (_, i) => fn(i / 64 * Math.PI * 2));
    const guides = [];
    for (const latitude of [-60, -30, 0, 30, 60]) {
      const a = latitude * Math.PI / 180, r = radius * Math.cos(a);
      guides.push({ points: circle(t => [r * Math.cos(t), radius * Math.sin(a), r * Math.sin(t)]), color: colors.grid, alpha: .44 });
    }
    for (let i = 0; i < 6; i++) {
      const a = i * Math.PI / 6;
      guides.push({ points: circle(t => [radius * Math.sin(t) * Math.cos(a), radius * Math.cos(t), radius * Math.sin(t) * Math.sin(a)]), color: colors.grid, alpha: .44 });
    }
    return guides;
  }

  const metricRadius = 1.26;
  const metricOrigin = -.50;

  function metricArc(radius, start, end, color, alpha) {
    const points = Array.from({ length: 41 }, (_, i) => {
      const angle = start + (end - start) * i / 40;
      return [radius * Math.sin(angle), metricOrigin + radius * Math.cos(angle), 0];
    });
    return { points, color, alpha };
  }

  function costComparison(active, samples, animate) {
    const box = $("metric-comparison");
    const scale = Math.max(...samples.flatMap(([, sample]) => [sample.direct, sample.hops])) * 1.08;
    box.replaceChildren(...samples.map(([metric, sample]) => {
      const panel = element("section", undefined, "metric-card");
      panel.dataset.active = String(metric === active);
      panel.dataset.tone = sample.satisfies ? "success" : "failure";
      const equal = Math.abs(sample.direct - sample.hops) < 1e-12;
      const comparison = equal ? "=" : sample.satisfies ? "<" : ">";
      const name = metric === "cosine" ? "Cosine dissimilarity" : "Chordal distance";
      const title = element("h3", name);
      const verdict = element("strong", equal ? "Equal cost" : sample.satisfies ? "Shortcut works" : "Shortcut fails", "metric-verdict");
      const header = element("div", undefined, "metric-card-header");
      header.append(title, verdict);
      panel.append(header);
      for (const [label, value, style] of [["Direct A → C", sample.direct, "direct"], ["Via B", sample.hops, "hops"]]) {
        const row = element("div", undefined, "metric-cost-row");
        const track = element("div", undefined, "metric-track");
        const fill = element("i", undefined, "metric-fill " + style);
        track.setAttribute("aria-hidden", "true");
        fill.style.width = value / scale * 100 + "%";
        track.append(fill);
        row.append(element("span", label), track, element("b", fixed(value, 3)));
        panel.append(row);
      }
      panel.append(element("p", fixed(sample.direct, 3) + " " + comparison + " " + fixed(sample.hops, 3), "metric-inequality"));
      return panel;
    }));
    if (animate && window.gsap && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      window.gsap.from(box.querySelector('[data-active="true"] .direct'), { scaleX: .06, duration: .62, ease: "power2.out" });
    }
  }

  function semicircleComparison(active, results, animate) {
    const box = $("metric-comparison");
    const scaleMst = Math.max(...results.map(([, r]) => r.ratioMst), 2.2) * 1.08;
    const scaleOpt = Math.max(...results.map(([, r]) => r.ratioOpt), 2.2) * 1.08;
    box.replaceChildren(...results.map(([metric, r]) => {
      const panel = element("section", undefined, "metric-card");
      panel.dataset.active = String(metric === active);
      panel.dataset.tone = r.breaksOpt || r.breaksMst ? "failure" : "success";
      const name = metric === "cosine" ? "Cosine dissimilarity" : "Chordal distance";
      const verdictText = r.breaksOpt
        ? "2× bound FAILS (" + fixed(r.ratioOpt, 3) + "×)"
        : r.breaksMst ? "H ≤ 2T FAILS (" + fixed(r.ratioMst, 2) + "×)" : "Exact OPT (1.000×)";
      const header = element("div", undefined, "metric-card-header");
      header.append(element("h3", name), element("strong", verdictText, "metric-verdict"));
      panel.append(header);
      for (const [label, value, maxVal, style] of [
        ["H / T (≤ 2)", r.ratioMst, scaleMst, "direct"],
        ["H / OPT (≤ 2)", r.ratioOpt, scaleOpt, r.breaksOpt ? "direct" : "hops"],
      ]) {
        const row = element("div", undefined, "metric-cost-row");
        const track = element("div", undefined, "metric-track");
        const fill = element("i", undefined, "metric-fill " + style);
        track.setAttribute("aria-hidden", "true");
        fill.style.width = Math.min(100, value / maxVal * 100) + "%";
        track.append(fill);
        row.append(element("span", label), track, element("b", fixed(value, 3) + "×"));
        panel.append(row);
      }
      panel.append(element("p", "T = " + fixed(r.mst, 3) + " · OPT = " + fixed(r.opt, 3) + " · H = " + fixed(r.approx, 3), "metric-inequality"));
      return panel;
    }));
    if (animate && window.gsap && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      window.gsap.from(box.querySelector('[data-active="true"] .direct'), { scaleX: .06, duration: .55, ease: "power2.out" });
    }
  }

  function distance(reset, animate = false) {
    const mode = radio("distance-mode");
    const metric = radio("metric");
    const isCosine = metric === "cosine";
    $("angle-control").hidden = mode !== "triangle";
    $("semicircle-control").hidden = mode !== "semicircle";
    $("cosine-formula").toggleAttribute("hidden", !isCosine);
    $("chordal-formula").toggleAttribute("hidden", isCosine);
    $("figure").dataset.metric = metric;
    $("metric-comparison").hidden = false;

    if (mode === "semicircle") {
      const n = Number($("semicircle-n").value);
      $("semicircle-n-value").textContent = String(n);
      $("semicircle-n").setAttribute("aria-valuetext", n + " vectors on semicircle");
      const results = ["cosine", "chordal"].map(name => [name, semicircleBreakdown(n, name)]);
      const activeRes = results.find(([name]) => name === metric)[1];
      semicircleComparison(metric, results, animate);
      const r = 1.28, cy = -.52;
      const nodes = activeRes.pts.map(([ux, uy], id) => ({
        id, x: -r * ux, y: cy + r * uy, z: 0,
        radius: id === 0 || id === n - 1 ? .068 : .046,
        color: id === 0 || id === n - 1 ? colors.gold : colors.purple,
        label: id === 0 ? "0°" : id === n - 1 ? "180°" : id === Math.floor(n / 2) ? "90°" : "",
        labelPosition: "above",
      }));
      const mstLinks = Array.from({ length: n - 1 }, (_, i) => wire(i, i + 1, colors.purple, .010, .68));
      const closeLink = wire(n - 1, 0, isCosine ? colors.red : colors.green, .028);
      const optLinks = [];
      const optGuides = [];
      if (isCosine && n >= 8) {
        const innerR = r * .86;
        const optPts = activeRes.optTour.map(id => {
          const [ux, uy] = activeRes.pts[id];
          const rad = id === 0 || id === n - 1 ? r : innerR;
          return [-rad * ux, cy + rad * uy, .05];
        });
        optPts.push(optPts[0]);
        for (let i = 0; i < n; i++) {
          const a = optPts[i], b = optPts[i + 1];
          const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, .05];
          const q1 = [a[0] + (b[0] - a[0]) * .38, a[1] + (b[1] - a[1]) * .38, .05];
          const q2 = [a[0] + (b[0] - a[0]) * .62, a[1] + (b[1] - a[1]) * .62, .05];
          optGuides.push({ points: [a, q1], color: colors.blue, alpha: .95 });
          optGuides.push({ points: [q2, b], color: colors.blue, alpha: .95 });
        }
        for (let i = 0; i < n; i++) {
          const link = wire(activeRes.optTour[i], activeRes.optTour[(i + 1) % n], colors.blue, .014, .92, true);
          link.dashLen = .045;
          link.gapLen = .035;
          link.zOffset = .06;
          optLinks.push(link);
        }
      }
      const guides = [metricArc(r, -Math.PI / 2, Math.PI / 2, colors.grid, .48), ...optGuides];
      const labels = [
        { x: 0, y: cy - .16, z: 0, kind: "edge", label: (isCosine ? "closing jump = 2.00" : "closing chord = 2.00") },
        ...(optLinks.length ? [{ x: 0, y: cy + r * .62, z: 0, kind: "edge", label: "zig-zag OPT = " + fixed(activeRes.opt, 3) + " (skips diameter)" }] : []),
      ];
      const legend = [
        ["Prim MST path", colors.purple, true],
        [isCosine ? "Cosine closing jump" : "Chordal closing edge", isCosine ? colors.red : colors.green, true],
        ...(optLinks.length ? [["Exact zig-zag OPT (dashed)", colors.blue, true]] : []),
      ];
      $("metric-result").textContent = isCosine
        ? (activeRes.breaksOpt
          ? "At n = " + n + ", raw cosine breaks H ≤ 2·OPT itself (" + fixed(activeRes.ratioOpt, 4) + "× > 2.0): the zig-zag OPT avoids the 2.0 diameter jump."
          : "At n = " + n + ", H / T = " + fixed(activeRes.ratioMst, 2) + "× already breaks H ≤ 2T. Push n to 18 to break H ≤ 2·OPT.")
        : "Chordal distance restores the triangle inequality: at n = " + n + ", H / OPT = 1.000× (exact optimum).";
      figure(
        isCosine ? "Adversarial semicircle: raw cosine breaks 2-approx" : "Adversarial semicircle: chordal stays optimal",
        "Report Fig. 5 · n = " + n + " unit vectors",
        "MST walks the arc; DFS preorder jumps 180° → 0° (cost 2.0). Under cosine, zig-zag OPT bypasses that jump.",
        legend, []
      );
      stage.setFrame({ nodes, links: [...mstLinks, ...optLinks, closeLink], guides, labels, flat: true, height: 2.45, width: 3.25 },
        { reset, animate, startAt: mstLinks.length + optLinks.length });
      return;
    }

    const degrees = Number($("angle").value);
    const theta = degrees * Math.PI / 180;
    const radius = metricRadius;
    const tipY = metricOrigin + radius;
    const projectionY = metricOrigin + radius * Math.cos(theta);
    const nodes = [-1, 0, 1].map((side, id) => ({
      id, x: side * radius * Math.sin(theta), y: side ? projectionY : tipY, z: 0,
      radius: .075, color: colors.purple, label: "ABC"[id], labelPosition: "above",
    }));
    const examples = ["cosine", "chordal"].map(name => [name, metricExample(degrees, name)]);
    $("angle-value").textContent = degrees + "°";
    $("angle").setAttribute("aria-valuetext", degrees + " degrees");
    $("metric-result").textContent = isCosine
      ? "The dot product gives cos θ. Direct A → C costs more than A → B → C."
      : "Chordal uses straight Euclidean chords, so direct A → C ≤ A → B + B → C.";
    costComparison(metric, examples, animate);

    const guides = [metricArc(radius, -Math.PI / 2, Math.PI / 2, colors.grid, .52)];
    let links;
    if (isCosine) {
      const origin = "origin", projection = "projection";
      nodes.push({ id: origin, x: 0, y: metricOrigin, z: 0, color: colors.grid, radius: .045, label: "O" },
        { id: projection, x: 0, y: projectionY, z: 0, color: "#a75b1a", radius: .028, alpha: degrees === 90 ? 0 : .95 });
      guides.push(metricArc(radius * .36, -theta, -.023, colors.purple, 1),
        metricArc(radius * .36, .023, theta, colors.purple, 1),
        metricArc(radius * .61, -theta, theta, "#a75b1a", .72));
      links = [wire(origin, 0, "#776a7e", .010, .53), wire(origin, 1, "#776a7e", .010, .53),
        wire(origin, 2, "#776a7e", .010, .53), wire(0, projection, colors.purple, .010, .63),
        wire(0, 2, colors.red, .013, .48, true), wire(projection, 1, "#a75b1a", .023)];
      figure("Cosine scores the angle between vectors", degrees + "° per hop · " + (degrees * 2) + "° direct",
        "The orange gap is 1 − cos θ for A → B. The dashed red line marks the direct A → C shortcut that fails.",
        [], []);
    } else {
      links = [wire(0, 1, colors.purple, .025), wire(1, 2, colors.purple, .025), wire(0, 2, colors.green, .028)];
      figure("Chordal distance measures straight lines", "Same three vector tips",
        "The green chord is the direct route. Its length is at most the total length of the two purple chords.",
        [], []);
    }
    const labels = isCosine ? [{ x: .24, y: (tipY + projectionY) / 2 - .10, z: 0, kind: "edge", label: "1 − cos θ" }] : [];
    stage.setFrame({ nodes, links, guides, labels, flat: true, height: 2.49, width: 3.20 },
      { reset, animate, startAt: isCosine ? 5 : 0 });
  }

  function candidates(reset, animate = false) {
    const key = radio("model");
    const rows = candidateRows[key];
    const slider = $("prune-radius");
    const currentEpsilon = Number(slider.dataset.epsilon);
    if (reset || slider.dataset.model !== key) {
      slider.max = rows.length - 1;
      const nearest = rows.reduce((best, x, i) => Math.abs(x.epsilon_prune - currentEpsilon) < Math.abs(rows[best].epsilon_prune - currentEpsilon) ? i : best, 0);
      if (Number.isFinite(currentEpsilon)) slider.value = nearest;
    }
    const row = rows[Number(slider.value)];
    const epsilon = row.epsilon_prune;
    slider.dataset.model = key;
    slider.dataset.epsilon = epsilon;
    const tree = getRecordedDefenseTree(pruning, key, epsilon);
    const showForest = $("show-mst-forest").checked;
    $("prune-value").textContent = fixed(epsilon);
    slider.setAttribute("aria-valuetext", epsilon ? fixed(epsilon) : "0, full tree");
    const depths = tree.nodes.reduce((map, node) => {
      (map[node.depth] ??= []).push(node);
      return map;
    }, {});
    const maxDepth = Math.max(...tree.nodes.map(node => node.depth));
    const coordsById = new Map();
    const nodes = tree.nodes.map(node => {
      const layer = depths[node.depth], index = layer.indexOf(node);
      const x = layer.length > 1 ? (index / (layer.length - 1) - .5) * (node.depth === 1 ? 3.25 : 4.55) : 0;
      const y = 1.08 - node.depth * 2.12 / maxDepth;
      coordsById.set(node.id, [x, y]);
      const tok = node.token.trim() || node.token;
      return {
        id: node.id, x, y, z: 0,
        radius: node.depth === 0 ? .092 : node.depth === 1 ? .072 : .034,
        color: node.depth === 0 ? colors.gold : node.pruned ? colors.faint : colors.purple,
        alpha: node.pruned ? .48 : undefined,
        hollow: node.pruned,
        label: node.depth === 0 ? "root “" + tok + "”" : node.depth === 1 ? "“" + tok + "”" : "",
        labelPosition: node.depth === 0 || node.depth === 1 ? "above" : undefined,
        emphasis: node.depth === 0 || (node.depth === 1 && !node.pruned),
        muted: node.depth === 1 && node.pruned,
      };
    });
    const treeLinks = tree.nodes.filter(node => node.parent_id != null).map(node =>
      wire(node.parent_id, node.id, node.pruned ? colors.faint : colors.purple, node.pruned ? .006 : .014, node.pruned ? .34 : undefined));
    const forestLinks = [];
    const edgeLabels = [];
    const mstMap = tree.per_depth_mst_edges || {};
    const d1IndexById = new Map((depths[1] || []).map((n, i) => [n.id, i]));
    const extraNodes = [];
    if (showForest) {
      for (const [depthStr, edges] of Object.entries(mstMap)) {
        const d = Number(depthStr);
        edges.forEach(([u, v, w]) => {
          if (!coordsById.has(u) || !coordsById.has(v)) return;
          const keptEdge = epsilon > 0 && w <= epsilon + 1e-9;
          if (d === 3 && !keptEdge) return;
          const width = d === 1 ? (keptEdge ? .022 : .017) : d === 2 ? .012 : .009;
          const alpha = d === 1 ? .95 : d === 2 ? (keptEdge ? .82 : .55) : .42;
          if (d === 1) {
            const [ux, uy] = coordsById.get(u);
            const [vx, vy] = coordsById.get(v);
            const span = Math.abs((d1IndexById.get(u) ?? 0) - (d1IndexById.get(v) ?? 0));
            if (span > 1) {
              const midId = "arc-" + u + "-" + v;
              const dipY = uy - .25;
              extraNodes.push({ id: midId, x: (ux + vx) / 2, y: dipY, z: 0, radius: .001, color: keptEdge ? colors.green : colors.red, alpha: 0 });
              const l1 = wire(u, midId, keptEdge ? colors.green : colors.red, width, alpha, !keptEdge);
              const l2 = wire(midId, v, keptEdge ? colors.green : colors.red, width, alpha, !keptEdge);
              l1.zOffset = .04; l2.zOffset = .04;
              forestLinks.push(l1, l2);
              edgeLabels.push({
                x: (ux + vx) / 2, y: dipY - .12, z: 0, kind: "edge",
                label: fixed(w, 2) + (keptEdge ? " ≤ ε" : " > ε"),
              });
            } else {
              const lnk = wire(u, v, keptEdge ? colors.green : colors.red, width, alpha, !keptEdge);
              lnk.zOffset = .04;
              forestLinks.push(lnk);
              edgeLabels.push({
                x: (ux + vx) / 2, y: uy - .11, z: 0, kind: "edge",
                label: fixed(w, 2) + (keptEdge ? " ≤ ε" : " > ε"),
              });
            }
          } else {
            forestLinks.push(wire(u, v, keptEdge ? colors.green : colors.red, width, alpha, !keptEdge));
          }
        });
      }
    }
    // Build Depth-1 DSU cluster summary for the active radius
    const d1Nodes = depths[1] || [];
    const d1Edges = mstMap["1"] || [];
    const parent = new Map(d1Nodes.map(n => [n.id, n.id]));
    const find = id => {
      while (parent.get(id) !== id) id = parent.get(id);
      return id;
    };
    let d1KeptEdges = 0, d1CutEdges = 0;
    for (const [u, v, w] of d1Edges) {
      if (epsilon > 0 && w <= epsilon + 1e-9) {
        d1KeptEdges++;
        if (parent.has(u) && parent.has(v)) parent.set(find(u), find(v));
      } else {
        d1CutEdges++;
      }
    }
    const groups = new Map();
    for (const node of d1Nodes) {
      const rootId = find(node.id);
      if (!groups.has(rootId)) groups.set(rootId, []);
      groups.get(rootId).push(node);
    }
    const clusterText = [...groups.values()].map(members => {
      members.sort((a, b) => b.cum_prob - a.cum_prob);
      const names = members.map(m => "“" + (m.token.trim() || m.token) + "”").join(", ");
      const winner = "“" + (members[0].token.trim() || members[0].token) + "”";
      return members.length > 1 ? "{" + names + "} → keeps " + winner : "{" + names + "}";
    }).join("; ");
    $("forest-summary").textContent = "Depth-1 Prim MST: " + d1KeptEdges + " edge" + (d1KeptEdges === 1 ? "" : "s") +
      " ≤ " + fixed(epsilon) + ", " + d1CutEdges + " cut → DSU components: " + clusterText + ".";
    $("token-detail").textContent = fixed(row.mean_verify_pruned_ms) + " ms GPU scoring + " + fixed(row.mean_mst_overhead_ms) + " ms CPU MST filtering (full scoring: " + fixed(row.mean_verify_full_ms) + " ms).";
    const legend = [
      ["Scored path", colors.purple, true],
      ["Pruned branch", colors.faint, true],
      ...(showForest ? [["MST cluster (w ≤ ε)", colors.green, true], ["MST cut (w > ε)", colors.red, true]] : []),
    ];
    figure("Candidate tree & MST forest · " + modelLabel(key), "Recorded Prompt 0 · real per-depth MST",
      "Vertical lines are token decoding branches. Horizontal emerald/red lines are the chordal Prim MST edges F_ℓ(ε) partitioned by DSU.",
      legend,
      [[fixed(row.mean_net_verify_speedup) + "×", "net scoring speed"], [percent(row.mean_leaf_mass_retained), "leaf mass retained"], [fixed(row.mean_kept_verify_paths, 1) + " / " + row.mean_full_verify_paths, "paths scored"]]);
    stage.setFrame({ nodes: [...nodes, ...extraNodes], links: [...treeLinks, ...forestLinks], labels: edgeLabels, flat: true, width: 5.2, height: 3.05 }, { reset, revealNodes: animate });
  }

  function histogram() {
    const bins = Array(16).fill(0);
    classical.ratios.forEach(r => { bins[Math.min(15, Math.floor((r - 1) * 30))]++; });
    const maximum = Math.max(...bins);
    const chart = element("section", undefined, "chart");
    const barPlot = element("div", undefined, "histogram");
    barPlot.setAttribute("aria-hidden", "true");
    bins.forEach(value => {
      const bar = element("i");
      bar.style.height = value / maximum * 100 + "%";
      barPlot.append(bar);
    });
    const axis = element("div", undefined, "chart-labels");
    axis.append(element("span", "1.00×"), element("span", "Approximate / exact tour cost"), element("span", "1.53×"));
    chart.append(element("h3", "Tour costs across 1,000 graphs"), barPlot, axis);
    return chart;
  }

  function comparisonBar(name, value, barColor, width, valueText) {
    const bar = element("div", undefined, "bar");
    const fill = element("i");
    fill.style.setProperty("--width", width + "%");
    fill.style.setProperty("--bar", barColor);
    fill.setAttribute("aria-hidden", "true");
    bar.append(element("span", name), fill, element("strong", valueText ?? value));
    return bar;
  }

  function evidence() {
    const corpusChart = element("section", undefined, "chart");
    const corpusBars = element("div", undefined, "bars");
    corpusBars.append(
      comparisonBar("Full text", String(operating.original_tokens), colors.faint, 100, operating.original_tokens + " tok"),
      comparisonBar("ε = " + fixed(operating.epsilon), String(operating.compressed_tokens), colors.green, operating.compressed_tokens / operating.original_tokens * 100, operating.compressed_tokens + " tok")
    );
    corpusChart.append(element("h3", "Corpus BPE tokens (anchor-protected MST cover)"), corpusBars);

    const chart = element("section", undefined, "chart");
    const bars = element("div", undefined, "bars");
    models.forEach((model, i) => {
      const speed = candidateRows[model].at(-1).mean_net_verify_speedup;
      bars.append(comparisonBar(modelLabel(model), fixed(speed) + "×", i ? colors.green : colors.purple, speed / 3.5 * 100));
    });
    chart.append(element("h3", "Net candidate-scoring speed at ε = 1.25"), bars);
    diagram.classList.remove("bpe-panel");
    diagram.replaceChildren(histogram(), corpusChart, chart);
    figure("The measured trade-offs across all three stages", "Recorded benchmark results",
      "Scoring speed includes CPU MST pruning. The corpus result uses 9 protected anchors and ε = " + fixed(operating.epsilon) + ".", [],
      [[fixed(classical.ratio_max, 4) + "×", "largest tour ratio"], [percent(operating.token_compression_ratio, 2), "fewer corpus tokens"], [String(classical.bound_violations), "observed 2×-bound violations"]], true);
  }

  const evidencePlots = createEvidencePlots({ raw, element, fixed, percent, models, modelLabel, candidateRows });
  const corpusLesson = createCorpusLesson({ raw, stage, figure, element, wire, colors, sphereGuides, fixed, percent });
  const storyFilm = typeof createStoryFilm === "function" ? createStoryFilm({ raw, fixed, percent }) : { mount() {}, pause() {}, playFromStart() {} };
  const scenes = [cities, cities, distance, () => corpusLesson.render(true), candidates, evidence, () => storyFilm.mount(false)];

  function showChapter(index, { focus = false, sync = true, autoPlayStory = false } = {}) {
    const previous = current;
    current = index;
    chapters.forEach((id, i) => {
      $(id).hidden = i !== index;
      if (i === index) chapterLinks[i].setAttribute("aria-current", "step");
      else chapterLinks[i].removeAttribute("aria-current");
    });
    const id = chapters[current];
    const isStory = id === "story";
    $("talk").classList.toggle("story-layout", isStory);
    $("figure").hidden = isStory;
    if (!isStory) storyFilm.pause();
    $("previous").disabled = current === 0;
    $("next-label").textContent = current === 0 ? "Begin talk" : current === chapters.length - 1 ? "Back to overview" : "Next";
    $("chapter-count").textContent = current + 1 + " / " + chapters.length;
    corpusLesson.show(id === "corpus");
    $("metric-comparison").hidden = id !== "distance";
    if (id !== "distance") delete $("figure").dataset.metric;
    diagram.classList.remove("scaling-panel");
    if (isStory) {
      if (autoPlayStory) storyFilm.playFromStart();
      else storyFilm.mount(false);
    } else {
      scenes[current](true);
    }
    if (sync && location.hash !== "#" + id) history.pushState(null, "", "#" + id);
    if (focus) {
      $(id + "-title").focus({ preventScroll: true });
      if (previous !== current) window.scrollTo({ top: 0 });
    }
  }

  function navigate(index) {
    if (index !== current) showChapter(index, { focus: true });
  }

  function fromHash() {
    if (!location.hash) return 0;
    return chapters.findIndex(id => "#" + id === location.hash);
  }

  chapterLinks.forEach((link, index) => link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(index);
  }));
  window.addEventListener("hashchange", () => {
    const index = fromHash();
    if (index >= 0 && index !== current) showChapter(index, { focus: true, sync: false });
  });
  $("previous").addEventListener("click", () => navigate(Math.max(0, current - 1)));
  $("next").addEventListener("click", () => navigate((current + 1) % chapters.length));
  $("tour-steps").addEventListener("change", () => cities(false, true));
  $("show-opt").addEventListener("change", () => cities(false, false));
  $("randomize-cities").addEventListener("click", () => {
    loadGraph(randomEuclideanPoints(10), true);
    cities(false, true);
  });
  $("reset-cities").addEventListener("click", () => {
    loadGraph(reportCoords, false);
    cities(false, true);
  });
  $("distance-mode").addEventListener("change", () => distance(false, true));
  $("metrics").addEventListener("change", () => distance(false, true));
  $("angle").addEventListener("input", () => distance(false));
  $("semicircle-n").addEventListener("input", () => distance(false));
  $("models").addEventListener("change", () => candidates(false, true));
  $("show-mst-forest").addEventListener("change", () => candidates(false, false));
  $("prune-radius").addEventListener("input", () => {
    const key = radio("model");
    $("prune-radius").dataset.epsilon = candidateRows[key][Number($("prune-radius").value)].epsilon_prune;
    candidates(false);
  });
  $("open-evidence").addEventListener("click", () => $("evidence-dialog").showModal());
  $("launch-story")?.addEventListener("click", () => showChapter(chapters.indexOf("story"), { focus: true, autoPlayStory: true }));
  const present = $("fullscreen");
  present.hidden = false;
  function updatePresentLabel() {
    const active = Boolean(document.fullscreenElement) || document.body.classList.contains("focus-view");
    const label = active ? "Exit presentation view" : "Present";
    present.querySelector("span").textContent = label;
    present.setAttribute("aria-label", label);
  }

  present.addEventListener("click", async () => {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else if (!document.body.classList.contains("focus-view") && document.fullscreenEnabled) {
      try {
        await document.documentElement.requestFullscreen();
      } catch {
        document.body.classList.add("focus-view");
      }
      if (!document.fullscreenElement) document.body.classList.add("focus-view");
    } else {
      document.body.classList.toggle("focus-view");
    }
    updatePresentLabel();
  });
  document.addEventListener("fullscreenchange", updatePresentLabel);
  updatePresentLabel();
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
        document.querySelector("dialog[open]") || event.target.closest("input, select, textarea, [contenteditable]")) return;
    if (event.key === "Escape" && document.body.classList.contains("focus-view")) {
      document.body.classList.remove("focus-view");
      updatePresentLabel();
      present.focus();
      return;
    }
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const direction = event.key === "ArrowLeft" ? -1 : 1;
    navigate(Math.min(chapters.length - 1, Math.max(0, current + direction)));
  });
  showChapter(Math.max(0, fromHash()), { sync: false });
  if (fromHash() > 0) requestAnimationFrame(() => window.scrollTo({ top: 0 }));
})();
