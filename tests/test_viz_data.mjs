import { existsSync, readFileSync, statSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";

const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const load = name => JSON.parse(read("results/" + name + ".json"));
const source = read("viz/presentation.js");
const state = vm.createContext({});
const snapshot = vm.createContext({});
vm.runInContext(source.slice(0, source.indexOf("\n(function () {")), state);
vm.runInContext(read("viz/reference-data.js"), snapshot);

test("the deck and WebGL scripts parse", () => {
  new vm.Script(source);
  new vm.Script(read("viz/graph-stage.js"));
  new vm.Script(read("viz/corpus-lesson.js"));
  new vm.Script(read("viz/evidence-plots.js"));
  new vm.Script(read("viz/story-film.js"));
});

test("the browser solvers reproduce the reference graph", () => {
  const sample = load("benchmark_classical").bound_verification.sample_graph;
  const mst = state.computePrimMST(sample.coords);
  const exact = state.computeHeldKarpOPT(sample.coords);
  const approximate = state.computeApproxTour(sample.coords, mst.adj);
  assert.equal(mst.edges.length, sample.coords.length - 1);
  assert.equal(new Set(approximate.tour).size, sample.coords.length);
  assert.ok(Math.abs(mst.cost - sample.mst_weight) < .001);
  assert.ok(Math.abs(exact.cost - sample.opt_cost) < .001);
  assert.ok(Math.abs(approximate.cost - sample.approx_cost) < .001);
  assert.ok(approximate.cost <= 2 * exact.cost);
});

test("the analytical example reproduces the 45-degree comparison", () => {
  const cosine = state.metricExample(45, "cosine");
  const chordal = state.metricExample(45, "chordal");
  assert.equal(cosine.hops.toFixed(3), "0.586");
  assert.equal(cosine.direct.toFixed(3), "1.000");
  assert.equal(cosine.satisfies, false);
  assert.equal(chordal.hops.toFixed(3), "1.531");
  assert.equal(chordal.direct.toFixed(3), "1.414");
  assert.equal(chordal.satisfies, true);
});

test("the offline replay preserves selections, representatives, and ordering controls", () => {
  const { corpus, ordering } = JSON.parse(JSON.stringify(snapshot.TSP_REFERENCE_SNAPSHOT));
  assert.deepEqual(corpus.sweep, load("benchmark_corpus_compression").sweep);
  assert.deepEqual(ordering, load("corpus_ordering_controls"));
  const row = corpus.recommended_operating_point;
  assert.equal(row.compressed_tokens, 265);
  for (const id of row.pruned_indices) assert.ok(row.kept_indices.includes(row.merge_map[id]));
});

test("pruning shows the actual prompt-zero tree at every recorded radius", () => {
  const pruning = load("benchmark_token_pruning");
  for (const [key, model] of Object.entries(pruning.models)) {
    for (const [epsilon, tree] of Object.entries(model.prompt_runs[0].viz_trees_by_epsilon)) {
      assert.deepEqual(state.getRecordedDefenseTree(pruning, key, Number(epsilon)).nodes, tree.nodes);
    }
    const baseline = state.getRecordedDefenseTree(pruning, key, 0);
    assert.equal(baseline.nodes.length, model.prompt_runs[0].total_tree_nodes);
    assert.equal(baseline.nodes.filter(node => node.pruned).length, 0);
    const rows = state.recordedCandidateRows(model);
    assert.equal(rows[0].mean_kept_verify_paths, 64);
    assert.equal(rows[0].mean_leaf_mass_retained, 1);
    assert.equal(rows.at(-1), model.aggregate_by_epsilon.at(-1));
  }
});

test("the teaching trace and token counts are consistent with the recorded experiment", () => {
  const { corpus, lesson } = snapshot.TSP_REFERENCE_SNAPSHOT;
  assert.equal(lesson.embedding_dimension, corpus.embedding_dim);
  assert.equal(lesson.example.tokens.map(token => token.text).join(""), lesson.example.text);
  assert.ok(corpus.viz_payload.segments[lesson.example.segment].startsWith(lesson.example.text));
  const mergeSteps = lesson.example.merge_steps;
  assert.equal(mergeSteps[0].length, lesson.example.merge_word.length);
  assert.deepEqual(Array.from(mergeSteps.at(-1)), ["Travel", "ing"]);
  mergeSteps.forEach((step, index) => {
    assert.equal(step.join(""), lesson.example.merge_word);
    if (index) assert.equal(mergeSteps[index - 1].length - 1, step.length);
  });
  for (const row of corpus.sweep) {
    const distances = lesson.representative_distances[row.epsilon.toFixed(2)];
    assert.deepEqual(Object.keys(distances), Object.keys(row.merge_map));
    for (const distance of Object.values(distances)) assert.ok(distance <= row.epsilon + 1e-6);
    const trace = lesson.selection_trace[row.epsilon.toFixed(2)];
    const decisions = Object.fromEntries(Object.entries(trace).filter(([, d]) => d.omitted).map(([index, d]) => [index, d.nearest]));
    assert.deepEqual(decisions, JSON.parse(JSON.stringify(row.merge_map)));
    assert.equal(Object.keys(trace).length + row.anchor_indices.length, row.num_segments_total);
    for (const d of Object.values(trace)) assert.equal(d.omitted, d.distance <= row.epsilon);
  }
});

test("semicircle breakdown reproduces the n=10 stress test and n=18 2-approx violation", () => {
  const metrics = load("scene_data").metric_semicircle_stress.results;
  const cos10 = state.semicircleBreakdown(10, "cosine");
  const cho10 = state.semicircleBreakdown(10, "chordal");
  assert.ok(Math.abs(cos10.ratioMst - metrics.cosine.approx_to_mst_ratio) < 1e-3);
  assert.ok(Math.abs(cos10.ratioOpt - metrics.cosine.approx_to_opt_ratio) < 1e-3);
  assert.equal(cos10.breaksMst, true);
  assert.equal(cos10.breaksOpt, false);
  assert.equal(cho10.breaksMst, false);
  assert.equal(cho10.breaksOpt, false);

  const cos18 = state.semicircleBreakdown(18, "cosine");
  const cho18 = state.semicircleBreakdown(18, "chordal");
  assert.ok(cos18.ratioOpt > 2.05);
  assert.equal(cos18.breaksOpt, true);
  assert.equal(cho18.ratioOpt, 1);
  assert.equal(cho18.breaksOpt, false);
});

test("recorded token trees expose per-depth Prim MST edges for forest visualization", () => {
  const pruning = load("benchmark_token_pruning");
  const gpt90 = state.getRecordedDefenseTree(pruning, "openai-community/gpt2", 0.90);
  const d1 = gpt90.per_depth_mst_edges["1"];
  assert.equal(d1.length, 3);
  assert.equal(d1.filter(([, , w]) => w <= 0.90 + 1e-9).length, 2);
  assert.equal(d1.filter(([, , w]) => w > 0.90 + 1e-9).length, 1);

  const baseline = state.getRecordedDefenseTree(pruning, "openai-community/gpt2", 0);
  assert.ok(baseline.per_depth_mst_edges && baseline.per_depth_mst_edges["1"].length === 3);
});

test("84-second explainer film defines 6 contiguous MathML acts, R2 fallback source, and poster asset", () => {
  const storySrc = read("viz/story-film.js");
  const storyCtx = vm.createContext({});
  vm.runInContext(storySrc.slice(0, storySrc.indexOf("\nfunction createStoryFilm(")), storyCtx);
  assert.equal(storyCtx.STORY_DURATION, 84);
  assert.equal(
    storyCtx.STORY_VIDEO_FALLBACK_URL,
    "https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/metric_graph_explainer.mp4"
  );
  assert.equal(storyCtx.STORY_ACTS.length, 6);
  let cursor = 0;
  for (const act of storyCtx.STORY_ACTS) {
    assert.equal(act.start, cursor);
    assert.ok(act.end > act.start);
    assert.ok(typeof act.label === "string" && act.label.length > 0);
    assert.ok(typeof act.engine === "string" && act.engine.length > 0);
    assert.ok(typeof act.formulaText === "string" && act.formulaText.length > 0);
    assert.ok(typeof act.formulaMathML === "string" && act.formulaMathML.includes("<math"), "each act provides semantic MathML");
    assert.ok(typeof act.caption === "string" && act.caption.length > 0);
    cursor = act.end;
  }
  assert.equal(cursor, 84);
  assert.equal(storyCtx.getStoryActIndex(0), 0);
  assert.equal(storyCtx.getStoryActIndex(20), 1);
  assert.equal(storyCtx.getStoryActIndex(35), 2);
  assert.equal(storyCtx.getStoryActIndex(50), 3);
  assert.equal(storyCtx.getStoryActIndex(65), 4);
  assert.equal(storyCtx.getStoryActIndex(80), 5);

  const html = read("viz/index.html");
  assert.ok(html.includes('loading="lazy"'), "story video uses native lazy loading");
  assert.ok(html.includes('width="1920"') && html.includes('height="1080"'), "story video declares explicit dimensions");
  assert.ok(html.includes('<source src="assets/metric_graph_explainer.mp4" type="video/mp4">'), "local offline source is first");
  assert.ok(html.includes(`<source src="${storyCtx.STORY_VIDEO_FALLBACK_URL}" type="video/mp4">`), "Cloudflare R2 fallback source is second");

  const localMp4Url = new URL("viz/assets/metric_graph_explainer.mp4", root);
  if (existsSync(localMp4Url)) {
    const mp4Stat = statSync(localMp4Url);
    assert.ok(mp4Stat.size > 500_000 && mp4Stat.size < 25_000_000, `unexpected MP4 size: ${mp4Stat.size}`);
  }
  const posterStat = statSync(new URL("viz/assets/story_poster.png", root));
  assert.ok(posterStat.size > 50_000, `unexpected poster size: ${posterStat.size}`);
});

test("BERTScore evaluation is bundled and covers all 7 radii and 4 ordering controls", () => {
  const disk = load("benchmark_bertscore");
  const bundled = JSON.parse(JSON.stringify(snapshot.TSP_REFERENCE_SNAPSHOT.bertscore));
  assert.deepEqual(bundled, disk);
  assert.equal(bundled.model, "bert-base-uncased");
  assert.equal(bundled.layer, 9);
  assert.equal(bundled.sweep.length, 7);
  assert.equal(bundled.ordering_controls.length, 4);
  const eps0 = bundled.sweep.find(r => r.epsilon === 0);
  assert.ok(Math.abs(eps0.bertscore_f1 - 1.0) < 1e-6);
  const mst = bundled.ordering_controls.find(r => r.method === "mst_dfs");
  const topk = bundled.ordering_controls.find(r => r.method === "query_top_k_matched_segments");
  assert.ok(mst.bertscore_f1 > topk.bertscore_f1);
});
