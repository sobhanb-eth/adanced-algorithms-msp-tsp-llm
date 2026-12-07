/* Each phase pairs one implementation step with its diagram. */
function createCorpusLesson({ raw, stage, figure, element, wire, colors, sphereGuides, fixed, percent }) {
  const $ = id => document.getElementById(id);
  const study = raw.corpus;
  const data = raw.lesson;
  const { segments, s2_coords: points, mst_edges: edges, anchor_indices: anchorIds } = study.viz_payload;
  const anchorSet = new Set(anchorIds);
  const select = $("segment");
  const slider = $("corpus-radius");
  const detail = $("segment-detail");
  const ruler = $("decision-ruler");
  const reported = $("reported-radius");
  const examples = [...document.querySelectorAll("[data-example-radius]")];
  const diagram = $("diagram");
  const toolbar = $("lesson-toolbar");
  const controls = [...toolbar.querySelectorAll("[data-phase]")];
  const lessons = [...$("corpus-lessons").children];
  const play = $("lesson-play");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const phaseMethods = [
    "embed_segments · project_to_s2", "pairwise_chordal_distance · mst_prim_dense",
    "select_anchors", "compress · nearest kept segment", "count_tokens · cl100k_base",
  ];
  const sphere = sphereGuides(1.26).filter((_, i) => i < 5 || i % 2 === 1).map(line => ({ ...line, alpha: .20 }));
  const phaseTime = 5200;
  let phase = 0;
  let lastPhase = -1;
  let timer = null;
  let tokensMotion = null;

  function implementationLink() {
    $("corpus-implementation").textContent = phaseMethods[phase];
  }

  function setPlaying(playing) {
    play.querySelector("span").textContent = playing ? "Pause" : "Play";
    play.setAttribute("aria-label", playing ? "Pause compression sequence" : "Play compression sequence");
    $("lesson-play-icon").setAttribute("d", playing ? "M9 5v14m6-14v14" : "M8 5v14l11-7Z");
  }

  function pause() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    setPlaying(false);
  }

  function show(isVisible) {
    toolbar.hidden = !isVisible;
    detail.hidden = !isVisible || phase !== 3;
    if (!isVisible) {
      delete $("figure").dataset.compression;
      ruler.hidden = true;
      lastPhase = -1;
    }
    if (!isVisible) {
      pause();
      tokensMotion?.kill();
    }
  }

  function textLine(label, text) {
    const row = element("p");
    row.append(element("strong", label), document.createTextNode(text));
    return row;
  }

  function graph(mode, animate) {
    const protect = mode === 2;
    const connects = mode > 0;
    const active = data.example.segment;
    const nodes = points.map(([x, y, z], id) => ({
      id, x: x * 1.26, y: y * 1.26, z: z * 1.26,
      color: protect && anchorSet.has(id) ? colors.gold : mode === 0 && id === active ? colors.blue : colors.purple,
      radius: protect && anchorSet.has(id) ? .073 : mode === 0 && id === active ? .089 : .048,
      alpha: mode === 0 && id !== active ? .44 : protect && !anchorSet.has(id) ? .52 : undefined,
      label: mode === 0 && id === active ? "Segment " + (id + 1) : protect && (id === 0 || id === segments.length - 1) ? "S" + (id + 1) : "",
      emphasis: id === active,
      attention: protect && anchorSet.has(id),
    }));
    const graphLinks = connects ? edges.map(([from, to]) => wire(from, to, protect ? colors.grid : colors.purple, protect ? .008 : .010, protect ? .43 : .73)) : [];
    const [title, caption, legend, stats] = [
      ["Each dot is a text segment", "PCA to 3D, then renormalized. This projection is for viewing. Drag to rotate.",
        [["Example segment", colors.blue], ["Other segments", colors.purple]],
        [[String(segments.length), "segments"], [String(data.embedding_dimension), "dimensions before PCA"]]],
      ["Prim connects the segments", "The lines show tree membership. The 3D lengths can differ from the original weights.",
        [["MST edge", colors.purple, true]], [[String(edges.length), "tree edges"], [String(segments.length), "connected segments"]]],
      ["Gold points are protected", "The first and last segments are labeled. The remaining gold points rank highest for this query.",
        [["Protected anchors", colors.gold], ["Other segments", colors.purple]],
        [[String(anchorIds.length), "kept by design"], [percent(study.anchor_fraction, 0), "anchor budget"]]],
    ][mode];
    figure(title, "Recorded embeddings · 3D projection", caption, legend, stats);
    stage.setFrame({ nodes, links: graphLinks, guides: sphere, yaw: .44, pitch: -.05, height: 3.31, width: 3.62 }, {
      reset: true, animate: mode === 1 && animate, revealNodes: animate && mode !== 1,
    });
  }

  function compareRadius(distance, epsilon, omitted) {
    const box = element("div", undefined, "radius-test " + (omitted ? "is-omit" : "is-keep"));
    const labels = element("div", undefined, "radius-labels");
    labels.append(element("span", "Allowed radius ε = " + fixed(epsilon)), element("strong", "Nearest distance = " + fixed(distance, 4)));
    const rail = element("div", undefined, "radius-rail");
    rail.setAttribute("aria-hidden", "true");
    const allowed = element("i", undefined, "radius-allowed");
    const marker = element("i", undefined, "radius-marker");
    allowed.style.width = epsilon / 2 * 100 + "%";
    marker.style.left = distance / 2 * 100 + "%";
    rail.append(allowed, marker);
    const axis = element("div", undefined, "radius-axis");
    axis.append(element("span", "0"), element("span", "Chordal distance"), element("span", "2"));
    box.append(labels, rail, axis);
    return box;
  }

  function selected(row, animate, resetView) {
    const index = Number(select.value);
    const epsilon = fixed(row.epsilon);
    const example = data.selection_trace[epsilon][index];
    slider.setAttribute("aria-valuetext", epsilon);
    $("corpus-value").textContent = epsilon;

    const keptSet = new Set(row.kept_indices);
    const prunedSet = new Set(row.pruned_indices);
    const neighbor = example ? example.nearest : null;

    const nodes = points.map(([x, y, z], id) => {
      const isInspected = id === index;
      const isNeighbor = neighbor !== null && id === neighbor;
      const isAnchor = anchorSet.has(id);
      const isKept = keptSet.has(id);
      const isPruned = prunedSet.has(id);
      return {
        id, x: x * 1.26, y: y * 1.26, z: z * 1.26,
        color: isInspected ? colors.blue
          : isAnchor ? colors.gold
          : isKept ? colors.green
          : colors.faint,
        radius: isInspected ? .096
          : isNeighbor ? .086
          : isAnchor ? .068
          : isKept ? .058
          : .038,
        alpha: isPruned && !isInspected ? .52 : undefined,
        hollow: isPruned && !isInspected,
        label: isInspected ? (example ? "Testing S" + (id + 1) : "Anchor S" + (id + 1))
          : isNeighbor ? "Rep S" + (id + 1) : "",
        labelPosition: isInspected ? "above" : isNeighbor ? "below" : undefined,
        emphasis: isInspected,
      };
    });

    const mstLinks = edges.map(([from, to]) => wire(from, to, colors.grid, .007, .24));
    const coverLinks = Object.entries(row.merge_map || {}).map(([prunedId, repId]) =>
      wire(Number(prunedId), repId, colors.green, .009, .55, true));
    const focusLinks = example ? [wire(index, neighbor, example.omitted ? colors.green : colors.purple, .026)] : [];
    const links = [...mstLinks, ...coverLinks, ...focusLinks];

    const measurements = [
      [row.num_segments_kept + " / " + segments.length, "segments kept"],
      [row.compressed_tokens + " BPE", percent(row.token_compression_ratio, 1) + " saved"],
    ];

    let caption;
    if (example) {
      const decision = example.omitted ? "Omit" : "Keep";
      detail.replaceChildren(textLine(decision + " sentence " + (index + 1) + ": ", segments[index]),
        textLine("Closest already-kept sentence " + (neighbor + 1) + ": ", segments[neighbor]));
      ruler.replaceChildren(compareRadius(example.distance, row.epsilon, example.omitted));
      ruler.hidden = false;
      measurements.push([decision + " S" + (index + 1), fixed(example.distance, 4) + (example.omitted ? " ≤ " : " > ") + epsilon]);
      caption = "Full 36-node Prim MST stays live. Dashed green edges show every pruned node’s cover assignment (384-D chordal distance). Drag to rotate.";
    } else {
      ruler.hidden = true;
      const boundary = index === 0 || index === segments.length - 1;
      detail.replaceChildren(textLine("Protected anchor sentence " + (index + 1) + ": ", segments[index]));
      measurements.push(["Always keep", boundary ? "Boundary anchor" : "Top query anchor"]);
      caption = "Protected anchors stay locked into K before the Prim MST preorder sweep begins. Drag to rotate.";
    }
    const legend = [
      ["Anchor (9)", colors.gold],
      ["Kept rep", colors.green],
      ["Pruned", colors.faint],
      ["Cover (≤ ε)", colors.green, true],
      ["Prim MST", colors.grid, true],
    ];
    figure(example ? "Live MST cover · slide ε to prune" : "Protected anchor inside live MST cover",
      "Recorded 384-D decisions · ε = " + epsilon, caption, legend, measurements);
    stage.setFrame({ nodes, links, guides: sphere, yaw: .44, pitch: -.05, height: 3.31, width: 3.62 }, {
      reset: resetView, animate: animate && Boolean(example), startAt: mstLinks.length + coverLinks.length,
    });
  }

  function tokenBar(label, count, max, kind) {
    const bar = element("div", undefined, "token-bar " + kind);
    const fill = element("i");
    fill.style.setProperty("--length", count / max * 100 + "%");
    fill.setAttribute("aria-hidden", "true");
    bar.append(element("span", label), fill, element("strong", String(count)));
    return bar;
  }

  function tokenize(row, animate) {
    const { example } = data;
    const phrase = element("p", "“" + example.text + "”", "bpe-source");
    const chips = element("div", undefined, "bpe-chips");
    chips.setAttribute("aria-label", "Exact token pieces with token IDs");
    for (const token of example.tokens) {
      const chip = element("span", undefined, "bpe-chip");
      const letters = element("code", token.text.replace(/ /g, "·"));
      letters.setAttribute("aria-label", token.text.replace(/^ /, "leading space followed by "));
      chip.append(letters, element("small", String(token.id)));
      chips.append(chip);
    }
    const merges = element("div", undefined, "bpe-merges");
    const letters = element("div", undefined, "bpe-letters");
    const mergeSteps = example.merge_steps;
    const finalPieces = mergeSteps.at(-1);
    function showPieces(parts) {
      letters.replaceChildren(...parts.map(part => element("code", part)));
    }
    showPieces(finalPieces);
    letters.setAttribute("aria-hidden", "true");
    const wordLabel = element("span", "Merges in “" + example.merge_word + "”");
    wordLabel.setAttribute("aria-label", "The bytes in " + example.merge_word + " merge into " + finalPieces.join(" and "));
    merges.append(wordLabel, letters);
    const full = row.original_tokens, kept = row.compressed_tokens;
    const bars = element("div", undefined, "token-bars");
    bars.append(tokenBar("Full text", full, full, "full"), tokenBar("Kept text", kept, full, "kept"));
    diagram.classList.add("bpe-panel");
    diagram.replaceChildren(phrase, merges, chips, bars);
    figure("The same tokenizer counts both texts", study.tokenizer + " · ε = " + fixed(row.epsilon),
      "· marks a leading space. The token chips show one phrase. Each bar counts one complete joined text.",
      [], [[full + " → " + kept, "BPE tokens"], [percent(row.token_compression_ratio, 2), "fewer prompt tokens"]], true);
    if (animate && window.gsap && !reduced.matches) {
      showPieces(mergeSteps[0]);
      tokensMotion = window.gsap.timeline({ defaults: { ease: "power2.out" } });
      mergeSteps.slice(1).forEach((parts, i) => tokensMotion.call(showPieces, [parts], .16 * (i + 1)));
      tokensMotion.fromTo(chips.children, { opacity: .25, y: -9 }, { opacity: 1, y: 0, duration: .36, stagger: .07 }, .53)
        .fromTo(bars.querySelectorAll("i"), { scaleX: .12 }, { scaleX: 1, duration: .60, stagger: .12 }, "-=.10");
    }
  }

  function render(animate = false) {
    tokensMotion?.kill();
    tokensMotion = null;
    diagram.classList.remove("bpe-panel");
    $("figure").dataset.compression = phase;
    const row = study.sweep[Number(slider.value)];
    lessons.forEach((item, i) => { item.hidden = i !== phase; });
    controls.forEach((item, i) => item.setAttribute("aria-pressed", String(i === phase)));
    detail.hidden = phase !== 3;
    ruler.hidden = phase !== 3;
    reported.hidden = row.epsilon === study.recommended_operating_point.epsilon;
    examples.forEach(button => button.setAttribute("aria-pressed", String(Number(select.value) === data.example.segment && Number(button.dataset.exampleRadius) === row.epsilon)));
    implementationLink();
    const enteredPhase = lastPhase !== phase;
    lastPhase = phase;
    if (phase < 3) graph(phase, animate);
    else if (phase === 3) selected(row, animate, enteredPhase);
    else tokenize(row, animate);
  }

  function useExample(epsilon, takeDefaultSentence = false) {
    pause();
    slider.value = study.sweep.findIndex(row => row.epsilon === epsilon);
    if (takeDefaultSentence) select.value = String(data.example.segment);
    render(true);
  }

  examples.forEach(button => button.addEventListener("click", () => useExample(Number(button.dataset.exampleRadius), true)));
  reported.addEventListener("click", () => useExample(study.recommended_operating_point.epsilon));
  slider.max = study.sweep.length - 1;
  slider.value = study.sweep.findIndex(row => row.epsilon === study.recommended_operating_point.epsilon);
  select.replaceChildren(...segments.map((_, i) => new Option("Sentence " + (i + 1) + " · " + segments[i].split(" ").slice(0, 4).join(" ") + "…", i)));
  select.value = String(data.example.segment);
  $("embed-example").textContent = "Segment " + (data.example.segment + 1) + " · " + segments[data.example.segment];
  controls.forEach((button, index) => button.addEventListener("click", () => {
    pause();
    phase = index;
    render(true);
  }));
  [slider, select].forEach(control => control.addEventListener("input", () => {
    pause();
    render(true);
  }));
  play.addEventListener("click", () => {
    if (timer !== null) {
      pause();
      return;
    }
    if (phase === controls.length - 1) phase = 0;
    render(true);
    setPlaying(true);
    timer = setInterval(() => {
      if (phase === controls.length - 1) pause();
      else {
        phase++;
        render(true);
      }
    }, phaseTime);
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  pause();
  return { render, show };
}
