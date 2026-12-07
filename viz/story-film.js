/* Keynote-grade 84-second Soft Matte Slate explainer film controller (Manim + Remotion MP4). */

var STORY_DURATION = 84;
var STORY_VIDEO_FALLBACK_URL =
  "https://pub-d51a0b4e59aa48ff913b0a9387f9c3f9.r2.dev/tsp-mst-llm/metric_graph_explainer.mp4";

var STORY_ACTS = [
  {
    id: 0,
    start: 0,
    end: 14,
    label: "1 Plain English",
    engine: "Remotion",
    title: "How AI Reads English: Tokens & Meaning Maps",
    formulaText: "x_i in S^(d-1), ||x_i||_2 = 1",
    formulaMathML:
      '<math display="block"><mrow><msub><mi mathvariant="bold">x</mi><mi>i</mi></msub><mo>&#x2208;</mo><msup><mi mathvariant="double-struck">S</mi><mrow><mi>d</mi><mo>&#x2212;</mo><mn>1</mn></mrow></msup><mo>,</mo><mspace width="0.8em"/><msub><mrow><mo>&#x2225;</mo><msub><mi mathvariant="bold">x</mi><mi>i</mi></msub><mo>&#x2225;</mo></mrow><mn>2</mn></msub><mo>=</mo><mn>1</mn></mrow></math>',
    caption:
      "Plain-English intro: Byte-Pair Encoding merges letters into subword tokens, and embeddings place similar words close together on a unit sphere."
  },
  {
    id: 1,
    start: 14,
    end: 29,
    label: "2 TSP & MST",
    engine: "Manim",
    title: "The Delivery-Truck Problem (TSP) & Cheapest Road Network",
    formulaText: "w(H) <= 2 w(T) <= 2 w(OPT)",
    formulaMathML:
      '<math display="block"><mrow><mi>w</mi><mo>(</mo><mi>H</mi><mo>)</mo><mo>&#x2264;</mo><mn>2</mn><mspace width="0.16em"/><mi>w</mi><mo>(</mo><mi>T</mi><mo>)</mo><mo>&#x2264;</mo><mn>2</mn><mspace width="0.16em"/><mi>w</mi><mo>(</mo><mi mathvariant="normal">OPT</mi><mo>)</mo></mrow></math>',
    caption:
      "From 4 cities (3 loops) to 25 cities (3 billion years): Prim's MST + DFS shortcuts guarantees a loop within 2× optimal (1.25× on the 10-city graph; 0 violations across 1,000 graphs)."
  },
  {
    id: 2,
    start: 29,
    end: 44,
    label: "3 Metric Repair",
    engine: "Manim",
    title: "The Broken Ruler Trap: Why Cosine Fails & the Chordal Fix",
    formulaText: "d_ch(u, v) = sqrt(2(1 - u^T v)) = ||u - v||_2",
    formulaMathML:
      '<math display="block"><mrow><msub><mi>d</mi><mi mathvariant="normal">ch</mi></msub><mo>(</mo><mi mathvariant="bold">u</mi><mo>,</mo><mi mathvariant="bold">v</mi><mo>)</mo><mo>=</mo><msqrt><mrow><mn>2</mn><mo>(</mo><mn>1</mn><mo>&#x2212;</mo><msup><mi mathvariant="bold">u</mi><mo>&#x22A4;</mo></msup><mi mathvariant="bold">v</mi><mo>)</mo></mrow></msqrt><mo>=</mo><msub><mrow><mo>&#x2225;</mo><mi mathvariant="bold">u</mi><mo>&#x2212;</mo><mi mathvariant="bold">v</mi><mo>&#x2225;</mo></mrow><mn>2</mn></msub></mrow></math>',
    caption:
      "Raw cosine warps distance so detours look shorter than direct jumps, breaking the 2× TSP bound at n = 18 (2.054×). Straight-line chordal distance restores 1.000× (0 / 260,000 violations)."
  },
  {
    id: 3,
    start: 44,
    end: 59,
    label: "4 Corpus MST",
    engine: "Remotion",
    title: "Application 1: Trimming Duplicate Reading Without Losing Facts",
    formulaText: "A <= K and min_{r in K} d_ch(x_i, x_r) <= eps",
    formulaMathML:
      '<math display="block"><mrow><mi>A</mi><mo>&#x2286;</mo><mi>K</mi><mspace width="0.9em"/><mtext>and</mtext><mspace width="0.9em"/><munder><mo>min</mo><mrow><mi>r</mi><mo>&#x2208;</mo><mi>K</mi></mrow></munder><mspace width="0.2em"/><msub><mi>d</mi><mi mathvariant="normal">ch</mi></msub><mo>(</mo><msub><mi mathvariant="bold">x</mi><mi>i</mi></msub><mo>,</mo><msub><mi mathvariant="bold">x</mi><mi>r</mi></msub><mo>)</mo><mo>&#x2264;</mo><mi>&#x03B5;</mi></mrow></math>',
    caption:
      "Merges near-duplicate sentences within ε = 1.05 while locking 9 query anchors: 673 → 265 BPE (−60.62%), 0.9267 centroid cosine, and 0.9043 independent BERTScore F1 (+3.12 vs top-k)."
  },
  {
    id: 4,
    start: 59,
    end: 75,
    label: "5 Token Pruning",
    engine: "Remotion",
    title: "Application 2: Cutting Duplicate Word Branches While AI Writes",
    formulaText: "F_l(eps) = { e in T_l : w(e) <= eps } -> argmax p_cum(v)",
    formulaMathML:
      '<math display="block"><mrow><msub><mi mathvariant="script">F</mi><mi>&#x2113;</mi></msub><mo>(</mo><mi>&#x03B5;</mi><mo>)</mo><mo>=</mo><mo>{</mo><mi>e</mi><mo>&#x2208;</mo><msub><mi>T</mi><mi>&#x2113;</mi></msub><mo>:</mo><mi>w</mi><mo>(</mo><mi>e</mi><mo>)</mo><mo>&#x2264;</mo><mi>&#x03B5;</mi><mo>}</mo><mo>&#x27F6;</mo><munder><mrow><mi mathvariant="normal">arg</mi><mspace width="0.14em"/><mi mathvariant="normal">max</mi></mrow><mrow><mi>v</mi><mo>&#x2208;</mo><mi>C</mi></mrow></munder><mspace width="0.2em"/><msub><mi>p</mi><mi mathvariant="normal">cum</mi></msub><mo>(</mo><mi>v</mi><mo>)</mo></mrow></math>',
    caption:
      "Cuts chordal MST edge 0.92 > 0.90 on GPT-2 Prompt-0 to keep winner 'it' (19.4%) and distinct 'of' (7.6%), reaching up to 3.19× (GPT-2) and 2.66× (Qwen2.5-0.5B) net GPU speedup."
  },
  {
    id: 5,
    start: 75,
    end: 84,
    label: "6 Takeaway",
    engine: "Remotion",
    title: "One Metric Graph Framework, Verified End-to-End",
    formulaText: "2.054x -> 1.000x | -60.62% BPE | 3.19x / 2.66x",
    formulaMathML:
      '<math display="block"><mrow><mn>2.054</mn><mo>&#x00D7;</mo><mo>&#x2192;</mo><mn>1.000</mn><mo>&#x00D7;</mo><mspace width="0.8em"/><mo>&#x00B7;</mo><mspace width="0.8em"/><mo>&#x2212;</mo><mn>60.62</mn><mo>%</mo><mspace width="0.2em"/><mi mathvariant="normal">BPE</mi><mspace width="0.8em"/><mo>&#x00B7;</mo><mspace width="0.8em"/><mn>3.19</mn><mo>&#x00D7;</mo><mo>/</mo><mn>2.66</mn><mo>&#x00D7;</mo></mrow></math>',
    caption:
      "Complete pipeline summary: straight-line chordal distance + Prim's MST unlocks both −60.62% input compression and up to 3.19× speculative verification speedup."
  }
];

function getStoryActIndex(t) {
  const clamped = Math.max(0, Math.min(STORY_DURATION, Number(t) || 0));
  for (let i = STORY_ACTS.length - 1; i >= 0; i -= 1) {
    if (clamped >= STORY_ACTS[i].start) return i;
  }
  return 0;
}

function formatStoryClock(seconds) {
  const s = Math.max(0, Math.min(STORY_DURATION, Math.floor(seconds || 0)));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${rem < 10 ? "0" : ""}${rem}`;
}

function createStoryFilm() {
  let mounted = false;
  let videoEl = null;
  let cinemaEl = null;
  let playBtn = null;
  let playLabel = null;
  let playIcon = null;
  let fsPlayBtn = null;
  let fsExitBtn = null;
  let fsTimeOut = null;
  let restartBtn = null;
  let fullscreenBtn = null;
  let scrubber = null;
  let timeOut = null;
  let actButtons = [];
  let formulaOut = null;
  let captionOut = null;
  let engineBadge = null;
  let lastActIdx = -1;
  let scrubbing = false;

  const prefersReducedMotion = () =>
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function syncPlayState() {
    if (!videoEl) return;
    const isPlaying = !videoEl.paused && !videoEl.ended;
    if (playLabel) playLabel.textContent = isPlaying ? "Pause" : "Play 84s Film";
    if (playIcon) {
      playIcon.setAttribute(
        "d",
        isPlaying ? "M7 5h3.5v14H7Zm6.5 0H17v14h-3.5Z" : "M8 5v14l11-7Z"
      );
    }
    if (fsPlayBtn) {
      fsPlayBtn.textContent = isPlaying ? "Pause" : "Play";
    }
  }

  function isFullscreenActive() {
    if (!cinemaEl) return false;
    return (
      document.fullscreenElement === cinemaEl ||
      document.webkitFullscreenElement === cinemaEl ||
      cinemaEl.classList.contains("is-fullscreen")
    );
  }

  function syncFullscreenButton() {
    if (!fullscreenBtn) return;
    fullscreenBtn.textContent = isFullscreenActive() ? "Exit Fullscreen" : "Fullscreen";
  }

  function syncTimeline(currentSec) {
    const t = Math.max(0, Math.min(STORY_DURATION, Number(currentSec) || 0));
    const clockText = `${formatStoryClock(t)} / ${formatStoryClock(STORY_DURATION)}`;
    if (scrubber && !scrubbing) {
      scrubber.value = t.toFixed(1);
    }
    if (timeOut) timeOut.textContent = clockText;
    if (fsTimeOut) fsTimeOut.textContent = clockText;

    const actIdx = getStoryActIndex(t);
    if (actIdx !== lastActIdx) {
      lastActIdx = actIdx;
      const act = STORY_ACTS[actIdx];
      actButtons.forEach((btn, idx) => {
        btn.setAttribute("aria-pressed", String(idx === actIdx));
      });
      if (formulaOut) formulaOut.innerHTML = act.formulaMathML;
      if (captionOut) captionOut.textContent = act.caption;
      if (engineBadge) engineBadge.textContent = `${act.label} · ${act.engine}`;
    }
  }

  function togglePlay() {
    if (!videoEl) return;
    if (videoEl.paused || videoEl.ended) {
      if (videoEl.ended || videoEl.currentTime >= STORY_DURATION - 0.15) {
        videoEl.currentTime = 0;
      }
      const p = videoEl.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    } else {
      videoEl.pause();
    }
  }

  function toggleFullscreen() {
    const container = cinemaEl || videoEl;
    if (!container) return;
    if (isFullscreenActive()) {
      if (cinemaEl) cinemaEl.classList.remove("is-fullscreen");
      if (document.fullscreenElement && document.exitFullscreen) {
        document.exitFullscreen().catch(() => {});
      } else if (document.webkitFullscreenElement && document.webkitExitFullscreen) {
        document.webkitExitFullscreen();
      }
      syncFullscreenButton();
      return;
    }
    if (cinemaEl) cinemaEl.classList.add("is-fullscreen");
    syncFullscreenButton();
    if (container.requestFullscreen) {
      container.requestFullscreen().catch(() => {});
    } else if (container.webkitRequestFullscreen) {
      container.webkitRequestFullscreen();
    } else if (videoEl && videoEl.webkitEnterFullscreen) {
      videoEl.webkitEnterFullscreen();
    }
  }

  function bindOnce() {
    if (mounted) return;
    videoEl = document.getElementById("story-video");
    cinemaEl = document.getElementById("story-cinema");
    playBtn = document.getElementById("story-play");
    playLabel = playBtn ? playBtn.querySelector("span") : null;
    playIcon = playBtn ? playBtn.querySelector("path") : null;
    fsPlayBtn = document.getElementById("story-fs-play");
    fsExitBtn = document.getElementById("story-fs-exit");
    fsTimeOut = document.getElementById("story-fs-time");
    restartBtn = document.getElementById("story-restart");
    fullscreenBtn = document.getElementById("story-fullscreen");
    scrubber = document.getElementById("story-scrubber");
    timeOut = document.getElementById("story-time");
    actButtons = [...document.querySelectorAll("#story-acts button[data-act]")];
    formulaOut = document.getElementById("story-formula");
    captionOut = document.getElementById("story-desc");
    engineBadge = document.getElementById("story-engine-badge");

    if (!videoEl) return;
    mounted = true;

    videoEl.addEventListener("timeupdate", () => syncTimeline(videoEl.currentTime));
    videoEl.addEventListener("loadedmetadata", () => syncTimeline(videoEl.currentTime));
    videoEl.addEventListener("play", syncPlayState);
    videoEl.addEventListener("pause", syncPlayState);
    videoEl.addEventListener("ended", () => {
      syncPlayState();
      syncTimeline(STORY_DURATION);
    });
    videoEl.addEventListener("click", togglePlay);

    if (playBtn) playBtn.addEventListener("click", togglePlay);
    if (fsPlayBtn) fsPlayBtn.addEventListener("click", togglePlay);
    if (fullscreenBtn) fullscreenBtn.addEventListener("click", toggleFullscreen);
    if (fsExitBtn) fsExitBtn.addEventListener("click", toggleFullscreen);

    document.addEventListener("fullscreenchange", () => {
      if (!document.fullscreenElement && cinemaEl) cinemaEl.classList.remove("is-fullscreen");
      syncFullscreenButton();
    });
    document.addEventListener("webkitfullscreenchange", () => {
      if (!document.webkitFullscreenElement && cinemaEl) cinemaEl.classList.remove("is-fullscreen");
      syncFullscreenButton();
    });

    if (restartBtn) {
      restartBtn.addEventListener("click", () => {
        if (!videoEl) return;
        videoEl.currentTime = 0;
        syncTimeline(0);
        if (!prefersReducedMotion()) {
          const p = videoEl.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        }
      });
    }

    if (scrubber) {
      scrubber.addEventListener("pointerdown", () => { scrubbing = true; });
      scrubber.addEventListener("pointerup", () => { scrubbing = false; });
      scrubber.addEventListener("input", () => {
        const val = parseFloat(scrubber.value) || 0;
        if (videoEl) videoEl.currentTime = val;
        syncTimeline(val);
      });
      scrubber.addEventListener("change", () => {
        scrubbing = false;
        const val = parseFloat(scrubber.value) || 0;
        if (videoEl) videoEl.currentTime = val;
        syncTimeline(val);
      });
    }

    actButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.act) || 0;
        const act = STORY_ACTS[idx] || STORY_ACTS[0];
        const target = act.start + 0.45;
        if (videoEl) {
          videoEl.currentTime = target;
        }
        syncTimeline(target);
      });
    });

    document.addEventListener("keydown", (event) => {
      const storySection = document.getElementById("story");
      if (!storySection || storySection.hidden) return;
      const tag = (event.target && event.target.tagName) || "";
      if (tag === "INPUT" || tag === "BUTTON" || tag === "TEXTAREA" || tag === "SELECT" || tag === "A") return;
      if (event.key === "Escape" && isFullscreenActive()) {
        event.preventDefault();
        toggleFullscreen();
      } else if (event.key === " " || event.code === "Space") {
        event.preventDefault();
        togglePlay();
      } else if (event.key === "f" || event.key === "F") {
        event.preventDefault();
        toggleFullscreen();
      }
    });

    syncTimeline(0);
    syncPlayState();
    syncFullscreenButton();
  }

  return {
    mount(autoPlay) {
      bindOnce();
      syncTimeline(videoEl ? videoEl.currentTime : 0);
      syncPlayState();
      syncFullscreenButton();
      if (autoPlay && videoEl && !prefersReducedMotion()) {
        const p = videoEl.play();
        if (p && typeof p.catch === "function") p.catch(() => {});
      }
    },
    pause() {
      if (videoEl && !videoEl.paused) {
        videoEl.pause();
      }
      syncPlayState();
    },
    playFromStart() {
      bindOnce();
      if (!videoEl) return;
      videoEl.currentTime = 0;
      syncTimeline(0);
      if (!prefersReducedMotion()) {
        const p = videoEl.play();
        if (p && typeof p.catch === "function") p.catch(() => {});
      }
      syncPlayState();
    }
  };
}
