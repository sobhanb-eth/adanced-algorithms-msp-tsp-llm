"""Export auditable values for the browser lesson without changing benchmark results."""

import json
from pathlib import Path

import tiktoken
from tsp_mst.corpus_compression import MSTCorpusCompressor
from tsp_mst.metrics import pairwise_chordal_distance

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "benchmark_corpus_compression.json"
OUTPUT = ROOT / "results" / "viz_lesson_data.json"


def merge_trace(tokenizer, word):
    """Record the ranked adjacent merges for one ASCII pre-token."""
    ranks = tokenizer._mergeable_ranks
    parts = [bytes([byte]) for byte in word.encode("ascii")]
    stages = [[part.decode("ascii") for part in parts]]
    while len(parts) > 1:
        pairs = []
        for index, (first, second) in enumerate(zip(parts, parts[1:])):
            merged = first + second
            if merged in ranks:
                pairs.append((ranks[merged], index, merged))
        if not pairs:
            break
        _, index, merged = min(pairs)
        parts[index:index + 2] = [merged]
        stages.append([part.decode("ascii") for part in parts])
    assert [ranks[part] for part in parts] == tokenizer.encode(word)
    return stages


def trace_selection(benchmark, distances):
    """Replay the benchmark traversal and validate every measured keep and omit decision."""
    payload = benchmark["viz_payload"]
    anchors = payload["anchor_indices"]
    neighbors = [[] for _ in payload["segments"]]
    for left, right, _ in payload["mst_edges"]:
        neighbors[left].append(right)
        neighbors[right].append(left)
    for index, adjacent in enumerate(neighbors):
        adjacent.sort(key=lambda neighbor: distances[index, neighbor])

    preorder = []
    stack = [(anchors[0], -1)]
    while stack:
        index, parent = stack.pop()
        preorder.append(index)
        stack.extend((neighbor, index) for neighbor in reversed(neighbors[index]) if neighbor != parent)
    assert len(preorder) == len(neighbors)

    traces = {}
    for row in benchmark["sweep"]:
        kept = list(anchors)
        omitted = {}
        decisions = {}
        for index in preorder:
            if index in anchors:
                continue
            nearest = min(kept, key=lambda other: distances[index, other])
            distance = float(distances[index, nearest])
            is_omitted = distance <= row["epsilon"]
            decisions[str(index)] = {"nearest": nearest, "distance": distance, "omitted": is_omitted}
            if is_omitted:
                omitted[str(index)] = nearest
            else:
                kept.append(index)
        assert sorted(kept) == row["kept_indices"]
        assert omitted == row["merge_map"]
        traces[f'{row["epsilon"]:.2f}'] = decisions
    return traces


def main():
    benchmark = json.loads(RESULT.read_text(encoding="utf-8"))
    segments = benchmark["viz_payload"]["segments"]
    compressor = MSTCorpusCompressor(
        embedding_model_name=benchmark["embedding_model"],
        tokenizer_name=benchmark["tokenizer"],
        device="cpu",
    )
    embeddings = compressor.embed_segments(segments)
    distances = pairwise_chordal_distance(embeddings)
    tokenizer = tiktoken.get_encoding(benchmark["tokenizer"])

    example_segment = 2
    example_text = "Traveling salesperson optimization"
    assert segments[example_segment].startswith(example_text)
    token_ids = tokenizer.encode(example_text)
    tokens = [
        {"id": token_id, "text": tokenizer.decode_single_token_bytes(token_id).decode("utf-8")}
        for token_id in token_ids
    ]

    word = example_text.split()[0]
    trace = merge_trace(tokenizer, word)

    sweeps = {}
    for row in benchmark["sweep"]:
        compact_text = " ".join(segments[i] for i in row["kept_indices"])
        assert len(tokenizer.encode(compact_text)) == row["compressed_tokens"]
        representative_distances = {}
        for omitted, retained in row["merge_map"].items():
            distance = float(distances[int(omitted), retained])
            assert distance <= row["epsilon"] + 1e-7
            representative_distances[omitted] = round(distance, 6)
        sweeps[f'{row["epsilon"]:.2f}'] = representative_distances

    result = {
        "example": {
            "segment": example_segment, "text": example_text, "tokens": tokens,
            "merge_word": word, "merge_steps": trace,
        },
        "embedding_dimension": int(embeddings.shape[1]),
        "representative_distances": sweeps,
        "selection_trace": trace_selection(benchmark, distances),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
