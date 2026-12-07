"""Evaluate controlled corpus compression and ordering controls with BERTScore (bert-base-uncased, layer 9) and ROUGE-L."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "bert-base-uncased"
LAYER_IDX = 9


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_l_f1(cand_text: str, ref_text: str) -> float:
    a = tokenize_words(cand_text)
    b = tokenize_words(ref_text)
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    p = lcs / m
    r = lcs / n
    return 2.0 * p * r / (p + r)


def bertscore_from_vecs(cand_vecs: torch.Tensor, ref_vecs: torch.Tensor) -> tuple[float, float, float]:
    sim = cand_vecs @ ref_vecs.T
    p = float(sim.max(dim=1).values.mean().item())
    r = float(sim.max(dim=0).values.mean().item())
    f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def encode_segments(segments: list[str], device: torch.device) -> list[torch.Tensor]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    per_seg: list[torch.Tensor] = []
    with torch.no_grad():
        for seg in segments:
            enc = tokenizer(seg, return_tensors="pt", truncation=True, max_length=512).to(device)
            out = model(**enc, output_hidden_states=True)
            h = out.hidden_states[LAYER_IDX][0]  # [seq_len, hidden]
            # Drop [CLS] and [SEP]
            tok_vecs = h[1:-1] if h.shape[0] > 2 else h
            tok_vecs = torch.nn.functional.normalize(tok_vecs.float(), p=2, dim=-1)
            per_seg.append(tok_vecs)
    return per_seg


def main() -> None:
    corpus_doc = json.loads((ROOT / "data/controlled_corpus.json").read_text(encoding="utf8"))
    corpus_bench = json.loads((ROOT / "results/benchmark_corpus_compression.json").read_text(encoding="utf8"))
    ordering_bench = json.loads((ROOT / "results/corpus_ordering_controls.json").read_text(encoding="utf8"))

    segments = list(corpus_bench["viz_payload"]["segments"])
    full_text = " ".join(segments)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding {len(segments)} segments with {MODEL_NAME} (layer {LAYER_IDX}) on {device} ...")
    seg_vecs = encode_segments(segments, device)
    ref_all = torch.cat(seg_vecs, dim=0)

    # Precompute 36x36 pairwise segment BERTScore F1 for fast mean-representative scoring
    n_seg = len(segments)
    seg_f1 = [[0.0] * n_seg for _ in range(n_seg)]
    for i in range(n_seg):
        seg_f1[i][i] = 1.0
        for j in range(i + 1, n_seg):
            _, _, f1 = bertscore_from_vecs(seg_vecs[i], seg_vecs[j])
            seg_f1[i][j] = f1
            seg_f1[j][i] = f1

    sweep_rows = []
    for row in corpus_bench["sweep"]:
        kept = sorted(int(i) for i in row["kept_indices"])
        cand_vecs = torch.cat([seg_vecs[i] for i in kept], dim=0)
        p, r, f1 = bertscore_from_vecs(cand_vecs, ref_all)
        merge_map = {int(k): int(v) for k, v in row["merge_map"].items()}
        rep_scores = [1.0 if i in kept else seg_f1[i][merge_map[i]] for i in range(n_seg)]
        mean_rep_f1 = sum(rep_scores) / n_seg
        cand_text = " ".join(segments[i] for i in kept)
        rl = rouge_l_f1(cand_text, full_text)
        sweep_rows.append({
            "epsilon": float(row["epsilon"]),
            "num_segments_kept": len(kept),
            "compressed_tokens": int(row["compressed_tokens"]),
            "token_compression_ratio": float(row["token_compression_ratio"]),
            "centroid_cosine": float(row["semantic_cosine_fidelity"]),
            "bertscore_precision": round(p, 6),
            "bertscore_recall": round(r, 6),
            "bertscore_f1": round(f1, 6),
            "mean_rep_bertscore_f1": round(mean_rep_f1, 6),
            "rouge_l_f1": round(rl, 6),
        })

    op_eps = float(corpus_bench["recommended_operating_point"]["epsilon"])
    ordering_rows = []
    for row in ordering_bench["records"]:
        if abs(float(row["epsilon"]) - op_eps) > 1e-9:
            continue
        kept = sorted(int(i) for i in row["kept_indices"])
        cand_vecs = torch.cat([seg_vecs[i] for i in kept], dim=0)
        p, r, f1 = bertscore_from_vecs(cand_vecs, ref_all)
        mean_best_rep_f1 = sum(max(seg_f1[i][k] for k in kept) for i in range(n_seg)) / n_seg
        cand_text = " ".join(segments[i] for i in kept)
        rl = rouge_l_f1(cand_text, full_text)
        ordering_rows.append({
            "epsilon": float(row["epsilon"]),
            "method": row["method"],
            "segments": int(row["segments"]),
            "tokens": int(row["tokens"]),
            "max_cover_radius": float(row["max_cover_radius"]),
            "fact_families_represented": int(row["fact_families_represented"]),
            "bertscore_precision": round(p, 6),
            "bertscore_recall": round(r, 6),
            "bertscore_f1": round(f1, 6),
            "mean_best_rep_bertscore_f1": round(mean_best_rep_f1, 6),
            "rouge_l_f1": round(rl, 6),
        })

    op_row = next(r for r in sweep_rows if abs(r["epsilon"] - op_eps) < 1e-9)
    out = {
        "model": MODEL_NAME,
        "layer": LAYER_IDX,
        "device": str(device),
        "protocol": "Segment-encoded non-special token contextual embeddings (bert-base-uncased layer 9, L2-normalized) with exact Zhang et al. (ICLR 2020) greedy cosine Precision/Recall/F1 across all 36 segments (zero 512-token truncation), plus per-segment representative BERTScore F1 and exact word-level ROUGE-L F1.",
        "operating_point": op_row,
        "sweep": sweep_rows,
        "ordering_controls": ordering_rows,
    }
    out_path = ROOT / "results/benchmark_bertscore.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print("Wrote:", out_path)
    print("Operating point (eps=1.05):", json.dumps(op_row, indent=2))
    print("Ordering controls (eps=1.05):")
    for r in ordering_rows:
        print(f"  {r['method']:30s} tok={r['tokens']:3d} BERT-F1={r['bertscore_f1']:.4f} (P={r['bertscore_precision']:.4f} R={r['bertscore_recall']:.4f}) RepF1={r['mean_best_rep_bertscore_f1']:.4f} ROUGE-L={r['rouge_l_f1']:.4f}")


if __name__ == "__main__":
    main()
