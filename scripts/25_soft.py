"""Soft-label variant: instead of binary "this sentence is in the reference", weight each positive
by how much of the reference's lemma bigrams it alone recovers (single-sentence ROUGE-2 against the
reference, normalised per document). The hypothesis is that the binary label makes all positives
equally attractive, while at selection time only some of them carry reference n-grams.

  python scripts/25_soft.py --stage labels
  python scripts/25_soft.py --stage train --seed 42
  python scripts/25_soft.py --stage predict --split validation --seed 42 --score
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics, rouge_ru  # noqa: E402

EXPERIMENT = "ext_hierext_soft"
ROOT = Path(__file__).resolve().parents[1]
CACHE = data.CACHE_DIR / "softlabels"


def soft_labels(split, ex, idx):
    p = CACHE / f"{split}_{ex.id}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    sents = data.doc_sentences(ex)
    pos = set(hierext.load_labels(split, ex.id)["positives"])
    y = np.zeros(len(idx), dtype=np.float32)
    vals = {}
    for i in idx:
        if int(i) not in pos:
            continue
        r = rouge_ru.rouge(sents[int(i)], ex.summary, norm="lemma")["rouge2"]
        vals[int(i)] = float(r)
    if vals:
        top = max(vals.values()) or 1.0
        for i, v in vals.items():
            y[np.searchsorted(idx, i)] = min(1.0, v / top)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(y, f, protocol=pickle.HIGHEST_PROTOCOL)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["labels", "train", "predict"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.stage == "labels":
        t0 = time.time()
        for ex in data.load_split("train", a.limit):
            emb, idx = hierext.load_embeddings("train", ex.id)
            if idx is None:
                idx = np.arange(len(emb))
            soft_labels("train", ex, idx)
        print(f"soft labels for {a.limit or 'all'} docs in {time.time() - t0:.1f} s -> {CACHE}")
        return

    if a.stage == "train":
        ck = ROOT / "runs" / EXPERIMENT / "checkpoints" / f"soft_lr{a.lr}_ep{a.epochs}_w{a.window}_seed{a.seed}.pt"
        if ck.exists() and not a.force:
            print(f"{ck} exists")
            return
        tr = hierext.DocStore("train", a.limit, label_fn=lambda ex, idx: soft_labels("train", ex, idx))
        va = hierext.DocStore("validation", a.limit, label_fn=lambda ex, idx: soft_labels("validation", ex, idx))
        info = hierext.train(a.seed, a.lr, a.epochs, a.window, ck, limit=a.limit,
                             train_store=tr, val_store=va, pw_override=1.0)
        print(f"best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f} -> {ck}")
        return

    ck = ROOT / "runs" / EXPERIMENT / "checkpoints" / f"soft_lr{a.lr}_ep{a.epochs}_w{a.window}_seed{a.seed}.pt"
    model, meta = hierext.load_model(ck)
    device = next(model.parameters()).device
    split = a.split
    out = ROOT / "runs" / EXPERIMENT / split / f"seed{a.seed}"
    rows = []
    r1 = r2 = 0.0
    t0 = time.time()
    for ex in data.load_split(split, a.limit):
        emb, idx = hierext.load_embeddings(split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{split}/{ex.id}: capped embeddings")
        sc = hierext.score_document(model, emb, a.window, device)
        sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(x) for x in sl), "fixed")
        sel = hierext.select_sentences(sc, sl, budget)
        summary = "\n".join(sents[i] for i in sel)
        rows.append({"id": ex.id, "summary": summary, "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": "fixed", "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel))}})
        if a.score:
            r = metrics.rouge_all(summary, ex.summary)
            r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": split, "seed": a.seed, "checkpoint": str(ck),
           "budget_mode": "fixed", "window": a.window,
           "component": "soft labels from single-sentence reference bigram recovery (scripts/25_soft.py)",
           "pos_weight": 1.0, "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} predictions to {out}")
    if a.score:
        n = len(rows)
        print(f"R1 {r1 / n:.2f} R2 {r2 / n:.2f}")


if __name__ == "__main__":
    main()
