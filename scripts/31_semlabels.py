"""Semantic supervision: label a source sentence by its embedding similarity to the reference
summary's sentences instead of by exact string overlap. The point is to include paraphrases that the
verbatim label misses, which is exactly the failure the diagnostic section measures.

  python scripts/31_semlabels.py --stats
  python scripts/31_semlabels.py --thr 0.85 --split validation --score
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
from brifly import data, hierext, metrics  # noqa: E402

EXPERIMENT = "ext_hierext_sem"
ROOT = Path(__file__).resolve().parents[1]
CACHE = data.CACHE_DIR / "semlabels"
_ENC = None


def encoder():
    global _ENC
    if _ENC is None:
        _ENC = hierext.E5Encoder()
    return _ENC


def sims_for(split, ex):
    """Max cosine similarity of each source sentence to any reference sentence of the same doc."""
    p = CACHE / f"{split}_{ex.id}.npy"
    if p.exists():
        return np.load(p)
    emb, _ = hierext.load_embeddings(split, ex.id)
    refs = data.sentences(ex.summary)
    R, _ = encoder().encode(refs) if refs else (np.zeros((0, hierext.EMB_DIM), np.float16), 0)
    if len(R) == 0:
        s = np.zeros(len(emb), dtype=np.float32)
    else:
        E = emb.astype(np.float32)
        s = (E @ R.astype(np.float32).T).max(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(p, s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--thr", type=float, default=0.85)
    ap.add_argument("--split", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.stats:
        vals = []
        t0 = time.time()
        for ex in data.load_split("train", 30):
            vals.append(sims_for("train", ex))
        v = np.concatenate(vals)
        print(f"30 docs in {time.time() - t0:.0f}s; n={len(v)} "
              f"q50={np.quantile(v, .5):.3f} q90={np.quantile(v, .9):.3f} q97={np.quantile(v, .97):.3f} "
              f"q99={np.quantile(v, .99):.3f} max={v.max():.3f}")
        for thr in (0.80, 0.82, 0.85, 0.88):
            print(f"thr {thr}: positives {100 * (v >= thr).mean():.2f}%")
        return

    def label_fn(split):
        def f(ex, idx):
            s = sims_for(split, ex)
            return (s >= a.thr).astype(np.float32)[:len(idx)] if len(s) >= len(idx) else \
                np.pad((s >= a.thr).astype(np.float32), (0, len(idx) - len(s)))
        return f

    ck = ROOT / "runs" / EXPERIMENT / "checkpoints" / f"sem_thr{a.thr}_seed{a.seed}.pt"
    if not ck.exists() or a.force:
        tr = hierext.DocStore("train", a.limit, label_fn=label_fn("train"))
        va = hierext.DocStore("validation", a.limit, label_fn=label_fn("validation"))
        info = hierext.train(a.seed, a.lr, a.epochs, a.window, ck, limit=a.limit,
                             train_store=tr, val_store=va)
        print(f"best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f}")

    split = a.split or "validation"
    model, meta = hierext.load_model(ck)
    device = next(model.parameters()).device
    out = ROOT / "runs" / EXPERIMENT / split / f"thr{a.thr}_seed{a.seed}"
    if (out / "predictions.jsonl").exists() and not a.force:
        print(f"{out} exists")
    rows, r1, r2 = [], 0.0, 0.0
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
                     "meta": {"budget": budget, "budget_mode": "fixed",
                              "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel))}})
        if a.score:
            r = metrics.rouge_all(summary, ex.summary)
            r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": split, "seed": a.seed, "checkpoint": str(ck),
           "budget_mode": "fixed", "window": a.window, "threshold": a.thr,
           "component": "semantic labels from e5 similarity to reference sentences (scripts/31_semlabels.py)",
           "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.score:
        n = len(rows)
        print(f"thr {a.thr}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")


if __name__ == "__main__":
    main()
