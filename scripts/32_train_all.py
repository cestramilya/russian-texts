"""Final variant: train on train+validation (more data), rank loss, selection without the trigram
block. Early stopping still watches validation, which is now also in training — a mild optimism that
is reported as such; the test split stays untouched.

  python scripts/32_train_all.py --seeds 42,13,2024 --pw 1.0
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics, plan  # noqa: E402

EXPERIMENT = "ext_hierext_allnb"
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,13,2024")
    ap.add_argument("--pw", type=float, default=1.0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    for s in [int(x) for x in a.seeds.split(",")]:
        ck = ROOT / "runs" / EXPERIMENT / "checkpoints" / f"all_pw{a.pw}_seed{s}.pt"
        if not ck.exists() or a.force:
            tr = hierext.DocStore("train", a.limit)
            va = hierext.DocStore("validation", a.limit)
            merged = hierext.DocStore("train", 0)
            merged.docs = tr.docs + va.docs
            merged.feats = {**tr.feats, **va.feats}
            merged.n_feats = tr.n_feats
            info = hierext.train(s, 1e-4, 10, 512, ck, train_store=merged, val_store=va,
                                 pair_weight=a.pw, pair_k=16)
            print(f"seed {s}: best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f} "
                  f"docs={len(merged.docs)}")
        model, meta = hierext.load_model(ck)
        device = next(model.parameters()).device
        out = ROOT / "runs" / EXPERIMENT / a.split / f"seed{s}"
        rows, r1, r2 = [], 0.0, 0.0
        t0 = time.time()
        for ex in data.load_split(a.split, a.limit):
            emb, idx = hierext.load_embeddings(a.split, ex.id)
            if idx is not None:
                raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
            sc = hierext.score_document(model, emb, meta["hparams"]["window"], device)
            sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
            budget = data.length_budget(sum(len(x) for x in sl), "fixed")
            sel = plan.select_mmr(sc, sl, budget, 0.0)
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
        n_train = len(merged.docs) if 'merged' in dir() else meta["hparams"].get("train_docs")
        cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": s, "checkpoint": str(ck),
               "budget_mode": "fixed", "pair_weight": a.pw, "train_docs": n_train,
               "component": "train+validation data, rank loss, no trigram block",
               "documents": len(rows),
               "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
               "predict_wall_seconds": round(time.time() - t0, 1)}
        (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        if a.score:
            n = len(rows)
            print(f"seed {s}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")


if __name__ == "__main__":
    main()
