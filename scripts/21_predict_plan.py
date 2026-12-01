"""C3 prototype runner: grid on validation, then predictions for a chosen quota.

  python scripts/21_predict_plan.py --mode grid --split validation --final-fracs 0.15,0.25 --quotas 0.1,0.15,0.2
  python scripts/21_predict_plan.py --mode predict --split test --seed 42 --final-frac 0.15 --quota 0.15
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics, plan  # noqa: E402

EXPERIMENT = "ext_hierext_plan"
ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "runs" / "ext_hierext" / "checkpoints" / "lr0.0001_ep10_w512_seed42.pt"


def score_all(split, limit=None):
    model, ck = hierext.load_model(CK)
    device = next(model.parameters()).device
    out = []
    for ex in data.load_split(split, limit):
        emb, idx = hierext.load_embeddings(split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{split}/{ex.id}: capped embeddings")
        sc = hierext.score_document(model, emb, ck["hparams"]["window"], device)
        out.append((ex, sc))
    return out, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["grid", "predict"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final-fracs", default="0.15,0.25")
    ap.add_argument("--quotas", default="0.1,0.15,0.2")
    ap.add_argument("--final-frac", type=float, default=0.15)
    ap.add_argument("--quota", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    scored, ck = score_all(a.split, a.limit)
    print(f"[{time.strftime('%H:%M:%S')}] scored {len(scored)} documents of {a.split}")

    if a.mode == "grid":
        refs = {ex.id: ex.summary for ex in data.load_split(a.split, a.limit)}
        grid = []
        for ff in [float(x) for x in a.final_fracs.split(",")]:
            for q in [float(x) for x in a.quotas.split(",")]:
                r1 = r2 = 0.0
                for ex, sc in scored:
                    sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
                    budget = data.length_budget(sum(len(s) for s in sl), "fixed")
                    sel = plan.select_with_finale_quota(sc, sl, budget, final_frac=ff, quota=q)
                    pred = "\n".join(sents[i] for i in sel)
                    r = metrics.rouge_all(pred, refs[ex.id])
                    r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
                n = len(scored)
                grid.append({"final_frac": ff, "quota": q, "rouge1": round(r1 / n, 2), "rouge2": round(r2 / n, 2)})
                print(f"final_frac={ff} quota={q}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")
        best = max(grid, key=lambda g: g["rouge2"])
        out = ROOT / "runs" / EXPERIMENT / f"tuning_{a.split}_plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"grid": grid, "best": best}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"best {best} -> {out}")
        return

    out = ROOT / "runs" / EXPERIMENT / a.split / f"seed{a.seed}"
    rows = []
    t0 = time.time()
    for ex, sc in scored:
        sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(s) for s in sl), "fixed")
        sel = plan.select_with_finale_quota(sc, sl, budget, final_frac=a.final_frac, quota=a.quota)
        rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in sel), "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": "fixed", "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel)),
                              "final_frac": a.final_frac, "quota": a.quota}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": a.seed, "checkpoint": str(CK),
           "budget_mode": "fixed", "window": ck["hparams"]["window"],
           "component": "finale quota in selection (plan.select_with_finale_quota)",
           "final_frac": a.final_frac, "quota": a.quota, "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} predictions to {out}")


if __name__ == "__main__":
    main()
