"""Combined variant: seed ensemble of ranking-trained models + selection without the trigram block.

Both parts showed a positive (non-significant) validation effect on their own; this script measures
whether they add up. Budget and word count stay at the baseline's fixed 900.

  python scripts/30_ensemble_nb.py --split test --seeds 13,42,2024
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

EXPERIMENT = "ext_hierext_ranknb_ens"
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--seeds", default="13,42,2024")
    ap.add_argument("--pw", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    seeds = [int(x) for x in a.seeds.split(",")]
    models = []
    for s in seeds:
        ck = ROOT / "runs" / "ext_hierext_ranknb" / "checkpoints" / f"rank_pw{a.pw}_w512_seed{s}.pt"
        m, meta = hierext.load_model(ck)
        models.append((m, meta))
    device = next(models[0][0].parameters()).device

    out = ROOT / "runs" / EXPERIMENT / a.split / "seedens"
    if (out / "predictions.jsonl").exists() and not a.force:
        print(f"{out} exists, nothing to do")
    rows, r1, r2 = [], 0.0, 0.0
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        acc = None
        for m, meta in models:
            p = hierext.score_document(m, emb, meta["hparams"]["window"], device)
            acc = p if acc is None else acc + p
        sc = acc / len(models)
        sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(x) for x in sl), "fixed")
        sel = plan.select_mmr(sc, sl, budget, 0.0)
        summary = "\n".join(sents[i] for i in sel)
        rows.append({"id": ex.id, "summary": summary, "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": "fixed", "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel))}})
        if a.score:
            r = metrics.rouge_all(summary, ex.summary)
            r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": "ens", "checkpoints": seeds,
           "budget_mode": "fixed", "pair_weight": a.pw,
           "component": "ensemble of ranking-trained models + selection without trigram block",
           "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.score:
        n = len(rows)
        print(f"R1 {r1 / n:.2f} R2 {r2 / n:.2f}")


if __name__ == "__main__":
    main()
