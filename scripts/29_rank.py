"""Ranking-objective variant: add a pairwise margin loss between reference sentences and hard
negatives to the pointwise BCE, so training optimises the order of sentences (which is what
selection consumes) instead of independent probabilities.

  python scripts/29_rank.py --pw 1.0 --split validation
  python scripts/29_rank.py --pw 1.0 --split test --seeds 13,42,2024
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
from brifly import data, hierext, metrics  # noqa: E402

EXPERIMENT = "ext_hierext_rank"
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pw", type=float, required=True, help="weight of the pairwise term")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="comma list for test predictions")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--no-block", action="store_true", help="select without the trigram de-duplication")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else [a.seed]
    exp = EXPERIMENT + ("nb" if a.no_block else "")
    for s in seeds:
        ck = ROOT / "runs" / exp / "checkpoints" / f"rank_pw{a.pw}_w{a.window}_seed{s}.pt"
        if not ck.exists():
            info = hierext.train(s, a.lr, a.epochs, a.window, ck, limit=a.limit,
                                 pair_weight=a.pw, pair_k=a.k)
            print(f"seed {s}: best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f}")
        model, meta = hierext.load_model(ck)
        device = next(model.parameters()).device
        out = ROOT / "runs" / exp / a.split / f"seed{s}"
        rows, r1, r2 = [], 0.0, 0.0
        t0 = time.time()
        for ex in data.load_split(a.split, a.limit):
            emb, idx = hierext.load_embeddings(a.split, ex.id)
            if idx is not None:
                raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
            sc = hierext.score_document(model, emb, a.window, device)
            sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
            budget = data.length_budget(sum(len(x) for x in sl), "fixed")
            if a.no_block:
                from brifly import plan
                sel = plan.select_mmr(sc, sl, budget, 0.0)
            else:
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
        cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": s, "checkpoint": str(ck),
               "budget_mode": "fixed", "window": a.window, "pair_weight": a.pw, "pair_k": a.k,
               "component": "pairwise ranking loss (scripts/29_rank.py)",
               "documents": len(rows),
               "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
               "predict_wall_seconds": round(time.time() - t0, 1)}
        (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        if a.score:
            n = len(rows)
            print(f"seed {s}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")


if __name__ == "__main__":
    main()
