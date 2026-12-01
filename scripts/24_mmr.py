"""C4 prototype: metric-aware set selection (MMR over lemma bigrams).

Top-k by independent sentence score ignores that ROUGE-2 rewards bigram coverage: two selected
sentences that say the same thing add nothing. This variant scores a candidate by its own score
discounted by the share of its lemma bigrams already covered by the selection:

    value(i) = s_i * (1 - lam * covered_bigram_share(i))

lam is tuned on validation only; lam = 0 reproduces the baseline rule up to the trigram block.

  python scripts/24_mmr.py --mode grid --split validation --lams 0,0.1,0.2,0.3,0.5
  python scripts/24_mmr.py --mode predict --split test --lam 0.2 --seed 42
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
from brifly import data, hierext, metrics  # noqa: E402

EXPERIMENT = "ext_hierext_mmr"
ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "runs" / "ext_hierext" / "checkpoints" / "lr0.0001_ep10_w512_seed42.pt"


def select_mmr(scores, sent_lemmas, budget, lam):
    n = len(scores)
    bigr = [set(zip(sl, sl[1:])) if len(sl) > 1 else set() for sl in sent_lemmas]
    lens = np.array([len(sl) for sl in sent_lemmas])
    remaining = np.ones(n, dtype=bool)
    covered = set()
    chosen, total = [], 0
    while total < budget and remaining.any():
        cand = np.flatnonzero(remaining)
        val = np.empty(len(cand))
        for j, i in enumerate(cand):
            b = bigr[i]
            share = len(b & covered) / len(b) if b else 0.0
            val[j] = scores[i] * (1.0 - lam * share)
        k = int(cand[int(np.argmax(val))])
        if lens[k] == 0:
            remaining[k] = False
            continue
        if total + lens[k] > budget:
            break
        chosen.append(k)
        total += int(lens[k])
        covered |= bigr[k]
        remaining[k] = False
    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["grid", "predict"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--lams", default="0,0.1,0.2,0.3,0.5")
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    ck_path = ROOT / "runs" / "ext_hierext" / "checkpoints" / f"lr0.0001_ep10_w512_seed{a.seed}.pt"
    model, ck = hierext.load_model(ck_path)
    device = next(model.parameters()).device
    docs = list(data.load_split(a.split, a.limit))
    scored = []
    for ex in docs:
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        scored.append((ex, hierext.score_document(model, emb, ck["hparams"]["window"], device)))
    print(f"[{time.strftime('%H:%M:%S')}] scored {len(scored)} docs")

    if a.mode == "grid":
        rows = []
        for lam in [float(x) for x in a.lams.split(",")]:
            r1 = r2 = 0.0
            for ex, sc in scored:
                sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
                budget = data.length_budget(sum(len(x) for x in sl), "fixed")
                sel = select_mmr(sc, sl, budget, lam)
                r = metrics.rouge_all("\n".join(sents[i] for i in sel), ex.summary)
                r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
            n = len(scored)
            rows.append({"lam": lam, "rouge1": round(r1 / n, 2), "rouge2": round(r2 / n, 2)})
            print(f"lam={lam}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")
        out = ROOT / "runs" / EXPERIMENT / f"tuning_{a.split}_mmr.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        best = max(rows, key=lambda r: r["rouge2"])
        out.write_text(json.dumps({"grid": rows, "best": best}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"best {best} -> {out}")
        return

    out = ROOT / "runs" / EXPERIMENT / a.split / f"seed{a.seed}"
    if (out / "predictions.jsonl").exists() and not a.force:
        print(f"{out} exists, nothing to do")
        return
    rows = []
    t0 = time.time()
    for ex, sc in scored:
        sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(x) for x in sl), "fixed")
        sel = select_mmr(sc, sl, budget, a.lam)
        rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in sel), "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": "fixed", "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel))}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": a.seed, "checkpoint": str(CK),
           "budget_mode": "fixed", "window": ck["hparams"]["window"], "lam": a.lam,
           "component": "bigram-coverage MMR selection (scripts/24_mmr.py)",
           "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} predictions to {out}")


if __name__ == "__main__":
    main()
