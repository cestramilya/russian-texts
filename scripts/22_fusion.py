"""Quality-oriented variants on top of HierExt: seed ensemble + book-level query boost.

Both are inference-side (no retraining) and keep the baseline's budget and selection rule:
  ensemble  mean sentence probability over the seed checkpoints (variance reduction)
  query     s' = s + beta * cos(emb_i, q), q = normalised mean embedding of the top-k sentences
            by the base score (a document-level "what is this book about" direction)

  python scripts/22_fusion.py --mode grid --split validation --betas 0,0.05,0.1,0.2 --topk 20
  python scripts/22_fusion.py --mode predict --split test --beta 0.1 --topk 20 --seeds 13,42,2024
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

EXPERIMENT = "ext_hierext_q"
ROOT = Path(__file__).resolve().parents[1]
CK_DIR = ROOT / "runs" / "ext_hierext" / "checkpoints"
SEEDS = (13, 42, 2024)


def load_models(seeds):
    out = []
    for s in seeds:
        m, ck = hierext.load_model(CK_DIR / f"lr0.0001_ep10_w512_seed{s}.pt")
        out.append((m, ck))
    return out


def score_ensemble(models, emb, window, device, batch=32):
    acc = None
    for m, _ in models:
        p = hierext.score_document(m, emb, window, device, batch_size=batch)
        acc = p if acc is None else acc + p
    return acc / len(models)


def query_boost(scores, emb, beta, topk):
    if beta <= 0:
        return scores
    k = min(topk, len(scores))
    top = np.argsort(-scores)[:k]
    q = emb[top].astype(np.float32).mean(0)
    nq = np.linalg.norm(q)
    if nq == 0:
        return scores
    q /= nq
    e = emb.astype(np.float32)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
    sim = e @ q
    return scores + beta * sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["grid", "predict"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--seeds", default="13,42,2024")
    ap.add_argument("--betas", default="0,0.05,0.1,0.2")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    seeds = tuple(int(x) for x in a.seeds.split(","))
    models = load_models(seeds)
    device = next(models[0][0].parameters()).device
    window = models[0][1]["hparams"]["window"]
    docs = list(data.load_split(a.split, a.limit))
    print(f"[{time.strftime('%H:%M:%S')}] {len(models)} checkpoints, {len(docs)} docs of {a.split}")

    if a.mode == "grid":
        refs = {ex.id: ex.summary for ex in docs}
        base = None
        rows = []
        scored = []
        for ex in docs:
            emb, idx = hierext.load_embeddings(a.split, ex.id)
            if idx is not None:
                raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
            scored.append((ex, emb, score_ensemble(models, emb, window, device)))
        for beta in [float(x) for x in a.betas.split(",")]:
            r1 = r2 = 0.0
            for ex, emb, sc in scored:
                s = query_boost(sc, emb, beta, a.topk)
                sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
                budget = data.length_budget(sum(len(x) for x in sl), "fixed")
                sel = hierext.select_sentences(s, sl, budget)
                r = metrics.rouge_all("\n".join(sents[i] for i in sel), refs[ex.id])
                r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
            n = len(scored)
            rows.append({"beta": beta, "topk": a.topk, "rouge1": round(r1 / n, 2), "rouge2": round(r2 / n, 2)})
            print(f"beta={beta}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")
        best = max(rows, key=lambda r: r["rouge2"])
        out = ROOT / "runs" / EXPERIMENT / f"tuning_{a.split}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"ensemble_seeds": seeds, "grid": rows, "best": best},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"best {best} -> {out}")
        return

    out = ROOT / "runs" / EXPERIMENT / a.split / "seedens"
    rows = []
    t0 = time.time()
    for ex in docs:
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        sc = query_boost(score_ensemble(models, emb, window, device), emb, a.beta, a.topk)
        sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(x) for x in sl), "fixed")
        sel = hierext.select_sentences(sc, sl, budget)
        rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in sel), "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": "fixed", "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel))}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": "ens", "checkpoints": list(seeds),
           "budget_mode": "fixed", "window": window, "beta": a.beta, "topk": a.topk,
           "component": "seed ensemble + book-level query boost (scripts/22_fusion.py)",
           "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} predictions to {out}")


if __name__ == "__main__":
    main()
