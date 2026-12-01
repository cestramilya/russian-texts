"""Length adaptation (I4): budget from a predicted reference length instead of a fixed 900 words.

Measured: reference length correlates with source length (rho = 0.84) and the oracle-length run
reaches R2 28.35 vs 27.39 for the oracle plan, so part of the gap is budget mismatch. This script
trains a ridge regressor on the train split (log source words, log sentences, chapters) and uses the
predicted length as the word budget, with the baseline's selection rule unchanged.

Modes:
  oracle     budget = true reference length (headroom probe, not deployable)
  predict    budget = predicted length x multiplier, clipped to the spec bounds

  python scripts/23_len.py --mode oracle --split validation
  python scripts/23_len.py --mode grid --split validation --mults 0.6,0.8,1.0,1.2
  python scripts/23_len.py --mode predict --split test --mult 1.0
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
from brifly import bookfeat, data, hierext, metrics  # noqa: E402

EXPERIMENT = "ext_hierext_len"
ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "runs" / "ext_hierext" / "checkpoints" / "lr0.0001_ep10_w512_seed42.pt"
MODEL_PATH = ROOT / "runs" / EXPERIMENT / "length_model.json"


def doc_features(ex):
    sents = data.doc_sentences(ex)
    lemmas = data.doc_sentence_lemmas(ex)
    words = sum(len(x) for x in lemmas)
    ch = bookfeat.chapter_index(sents)
    return np.array([np.log1p(words), np.log1p(len(sents)), float(ch.max() + 1)], dtype=np.float64)


def fit_length_model():
    if MODEL_PATH.exists():
        return json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    X, y = [], []
    for ex in data.load_split("train"):
        X.append(doc_features(ex))
        y.append(np.log1p(len(ex.summary.split())))
    X = np.asarray(X); y = np.asarray(y)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    A = np.c_[np.ones(len(Xs)), Xs]
    w = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ y)
    pred = A @ w
    rho = float(np.corrcoef(pred, y)[0, 1])
    m = {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "train_pearson_log": rho,
         "train_docs": len(y)}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"length model: train r(log) = {rho:.3f} on {len(y)} docs")
    return m


def predict_length(m, ex):
    x = doc_features(ex)
    xs = (x - np.asarray(m["mu"])) / np.asarray(m["sd"])
    a = np.r_[1.0, xs]
    return float(np.expm1(a @ np.asarray(m["w"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["oracle", "grid", "predict"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--mults", default="0.6,0.8,1.0,1.2")
    ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    model, ck = hierext.load_model(CK)
    device = next(model.parameters()).device
    lm = fit_length_model()
    docs = list(data.load_split(a.split, a.limit))
    scored = []
    for ex in docs:
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        scored.append((ex, hierext.score_document(model, emb, ck["hparams"]["window"], device)))
    print(f"[{time.strftime('%H:%M:%S')}] scored {len(scored)} docs")

    def run(budget_of, name):
        r1 = r2 = 0.0
        for ex, sc in scored:
            sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
            b = budget_of(ex, sl)
            sel = hierext.select_sentences(sc, sl, b)
            r = metrics.rouge_all("\n".join(sents[i] for i in sel), ex.summary)
            r1 += r["rouge1_lemma_f"]; r2 += r["rouge2_lemma_f"]
        n = len(scored)
        print(f"{name}: R1 {r1 / n:.2f} R2 {r2 / n:.2f}")
        return {"variant": name, "rouge1": round(r1 / n, 2), "rouge2": round(r2 / n, 2)}

    if a.mode == "oracle":
        res = run(lambda ex, sl: data.length_budget(0, "fixed", fixed=max(len(ex.summary.split()), 1)), "oracle length")
    elif a.mode == "grid":
        res = []
        for m in [float(x) for x in a.mults.split(",")]:
            res.append(run(lambda ex, sl, m=m: data.length_budget(0, "fixed",
                                                                  fixed=int(predict_length(lm, ex) * m)),
                           f"predicted x{m}"))
        res = {"grid": res, "best": max(res, key=lambda r: r["rouge2"])}
        (ROOT / "runs" / EXPERIMENT / f"tuning_{a.split}_len.json").parent.mkdir(parents=True, exist_ok=True)
        (ROOT / "runs" / EXPERIMENT / f"tuning_{a.split}_len.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"best {res['best']}")
        return
    else:
        out = ROOT / "runs" / EXPERIMENT / a.split / f"seed{a.seed}"
        rows = []
        t0 = time.time()
        for ex, sc in scored:
            sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
            b = data.length_budget(0, "fixed", fixed=int(predict_length(lm, ex) * a.mult))
            sel = hierext.select_sentences(sc, sl, b)
            rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in sel), "sentence_indices": sel,
                         "meta": {"budget": b, "budget_mode": "predicted", "source_sentences": len(sents),
                                  "summary_words": int(sum(len(sl[i]) for i in sel))}})
        out.mkdir(parents=True, exist_ok=True)
        data.write_predictions(out / "predictions.jsonl", rows)
        cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": a.seed, "checkpoint": str(CK),
               "budget_mode": "predicted", "mult": a.mult, "window": ck["hparams"]["window"],
               "component": "predicted reference length as budget (scripts/23_len.py)",
               "length_model": str(MODEL_PATH), "documents": len(rows),
               "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
               "predict_wall_seconds": round(time.time() - t0, 1)}
        (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {len(rows)} predictions to {out}")
        res = run(lambda ex, sl: int(predict_length(lm, ex) * a.mult), f"predicted x{a.mult}")


if __name__ == "__main__":
    main()
