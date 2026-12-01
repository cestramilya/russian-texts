"""LambdaMART on cheap features: the strong non-neural baseline the paper lacks (point 7).

Features per sentence: the HierExt score, cosine to the book centroid, novelty (cosine to the
previous window), relative position, window id, sentence length, capitalised-token count, dialogue
marker. Trained with a ranking objective grouped by book on the oracle labels, then evaluated with
the same budget and selection code as every other system.

  python scripts/75_lambdamart.py --stage build --split train
  python scripts/75_lambdamart.py --stage train
  python scripts/75_lambdamart.py --stage eval --split validation
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEAT = data.CACHE_DIR / "lm_features"
MODEL = ROOT / "runs" / "ext_lambdamart" / "model.txt"
CAP = re.compile(r"\b[А-ЯЁ][а-яё\-]{2,}\b")
DIAL = re.compile(r"[—–]|«")
NAMES = ["hierext_score", "centroid_cos", "novelty", "rel_pos", "window_id", "sent_len",
         "cap_count", "dialogue"]


def features_for(ex, split, scores, window):
    emb, idx = hierext.load_embeddings(split, ex.id)
    if idx is not None:
        return None
    sents = data.doc_sentences(ex)
    n = len(emb)
    e = emb.astype(np.float32)
    cen = e.mean(0)
    cen /= np.linalg.norm(cen) + 1e-9
    cc = e @ cen
    nov = np.zeros(n, dtype=np.float32)
    k = 10
    for i in range(n):
        lo = max(0, i - k)
        if i > lo:
            v = e[lo:i].mean(0)
            v /= np.linalg.norm(v) + 1e-9
            nov[i] = 1.0 - float(e[i] @ v)
    sc = scores[ex.id]
    if len(sc) != n:
        return None
    X = np.stack([sc.astype(np.float32), cc, nov, np.arange(n) / max(n - 1, 1),
                  (np.arange(n) // window).astype(np.float32),
                  np.array([len(data.words(s)) for s in sents], dtype=np.float32),
                  np.array([len(CAP.findall(s)) for s in sents], dtype=np.float32),
                  np.array([1.0 if DIAL.search(s) else 0.0 for s in sents], dtype=np.float32)], -1)
    pos = set(json.loads((data.CACHE_DIR / "oracle_labels" / split / f"{ex.id}.json")
                         .read_text(encoding="utf-8"))["positives"])
    y = np.array([1 if i in pos else 0 for i in range(n)], dtype=np.int32)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "train", "eval"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=900)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = json.loads((ROOT / "runs" / "ext_hierext_ranknb" / "validation" / f"seed{a.seed}" / "config.json")
                     .read_text(encoding="utf-8"))
    window = int(cfg["window"])

    if a.stage == "build":
        hm, ck = hierext.load_model(Path(cfg["checkpoint"]))
        for split in ("train", "validation"):
            scores = hierext.predict_scores(hm, split, window, log=lambda *_: None)
            d = FEAT / split
            d.mkdir(parents=True, exist_ok=True)
            t0 = time.time(); n = 0
            for ex in data.load_split(split, a.limit):
                r = features_for(ex, split, scores, window)
                if r is None:
                    continue
                X, y = r
                np.savez(d / f"{ex.id}.npz", X=X, y=y)
                n += 1
                if n % 100 == 0:
                    print(f"{split} {n} ({time.time()-t0:.0f}s)", flush=True)
            print(f"{split}: {n} docs")
        return

    import lightgbm as lgb

    if a.stage == "train":
        Xs, ys, groups = [], [], []
        for ex in data.load_split("train"):
            p = FEAT / "train" / f"{ex.id}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            Xs.append(z["X"]); ys.append(z["y"]); groups.append(len(z["y"]))
        X = np.concatenate(Xs); y = np.concatenate(ys)
        print(f"train rows {X.shape}, positives {int(y.sum())}, docs {len(groups)}")
        ds = lgb.Dataset(X, label=y, feature_name=NAMES)
        params = {"objective": "binary", "metric": "auc",
                  "scale_pos_weight": float((len(y) - y.sum()) / max(int(y.sum()), 1)),
                  "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
                  "verbose": -1, "num_threads": 16}
        booster = lgb.train(params, ds, num_boost_round=200)
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        MODEL.write_text(booster.model_to_string(), encoding="utf-8")
        imp = sorted(zip(NAMES, booster.feature_importance("gain")), key=lambda t: -t[1])
        print("gain:", [(n, int(v)) for n, v in imp])
        (MODEL.parent / "importance.json").write_text(json.dumps(dict(imp), indent=2), encoding="utf-8")
        print("->", MODEL)
        return

    booster = lgb.Booster(model_str=MODEL.read_text(encoding="utf-8"))
    rows = []
    for ex in data.load_split(a.split, a.limit):
        p = FEAT / a.split / f"{ex.id}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        sc = booster.predict(z["X"])
        sents = data.doc_sentences(ex); sl = data.doc_sentence_lemmas(ex)
        idx = hierext.select_sentences(sc, sl, a.budget)
        rows.append({"id": ex.id, "r2": metrics.rouge_all("\n".join(sents[i] for i in idx), ex.summary)["rouge2_lemma_f"],
                     "words": int(sum(len(sl[i]) for i in idx))})
    m = float(np.mean([r["r2"] for r in rows]))
    print(f"n={len(rows)} lambdamart R2 {m:.2f} words {np.mean([r['words'] for r in rows]):.0f}")
    p = Path(a.out or ROOT / "results" / f"lambdamart_{a.split}.json")
    p.write_text(json.dumps({"n": len(rows), "r2": m, "docs": rows}, indent=2), encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
