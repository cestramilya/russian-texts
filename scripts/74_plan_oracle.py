"""Plan-constrained oracle: re-label the training set so the labels themselves cover the book.

The global greedy oracle concentrates on bigram-dense stretches, which is why the scorer learned to
ignore coverage. Here the oracle is run inside each of the 25 segments with a budget equal to that
segment's reference share, so the positive set is forced to spread over the book. Everything else
(the model, the features, the selection) stays the same.

  python scripts/74_plan_oracle.py --stage labels --split train
  python scripts/74_plan_oracle.py --stage train
  python scripts/74_plan_oracle.py --stage eval --split validation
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

ROOT = Path(__file__).resolve().parents[1]
PLAN = data.CACHE_DIR / "plan"
OUT = data.CACHE_DIR / "oracle_labels_plan"
EXP = ROOT / "runs" / "ext_plan_oracle"
BUDGET = 900


def label_doc(ex):
    split = ex.meta["_split"]
    z = np.load(PLAN / split / f"{ex.id}.npz")
    share = z["share"].astype(np.float64)
    block = z["block"]
    nb = int(z["nb"])
    sl = data.doc_sentence_lemmas(ex)
    ref = data.lemmas(ex.summary)
    pos = set()
    for b in range(nb):
        rows = np.where(block == b)[0]
        if not len(rows):
            continue
        sub = [sl[i] for i in rows]
        idx, _ = hierext.greedy_oracle(sub, ref, max(1, int(share[b] * BUDGET)))
        pos |= {int(rows[j]) for j in idx}
    rec = {"id": ex.id, "positives": sorted(pos), "n_pos": len(pos),
           "selected_words": int(sum(len(sl[i]) for i in pos)), "plan_oracle": True}
    p = OUT / split / f"{ex.id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["labels", "train", "eval"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.stage == "labels":
        import multiprocessing as mp
        todo = []
        for ex in data.load_split(a.split, a.limit):
            if not (OUT / a.split / f"{ex.id}.json").exists():
                ex.meta["_split"] = a.split
                todo.append(ex)
        t0 = time.time()
        with mp.get_context("spawn").Pool(a.procs) as pool:
            for k, _ in enumerate(pool.imap_unordered(label_doc, todo, chunksize=1)):
                if (k + 1) % 50 == 0 or k + 1 == len(todo):
                    print(f"{k+1}/{len(todo)} ({(time.time()-t0)/60:.1f} min)", flush=True)
        print("->", OUT / a.split)
        return

    split_of = {}
    for s in data.SPLITS:
        for ex in data.load_split(s):
            split_of[ex.id] = s

    def label_fn(ex, idx):
        rec = json.loads((OUT / split_of[ex.id] / f"{ex.id}.json").read_text(encoding="utf-8"))
        pos = set(rec["positives"])
        return np.array([1.0 if int(i) in pos else 0.0 for i in idx], dtype=np.float32)

    if a.stage == "train":
        tr = hierext.DocStore("train", a.limit, label_fn=label_fn)
        va = hierext.DocStore("validation", None, label_fn=label_fn)
        run = EXP / "validation" / f"seed{a.seed}"
        stats = hierext.train(seed=a.seed, lr=1e-4, epochs=a.epochs, window=512,
                              ckpt_path=run / "model.pt", train_store=tr, val_store=va)
        (run / "config.json").write_text(json.dumps({"checkpoint": str(run / "model.pt"),
                                                     "hp_window": 512}), encoding="utf-8")
        print(json.dumps({k: stats[k] for k in ("best_epoch", "best_val_loss", "train_seconds")}))
        return

    run = EXP / "validation" / f"seed{a.seed}"
    model, ck = hierext.load_model(run / "model.pt")
    scores = hierext.predict_scores(model, a.split, int(ck["hparams"]["window"]), log=lambda *_: None)
    rows = []
    for ex in data.load_split(a.split, a.limit):
        sents = data.doc_sentences(ex); sl = data.doc_sentence_lemmas(ex)
        idx = hierext.select_sentences(scores[ex.id], sl, BUDGET)
        rows.append({"id": ex.id, "r2": metrics.rouge_all("\n".join(sents[i] for i in idx), ex.summary)["rouge2_lemma_f"],
                     "words": int(sum(len(sl[i]) for i in idx))})
    m = float(np.mean([r["r2"] for r in rows]))
    print(f"n={len(rows)} plan-oracle labels R2 {m:.2f} words {np.mean([r['words'] for r in rows]):.0f}")
    p = Path(a.out or ROOT / "results" / f"plan_oracle_{a.split}.json")
    p.write_text(json.dumps({"n": len(rows), "r2": m, "docs": rows}, indent=2), encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
