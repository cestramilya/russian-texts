"""I4: predicted reference length instead of a fixed 900-word budget (CPU only).

Fits log(reference words) on log(source words) over the training split, then re-selects from the
cached candidate pool at the predicted budget and compares with the same pool at the fixed budget,
so the length effect is isolated from the pool restriction.

  python scripts/63_len_pred.py --split validation
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = data.CACHE_DIR / "candidates"


def select(sc, sl, cand, budget, overshoot=1.2):
    order = np.argsort(-sc, kind="stable")
    seen, chosen, total = set(), [], 0
    limit = budget * (1 + overshoot)
    for j in order:
        i = int(cand[j])
        w = len(sl[i])
        if w == 0:
            continue
        tri = set(zip(sl[i], sl[i][1:], sl[i][2:]))
        if tri & seen:
            continue
        if total + w > limit:
            continue
        chosen.append(i); seen |= tri; total += w
        if total >= budget:
            break
    return chosen, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    xs, ys = [], []
    for ex in data.load_split("train"):
        src = sum(len(s) for s in data.doc_sentence_lemmas(ex))
        xs.append(np.log(max(src, 1)))
        ys.append(np.log(max(len(ex.summary.split()), 1)))
    xs, ys = np.array(xs), np.array(ys)
    b, a0 = np.polyfit(xs, ys, 1)
    resid = ys - (b * xs + a0)
    print(f"fit: log(ref) = {a0:.3f} + {b:.3f} * log(src), residual sd {resid.std():.3f}")

    fixed, pred = [], []
    for ex in data.load_split(a.split, a.limit):
        z = np.load(CACHE / a.split / f"{ex.id}.npz")
        cand = z["cand"].astype(np.int64)
        sc = z["pos_feat"][:, 1].astype(np.float64)
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        src = sum(len(s) for s in sl)
        b_pred = int(np.exp(a0 + b * np.log(max(src, 1))))
        b_pred = int(np.clip(b_pred, 300, 2000))
        for budget, store in ((900, fixed), (b_pred, pred)):
            sel, _ = select(sc, sl, cand, budget)
            text = "\n".join(sents[i] for i in sel)
            store.append(metrics.rouge_all(text, ex.summary)["rouge2_lemma_f"])
    print(f"fixed 900: {np.mean(fixed):.2f}   predicted length: {np.mean(pred):.2f} "
          f"(delta {np.mean(pred)-np.mean(fixed):+.2f})")
    p = Path(a.out or ROOT / "results" / f"len_pred_{a.split}.json")
    p.write_text(json.dumps({"split": a.split, "n": len(fixed), "coef": [float(a0), float(b)],
                             "fixed_900": float(np.mean(fixed)), "predicted": float(np.mean(pred))},
                            indent=2), encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
