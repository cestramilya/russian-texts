"""Style layer: prepend frequent synopsis connectives to selected sentences (CPU only).

36.7 % of the reference is "new lexicon" that extraction cannot reach: discourse markers such as
"в это время", "тем временем", "в итоге". Those are frequent across the 1100 training synopses, so
they can be inserted between extracted sentences without touching the selection. This tests the
upper bound of that layer: it can only add lemma matches.

  python scripts/67_style_layer.py --split validation
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MARKERS = ["в это время", "тем временем", "вскоре", "позже", "затем", "после этого",
           "в итоге", "в конце концов", "наконец", "однако", "тогда", "к этому времени",
           "в тот же день", "на следующий день", "через некоторое время", "в результате"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--run", default=str(ROOT / "runs" / "ext_hierext_ranknb" / "validation" / "seed42"))
    ap.add_argument("--every", type=int, default=3, help="insert one marker every N sentences")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "style_layer_validation.json"))
    a = ap.parse_args()

    df = Counter()
    for ex in data.load_split("train"):
        low = ex.summary.lower()
        for m in MARKERS:
            if m in low:
                df[m] += 1
    n_train = 1100
    ranked = [m for m, c in df.most_common() if c / n_train >= 0.02]
    print("markers by document frequency:", [(m, round(df[m] / n_train, 3)) for m in ranked])

    preds = {}
    for line in (Path(a.run) / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        preds[r["id"]] = r

    base, styled = [], []
    added = []
    for ex in data.load_split(a.split, a.limit):
        p = preds.get(ex.id)
        if not p:
            continue
        sents = data.doc_sentences(ex)
        idx = p["sentence_indices"]
        base.append(metrics.rouge_all("\n".join(sents[i] for i in idx), ex.summary)["rouge2_lemma_f"])
        out, k = [], 0
        for j, i in enumerate(idx):
            s = sents[i]
            low = s.lower()
            if j > 0 and j % a.every == 0 and not any(low.startswith(m) for m in ranked):
                m = ranked[k % len(ranked)]
                k += 1
                s = m[0].upper() + m[1:] + ", " + s[0].lower() + s[1:]
                added.append(m)
            out.append(s)
        styled.append(metrics.rouge_all("\n".join(out), ex.summary)["rouge2_lemma_f"])
    print(f"n={len(base)} baseline {np.mean(base):.2f} styled {np.mean(styled):.2f} "
          f"(delta {np.mean(styled)-np.mean(base):+.2f}), insertions/doc {np.mean([len(x) for x in [added]]) if added else 0:.1f}, "
          f"wins {sum(1 for b,s in zip(base,styled) if s>b)}/{len(base)}")
    Path(a.out).write_text(json.dumps({"n": len(base), "baseline": float(np.mean(base)),
                                       "styled": float(np.mean(styled)), "markers": ranked}, indent=2),
                           encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
