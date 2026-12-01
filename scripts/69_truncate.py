"""Sentence trimming: cut selected sentences at a word limit (CPU only).

Reference sentences average 12.2 words, extracted ones 13.1, and the tails of long literary
sentences are dialogue tags, subordinate clauses and asides that never appear in a synopsis.
Trimming the tail of each selected sentence should raise precision without touching the selection.

  python scripts/69_truncate.py --split validation --ks 10,15,20,25,30
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOK = re.compile(r"\S+")


def trim(sentence, k):
    parts = TOK.findall(sentence)
    if len(parts) <= k:
        return sentence
    out = " ".join(parts[:k])
    # cut at the last clause boundary so the fragment stays readable
    m = list(re.finditer(r"[,;:—–]", out))
    if m and m[-1].start() > len(out) * 0.5:
        out = out[:m[-1].start()]
    return out.rstrip(" ,;:—–") + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--run", default=str(ROOT / "runs" / "ext_hierext_ranknb" / "validation" / "seed42"))
    ap.add_argument("--ks", default="10,15,20,25,30")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "truncate_validation.json"))
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]

    preds = {}
    for line in (Path(a.run) / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        preds[r["id"]] = r

    base = []
    res = {k: [] for k in ks}
    for ex in data.load_split(a.split, a.limit):
        p = preds.get(ex.id)
        if not p:
            continue
        sents = data.doc_sentences(ex)
        idx = p["sentence_indices"]
        base.append(metrics.rouge_all("\n".join(sents[i] for i in idx), ex.summary)["rouge2_lemma_f"])
        for k in ks:
            txt = "\n".join(trim(sents[i], k) for i in idx)
            res[k].append(metrics.rouge_all(txt, ex.summary)["rouge2_lemma_f"])
    print(f"n={len(base)} baseline {np.mean(base):.2f}")
    for k in ks:
        print(f"  trim {k}: {np.mean(res[k]):.2f} (delta {np.mean(res[k])-np.mean(base):+.2f}, "
              f"wins {sum(1 for b,s in zip(base,res[k]) if s>b)}/{len(base)})")
    Path(a.out).write_text(json.dumps({"n": len(base), "baseline": float(np.mean(base)),
                                       "trim": {str(k): float(np.mean(v)) for k, v in res.items()}},
                                      indent=2), encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
