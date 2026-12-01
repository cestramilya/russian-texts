"""Oracle ablations: break one property of the ceiling at a time and measure the R2 loss.

Variants (all at the reference word budget, same as ext_oracle):
  full        greedy oracle over every eligible sentence (the ceiling)
  no_finale   candidate pool without the last 10 % of the book
  no_periph   pool without sentences that mention only peripheral characters
              (characters confined to <= 20 % of chapters)
  uniform     evenly spaced sentences instead of ROUGE-greedy selection

The point is to learn which property actually has a ceiling before building a component
for it (docs/PLAN_METRICS_V2.md §3).

  python scripts/51_oracle_ablations.py --split validation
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

ROOT = Path(__file__).resolve().parents[1]


def peripheral_mask(sents):
    """True for sentences whose mentioned names are all confined to <= 20 % of chapters."""
    ch = bookfeat.chapter_index(sents)
    n_ch = int(ch.max()) + 1
    names = bookfeat._name_keys(sents)
    chapters = {}
    for i, ks in enumerate(names):
        for k in ks:
            chapters.setdefault(k, set()).add(int(ch[i]))
    span = {k: len(v) / n_ch for k, v in chapters.items()}
    mask = np.zeros(len(sents), dtype=bool)
    for i, ks in enumerate(names):
        if ks and max(span[k] for k in ks) <= 0.2:
            mask[i] = True
    return mask


def select_uniform(n_sents, sl, budget):
    avg = max(1.0, sum(len(s) for s in sl) / max(n_sents, 1))
    k = max(1, int(budget / avg))
    if k >= n_sents:
        return list(range(n_sents))
    idx = np.linspace(0, n_sents - 1, k).round().astype(int)
    out, words = [], 0
    for i in idx:
        if words + len(sl[i]) > budget * 1.1:
            continue
        out.append(int(i))
        words += len(sl[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or ROOT / "results" / f"oracle_ablations_{a.split}.json")

    rows = []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        sents = data.doc_sentences(ex)
        sl = data.doc_sentence_lemmas(ex)
        ref = data.lemmas(ex.summary)
        budget = len(ex.summary.split())
        n = len(sents)
        if n < 20:
            continue
        variants = {}
        # full ceiling
        idx, _ = hierext.greedy_oracle(sl, ref, budget)
        variants["full"] = idx
        # no finale: last 10 % of sentences are not eligible
        keep = np.arange(n) < int(0.9 * n)
        sub = [sl[i] for i in range(n) if keep[i]]
        idx_sub, _ = hierext.greedy_oracle(sub, ref, budget)
        variants["no_finale"] = [int(i) for i in np.flatnonzero(keep)[idx_sub]]
        # no peripheral characters
        pm = peripheral_mask(sents)
        keep2 = ~pm
        sub2 = [sl[i] for i in range(n) if keep2[i]]
        idx2, _ = hierext.greedy_oracle(sub2, ref, budget)
        variants["no_periph"] = [int(i) for i in np.flatnonzero(keep2)[idx2]]
        # uniform positions
        variants["uniform"] = select_uniform(n, sl, budget)
        row = {"id": ex.id, "n_sentences": n, "budget": budget, "variants": {}}
        for name, sel in variants.items():
            text = "\n".join(sents[i] for i in sel)
            r = metrics.rouge_all(text, ex.summary)
            row["variants"][name] = {"r2": r["rouge2_lemma_f"], "r1": r["rouge1_lemma_f"],
                                     "words": int(sum(len(sl[i]) for i in sel)), "n": len(sel)}
        rows.append(row)
        print(f"{ex.id}: " + " ".join(f"{k}={v['r2']:.1f}" for k, v in row["variants"].items()), flush=True)

    keys = ["full", "no_finale", "no_periph", "uniform"]
    agg = {k: float(np.mean([r["variants"][k]["r2"] for r in rows])) for k in keys}
    agg_words = {k: float(np.mean([r["variants"][k]["words"] for r in rows])) for k in keys}
    res = {"split": a.split, "n_docs": len(rows), "mean_r2": agg, "mean_words": agg_words,
           "loss_vs_full": {k: agg["full"] - agg[k] for k in keys}, "docs": rows,
           "wall_seconds": round(time.time() - t0, 1)}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("mean R2:", {k: round(v, 2) for k, v in agg.items()})
    print("loss vs full:", {k: round(v, 2) for k, v in res["loss_vs_full"].items()})
    print("->", out)


if __name__ == "__main__":
    main()
