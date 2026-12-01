"""Two spatial probes on validation: stratified equal-budget selection and window calibration.

(1) Stratified: cut the book into 10 segments and give each an equal share of the 900-word budget,
then rank inside the segment with HierExt, with Lead (first sentences) and with a random control.
If stratified HierExt beats global HierExt in the most compressed quartile, the spatial diagnosis
has a fix; if not, the spatial hypothesis is dead for the cost of one run.
(2) Window calibration: z-score the scores inside each 512-sentence window before pooling, so that
windows are comparable.

  python scripts/73_spatial.py --split validation --segments 10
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
from brifly import data, hierext, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def pick(sc, sl, budget, order=None, overshoot=0.2):
    order = np.argsort(-sc, kind="stable") if order is None else order
    chosen, seen, total = [], set(), 0
    for i in order:
        w = len(sl[i])
        if w == 0:
            continue
        tri = set(zip(sl[i], sl[i][1:], sl[i][2:]))
        if tri & seen:
            continue
        if total + w > budget * (1 + overshoot):
            continue
        chosen.append(int(i)); seen |= tri; total += w
        if total >= budget:
            break
    return sorted(chosen)


def stratified(sc, sl, budget, segments, mode, rng):
    n = len(sl)
    size = max(1, n // segments)
    per = budget / segments
    chosen = []
    for b in range(segments):
        rows = np.arange(b * size, min((b + 1) * size, n) if b < segments - 1 else n)
        if not len(rows):
            continue
        if mode == "hierext":
            order = rows[np.argsort(-sc[rows], kind="stable")]
        elif mode == "lead":
            order = rows
        else:
            order = rng.permutation(rows)
        chosen += pick(sc, sl, per, order=order)
    return sorted(set(chosen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--budget", type=int, default=900)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "spatial_validation.json"))
    a = ap.parse_args()

    cfg = json.loads((ROOT / "runs" / "ext_hierext_ranknb" / "validation" / f"seed{a.seed}" / "config.json")
                     .read_text(encoding="utf-8"))
    hm, ck = hierext.load_model(Path(cfg["checkpoint"]))
    scores = hierext.predict_scores(hm, a.split, int(ck["hparams"]["window"]), log=lambda *_: None)

    rows = []
    rng = np.random.default_rng(0)
    for ex in data.load_split(a.split, a.limit):
        sents = data.doc_sentences(ex); sl = data.doc_sentence_lemmas(ex)
        sc = scores[ex.id].astype(np.float64)
        src = sum(len(s) for s in sl)
        ratio = len(ex.summary.split()) / max(src, 1)
        res = {}
        for name, idx in (("global", hierext.select_sentences(sc, sl, a.budget)),
                          ("strat_hierext", stratified(sc, sl, a.budget, a.segments, "hierext", rng)),
                          ("strat_lead", stratified(sc, sl, a.budget, a.segments, "lead", rng)),
                          ("strat_random", stratified(sc, sl, a.budget, a.segments, "random", rng))):
            res[name] = metrics.rouge_all("\n".join(sents[i] for i in idx), ex.summary)["rouge2_lemma_f"]
        # window calibration
        sc2 = sc.copy()
        w = int(ck["hparams"]["window"])
        for s0 in range(0, len(sc2), w):
            blk = sc2[s0:s0 + w]
            if blk.std() > 1e-9:
                sc2[s0:s0 + w] = (blk - blk.mean()) / blk.std()
        res["window_z"] = metrics.rouge_all("\n".join(sents[i] for i in hierext.select_sentences(sc2, sl, a.budget)),
                                            ex.summary)["rouge2_lemma_f"]
        rows.append({"id": ex.id, "ratio": ratio, **res})
    qs = np.quantile([r["ratio"] for r in rows], [0.25, 0.5, 0.75])
    print(f"n={len(rows)}")
    keys = ["global", "strat_hierext", "strat_lead", "strat_random", "window_z"]
    print("overall: " + ", ".join(f"{k} {np.mean([r[k] for r in rows]):.2f}" for k in keys))
    for qi, name in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        sel = [r for r in rows if (qi == 0 and r["ratio"] <= qs[0]) or
               (qi == 1 and qs[0] < r["ratio"] <= qs[1]) or
               (qi == 2 and qs[1] < r["ratio"] <= qs[2]) or (qi == 3 and r["ratio"] > qs[2])]
        print(f"{name} n={len(sel)}: " + ", ".join(f"{k} {np.mean([r[k] for r in sel]):.2f}" for k in keys))
    Path(a.out).write_text(json.dumps({"segments": a.segments, "overall": {k: float(np.mean([r[k] for r in rows])) for k in keys},
                                       "docs": rows}, indent=2), encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
