"""Lever 1: graded labels instead of the binary "in the oracle" label.

For every training document the oracle's greedy order gives each chosen sentence a marginal
ROUGE-2 gain (how much the summary's ROUGE-2 rises when the sentence is added). Those gains are
the training target, normalised to [0, 1]: the scorer learns how much a sentence is worth, not
merely whether it belongs to one particular oracle set. This attacks the measured failure mode
(the scorer selects sentences with the profile of the source, not of the reference).

  python scripts/59_graded.py --stage labels
  python scripts/59_graded.py --stage train --seed 42
  python scripts/59_graded.py --stage predict --split validation --seed 42
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = data.CACHE_DIR / "graded"
EXP = "ext_hierext_graded"


def gains_order(sent_lemmas, ref_lemmas, budget, overshoot=0.2):
    """Greedy oracle that also records the marginal ROUGE-2 gain of each step."""
    ref_bg = Counter(zip(ref_lemmas, ref_lemmas[1:]))
    if not ref_bg or not sent_lemmas:
        return [], []
    bid = {b: i for i, b in enumerate(ref_bg)}
    refc = np.array([ref_bg[b] for b in bid], dtype=np.float64)
    R = float(refc.sum())
    rows, cols, vals, cand = [], [], [], []
    for i, sl in enumerate(sent_lemmas):
        c = Counter(b for b in zip(sl, sl[1:]) if b in bid)
        if not c:
            continue
        r = len(cand)
        cand.append(i)
        for b, v in c.items():
            rows.append(r); cols.append(bid[b]); vals.append(v)
    if not cand:
        return [], []
    rows = np.array(rows); cols = np.array(cols); vals = np.array(vals, dtype=np.float64)
    cand = np.array(cand)
    m = len(cand)
    wl = np.array([len(sent_lemmas[i]) for i in cand], dtype=np.float64)
    nb = np.maximum(wl - 1, 0)
    ref_at = refc[cols]
    cS = np.zeros(len(refc))
    used = np.zeros(m, dtype=bool)
    overlap = cand_bg = words = 0.0
    best_f = 0.0
    limit = budget * (1 + overshoot)
    order, gains = [], []
    while True:
        cur = cS[cols]
        new = np.minimum(ref_at, cur + vals) - np.minimum(ref_at, cur)
        gain = np.bincount(rows, weights=new, minlength=m)
        f = 2.0 * (overlap + gain) / (cand_bg + nb + R)
        f[used | (words + wl > limit)] = -1.0
        j = int(np.argmax(f))
        if f[j] <= best_f:
            break
        used[j] = True
        order.append(int(cand[j]))
        gains.append(float(f[j] - best_f))
        sel = rows == j
        cS[cols[sel]] += vals[sel]
        overlap += gain[j]
        cand_bg += nb[j]
        words += wl[j]
        best_f = float(f[j])
        if words >= budget:
            break
    return order, gains


def label_path(split, doc_id):
    return CACHE / split / f"{doc_id}.npz"


def build_labels(split, limit=None):
    out = CACHE / split
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    for ex in data.load_split(split, limit):
        p = label_path(split, ex.id)
        if p.exists():
            n += 1
            continue
        sl = data.doc_sentence_lemmas(ex)
        ref = data.lemmas(ex.summary)
        budget = len(ex.summary.split())
        order, gains = gains_order(sl, ref, budget)
        idx = np.array(order, dtype=np.int64)
        g = np.array(gains, dtype=np.float32)
        if g.size:
            g = g / max(g.max(), 1e-6)
        np.savez_compressed(p, idx=idx, gain=g, n=np.int32(len(sl)))
        n += 1
        if n % 100 == 0:
            print(f"{n} docs {time.time()-t0:.0f}s", flush=True)
    print(f"labels for {n} docs in {time.time()-t0:.0f}s -> {out}")


def make_label_fn(split):
    def fn(ex, positions):
        p = label_path(split, ex.id)
        y = np.zeros(len(positions), dtype=np.float32)
        if not p.exists():
            return y
        z = np.load(p)
        idx, gain = z["idx"], z["gain"]
        pos = {int(i): float(g) for i, g in zip(idx, gain)}
        for k, i in enumerate(positions):
            y[k] = pos.get(int(i), 0.0)
        return y
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["labels", "train", "predict"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pw", type=float, default=None, help="override pos_weight (soft labels otherwise inflate it)")
    a = ap.parse_args()

    if a.stage == "labels":
        build_labels("train", a.limit)
        build_labels("validation", a.limit)
        return

    tag = f"_pw{a.pw:g}" if a.pw is not None else ""
    ck = ROOT / "runs" / EXP / "checkpoints" / f"graded_lr{a.lr}_ep{a.epochs}_w{a.window}_seed{a.seed}{tag}.pt"
    if a.stage == "train":
        if ck.exists() and not a.force:
            print(f"{ck} exists")
            return
        tr = hierext.DocStore("train", a.limit, label_fn=make_label_fn("train"))
        va = hierext.DocStore("validation", a.limit, label_fn=make_label_fn("validation"))
        print(f"train docs {len(tr.docs)}, soft-label mass {tr.n_pos():.0f}", flush=True)
        info = hierext.train(a.seed, a.lr, a.epochs, a.window, ck, limit=a.limit,
                             train_store=tr, val_store=va, pw_override=a.pw)
        print(f"best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f} "
              f"({info['train_seconds']} s) -> {ck}")
        return

    model, meta = hierext.load_model(ck)
    device = next(model.parameters()).device
    out = ROOT / "runs" / EXP / a.split / f"seed{a.seed}"
    rows = []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        sc = hierext.score_document(model, emb, a.window, device)
        sents = data.doc_sentences(ex)
        sl = data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(s) for s in sl), "fixed")
        sel = hierext.select_sentences(sc, sl, budget)
        text = "\n".join(sents[i] for i in sel)
        r = metrics.rouge_all(text, ex.summary)
        rows.append({"id": ex.id, "summary": text, "sentence_indices": sel,
                     "meta": {"budget": budget, "summary_words": int(sum(len(sl[i]) for i in sel)),
                              "rouge2_lemma_f": r["rouge2_lemma_f"], "rouge1_lemma_f": r["rouge1_lemma_f"]}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    print(f"{a.split}: {len(rows)} docs R1 {np.mean([x['meta']['rouge1_lemma_f'] for x in rows]):.2f} "
          f"R2 {np.mean([x['meta']['rouge2_lemma_f'] for x in rows]):.2f} "
          f"words {np.mean([x['meta']['summary_words'] for x in rows]):.0f} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
