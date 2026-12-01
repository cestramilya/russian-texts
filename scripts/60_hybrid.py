"""Hybrid re-ranking: scorer utility + overlap with an abstractive draft.

Neither pure draft-guided selection (4.97) nor the scorer alone (11.1) is enough. This script
re-ranks the scorer's candidate pool with a bonus for sentences that cover the draft's bigrams,
which brings summary-style content (names, events) into the selection without letting the weak
draft dictate it. CPU only: candidates and scores are cached.

  python scripts/60_hybrid.py --split validation --draft-run runs/abs_mlongt5/validation/seed42
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
from collections import Counter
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
        chosen.append(i)
        seen |= tri
        total += w
        if total >= budget:
            break
    return chosen, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--draft-run", required=True)
    ap.add_argument("--alphas", default="0,0.2,0.5,1,2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    drafts = {r["id"]: r["summary"] for r in map(json.loads,
              (Path(a.draft_run) / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    alphas = [float(x) for x in a.alphas.split(",")]
    res = {al: [] for al in alphas}
    for ex in data.load_split(a.split, a.limit):
        if ex.id not in drafts:
            continue
        z = np.load(CACHE / a.split / f"{ex.id}.npz")
        cand = z["cand"].astype(np.int64)
        score = z["pos_feat"][:, 1].astype(np.float64)
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        budget = len(ex.summary.split())
        dbg = Counter(b for b in zip(data.lemmas(drafts[ex.id]), data.lemmas(drafts[ex.id])[1:]))
        ov = np.zeros(len(cand))
        for j, i in enumerate(cand):
            sli = sl[int(i)]
            c = Counter(b for b in zip(sli, sli[1:]) if b in dbg)
            ov[j] = sum(min(v, dbg[b]) for b, v in c.items()) / max(len(sli) - 1, 1)
        s = (score - score.mean()) / (score.std() + 1e-9)
        for al in alphas:
            hy = s + al * ov
            sel, _ = select(hy, sl, cand, budget)
            text = "\n".join(sents[i] for i in sel)
            res[al].append(metrics.rouge_all(text, ex.summary)["rouge2_lemma_f"])
    out = {str(al): float(np.mean(v)) for al, v in res.items()}
    print("R2 by alpha:", {k: round(v, 2) for k, v in out.items()})
    p = Path(a.out or ROOT / "results" / f"hybrid_{a.split}.json")
    p.write_text(json.dumps({"split": a.split, "draft_run": a.draft_run, "r2": out,
                             "n_docs": len(res[alphas[0]])}, indent=2), encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
