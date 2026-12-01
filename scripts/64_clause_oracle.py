"""Clause-level ceiling: does cutting sentences into clauses raise the oracle?

Russian literary sentences carry subordinate clauses, introductory phrases and dialogue tags that
never match the synopsis; at a 900-word budget they also crowd out content. If the oracle can pick
clauses, its ceiling rises, and the whole pipeline has room above 27.4.

  python scripts/64_clause_oracle.py --split validation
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
SPLIT = re.compile(r"(?<=[,;:—–])\s+|\s+[—–]\s+")
MIN_WORDS = 4


def clauses(sentence):
    parts = [p.strip(" ,;:—–") for p in SPLIT.split(sentence)]
    return [p for p in parts if len(data.words(p)) >= MIN_WORDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        sents = data.doc_sentences(ex)
        budget = len(ex.summary.split())
        # clause pool
        cl_text, cl_lemmas = [], []
        for s in sents:
            for c in clauses(s):
                cl_text.append(c)
                cl_lemmas.append(data.lemmas(c))
        # sentence pool
        sl = data.doc_sentence_lemmas(ex)
        ref = data.lemmas(ex.summary)
        idx_s, _ = hierext.greedy_oracle(sl, ref, budget)
        r_sent = metrics.rouge_all("\n".join(sents[i] for i in idx_s), ex.summary)["rouge2_lemma_f"]
        idx_c, _ = hierext.greedy_oracle(cl_lemmas, ref, budget)
        r_clause = metrics.rouge_all("\n".join(cl_text[i] for i in idx_c), ex.summary)["rouge2_lemma_f"]
        rows.append({"id": ex.id, "n_sent": len(sents), "n_clauses": len(cl_text),
                     "sent_oracle": r_sent, "clause_oracle": r_clause,
                     "avg_clause_words": float(np.mean([len(x) for x in cl_lemmas])) if cl_lemmas else 0})
        print(f"{ex.id}: sent {r_sent:.1f} clause {r_clause:.1f} ({len(cl_text)} clauses)", flush=True)
    agg = {"n_docs": len(rows),
           "sent_oracle": float(np.mean([r["sent_oracle"] for r in rows])),
           "clause_oracle": float(np.mean([r["clause_oracle"] for r in rows])),
           "clauses_per_doc": float(np.mean([r["n_clauses"] for r in rows])),
           "avg_clause_words": float(np.mean([r["avg_clause_words"] for r in rows])),
           "wall_seconds": round(time.time() - t0, 1)}
    out = Path(a.out or ROOT / "results" / f"clause_oracle_{a.split}.json")
    out.write_text(json.dumps({"aggregate": agg, "docs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("aggregate:", {k: round(v, 2) for k, v in agg.items()})
    print("->", out)


if __name__ == "__main__":
    main()
