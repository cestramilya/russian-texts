"""Draft-guided extraction: use an abstractive draft as the coverage target.

The oracle (28.35 R2) is greedy selection against the reference, which is unavailable at test
time. A generated draft is a noisy stand-in: it carries the same events in summary style, so
selecting sentences that maximise overlap with the draft approximates the oracle without the
reference. This script measures that directly, plus two controls (the reference itself, and the
draft restricted to the scorer's top-K candidates).

  python scripts/58_draft_guided.py --split validation \
      --draft-run runs/abs_mlongt5/validation/seed42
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--draft-run", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    drafts = {r["id"]: r["summary"] for r in map(json.loads,
              (Path(a.draft_run) / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        if ex.id not in drafts:
            continue
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        budget = len(ex.summary.split())
        draft_lemmas = data.lemmas(drafts[ex.id])
        sel, _ = hierext.greedy_oracle(sl, draft_lemmas, budget)
        text = "\n".join(sents[i] for i in sel)
        r_draft = metrics.rouge_all(text, ex.summary)
        # control 1: greedy against the reference itself (the oracle, as a sanity check)
        sel_ref, _ = hierext.greedy_oracle(sl, data.lemmas(ex.summary), budget)
        r_ref = metrics.rouge_all("\n".join(sents[i] for i in sel_ref), ex.summary)
        # control 2: what the draft itself scores against the reference
        r_raw = metrics.rouge_all(drafts[ex.id], ex.summary)
        rows.append({"id": ex.id, "draft_guided_r2": r_draft["rouge2_lemma_f"],
                     "oracle_r2": r_ref["rouge2_lemma_f"], "draft_raw_r2": r_raw["rouge2_lemma_f"],
                     "words": int(sum(len(sl[i]) for i in sel))})
        print(f"{ex.id}: draft-guided {rows[-1]['draft_guided_r2']:.1f} oracle {rows[-1]['oracle_r2']:.1f} "
              f"raw draft {rows[-1]['draft_raw_r2']:.1f}", flush=True)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in
           ("draft_guided_r2", "oracle_r2", "draft_raw_r2", "words")}
    agg["n_docs"] = len(rows)
    agg["wall_seconds"] = round(time.time() - t0, 1)
    out = Path(a.out or ROOT / "results" / f"draft_guided_{a.split}.json")
    out.write_text(json.dumps({"aggregate": agg, "docs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("aggregate:", {k: round(v, 2) for k, v in agg.items()})
    print("->", out)


if __name__ == "__main__":
    main()
