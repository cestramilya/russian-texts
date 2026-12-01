"""Build sentence-level rewrite pairs: (source sentence, reference sentence).

For every reference sentence we take the source sentence of the same book with the highest lemma
bigram overlap, requiring at least MIN_OVERLAP shared bigrams. The rewriter is trained on the train
split only; validation and test references are never seen during training.

  python scripts/26_build_pairs.py --split train --out cache/rewrite_pairs_train.jsonl
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIN_OVERLAP = 2
MAX_SRC_CHARS = 400
MIN_REF_CHARS = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="cache/rewrite_pairs_train.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    n_pairs = 0
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for ex in data.load_split(a.split, a.limit):
            src = data.doc_sentences(ex)
            lem = data.doc_sentence_lemmas(ex)
            index = defaultdict(list)
            bigrams = []
            for i, sl in enumerate(lem):
                bg = set(zip(sl, sl[1:])) if len(sl) > 1 else set()
                bigrams.append(bg)
                for b in bg:
                    index[b].append(i)
            for ref in data.sentences(ex.summary):
                ref = ref.strip()
                if len(ref) < MIN_REF_CHARS:
                    continue
                rl = data.lemmas(ref)
                rb = set(zip(rl, rl[1:])) if len(rl) > 1 else set()
                if not rb:
                    continue
                score = defaultdict(int)
                for b in rb:
                    for i in index.get(b, ()):
                        score[i] += 1
                if not score:
                    continue
                best = max(score.items(), key=lambda kv: (kv[1], -kv[0]))
                if best[1] < MIN_OVERLAP:
                    continue
                s = src[best[0]]
                if len(s) > MAX_SRC_CHARS or len(s) < MIN_REF_CHARS:
                    continue
                f.write(json.dumps({"source": s, "target": ref, "doc": ex.id,
                                    "overlap": best[1]}, ensure_ascii=False) + "\n")
                n_pairs += 1
            if n_pairs and n_pairs % 20000 < 60:
                print(f"  {n_pairs} pairs, {time.time() - t0:.0f}s")
    print(f"{n_pairs} pairs in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
