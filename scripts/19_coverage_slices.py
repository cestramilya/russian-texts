"""Targeted slices for the name-coverage prototype: reference-name miss by source rank,
character coverage, ROUGE and length, per run directory (prototype step 7).

  python scripts/19_coverage_slices.py --split validation \
      --runs runs/ext_hierext/validation/seed42 runs/ext_hierext_cov/validation/seed42 \
      --out results/coverage_slices_validation.json

Reference-name rank: number of source sentences that mention the name lemma (same rule as
``metrics.proper_names``). "rank > 30" is the periphery slice from docs/ERROR_ANALYSIS.md
(54.3 % miss for HierExt); "rank <= 5" is the central-character slice.
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics, rouge_ru  # noqa: E402


def source_name_ranks(ex) -> dict[str, int]:
    import pickle
    p = data.CACHE_DIR / "name_ranks" / f"{ex.id}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    counts = Counter()
    for s in data.doc_sentences(ex):
        for j, tok in enumerate(data.words(s, lowercase=False)):
            if not tok[:1].isupper():
                continue
            low = tok.lower()
            if not data.is_proper_name(low):
                continue
            if j == 0 and not metrics._first_parse_is_name(low):
                continue
            counts[data.lemma(low)] += 1
    order = sorted(counts, key=lambda k: (-counts[k], k))
    ranks = {k: i + 1 for i, k in enumerate(order)}
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(ranks, f, protocol=pickle.HIGHEST_PROTOCOL)
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    refs = data.load_references(a.split)
    exs = {ex.id: ex for ex in data.load_split(a.split)}
    ranks = {i: source_name_ranks(ex) for i, ex in exs.items()}
    out = {"split": a.split, "runs": {}}
    for run in a.runs:
        preds = data.read_predictions(Path(run) / "predictions.jsonl")
        rows = []
        for doc_id, p in preds.items():
            ref = refs[doc_id]
            cand = p["summary"]
            names = metrics.proper_names(ref)
            matcher = metrics.NameMatcher(data.lemmas(cand), cand)
            miss_all = [x for x in names if not matcher.strict(x)]
            rk = ranks[doc_id]
            periph = [x for x in names if rk.get(x, 10 ** 6) > 30]
            central = [x for x in names if rk.get(x, 10 ** 6) <= 5]
            r = rouge_ru.rouge(cand, ref, norm="lemma")
            rows.append({
                "id": doc_id,
                "names_ref": len(names),
                "miss_all": len(miss_all) / len(names) if names else None,
                "miss_periph": (sum(1 for x in periph if not matcher.strict(x)) / len(periph)) if periph else None,
                "n_periph": len(periph),
                "miss_central": (sum(1 for x in central if not matcher.strict(x)) / len(central)) if central else None,
                "char_cov": metrics.character_coverage(names, data.lemmas(cand), cand),
                "rouge2": 100 * r["rouge2"], "rouge1": 100 * r["rouge1"],
                "words": len(data.words(cand)),
                "src_words": len(data.words(exs[doc_id].source_text)),
            })
        def mean(key):
            vals = [x[key] for x in rows if x[key] is not None]
            return round(100 * sum(vals) / len(vals), 3) if vals else None
        agg = {k: mean(k) for k in ("miss_all", "miss_periph", "miss_central", "char_cov")}
        agg["rouge2"] = round(sum(x["rouge2"] for x in rows) / len(rows), 3)
        agg["rouge1"] = round(sum(x["rouge1"] for x in rows) / len(rows), 3)
        agg["words"] = round(sum(x["words"] for x in rows) / len(rows), 1)
        agg["n_docs"] = len(rows)
        agg["n_docs_with_periph"] = sum(1 for x in rows if x["n_periph"])
        # periphery slice: documents whose reference has at least one rank>30 name
        per = [x for x in rows if x["n_periph"]]
        agg["periph_slice"] = {
            "n": len(per),
            "miss_periph": round(100 * sum(x["miss_periph"] for x in per) / len(per), 3) if per else None,
            "rouge2": round(sum(x["rouge2"] for x in per) / len(per), 3) if per else None,
        }
        out["runs"][run] = {"aggregate": agg, "per_doc": rows}
        print(json.dumps({run: agg}, ensure_ascii=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
