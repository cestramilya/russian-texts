"""R2 vs CharCov trade-off curve for the coverage bonus, with two controls.

Curves (validation only; the test split is not touched):
  names       bonus for a sentence that introduces a new character name (I1)
  random      same bonus size and same dynamic structure, but pseudo-entities are assigned
              at random (control for "any novelty bonus would do")
  centrality  bonus only for top-30 characters (control for "the bonus is just popularity")

  python scripts/52_coverage_curve.py --from-run runs/ext_hierext/validation/seed42 \
      --mus 0,0.02,0.05,0.1,0.2
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import coverage, data, hierext, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", required=True)
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--mus", default="0,0.02,0.05,0.1,0.2")
    ap.add_argument("--modes", default="names,random,centrality")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "coverage_curve_validation.json"))
    a = ap.parse_args()

    parent = Path(a.from_run)
    cfg = json.loads((parent / "config.json").read_text(encoding="utf-8"))
    model, _ = hierext.load_model(Path(cfg["checkpoint"]))
    device = next(model.parameters()).device
    budget_mode = cfg["budget_mode"]
    window = int(cfg["hp_window"])

    exs = data.load_split(a.split, a.limit)
    print(f"scoring {len(exs)} documents", flush=True)
    t0 = time.time()
    cache = {}
    for ex in exs:
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        sents = data.doc_sentences(ex)
        cache[ex.id] = (hierext.score_document(model, emb, window, device),
                        data.doc_sentence_lemmas(ex), sents,
                        coverage.doc_name_entities(a.split, ex.id, sents),
                        metrics.proper_names(ex.summary), ex.summary)
    print(f"scored in {time.time() - t0:.0f} s", flush=True)

    mus = [float(x) for x in a.mus.split(",")]
    modes = a.modes.split(",")
    out = {"split": a.split, "parent_run": str(parent), "budget_mode": budget_mode, "curves": {}}
    for mode in modes:
        pts = []
        for mu in mus:
            r2, cc, words = [], [], []
            for doc, (sc, sl, sents, ents, ref_names, ref) in cache.items():
                budget = data.length_budget(sum(len(s) for s in sl), budget_mode)
                ranks = coverage.entity_ranks(ents)
                sel = coverage.select_with_coverage(sc, sl, ents, budget, mu=mu, ranks=ranks, mode=mode)
                text = "\n".join(sents[i] for i in sel)
                r = metrics.rouge_all(text, ref)
                r2.append(r["rouge2_lemma_f"])
                cc.append(metrics.character_coverage(ref_names, [l for i in sel for l in sl[i]], text))
                words.append(sum(len(sl[i]) for i in sel))
            import statistics
            cc_vals = [x for x in cc if x is not None]
            pts.append({"mu": mu, "r2": statistics.mean(r2),
                        "charcov": statistics.mean(cc_vals) if cc_vals else None,
                        "words": statistics.mean(words), "n": len(r2)})
            print(f"{mode} mu={mu}: R2 {pts[-1]['r2']:.2f} CharCov {pts[-1]['charcov']} words {pts[-1]['words']:.0f}",
                  flush=True)
        out["curves"][mode] = pts
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
