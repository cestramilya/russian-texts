"""Prototype: HierExt + name-coverage aware selection (one added component).

Example (grid on validation, never on test):
  python scripts/18_predict_coverage.py --from-run runs/ext_hierext/validation/seed42 \
      --split validation --mode grid --mus 0,0.02,0.05,0.1,0.2

Materialise the chosen mu (validation and test) and evaluate:
  python scripts/18_predict_coverage.py --from-run runs/ext_hierext/test/seed42 \
      --split test --mode predict --mu 0.05 --out runs/ext_hierext_cov/test/seed42
  python scripts/90_evaluate.py --run runs/ext_hierext_cov/test/seed42

`mu = 0` reproduces ext_hierext exactly (checked in --mode grid by comparing sentence
indices with the parent run).
"""
import sys as _sys, os as _os  # scripts/queue.py would shadow the stdlib "queue" module
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import coverage, data, hierext, rouge_ru  # noqa: E402

EXPERIMENT = "ext_hierext_cov"
ROOT = Path(__file__).resolve().parents[1]


def _rouge_pair(args):
    cand, ref = args
    return rouge_ru.rouge(cand, ref, norm="lemma")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-run", required=True, help="parent ext_hierext run dir (checkpoint + budget mode)")
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--mode", required=True, choices=["grid", "predict"])
    ap.add_argument("--mus", default="0,0.02,0.05,0.1,0.2", help="grid values (mode grid)")
    ap.add_argument("--mu", type=float, default=0.0, help="bonus for a sentence introducing a new name")
    ap.add_argument("--periph-only", action="store_true", help="bonus only for names with source rank > 30")
    ap.add_argument("--top-frac", type=float, default=None,
                    help="bonus only for sentences in the top share of base scores (e.g. 0.5)")
    ap.add_argument("--out", default=None, help="run dir for mode predict")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    parent = Path(a.from_run)
    cfg = json.loads((parent / "config.json").read_text(encoding="utf-8"))
    ckpt = Path(cfg["checkpoint"])
    budget_mode = cfg["budget_mode"]
    window = int(cfg["hp_window"])
    seed = int(cfg["seed"])
    log = []

    def say(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.append(line)

    say(f"parent {parent.name}: checkpoint {ckpt.name}, budget {budget_mode}, window {window}")
    model, ck = hierext.load_model(ckpt)
    device = next(model.parameters()).device
    exs = data.load_split(a.split, a.limit)
    say(f"scoring {len(exs)} documents of {a.split}")
    t0 = time.time()
    scores = {}
    ents = {}
    for ex in exs:
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        scores[ex.id] = hierext.score_document(model, emb, window, device)
        ents[ex.id] = coverage.doc_name_entities(a.split, ex.id, data.doc_sentences(ex))
    say(f"scored in {time.time() - t0:.1f} s")

    if a.mode == "grid":
        mus = [float(x) for x in a.mus.split(",")]
        refs = data.load_references(a.split)
        results = {}
        base_rows = None
        for mu in mus:
            rows = []
            for ex in exs:
                sents = data.doc_sentences(ex)
                sl = data.doc_sentence_lemmas(ex)
                src_words = sum(len(s) for s in sl)
                budget = data.length_budget(src_words, budget_mode)
                rk = coverage.entity_ranks(ents[ex.id])
                idx = coverage.select_with_coverage(scores[ex.id], sl, ents[ex.id], budget, mu=mu,
                                                    ranks=rk, periph_only=a.periph_only,
                                                    top_frac=a.top_frac)
                rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in idx),
                             "sentence_indices": idx})
            if mu == 0.0:
                base_rows = rows
                # sanity: mu = 0 must reproduce the parent run's selection
                parent_pred = data.read_predictions(parent / "predictions.jsonl")
                diff = sum(1 for r in rows if parent_pred.get(r["id"], {}).get("sentence_indices") != r["sentence_indices"])
                say(f"mu=0 vs parent: {diff} documents differ")
            with mp.get_context("spawn").Pool(a.workers) as pool:
                res = pool.map(_rouge_pair, [(r["summary"], refs[r["id"]]) for r in rows], chunksize=4)
            agg = {k: 100.0 * sum(x[k] for x in res) / len(res) for k in ("rouge1", "rouge2", "rougeL")}
            agg["n"] = len(res)
            agg["mean_words"] = sum(len(data.words(r["summary"])) for r in rows) / len(rows)
            results[f"mu={mu}"] = agg
            say(f"mu={mu}: R1 {agg['rouge1']:.2f} R2 {agg['rouge2']:.2f} RL {agg['rougeL']:.2f} words {agg['mean_words']:.0f}")
        out = ROOT / "runs" / EXPERIMENT / f"tuning_{a.split}{'_periph' if a.periph_only else ''}{'' if a.top_frac is None else '_top%.2f' % a.top_frac}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"experiment": EXPERIMENT, "split": a.split, "parent_run": str(parent),
                                   "budget_mode": budget_mode, "selection": "score + mu * introduces new name",
                                   "periph_only": a.periph_only, "top_frac": a.top_frac,
                                   "grid": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        say(f"wrote {out}")
        return

    out = Path(a.out) if a.out else ROOT / "runs" / EXPERIMENT / a.split / f"seed{seed}"
    if (out / "predictions.jsonl").exists() and not a.force:
        say(f"{out} exists, nothing to do")
        return
    rows = []
    for ex in exs:
        sents = data.doc_sentences(ex)
        sl = data.doc_sentence_lemmas(ex)
        src_words = sum(len(s) for s in sl)
        budget = data.length_budget(src_words, budget_mode)
        ranks = coverage.entity_ranks(ents[ex.id])
        idx = coverage.select_with_coverage(scores[ex.id], sl, ents[ex.id], budget, mu=a.mu,
                                            ranks=ranks, periph_only=a.periph_only,
                                            top_frac=a.top_frac)
        sel_names = {e for i in idx for e in ents[ex.id][i]}
        rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in idx), "sentence_indices": idx,
                     "meta": {"budget": budget, "budget_mode": budget_mode, "source_words": src_words,
                              "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in idx)),
                              "mu": a.mu,
                              "names_covered": len(sel_names),
                              "names_total": len(ranks),
                              "names_covered_below_rank30": sum(1 for e in sel_names if ranks.get(e, 0) > 30),
                              "names_total_below_rank30": sum(1 for r in ranks.values() if r > 30)}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg_out = {"experiment": EXPERIMENT, "split": a.split, "seed": seed, "parent_run": str(parent),
               "checkpoint": str(ckpt), "budget_mode": budget_mode, "mu": a.mu,
               "periph_only": a.periph_only, "top_frac": a.top_frac,
               "selection": "descending (score + mu * introduces an uncovered name), lemma-trigram blocking",
               "component": "name-coverage aware selection (coverage.select_with_coverage)",
               "overshoot": hierext.OVERSHOOT, "documents": len(rows), "limit": a.limit,
               "model": "HierExt checkpoint of the parent run, unchanged",
               "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows)}
    (out / "config.json").write_text(json.dumps(cfg_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    say(f"wrote {len(rows)} predictions to {out}")


if __name__ == "__main__":
    main()
