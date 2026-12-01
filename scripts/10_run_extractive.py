"""Run one unsupervised extractive baseline on one split (SPEC §5).

Examples
  python scripts/10_run_extractive.py --method lead --split validation --budget ratio --ratio 0.081
  python scripts/10_run_extractive.py --method random --split test --seed 42
  python scripts/10_run_extractive.py --method textrank --split test --from-tuning
  python scripts/10_run_extractive.py --method oracle --split test --budget oracle   # -> ext_oracle_reflen
  python scripts/10_run_extractive.py --warm-cache --split train                   # only fill the caches
  python scripts/10_run_extractive.py --method textrank --split test --from-tuning --indicative 0.5  # -> ext_textrank_ind

Writes runs/ext_<method>/<split>/seed<K>/{predictions.jsonl,config.json,log.txt}
(and rouge.json with lemma/surface ROUGE means when --score is given).
--indicative F (indicative, spoiler-free variant): only sentences with index < F x n_sentences
are eligible; writes runs/ext_<method>_ind/... (oracle: ext_oracle_ind / ext_oracle_reflen_ind).
With --from-tuning the budget mode and hyper-parameters come from the PARENT method's
runs/ext_<method>/tuning.json (the indicative variant is not tuned separately).
Idempotent: exits at once if predictions.jsonl is already complete (use --force).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# scripts/queue.py would shadow the stdlib `queue` (used by multiprocessing): drop the script dir
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))

from brifly import data, extractive as E  # noqa: E402


def experiment_id(method: str, budget: str, indicative: float | None = None) -> str:
    if method == "oracle":
        exp = "ext_oracle_reflen" if budget == "oracle" else "ext_oracle"
    else:
        exp = f"ext_{method}"
    return exp + ("_ind" if indicative is not None else "")


def parse_threshold(s):
    if s is None or s == "continuous":
        return "continuous"
    return float(s)


def build_cfg(args) -> dict:
    cfg = {"budget_mode": args.budget}
    if args.budget == "ratio":
        cfg["ratio"] = args.ratio
    if args.method == "random":
        cfg["seed"] = args.seed
    elif args.method == "textrank":
        cfg.update(sim_floor=args.sim_floor, min_len=args.min_len, use_lemmas=not args.surface,
                   damping=args.damping)
    elif args.method == "lexrank":
        cfg.update(threshold=parse_threshold(args.threshold), min_len=E.LEXRANK_MIN_LEN)
    if args.indicative is not None:     # key absent for ordinary runs: their cfg is unchanged
        cfg["indicative_frac"] = args.indicative
    return cfg


def apply_tuning(args):
    """Winner of runs/ext_<method>/tuning.json (the parent method's file, also for
    --indicative). Exits with a clear message if the file is missing."""
    p = data.RUNS_DIR / f"ext_{args.method}" / "tuning.json"
    if not p.exists():
        hint = (" The oracle is not tuned: pass --budget ratio|oracle instead of --from-tuning."
                if args.method == "oracle" else
                f" Run `python scripts/11_tune_extractive.py --method {args.method}` first"
                + (" (the indicative variant inherits the parent's tuning)" if args.indicative is not None else "")
                + ", or pass explicit --budget/hyper-parameters.")
        raise SystemExit(f"ERROR: --from-tuning: {p} does not exist.{hint}")
    w = json.loads(p.read_text(encoding="utf-8"))["winner"]
    args.budget = w.get("budget_mode", args.budget)
    if "ratio" in w:
        args.ratio = w["ratio"]
    if args.method == "textrank":
        args.sim_floor, args.min_len, args.surface = w["sim_floor"], w["min_len"], not w["use_lemmas"]
    if args.method == "lexrank":
        args.threshold = str(w["threshold"])
    return str(p)


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with open(p, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def warm(split: str, workers: int, limit=None):
    import multiprocessing as mp
    exs = data.load_split(split, limit=limit)
    exs.sort(key=lambda e: -e.source_characters)
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(workers, len(exs))) as pool:
        for k, (i, n, dt) in enumerate(pool.imap_unordered(E.warm_doc, exs, chunksize=1), 1):
            if k % 50 == 0 or k == len(exs):
                print(f"[warm {split}] {k}/{len(exs)} docs, last {i} {n} sents {dt:.1f}s, "
                      f"elapsed {time.time() - t0:.0f}s", flush=True)
    print(f"[warm {split}] done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=E.METHODS)
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=None, help="random: seed (default 13); others: always 0")
    ap.add_argument("--limit", type=int, default=None, help="first N documents only (smoke test)")
    ap.add_argument("--budget", default="ratio", choices=("ratio", "fixed", "oracle"),
                    help="length budget mode (SPEC §3); 'oracle' = reference length, oracle method only")
    ap.add_argument("--ratio", type=float, default=data.TRAIN_MEDIAN_RATIO)
    ap.add_argument("--sim-floor", type=float, default=0.0, help="textrank: drop edges with cosine < F")
    ap.add_argument("--min-len", type=int, default=3, help="textrank: min sentence length (words) for nodes")
    ap.add_argument("--surface", action="store_true", help="textrank: surface instead of lemma TF-IDF")
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--threshold", default="continuous", help="lexrank: 'continuous' or a cosine threshold")
    ap.add_argument("--from-tuning", action="store_true",
                    help="take budget/hyper-parameters from runs/ext_<method>/tuning.json winner")
    ap.add_argument("--workers", type=int, default=E.MAX_WORKERS)
    ap.add_argument("--score", action="store_true", help="also write rouge.json (lemma+surface ROUGE means)")
    ap.add_argument("--force", action="store_true", help="recompute even if predictions are complete")
    ap.add_argument("--warm-cache", action="store_true", help="only fill sentence/lemma caches for --split")
    ap.add_argument("--indicative", type=float, default=None, metavar="F",
                    help="indicative (spoiler-free) variant: only sentences with index < F x n_sentences are "
                         "eligible (we use 0.5); writes to ext_<method>_ind. With --from-tuning the parent "
                         "method's tuning.json is used")
    args = ap.parse_args()
    if args.indicative is not None and not 0.0 < args.indicative <= 1.0:
        ap.error("--indicative must be in (0, 1]")

    if args.warm_cache:
        warm(args.split, args.workers, args.limit)
        return
    if not args.method:
        ap.error("--method is required")
    if args.budget == "oracle" and args.method != "oracle":
        ap.error("--budget oracle is only for --method oracle")
    tuning_src = apply_tuning(args) if args.from_tuning else None
    if args.method == "random":
        seed = 13 if args.seed is None else args.seed
        args.seed = seed
    else:
        seed = 0
    exp = experiment_id(args.method, args.budget, args.indicative)
    out = data.run_dir(exp, args.split, seed)
    pred_path = out / "predictions.jsonl"

    examples = data.load_split(args.split, limit=args.limit)
    cfg = build_cfg(args)
    if not args.force and count_lines(pred_path) == len(examples):
        cfgp = out / "config.json"
        old = json.loads(cfgp.read_text(encoding="utf-8")) if cfgp.exists() else {}
        if old.get("n_docs") == len(examples) and old.get("hyperparameters") == cfg:
            print(f"{pred_path} complete ({len(examples)} lines, same configuration); nothing to do.")
            return
    log_lines = []

    def log(msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    log(f"{exp} split={args.split} seed={seed} n_docs={len(examples)} cfg={cfg}")
    t0 = time.time()

    def progress(k, n, r):
        if k % 20 == 0 or k == n:
            log(f"  {k}/{n} docs (last {r['id']}: {r['n_sentences']} sents, "
                f"{r['results'][0]['seconds']:.2f}s), elapsed {time.time() - t0:.0f}s")

    res = E.run_docs(examples, args.method, [cfg], workers=args.workers, progress=progress)
    wall = time.time() - t0

    rows, windowed, empty = [], [], []
    for r in res:
        x = r["results"][0]
        row = {"id": r["id"], "summary": x["summary"], "sentence_indices": x["sentence_indices"],
               "meta": {"budget": x["budget"], "words": x["words"], "n_sentences": r["n_sentences"],
                        "seconds": round(x["seconds"], 4)}}
        if "oracle_r2_fast" in x["info"]:
            row["meta"]["oracle_r2_lemma_fast"] = x["info"]["oracle_r2_fast"]
        if "indicative_cut" in x["info"]:
            row["meta"]["indicative_cut"] = x["info"]["indicative_cut"]
        if x["info"].get("n_windows", 1) > 1:
            windowed.append({"id": r["id"], "n_sentences": r["n_sentences"], "n_windows": x["info"]["n_windows"]})
        if not x["sentence_indices"]:
            empty.append(r["id"])
        rows.append(row)
    n = data.write_predictions(pred_path, rows)

    sel_secs = [r["results"][0]["seconds"] for r in res]
    load_secs = [r["load_seconds"] for r in res]
    config = {
        "experiment": exp, "method": args.method, "split": args.split, "seed": seed,
        "model": None, "hyperparameters": cfg, "budget_mode": cfg["budget_mode"],
        "budget_rule": "whole sentences in preference order; add while total < budget; stop at the first "
                       "sentence that would exceed 1.2 x budget (skip over-long sentences while nothing "
                       "is selected); zero-word sentences never selected",
        "budget_ratio": cfg.get("ratio"), "budget_fixed_words": data.BUDGET_FIXED_WORDS,
        "budget_clip": [data.BUDGET_MIN_WORDS, data.BUDGET_MAX_WORDS],
        "graph": ({"tfidf": "scikit-learn TfidfVectorizer fitted per document (per window), "
                            "smooth idf, L2 rows, float32; Russian function words removed "
                            f"({len(E.stopwords())} surface+lemma forms)",
                   "similarity": "cosine (sparse dot product)",
                   "centrality": ("PageRank power iteration, tol 1e-6 L1, max 200 iter, dangling mass "
                                  "spread uniformly" if args.method == "textrank" else
                                  "degree centrality (continuous = sum of cosines, thresholded = number "
                                  "of neighbours with cosine >= t)"),
                   "min_len_note": "sentences shorter than min_len words are neither nodes nor selectable"}
                  if args.method in ("textrank", "lexrank") else None),
        "oracle": ({"objective": "ROUGE-2 F on pymorphy3 lemmas, exact incremental bigram counting incl. "
                                 "cross-sentence bigrams of the source-order concatenation; candidates = "
                                 "sentences with >= 1 internal reference bigram; sentences that would push "
                                 "the total above 1.2 x budget are skipped; stops when no sentence improves F "
                                 "or total >= budget",
                    "budget": "reference word count" if args.budget == "oracle" else cfg["budget_mode"]}
                   if args.method == "oracle" else None),
        "windowing": {"rule": f"documents with > {E.WINDOW_THRESHOLD} sentences: windows of {E.WINDOW_SIZE} "
                              f"sentences, {E.WINDOW_OVERLAP} overlap split at its midpoint, rank within "
                              "windows, budget allocated proportionally to owned words",
                      "applies_to": "textrank, lexrank",
                      "n_docs_windowed": len(windowed), "docs": windowed},
        "n_docs": n, "n_sentences_processed": int(sum(r["n_sentences"] for r in res)),
        "source_words_processed": int(sum(r["source_words"] for r in res)),
        "n_empty_summaries": len(empty), "empty_ids": empty,
        "mean_summary_words": sum(r["results"][0]["words"] for r in res) / max(1, n),
        "wall_seconds": round(wall, 2), "workers": min(args.workers, n),
        "selection_seconds_total": round(sum(sel_secs), 3),
        "selection_seconds_per_doc": round(sum(sel_secs) / max(1, n), 4),
        "load_seconds_total": round(sum(load_secs), 3),
        "wall_seconds_per_doc": round(wall / max(1, n), 4),
        "tokens_processed": None, "n_model_calls": 0, "context_length": None,
        "input_coverage": 1.0, "truncation_rate": 0.0,
        "limit": args.limit, "tuning_source": tuning_src,
        "deviations": ["budget fill: over-long sentences are skipped while nothing is selected yet "
                       "(SPEC rule would otherwise yield an empty summary)"],
        "python": platform.python_version(), "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    if args.indicative is not None:
        config["indicative_frac"] = args.indicative
        config["indicative"] = {
            "frac": args.indicative,
            "parent_experiment": experiment_id(args.method, args.budget),
            "rule": "only source sentences with index < frac x n_sentences are eligible for selection "
                    "(eligible count = ceil(frac x n)); budget rule, source-order output and skipping of "
                    "over-long sentences unchanged" + ("; TextRank/LexRank graph scores are computed on the "
                    "whole document, only the selection is masked" if args.method in ("textrank", "lexrank")
                    else "") + ("; oracle candidates restricted to eligible sentences, target = full "
                    "reference" if args.method == "oracle" else ""),
            "settings": "inherited from the parent method's tuning.json (not tuned separately)"
                        if tuning_src else "explicit command-line settings",
        }
    else:
        config["indicative_frac"] = None
    if args.method == "oracle":
        config["mean_oracle_r2_lemma_fast"] = (
            sum(r["meta"].get("oracle_r2_lemma_fast", 0.0) for r in rows) / max(1, n))
    log(f"wrote {n} predictions to {pred_path}; wall {wall:.1f}s, mean words {config['mean_summary_words']:.0f}, "
        f"windowed docs {len(windowed)}, empty {len(empty)}")

    if args.score:
        refs = {ex.id: ex.summary for ex in examples}
        t1 = time.time()
        sc = E.score_pairs([(r["summary"], refs[r["id"]]) for r in rows], norms=("lemma", "surface"),
                           workers=args.workers)
        means = {k: round(100 * v, 3) for k, v in E.mean_scores(sc).items()}
        data.write_json(out / "rouge.json", {"means_x100": means,
                                             "per_doc": [dict(id=r["id"], **s) for r, s in zip(rows, sc)]})
        log(f"ROUGE x100 (scored in {time.time() - t1:.0f}s): " + ", ".join(f"{k}={v}" for k, v in means.items()))
        config["rouge_x100"] = means

    data.write_json(out / "config.json", config)
    (out / "log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
