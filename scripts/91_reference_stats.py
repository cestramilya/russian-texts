"""Reference-free measures of the reference summaries themselves (symmetric
evaluation, review §6/§8; docs/SPEC.md §4 items 4-9 and 11).

Usage:
  python scripts/91_reference_stats.py --split validation [--md] [--no-coherence]
         [--limit N] [--workers W]

Writes results/reference_stats_<split>.json:
  {"split", "n", "corpus": {metric: mean}, "describe": {metric: {mean, median, q1, q3, n}},
   "per_doc": [{"id", metric...}]}
and with --md results/reference_stats_<split>.md (median [Q1-Q3], Table-6 style).

Item 11 for a reference: resolution leakage of the reference against itself is
trivially 100 and is not reported; the reference-side counterpart is
``tail10_aligned`` = share of reference sentences whose best-aligned source
sentence lies in the last 10 % of the source.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# scripts/queue.py would shadow the stdlib "queue" module (used by multiprocessing)
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from brifly import data, metrics  # noqa: E402

ROWS = [  # (key, label, kind) kind: "dist" -> median [Q1-Q3]; "share" -> mean (% of summaries)
    ("words", "Words in summary", "dist"),
    ("src_words", "Words in source", "dist"),
    ("cr", "Compression ratio CR = words(src)/words(sum)", "dist"),
    ("novel1", "Novel lemma unigrams, %", "dist"),
    ("novel2", "Novel lemma bigrams, %", "dist"),
    ("novel3", "Novel lemma trigrams, %", "dist"),
    ("novel4", "Novel lemma 4-grams, %", "dist"),
    ("coverage", "Fragment coverage (0-1)", "dist"),
    ("density", "Fragment density", "dist"),
    ("jsd", "JSD source vs summary unigrams (bits)", "dist"),
    ("names_n", "Proper-name lemmas per summary", "dist"),
    ("absent_lenient_share", "Absent names, lenient, % of names", "dist"),
    ("absent_strict_share", "Absent names, strict, % of names", "dist"),
    ("absent_lenient_any", "Summaries with >= 1 absent name, lenient, %", "share"),
    ("absent_strict_any", "Summaries with >= 1 absent name, strict, %", "share"),
    ("coh_mean", "Coherence: mean adjacent cosine (e5, adapted)", "dist"),
    ("coh_cv", "Coherence CV (adapted)", "dist"),
    ("tail10_aligned", "Sentences aligned to last 10 % of source, %", "dist"),
]


def fmt(x, key):
    if x is None:
        return "n/a"
    if key in ("words", "src_words", "names_n"):
        return f"{x:.0f}"
    if key in ("coverage", "jsd", "coh_mean", "coh_cv"):
        return f"{x:.3f}"
    return f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def write_md(path: Path, split: str, n: int, desc: dict, corpus: dict):
    lines = [f"# Reference summaries, {split} split (n = {n})", "",
             "Reference-free measures of the reference summaries against their sources "
             "(docs/SPEC.md §4 items 4-9, 11; definitions in docs/METRICS.md).", "",
             "| Measure | Median [Q1–Q3] | Mean |", "|---|---|---|"]
    for key, label, kind in ROWS:
        d = desc.get(key, {})
        if not d or not d.get("n"):
            continue
        if kind == "share":
            lines.append(f"| {label} | — | {fmt(d['mean'], key)} |")
        else:
            lines.append(f"| {label} | {fmt(d['median'], key)} [{fmt(d['q1'], key)}–{fmt(d['q3'], key)}] "
                         f"| {fmt(d['mean'], key)} |")
    lines += ["", "Absent-name shares are averaged over summaries that contain at least one proper name "
              f"(n = {desc.get('absent_strict_share', {}).get('n', 0)})."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--md", action="store_true", help="also write the Markdown summary table")
    ap.add_argument("--no-coherence", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 2) - 4)))
    a = ap.parse_args()

    # reuse the evaluator's pool runner
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluate90", ROOT / "scripts" / "90_evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    t_start = time.time()
    examples = data.load_split(a.split, limit=a.limit)
    tasks = [(ex, ex.summary, None, "reference") for ex in examples]
    rows = ev.run_cpu(tasks, a.workers)
    t_cpu = time.time() - t_start
    t_coh = 0.0
    if not a.no_coherence:
        t0 = time.time()
        for r, c in zip(rows, metrics.coherence([ex.summary for ex in examples])):
            r.update(c)
        t_coh = time.time() - t0
        metrics.free_models()
    for r in rows:
        r.pop("_cpu_s", None)
    corpus = {k: v for k, v in metrics.corpus_means(rows).items() if not k.endswith("__n")}
    desc = metrics.describe(rows)
    out = {"split": a.split, "n": len(rows), "limit": a.limit,
           "corpus": corpus, "describe": desc, "per_doc": rows,
           "timing": {"cpu_s": round(t_cpu, 1), "coherence_s": round(t_coh, 1),
                      "total_s": round(time.time() - t_start, 1)},
           "note": "Items 4-9 and 11 of SPEC §4 for the reference summaries. len_ratio and "
                   "resolution_leakage are trivial for a reference and omitted; tail10_aligned is "
                   "the reference-side counterpart of item 11."}
    suffix = "" if a.limit is None else f"_limit{a.limit}"
    path = data.RESULTS_DIR / f"reference_stats_{a.split}{suffix}.json"
    data.write_json(path, out)
    print(f"[91_reference_stats] wrote {path}  ({out['timing']})")
    if a.md:
        mpath = path.with_suffix(".md")
        write_md(mpath, a.split, len(rows), desc, corpus)
        print(f"[91_reference_stats] wrote {mpath}")
        print(mpath.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
