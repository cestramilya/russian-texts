"""Evaluate one run folder (docs/SPEC.md §4) and write its metrics.json.

Usage:
  python scripts/90_evaluate.py --run runs/<exp>/<split>/seed<k>
         [--split auto] [--no-bertscore] [--no-coherence] [--limit N]
         [--allow-missing] [--workers W]

Reads <run>/predictions.jsonl ({"id", "summary", "sentence_indices"?}) and the
reference split via brifly.data.iter_split. CPU measures run in a process pool
(source lemmas come from the shared disk cache); windowed BERTScore
(xlm-roberta-large, layer 17) and e5 coherence run on the GPU if available.

Output <run>/metrics.json:
  {"experiment", "split", "seed", "n", "n_split", "coverage", "limit",
   "corpus": {metric: mean over documents}, "per_doc": [{"id", metric...}],
   "timing": {...}, "settings": {...}}
"""
from __future__ import annotations

import argparse
import json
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
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402  (after the sys.path fix)

from brifly import data, metrics  # noqa: E402


def parse_run(run: Path, split_arg: str):
    parts = run.resolve().parts
    seed_part, split_part, exp = parts[-1], parts[-2], parts[-3]
    if not seed_part.startswith("seed"):
        raise SystemExit(f"run folder must end with seed<k>: {run}")
    seed = seed_part[4:]
    seed = int(seed) if seed.isdigit() else seed
    split = split_part if split_arg == "auto" else split_arg
    if split not in data.SPLITS:
        raise SystemExit(f"cannot infer split from {run} (got {split!r}); pass --split")
    return exp, split, seed


def run_cpu(tasks, workers: int):
    """tasks: list of (Example, candidate, indices, mode). Largest sources first."""
    order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i][0].source_text))
    res = [None] * len(tasks)
    t0 = time.time()
    if workers <= 1:
        for k, i in enumerate(order):
            res[i] = metrics.doc_metrics_cpu(*tasks[i])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {i: pool.submit(metrics.doc_metrics_cpu, *tasks[i]) for i in order}
            done = 0
            for i in order:
                res[i] = futs[i].result()
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    print(f"  cpu {done}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="runs/<exp>/<split>/seed<k>")
    ap.add_argument("--split", default="auto", help="split name or 'auto' (from the path)")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--no-coherence", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents of the split")
    ap.add_argument("--allow-missing", action="store_true",
                    help="score only ids present in predictions; record the coverage")
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 2) - 4)))
    ap.add_argument("--bert-batch", type=int, default=metrics.BERTSCORE_BATCH)
    ap.add_argument("--out", default=None, help="output path (default <run>/metrics.json)")
    a = ap.parse_args()

    t_start = time.time()
    run = Path(a.run)
    if not run.is_absolute():
        run = (Path.cwd() / run) if (Path.cwd() / run).exists() else ROOT / run
    exp, split, seed = parse_run(run, a.split)
    pred_path = run / "predictions.jsonl"
    if not pred_path.exists():
        raise SystemExit(f"missing {pred_path}")
    preds = data.read_predictions(pred_path)
    examples = data.load_split(split, limit=a.limit)
    n_split = len(examples)
    split_ids = {ex.id for ex in examples}
    missing = [ex.id for ex in examples if ex.id not in preds]
    extra = [i for i in preds if i not in split_ids] if a.limit is None else []
    if extra:
        print(f"WARNING: {len(extra)} prediction ids are not in split {split}: {extra[:5]}", flush=True)
    if missing and not a.allow_missing:
        print(f"ERROR: {len(missing)} of {n_split} ids of split {split} missing from {pred_path}:", flush=True)
        for i in missing:
            print("  ", i)
        raise SystemExit(2)
    examples = [ex for ex in examples if ex.id in preds]
    print(f"[90_evaluate] {exp} / {split} / seed{seed}: {len(examples)} of {n_split} docs, "
          f"workers={a.workers}", flush=True)

    tasks = []
    for ex in examples:
        p = preds[ex.id]
        tasks.append((ex, p.get("summary") or "", p.get("sentence_indices"), "system"))
    t0 = time.time()
    rows = run_cpu(tasks, a.workers)
    t_cpu = time.time() - t0

    cands = [t[1] for t in tasks]
    refs = [ex.summary for ex in examples]
    corpus_extra = metrics.corpus_bleu_chrf([r["_cand_lemma_str"] for r in rows],
                                            [r["_ref_lemma_str"] for r in rows], cands, refs)
    t_bs = t_coh = 0.0
    if not a.no_bertscore:
        t0 = time.time()
        bs = metrics.bertscore(cands, refs, batch_size=a.bert_batch, progress=True)
        for r, b in zip(rows, bs):
            r.update(b)
        t_bs = time.time() - t0
        try:
            import torch
            if torch.cuda.is_available():
                corpus_extra["_bertscore_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        except ImportError:
            pass
        metrics.free_models()
    if not a.no_coherence:
        t0 = time.time()
        for r, c in zip(rows, metrics.coherence(cands)):
            r.update(c)
        t_coh = time.time() - t0
        metrics.free_models()

    cpu_doc_s = [r.pop("_cpu_s") for r in rows]
    for r in rows:
        r.pop("_cand_lemma_str", None)
        r.pop("_ref_lemma_str", None)
    corpus = {k: v for k, v in metrics.corpus_means(rows).items() if not k.endswith("__n")}
    corpus.update({k: v for k, v in corpus_extra.items() if not k.startswith("_")})
    out = {
        "experiment": exp, "split": split, "seed": seed,
        "n": len(rows), "n_split": n_split, "coverage": len(rows) / n_split if n_split else None,
        "missing_ids": missing, "limit": a.limit,
        "corpus": corpus,
        "per_doc": rows,
        "timing": {"cpu_s": round(t_cpu, 1), "bertscore_s": round(t_bs, 1),
                   "coherence_s": round(t_coh, 1), "total_s": round(time.time() - t_start, 1),
                   "cpu_doc_s_max": round(max(cpu_doc_s), 2) if cpu_doc_s else None,
                   "workers": a.workers,
                   "bertscore_peak_mem_gb": round(corpus_extra.get("_bertscore_peak_mem_gb", 0.0), 2)},
        "settings": {
            "bertscore": {"model": metrics.BERTSCORE_MODEL, "layer": metrics.BERTSCORE_LAYER,
                          "window": metrics.BERTSCORE_WINDOW, "stride": metrics.BERTSCORE_WINDOW,
                          "idf": False, "rescale": False,
                          "dtype": "float16 on cuda, float32 on cpu",
                          "enabled": not a.no_bertscore},
            "coherence": {"model": metrics.COHERENCE_MODEL, "prefix": metrics.COHERENCE_PREFIX,
                          "adapted": True, "enabled": not a.no_coherence},
            "bleu": "sacrebleu, tokenize=none on lemma strings; per-doc sentence BLEU (effective order), corpus BLEU in bleu_lemma_corpus",
            "chrf": "sacrebleu chrF (surface), per-doc; corpus chrF in chrf_corpus",
            "scale": "x100 except words, src_words, ref_words, cr, len_ratio, coverage, density, jsd, coh_mean, coh_cv, names_n, summary_sents",
            "firsthalf": "rouge{1,2,L}_lemma_firsthalf_f: lemma ROUGE F vs the first ceil(k/2) razdel sentences "
                         "of the reference (k = reference sentences); firsthalf_share_of_words = words of that "
                         "half / reference words x100",
        },
    }
    out_path = Path(a.out) if a.out else run / "metrics.json"
    data.write_json(out_path, out)
    c = corpus
    def g(k):
        v = c.get(k)
        return "n/a" if v is None else f"{v:.2f}"
    print(f"[90_evaluate] wrote {out_path}")
    print(f"  R1/R2/RL lemma F = {g('rouge1_lemma_f')} / {g('rouge2_lemma_f')} / {g('rougeL_lemma_f')}"
          f"   R2 lemma 1st-half = {g('rouge2_lemma_firsthalf_f')}"
          f"   BERTScore F1 = {g('bertscore_f')}   words = {g('words')}   CR = {g('cr')}")
    print(f"  timing: {out['timing']}")


if __name__ == "__main__":
    main()
