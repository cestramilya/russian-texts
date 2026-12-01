"""ext_hierext: full protocol, unattended and resumable.

Stages (comma list, default embed,labels,tune,final,report):
  embed   e5 sentence vectors for train/validation/test (skips cached documents)
  labels  greedy-oracle labels for train/validation (skips cached documents)
  tune    grid lr x epochs x window on validation, seed 42; budget mode {ratio, fixed}
          chosen at prediction time; writes <root>/tuning.json
  final   winner config trained with seeds 13/42/2024; predictions for validation and
          test in <root>/<split>/seed<K>/ (predictions.jsonl, config.json, log.txt)
  report  lemma ROUGE of the final runs (validation and test) -> <root>/scores.json
  indicative  (opt-in, not in the default list) indicative variant ext_hierext_ind: the three
          final checkpoints and the tuned budget mode, but only sentences with index
          < F x n_sentences are eligible (--indicative-frac, default 0.5); predictions for
          validation and test in <ind-root>/<split>/seed<K>/ (default <ind-root> = the sibling
          folder <root>_ind, i.e. runs/ext_hierext_ind) and lemma ROUGE in
          <ind-root>/scores.json. Needs <root>/tuning.json and the final checkpoints; never trains.

Examples:
  python scripts/17_hierext_full.py                         # everything
  python scripts/17_hierext_full.py --limit 20 --root runs/ext_hierext/smoke --grid smoke
  python scripts/17_hierext_full.py --stages indicative     # after the default run: ext_hierext_ind
Every stage skips work whose output already exists, so the command can be re-run after
an interruption.
"""
import sys as _sys, os as _os  # scripts/queue.py would shadow the stdlib "queue" module
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import importlib.util
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brifly import data, hierext  # noqa: E402

_spec = importlib.util.spec_from_file_location("predict16", ROOT / "scripts" / "16_predict_hierext.py")
predict16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(predict16)

GRIDS = {
    "full": {"lr": [1e-4, 3e-4], "epochs": [5, 10], "window": [256, 512]},
    "smoke": {"lr": [3e-4], "epochs": [1], "window": [256]},
}
BUDGET_MODES = ("ratio", "fixed")
TUNE_SEED = 42


def cfg_key(lr, ep, w):
    return f"lr{lr:g}_ep{ep}_w{w}"


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def n_docs(split, limit):
    if limit:
        return len(data.load_split(split, limit))
    return sum(1 for l in open(data.DATA_DIR / f"{split}.jsonl", encoding="utf-8") if l.strip())


def complete(pred: Path, n: int) -> bool:
    return pred.exists() and sum(1 for l in open(pred, encoding="utf-8") if l.strip()) == n


def embedding_stats(split):
    p = hierext.EMB_DIR / split / "_stats.jsonl"
    if not p.exists():
        return {}
    recs = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            recs[r["id"]] = r
    n = sum(r["n_embedded"] for r in recs.values())
    sec = sum(r["seconds"] for r in recs.values())
    return {"docs": len(recs), "sentences_embedded": n,
            "sentences_total": sum(r["n_sentences"] for r in recs.values()),
            "truncated_share": sum(r["n_truncated"] for r in recs.values()) / max(n, 1),
            "gpu_seconds": round(sec, 1), "sentences_per_second": round(n / max(sec, 1e-9), 1),
            "capped_docs": sum(1 for r in recs.values() if r["n_embedded"] < r["n_sentences"])}


def indicative_stage(a, root: Path, ckdir: Path, tuning_path: Path, log, pool) -> None:
    """ext_hierext_ind: re-select from the scores of the three final checkpoints with the
    indicative position mask. Reads <root>/tuning.json and the checkpoints; never trains."""
    frac = a.indicative_frac
    if not 0.0 < frac <= 1.0:
        raise SystemExit(f"--indicative-frac must be in (0, 1], got {frac}")
    if not tuning_path.exists():
        raise SystemExit(f"[indicative] {tuning_path} not found: run the default stages first "
                         "(this stage never tunes or trains)")
    ind_root = Path(a.ind_root) if a.ind_root else root.parent / f"{root.name}_ind"
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    ch = tuning["chosen"]
    key = cfg_key(ch["lr"], ch["epochs"], ch["window"])
    cks = {seed: ckdir / f"{key}_seed{seed}.pt" for seed in data.SEEDS}
    missing = [str(p) for p in cks.values() if not p.exists()]
    if missing:
        raise SystemExit(f"[indicative] missing final checkpoints {missing}: run the 'final' stage first "
                         "(this stage never trains)")
    log(f"[indicative] frac={frac} config {key} budget={ch['budget_mode']} -> {ind_root}")
    for seed, ck in cks.items():
        model = ckd = None
        for split in ("validation", "test"):
            out = ind_root / split / f"seed{seed}"
            if complete(out / "predictions.jsonl", n_docs(split, a.limit)):
                log(f"[indicative] {out} complete")
                continue
            if model is None:
                model, ckd = hierext.load_model(ck)
            extra = {"tuning_choice": ch, "tuning_file": str(tuning_path),
                     "parent_run": str(root / split / f"seed{seed}"),
                     "deviations": ["indicative variant: settings inherited from ext_hierext, not tuned separately"]}
            predict16.predict_run(ck, split, ch["budget_mode"], out, a.limit, True, extra,
                                  model=model, ck=ckd, indicative_frac=frac)
        del model
    rep = {}
    for split in ("validation", "test"):
        refs = data.load_references(split)
        for seed in data.SEEDS:
            p = ind_root / split / f"seed{seed}" / "predictions.jsonl"
            if p.exists():
                rows = list(data.read_predictions(p).values())
                rep[f"{split}/seed{seed}"] = hierext.rouge_means(rows, refs, pool=pool)
                log(f"[indicative] {split} seed{seed}: {rep[split + '/seed' + str(seed)]}")
    data.write_json(ind_root / "scores.json", rep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="embed,labels,tune,final,report")
    ap.add_argument("--root", default=str(data.RUNS_DIR / hierext.EXPERIMENT))
    ap.add_argument("--limit", type=int, default=None, help="first N documents per split (smoke test)")
    ap.add_argument("--grid", default="full", choices=sorted(GRIDS))
    ap.add_argument("--cap", type=int, default=None,
                    help="max sentences embedded per TRAIN document (uniformly spaced 512-sentence windows)")
    ap.add_argument("--procs", type=int, default=12, help="CPU processes for labels / ROUGE")
    ap.add_argument("--indicative-frac", type=float, default=0.5,
                    help="stage 'indicative': only sentences with index < F x n_sentences are eligible")
    ap.add_argument("--ind-root", default=None,
                    help="stage 'indicative' output root (default: sibling <root>_ind, i.e. runs/ext_hierext_ind)")
    a = ap.parse_args()
    stages = set(a.stages.split(","))
    root = Path(a.root)
    ckdir = root / "checkpoints"
    log = Logger(root / "driver_log.txt")
    log(f"start stages={sorted(stages)} root={root} limit={a.limit} grid={a.grid} cap={a.cap}")
    t_all = time.time()

    if "embed" in stages:
        for split in data.SPLITS:
            st = hierext.embed_split(split, a.limit, cap=a.cap, log=log)
            if st["docs"]:
                log(f"[embed] {split}: {st}")

    label_info = {}
    if "labels" in stages:
        for split in ("train", "validation"):
            label_info[split] = hierext.build_labels(split, a.limit, procs=a.procs, log=log)
            log(f"[labels] {split}: {label_info[split]}")
        data.write_json(root / "label_stats.json", label_info)
    elif (root / "label_stats.json").exists():
        label_info = json.loads((root / "label_stats.json").read_text(encoding="utf-8"))

    tuning_path = root / "tuning.json"
    partial_path = root / "tuning_partial.json"
    need_stores = ("tune" in stages and not tuning_path.exists()) or "final" in stages
    pool = mp.get_context("spawn").Pool(a.procs) if ({"tune", "final", "report", "indicative"} & stages) else None
    tr = va = None
    if need_stores:
        t = time.time()
        tr = hierext.DocStore("train", a.limit)
        va = hierext.DocStore("validation", a.limit)
        log(f"loaded stores: train {len(tr.docs)} docs / {tr.n_sentences()} sents, "
            f"validation {len(va.docs)} docs ({time.time() - t:.0f} s)")
    refs_val = data.load_references("validation")

    if "tune" in stages and not tuning_path.exists():
        g = GRIDS[a.grid]
        partial = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.exists() else {}
        for lr, ep, w in itertools.product(g["lr"], g["epochs"], g["window"]):
            key = cfg_key(lr, ep, w)
            if key in partial:
                continue
            ck = ckdir / f"{key}_seed{TUNE_SEED}.pt"
            if not ck.exists():
                hierext.train(TUNE_SEED, lr, ep, w, ck, limit=a.limit, log=log, train_store=tr, val_store=va)
            model, ckd = hierext.load_model(ck)
            t = time.time()
            scores = hierext.predict_scores(model, "validation", w, a.limit)
            ent = {"lr": lr, "epochs": ep, "window": w, "seed": TUNE_SEED,
                   "best_epoch": ckd["best_epoch"], "best_val_bce": ckd["best_val_loss"],
                   "epochs_run": ckd["epochs_run"], "train_seconds": ckd["train_seconds"],
                   "by_budget": {}}
            for mode in BUDGET_MODES:
                rows = hierext.build_predictions("validation", scores, mode, a.limit)
                m = hierext.rouge_means(rows, refs_val, pool=pool)
                m["mean_words"] = sum(r["meta"]["summary_words"] for r in rows) / len(rows)
                ent["by_budget"][mode] = m
                log(f"[tune] {key} {mode}: R1 {m['rouge1']:.2f} R2 {m['rouge2']:.2f} RL {m['rougeL']:.2f} "
                    f"words {m['mean_words']:.0f}")
            ent["predict_score_seconds"] = round(time.time() - t, 1)
            partial[key] = ent
            data.write_json(partial_path, partial)
            del model
        rows = []
        for key, e in partial.items():
            for mode, m in e["by_budget"].items():
                rows.append({"config": key, "lr": e["lr"], "epochs": e["epochs"], "window": e["window"],
                             "budget_mode": mode, "rouge1": m["rouge1"], "rouge2": m["rouge2"],
                             "rougeL": m["rougeL"], "rougeLsum": m["rougeLsum"],
                             "mean_words": m["mean_words"], "best_epoch": e["best_epoch"],
                             "best_val_bce": e["best_val_bce"]})
        best = max(rows, key=lambda r: (round(r["rouge2"], 6), round(r["rougeL"], 6)))
        tuning = {"experiment": hierext.EXPERIMENT, "split": "validation", "seed": TUNE_SEED,
                  "criterion": "lemma ROUGE-2 F (x100), tie-break lemma ROUGE-L",
                  "grid": GRIDS[a.grid] | {"budget_mode": list(BUDGET_MODES)},
                  "limit": a.limit, "results": sorted(rows, key=lambda r: -r["rouge2"]),
                  "chosen": best, "per_config": partial}
        data.write_json(tuning_path, tuning)
        log(f"[tune] chosen {best}")

    if "final" in stages:
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        ch = tuning["chosen"]
        key = cfg_key(ch["lr"], ch["epochs"], ch["window"])
        extra_base = {
            "tuning_choice": ch, "tuning_file": str(tuning_path),
            "labels": "greedy oracle, lemma ROUGE-2, budget = reference words (cache/oracle_labels)",
            "label_stats": label_info,
            "embedding_stats": {s: embedding_stats(s) for s in data.SPLITS},
            "train_sentence_cap": a.cap,
            "deviations": [
                "input LayerNorm on the frozen e5 vectors before adding position embeddings "
                "(scale match; not in BertSumExt)",
                "e5 sentence vectors L2-normalised after mean pooling",
                "labels: SPEC oracle with 'oracle' budget (agent B's extractive.greedy_oracle)",
            ] + ([f"train documents capped at {a.cap} embedded sentences (uniformly spaced 512-sentence windows)"]
                 if a.cap else []),
        }
        for seed in data.SEEDS:
            ck = ckdir / f"{key}_seed{seed}.pt"
            if not ck.exists():
                hierext.train(seed, ch["lr"], ch["epochs"], ch["window"], ck, limit=a.limit, log=log,
                              train_store=tr, val_store=va)
            model = ckd = None
            for split in ("validation", "test"):
                out = root / split / f"seed{seed}"
                if complete(out / "predictions.jsonl", n_docs(split, a.limit)):
                    log(f"[final] {out} complete")
                    continue
                if model is None:
                    model, ckd = hierext.load_model(ck)
                predict16.predict_run(ck, split, ch["budget_mode"], out, a.limit, True,
                                      extra_base, model=model, ck=ckd)
            del model

    if "indicative" in stages:
        indicative_stage(a, root, ckdir, tuning_path, log, pool)

    if "report" in stages:
        rep = {}
        for split in ("validation", "test"):
            refs = data.load_references(split)
            for seed in data.SEEDS:
                p = root / split / f"seed{seed}" / "predictions.jsonl"
                if p.exists():
                    rows = list(data.read_predictions(p).values())
                    rep[f"{split}/seed{seed}"] = hierext.rouge_means(rows, refs, pool=pool)
                    log(f"[report] {split} seed{seed}: {rep[split + '/seed' + str(seed)]}")
        for split in ("validation", "test"):
            ks = [k for k in rep if k.startswith(split + "/seed")]
            if ks:
                rep[f"{split}/mean_sd"] = {
                    m: [float(np.mean([rep[k][m] for k in ks])),
                        float(np.std([rep[k][m] for k in ks], ddof=1)) if len(ks) > 1 else 0.0]
                    for m in ("rouge1", "rouge2", "rougeL", "rougeLsum")}
        data.write_json(root / "scores.json", rep)
    if pool is not None:
        pool.close()
    log(f"done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
