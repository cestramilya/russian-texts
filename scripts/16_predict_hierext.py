"""Predict with a trained HierExt checkpoint and write the SPEC run layout.

Example:
  python scripts/16_predict_hierext.py --checkpoint runs/ext_hierext/checkpoints/lr3e-4_ep10_w512_seed42.pt \
      --split test --budget ratio --out runs/ext_hierext/test/seed42

Indicative (spoiler-free) variant, same checkpoint and tuned budget mode as ext_hierext:
  python scripts/16_predict_hierext.py --from-run runs/ext_hierext/test/seed42 --split test --indicative 0.5
      # -> runs/ext_hierext_ind/test/seed42
--indicative F keeps only sentences with index < F x n_sentences eligible before the
score-ordered selection (extractive.eligible); --from-run takes --checkpoint and --budget
from the parent run's config.json.

Writes <out>/predictions.jsonl ({"id", "summary", "sentence_indices", "meta"}), config.json, log.txt.
Default --out: runs/ext_hierext[_ind]/<split>/seed<checkpoint seed>.
--score also computes lemma ROUGE against the references (never use it to tune on test).
Idempotent: exits if predictions.jsonl is complete (use --force to redo).
"""
import sys as _sys, os as _os  # scripts/queue.py would shadow the stdlib "queue" module
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext  # noqa: E402


def checkpoint_seed(ckpt: Path):
    """Training seed of a checkpoint: from its sidecar <ckpt>.json, else from the .pt."""
    side = ckpt.with_suffix(".json")
    if side.exists():
        return json.loads(side.read_text(encoding="utf-8"))["hparams"]["seed"]
    return hierext.load_model(ckpt, device="cpu")[1]["hparams"]["seed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="HierExt .pt (required unless --from-run)")
    ap.add_argument("--from-run", default=None,
                    help="parent ext_hierext run dir: take --checkpoint and --budget from its config.json")
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--budget", default=None, choices=["ratio", "fixed"], help="default ratio (or the parent run's)")
    ap.add_argument("--out", default=None,
                    help="run directory; default runs/ext_hierext[_ind]/<split>/seed<checkpoint seed>")
    ap.add_argument("--indicative", type=float, default=None, metavar="F",
                    help="indicative variant: only sentences with index < F x n_sentences are eligible "
                         "(we use 0.5); default output experiment ext_hierext_ind")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-trigram-block", action="store_true")
    ap.add_argument("--score", action="store_true", help="print lemma ROUGE vs references")
    ap.add_argument("--extra-config", default=None, help="JSON file merged into config.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.indicative is not None and not 0.0 < a.indicative <= 1.0:
        ap.error("--indicative must be in (0, 1]")
    parent = None
    if a.from_run:
        pc = Path(a.from_run) / "config.json"
        if not pc.exists():
            ap.error(f"--from-run: {pc} does not exist")
        parent = json.loads(pc.read_text(encoding="utf-8"))
        a.checkpoint = a.checkpoint or parent["checkpoint"]
        a.budget = a.budget or parent["budget_mode"]
    if not a.checkpoint:
        ap.error("--checkpoint or --from-run is required")
    a.budget = a.budget or "ratio"
    if not Path(a.checkpoint).exists():
        ap.error(f"checkpoint {a.checkpoint} does not exist")
    if a.out is None:
        exp = hierext.EXPERIMENT_IND if a.indicative is not None else hierext.EXPERIMENT
        a.out = str(data.RUNS_DIR / exp / a.split / f"seed{checkpoint_seed(Path(a.checkpoint))}")
    out = Path(a.out)
    n_expected = len(data.load_split(a.split, a.limit)) if a.limit else \
        sum(1 for _ in open(data.DATA_DIR / f"{a.split}.jsonl", encoding="utf-8") if _.strip())
    pred = out / "predictions.jsonl"
    if pred.exists() and not a.force:
        n = sum(1 for l in open(pred, encoding="utf-8") if l.strip())
        if n == n_expected:
            print(f"{pred} complete ({n} lines), nothing to do")
            return
    extra = json.loads(Path(a.extra_config).read_text(encoding="utf-8")) if a.extra_config else {}
    if parent is not None:
        extra = {"parent_run": str(Path(a.from_run).resolve()),
                 "tuning_choice": parent.get("tuning_choice"), "tuning_file": parent.get("tuning_file"),
                 **extra}
    cfg = predict_run(Path(a.checkpoint), a.split, a.budget, out, a.limit, not a.no_trigram_block, extra,
                      indicative_frac=a.indicative)
    if a.score:
        rows = list(data.read_predictions(pred).values())
        m = hierext.rouge_means(rows, data.load_references(a.split))
        print(json.dumps(m, indent=1))


def predict_run(ckpt: Path, split: str, budget: str, out: Path, limit=None, trigram_block=True,
                extra: dict | None = None, model=None, ck=None, indicative_frac: float | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t0 = time.time()
    if model is None:
        model, ck = hierext.load_model(ckpt)
    hp = ck["hparams"]
    log(f"predict {split} budget={budget} checkpoint={ckpt} window={hp['window']}"
        + (f" indicative_frac={indicative_frac}" if indicative_frac is not None else ""))
    scores = hierext.predict_scores(model, split, hp["window"], limit)
    rows = hierext.build_predictions(split, scores, budget, limit, trigram_block,
                                     indicative_frac=indicative_frac)
    data.write_predictions(out / "predictions.jsonl", rows)
    dt = time.time() - t0
    n_sent = sum(r["meta"]["source_sentences"] for r in rows)
    cfg = {
        "experiment": hierext.EXPERIMENT, "split": split, "seed": hp["seed"],
        "model": "HierExt (2-layer Transformer over frozen e5 sentence vectors)",
        "sentence_encoder": hierext.E5_MODEL, "encoder_prefix": hierext.E5_PREFIX,
        "encoder_pooling": "mean, L2-normalised", "encoder_max_tokens": hierext.E5_MAX_TOKENS,
        "checkpoint": str(ckpt), **{f"hp_{k}": v for k, v in hp.items()},
        "best_epoch_by_val_bce": ck["best_epoch"], "best_val_bce": ck["best_val_loss"],
        "epochs_run": ck["epochs_run"], "train_history": ck["history"],
        "train_wall_seconds": ck["train_seconds"],
        "budget_mode": budget, "selection": "descending score, lemma-trigram blocking" if trigram_block
        else "descending score, no blocking", "overshoot": hierext.OVERSHOOT,
        "inference_stride": max(1, hp["window"] // 2), "input_coverage": 1.0, "truncation_rate": 0.0,
        "context_note": "every source sentence is scored (sliding windows); sentences are truncated to "
                        f"{hierext.E5_MAX_TOKENS} e5 tokens before embedding",
        "documents": len(rows), "source_sentences_scored": n_sent,
        "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / max(len(rows), 1),
        "predict_wall_seconds": round(dt, 1), "model_calls": None, "limit": limit,
    }
    if indicative_frac is not None:
        cfg["experiment"] = hierext.EXPERIMENT_IND
        cfg["indicative_frac"] = indicative_frac
        cfg["indicative"] = {
            "frac": indicative_frac, "parent_experiment": hierext.EXPERIMENT,
            "rule": "same per-sentence scores as ext_hierext; only sentences with index < frac x n_sentences "
                    "(eligible count = ceil(frac x n)) enter the score-ordered selection; budget, trigram "
                    "blocking, overshoot rule and source-order output unchanged",
            "settings": "checkpoint and budget mode of ext_hierext (tuned there; not tuned separately)",
        }
    cfg.update(extra or {})
    data.write_json(out / "config.json", cfg)
    log(f"wrote {len(rows)} predictions to {out} in {dt:.1f} s")
    logf.close()
    return cfg


if __name__ == "__main__":
    main()
