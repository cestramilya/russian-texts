"""Full unattended, resumable protocol of abs_rut5_summn (SummN-style two-stage ruT5).

Steps (each skipped when its output exists; safe to re-run after a crash):
  0. stage-1 datasets (train/validation; CPU, cached arrow)
  1. stage-1 tuning, seed 42: one run per lr for max(epochs grid) epochs with constant lr, snapshots of
     the best-by-val-loss checkpoint among epochs <= k for k in the epochs grid (== a k-epoch run);
     each (lr, k) scored by ROUGE-2 lemma (tie ROUGE-L) of the stage-1 concatenation on the 40 tuning
     validation documents (greedy, no_repeat_ngram 3)
  2. per seed (42 first; its stage-1 model is the tuning checkpoint):
       stage-1 model -> stage-1 predictions on full validation and test (runs/abs_rut5_summn_stage1/...)
       2-fold cross-fit on train (fold models trained on the other fold, prefix-mode predictions:
       chunks summarised in order until the concatenation has >= 1024 tokens)
       stage-2 training (chosen lr, --s2-epochs) on cross-fit concatenation -> reference
       seed 42 only: generation tuning on the 40 tuning docs: beams x no_repeat_ngram x budget mode
       stage-2 predictions on full validation and test (runs/abs_rut5_summn/...)
  3. runs/abs_rut5_summn/tuning.json

Example: python scripts/25_rut5_summn_full.py            (defaults = the shrunk protocol in docs/SEQ2SEQ.md)
         python scripts/25_rut5_summn_full.py --limit 20 --max-steps 30 --work runs/_smoke/summn_driver  (smoke)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from brifly import data, rouge_ru  # noqa: E402
from brifly import seq2seq_data as sd  # noqa: E402

EXP, EXP1 = "abs_rut5_summn", "abs_rut5_summn_stage1"
MODEL = "ai-forever/ruT5-base"
PY = sys.executable


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lrs", default="3e-4,5e-4")
    ap.add_argument("--epochs-grid", default="1,2", help="SPEC {3,5}; shrunk for the 8 h budget (docs/SEQ2SEQ.md)")
    ap.add_argument("--s2-epochs", type=int, default=3, help="SPEC/brief 5; shrunk to 3")
    ap.add_argument("--seeds", default="42,13,2024")
    ap.add_argument("--beams-grid", default="1,4")
    ap.add_argument("--nrng-grid", default="0,3")
    ap.add_argument("--budget-grid", default="ratio,fixed")
    ap.add_argument("--s1-batch", type=int, default=8)
    ap.add_argument("--s2-batch", type=int, default=4)
    ap.add_argument("--s2-grad-accum", type=int, default=2)
    ap.add_argument("--s1-train-frac", type=float, default=0.25,
                    help="fixed seeded share of stage-1 training rows used (time budget)")
    ap.add_argument("--no-s1-grad-ckpt", dest="s1_grad_ckpt", action="store_false",
                    help="stage-1 without gradient checkpointing (0.59 vs 0.78 s/step but 16 GB instead of 5 GB)")
    ap.add_argument("--per-seed-crossfit", dest="shared_crossfit", action="store_false",
                    help="rebuild the cross-fit stage-2 training inputs for every seed (default: once, seed 42, reused)")
    ap.add_argument("--s1-gen-batch", type=int, default=48)
    ap.add_argument("--s2-gen-batch", type=int, default=16)
    ap.add_argument("--work", default=f"runs/{EXP}/_work")
    ap.add_argument("--runs-root", default="runs", help="where runs/<exp>/<split>/seed<k> go")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N docs of every split")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke: optimizer steps per training run")
    ap.add_argument("--n-tune-docs", type=int, default=sd.N_TUNING_DOCS)
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--s1-max-new", type=int, default=512, help="stage-1 max new tokens per chunk")
    ap.add_argument("--s2-max-new-cap", type=int, default=2048)
    return ap.parse_args()


def main():
    a = parse()
    work = ROOT / a.work
    work.mkdir(parents=True, exist_ok=True)
    runs_root = ROOT / a.runs_root
    logf = open(work / "driver_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    def run(script, *args):
        cmd = [PY, str(ROOT / "scripts" / script), *map(str, args)]
        log("RUN " + " ".join(cmd[1:]))
        t = time.time()
        rc = subprocess.call(cmd, cwd=ROOT)
        log(f"  rc={rc} ({time.time() - t:.0f}s)")
        if rc != 0:
            raise SystemExit(f"step failed: {' '.join(cmd)}")

    lrs = a.lrs.split(",")
    egrid = sorted(int(x) for x in a.epochs_grid.split(","))
    seeds = [int(x) for x in a.seeds.split(",")]
    smoke = []
    if a.limit:
        smoke += ["--limit", a.limit]
    if a.max_steps:
        smoke += ["--max-steps", a.max_steps]
    train_common = ["--model", MODEL, "--bf16", "--optimizer", "adafactor", *smoke]
    if a.s1_train_frac < 1.0:
        train_common_s1 = train_common + ["--train-frac", a.s1_train_frac]
    else:
        train_common_s1 = list(train_common)
    if a.s1_grad_ckpt:
        train_common_s1 += ["--grad-ckpt"]
    tuning_path = runs_root / EXP / "tuning.json"
    tuning = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else {}
    tuning.setdefault("protocol", vars(a))

    def save_tuning():
        data.write_json(tuning_path, tuning)

    refs = data.load_references("validation")
    tids = sd.tuning_ids(a.n_tune_docs)
    if a.limit:
        lim_ids = [ex.id for ex in data.load_split("validation", limit=a.limit)]
        tids = lim_ids[: min(len(lim_ids), 10)]
    ids_file = work / "tuning_ids.json"
    ids_file.write_text(json.dumps(tids), encoding="utf-8")

    def score(pred_dir: Path) -> dict:
        P = data.read_predictions(pred_dir / "predictions.jsonl")
        sc = [rouge_ru.rouge(P[i]["summary"], refs[i], norm="lemma") for i in tids]
        return {k: 100 * sum(s[k] for s in sc) / len(sc) for k in rouge_ru.TYPES}

    # ---------------------------------------------------------------- 0. data
    t_all = time.time()
    sd.build_stage1(MODEL, "train", limit=a.limit, workers=16, log=log)
    sd.build_stage1(MODEL, "validation", limit=a.limit, workers=16, log=log)

    # ---------------------------------------------------------------- 1. stage-1 tuning
    s1_scores = tuning.setdefault("stage1", {})
    for lr in lrs:
        out = work / f"s1_lr{lr}_seed42"
        run("20_train_seq2seq.py", *train_common_s1, "--stage", "1", "--lr", lr, "--epochs", egrid[-1],
            "--snapshot-epochs", ",".join(map(str, egrid)), "--seed", 42, "--batch-size", a.s1_batch,
            "--out", out)
        done = json.loads((out / "done.json").read_text(encoding="utf-8"))
        for e in egrid:
            key = f"lr={lr},epochs={e}"
            ck = out / f"best_e{e}"
            if not ck.exists():          # smoke runs stopped by --max-steps
                ck = out / "best"
            pdir = work / "tune_s1" / f"lr{lr}_e{e}"
            run("21_predict_seq2seq.py", "--checkpoint", ck, "--mode", "stage1", "--split", "validation",
                "--ids-file", ids_file, "--beams", 1, "--no-repeat-ngram", 3, "--bf16", "--stage1-max-new", a.s1_max_new,
                "--gen-batch", a.s1_gen_batch, "--experiment", EXP1, "--seed", 42, "--out", pdir)
            s1_scores[key] = {"lr": lr, "epochs": e, "checkpoint": str(ck), **score(pdir),
                              "val_loss": done.get("best_upto", {}).get(str(e), {}).get("val_loss", done["best_val"]),
                              "best_epoch": done.get("best_upto", {}).get(str(e), {}).get("epoch")}
            save_tuning()
            log(f"stage-1 {key}: R2 {s1_scores[key]['rouge2']:.2f} RL {s1_scores[key]['rougeL']:.2f}")
    best_key = max(s1_scores, key=lambda k: (s1_scores[k]["rouge2"], s1_scores[k]["rougeL"]))
    lr_star, e_star = s1_scores[best_key]["lr"], int(s1_scores[best_key]["epochs"])
    tuning["stage1_chosen"] = {"lr": lr_star, "epochs": e_star, "by": "ROUGE-2 lemma of stage-1 concatenation "
                               f"on {len(tids)} validation docs (greedy, no_repeat_ngram 3); tie ROUGE-L"}
    save_tuning()
    log(f"stage-1 chosen: lr {lr_star}, epochs {e_star}")

    # ---------------------------------------------------------------- 2. seeds
    gen_choice = tuning.get("generation_chosen")
    for seed in seeds:
        log(f"===== seed {seed}")
        # stage-1 model
        if seed == 42:
            s1_ck = Path(s1_scores[best_key]["checkpoint"])
        else:
            out = work / f"s1_final_seed{seed}"
            run("20_train_seq2seq.py", *train_common_s1, "--stage", "1", "--lr", lr_star, "--epochs", e_star,
                "--seed", seed, "--batch-size", a.s1_batch, "--out", out)
            s1_ck = out / "best"
        # stage-1 predictions on validation / test (seed the 40 tuned docs from the tuning run)
        s1_pred = {}
        for split in a.splits.split(","):
            pdir = runs_root / EXP1 / split / f"seed{seed}"
            if seed == 42 and split == "validation" and not (pdir / "predictions.jsonl").exists() \
                    and not (pdir / "partial.jsonl").exists():
                src = work / "tune_s1" / f"lr{lr_star}_e{e_star}" / "predictions.jsonl"
                if src.exists():
                    pdir.mkdir(parents=True, exist_ok=True)
                    (pdir / "partial.jsonl").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            run("21_predict_seq2seq.py", "--checkpoint", s1_ck, "--mode", "stage1", "--split", split,
                "--beams", 1, "--no-repeat-ngram", 3, "--bf16", "--stage1-max-new", a.s1_max_new, "--gen-batch", a.s1_gen_batch,
                "--experiment", EXP1, "--seed", seed, "--out", pdir, *(["--limit", a.limit] if a.limit else []))
            s1_pred[split] = pdir / "predictions.jsonl"
        # cross-fit stage-1 predictions on train
        cf_seed = 42 if a.shared_crossfit else seed
        cf = work / f"crossfit_seed{cf_seed}"
        merged = cf / "predictions.jsonl"
        if not merged.exists():
            rows = {}
            for f in (0, 1):
                fo = work / f"s1_fold{f}_seed{cf_seed}"
                run("20_train_seq2seq.py", *train_common_s1, "--stage", "1", "--lr", lr_star, "--epochs", e_star,
                    "--seed", cf_seed, "--batch-size", a.s1_batch, "--fold-exclude", f, "--out", fo)
                pd = cf / f"fold{f}"
                run("21_predict_seq2seq.py", "--checkpoint", fo / "best", "--mode", "stage1", "--split", "train",
                    "--fold", f, "--prefix-tokens", 1024, "--beams", 1, "--no-repeat-ngram", 3, "--bf16", "--stage1-max-new", a.s1_max_new,
                    "--gen-batch", a.s1_gen_batch, "--seed", cf_seed, "--out", pd,
                    *(["--limit", a.limit] if a.limit else []))
                rows.update(data.read_predictions(pd / "predictions.jsonl"))
            order = [ex.id for ex in data.load_split("train", limit=a.limit)]
            data.write_predictions(merged, [rows[i] for i in order if i in rows])
        # stage 2
        s2 = work / f"s2_seed{seed}"
        run("20_train_seq2seq.py", *train_common, "--stage", "2", "--lr", lr_star, "--epochs", a.s2_epochs,
            "--seed", seed, "--batch-size", a.s2_batch, "--grad-accum", a.s2_grad_accum, "--grad-ckpt",
            "--max-target-len", 2048, "--stage2-train-preds", merged, "--stage2-val-preds", s1_pred["validation"],
            "--stage2-tag", f"cf{cf_seed}_s1seed{seed}_lr{lr_star}_e{e_star}" + (f"_limit{a.limit}" if a.limit else ""),
            "--out", s2)
        # generation tuning (seed 42)
        if gen_choice is None:
            gs = tuning.setdefault("generation", {})
            for b, n, bud in itertools.product(a.beams_grid.split(","), a.nrng_grid.split(","),
                                               a.budget_grid.split(",")):
                key = f"beams={b},no_repeat_ngram={n},budget={bud}"
                pdir = work / "tune_gen" / f"b{b}_n{n}_{bud}"
                run("21_predict_seq2seq.py", "--checkpoint", s2 / "best", "--mode", "stage2", "--split", "validation",
                    "--ids-file", ids_file, "--stage1-preds", s1_pred["validation"], "--beams", b,
                    "--no-repeat-ngram", n, "--budget", bud, "--bf16", "--gen-batch", a.s2_gen_batch,
                    "--max-new-cap", a.s2_max_new_cap, "--tokens-per-word", 2.0, "--experiment", EXP, "--seed", seed,
                    "--out", pdir)
                cfg = json.loads((pdir / "config.json").read_text(encoding="utf-8"))
                gs[key] = {"beams": int(b), "no_repeat_ngram": int(n), "budget": bud, **score(pdir),
                           "seconds_per_doc": cfg["seconds_per_doc"]}
                save_tuning()
                log(f"gen {key}: R2 {gs[key]['rouge2']:.2f} RL {gs[key]['rougeL']:.2f}")
            k = max(gs, key=lambda k: (gs[k]["rouge2"], gs[k]["rougeL"]))
            gen_choice = {kk: gs[k][kk] for kk in ("beams", "no_repeat_ngram", "budget")}
            tuning["generation_chosen"] = gen_choice
            save_tuning()
            log(f"generation chosen: {gen_choice}")
        for split in a.splits.split(","):
            pdir = runs_root / EXP / split / f"seed{seed}"
            run("21_predict_seq2seq.py", "--checkpoint", s2 / "best", "--mode", "stage2", "--split", split,
                "--stage1-preds", s1_pred[split], "--beams", gen_choice["beams"],
                "--no-repeat-ngram", gen_choice["no_repeat_ngram"], "--budget", gen_choice["budget"], "--bf16",
                "--gen-batch", a.s2_gen_batch, "--max-new-cap", a.s2_max_new_cap, "--tokens-per-word", 2.0,
                "--experiment", EXP, "--seed", seed, "--out", pdir, *(["--limit", a.limit] if a.limit else []))
            # record the protocol in the run config
            cfg_p = pdir / "config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg.update({"stage1_checkpoint": str(s1_ck), "stage1_run": str(s1_pred[split].parent),
                        "crossfit": {"folds": 2, "by": "group_id", "seed": cf_seed, "prefix_tokens": 1024,
                                     "shared_across_seeds": bool(a.shared_crossfit)},
                        "stage1_chosen": tuning["stage1_chosen"], "generation_chosen": gen_choice,
                        "align_threshold": sd.ALIGN_THRESHOLD, "s1_train_frac": a.s1_train_frac})
            data.write_json(cfg_p, cfg)
    tuning["wall_hours_this_session"] = round((time.time() - t_all) / 3600, 2)
    save_tuning()
    log("all done")


if __name__ == "__main__":
    main()
