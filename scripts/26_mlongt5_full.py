"""Full unattended, resumable protocol of abs_mlongt5 (direct long-input mLongT5-base).

  0. direct datasets (pre-tokenised, source truncated to --src-len, target to --tgt-len)
  1. tuning, seed 42: one run per lr for max(epochs grid) epochs (constant lr after warm-up, Adafactor,
     bf16 autocast over fp32 weights, gradient checkpointing, batch 1 x grad-accum 8); the best-by-val-loss
     checkpoint among epochs <= k (k in the epochs grid) == a k-epoch run. Each (lr, k): validation loss and
     ROUGE-2 lemma on the 40 tuning validation docs (beams 2, no_repeat_ngram 3, ratio budget). Chosen by
     ROUGE-2 lemma (tie ROUGE-L); then the budget mode {ratio, fixed} is chosen on the same 40 docs.
  2. seeds (42 reuses the tuning run; others retrain with the chosen config) -> predictions on full
     validation and test: runs/abs_mlongt5/<split>/seed<k>/
  3. runs/abs_mlongt5/tuning.json
Every step is skipped when its output exists.
"""
from __future__ import annotations

import argparse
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

EXP = "abs_mlongt5"
MODEL = "agemagician/mlong-t5-tglobal-base"
PY = sys.executable


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-len", default="auto",
                    help="16384, 8192, or auto = probe 5 steps at 16384 and fall back to 8192 if the median step "
                         "takes > --max-step-seconds or OOMs (SPEC rule)")
    ap.add_argument("--max-step-seconds", type=float, default=6.0)
    ap.add_argument("--probe-timeout", type=int, default=900, help="seconds; a slower probe counts as a fallback")
    ap.add_argument("--train-frac-16k", type=float, default=0.3, help="share of train docs if 16384 is used (time budget)")
    ap.add_argument("--train-frac-8k", type=float, default=0.5, help="share of train docs if 8192 is used")
    ap.add_argument("--tgt-len", type=int, default=2048)
    ap.add_argument("--lrs", default="5e-4,1e-3")
    ap.add_argument("--epochs-grid", default="1,2", help="SPEC {3,5}; shrunk for the 14 h budget (docs/SEQ2SEQ.md)")
    ap.add_argument("--seeds", default="42,13,2024")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--budget-grid", default="ratio,fixed")
    ap.add_argument("--tokens-per-word", type=float, default=2.4)
    ap.add_argument("--max-new-cap", type=int, default=2048)
    ap.add_argument("--gen-batch", type=int, default=4)
    ap.add_argument("--val-max-examples", type=int, default=100)
    ap.add_argument("--train-frac", type=float, default=None, help="override the context-dependent share")
    ap.add_argument("--work", default=f"runs/{EXP}/_work")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--n-tune-docs", type=int, default=sd.N_TUNING_DOCS)
    ap.add_argument("--splits", default="validation,test")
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

    # ---------------------------------------------------------------- context length (SPEC fallback rule)
    tuning_path0 = runs_root / EXP / "tuning.json"
    t0j = json.loads(tuning_path0.read_text(encoding="utf-8")) if tuning_path0.exists() else {}
    if str(a.src_len) == "auto":
        if "context" in t0j:
            a.src_len = int(t0j["context"]["src_len"])
        else:
            probe = work / f"probe_16384_{a.tgt_len}.json"
            if not probe.exists():
                cmd = [PY, str(ROOT / "scripts" / "23_probe_mlongt5.py"), "--src-len", "16384", "--tgt-len",
                       str(a.tgt_len), "--steps", "6", "--out", str(probe)]
                log("RUN " + " ".join(cmd[1:]))
                try:       # a 16k step that spills out of VRAM takes minutes: treat a slow probe as a failure
                    rc = subprocess.call(cmd, cwd=ROOT, timeout=a.probe_timeout)
                except subprocess.TimeoutExpired:
                    rc = "timeout"
                    data.write_json(probe, {"oom": False, "timeout_s": a.probe_timeout,
                                            "seconds_per_step_steady": None})
                log(f"  rc={rc}")
            pr = json.loads(probe.read_text(encoding="utf-8")) if probe.exists() else {"oom": True}
            ok = (not pr.get("oom")) and pr.get("seconds_per_step_steady") is not None                 and pr["seconds_per_step_steady"] <= a.max_step_seconds
            a.src_len = 16384 if ok else 8192
            t0j["context"] = {"src_len": a.src_len, "probe_16384": {k: pr.get(k) for k in
                              ("seconds_per_step_steady", "peak_mem_gb", "peak_reserved_gb", "oom", "losses",
                               "gpu_free_gb_before_steps")},
                              "rule": f"16384 if median step <= {a.max_step_seconds}s and no OOM, else 8192"}
            data.write_json(tuning_path0, t0j)
            log(f"context length: {t0j['context']}")
    a.src_len = int(a.src_len)
    if a.train_frac is None:
        a.train_frac = a.train_frac_16k if a.src_len >= 16384 else a.train_frac_8k
    log(f"src_len {a.src_len}, tgt_len {a.tgt_len}, train_frac {a.train_frac}")

    lrs = a.lrs.split(",")
    egrid = sorted(int(x) for x in a.epochs_grid.split(","))
    seeds = [int(x) for x in a.seeds.split(",")]
    smoke = (["--limit", a.limit] if a.limit else []) + (["--max-steps", a.max_steps] if a.max_steps else [])
    train_common = ["--model", MODEL, "--stage", "direct", "--max-source-len", a.src_len,
                    "--max-target-len", a.tgt_len, "--bf16", "--grad-ckpt", "--optimizer", "adafactor",
                    "--batch-size", 1, "--grad-accum", a.grad_accum, "--warmup-steps", 20,
                    "--val-max-examples", a.val_max_examples, "--train-frac", a.train_frac, *smoke]
    gen_common = ["--mode", "direct", "--max-source-len", a.src_len, "--beams", 2, "--no-repeat-ngram", 3,
                  "--bf16", "--gen-batch", a.gen_batch, "--max-new-cap", a.max_new_cap,
                  "--tokens-per-word", a.tokens_per_word, "--experiment", EXP]
    tuning_path = runs_root / EXP / "tuning.json"
    tuning = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else {}
    tuning.setdefault("protocol", vars(a))

    def save_tuning():
        data.write_json(tuning_path, tuning)

    refs = data.load_references("validation")
    tids = sd.tuning_ids(a.n_tune_docs)
    if a.limit:
        tids = [ex.id for ex in data.load_split("validation", limit=a.limit)][:10]
    ids_file = work / "tuning_ids.json"
    ids_file.write_text(json.dumps(tids), encoding="utf-8")

    def score(pdir: Path) -> dict:
        P = data.read_predictions(pdir / "predictions.jsonl")
        sc = [rouge_ru.rouge(P[i]["summary"], refs[i], norm="lemma") for i in tids]
        return {k: 100 * sum(s[k] for s in sc) / len(sc) for k in rouge_ru.TYPES}

    t_all = time.time()
    for split in ("train", "validation"):
        sd.build_direct(MODEL, split, a.src_len, a.tgt_len, limit=a.limit, log=log)

    # ---------------------------------------------------------------- 1. tuning
    ts = tuning.setdefault("train_grid", {})
    for lr in lrs:
        out = work / f"lr{lr}_seed42"
        run("20_train_seq2seq.py", *train_common, "--lr", lr, "--epochs", egrid[-1],
            "--snapshot-epochs", ",".join(map(str, egrid)), "--seed", 42, "--out", out)
        done = json.loads((out / "done.json").read_text(encoding="utf-8"))
        for e in egrid:
            key = f"lr={lr},epochs={e}"
            ck = out / f"best_e{e}"
            if not ck.exists():
                ck = out / "best"
            pdir = work / "tune" / f"lr{lr}_e{e}_ratio"
            run("21_predict_seq2seq.py", "--checkpoint", ck, *gen_common, "--split", "validation",
                "--ids-file", ids_file, "--budget", "ratio", "--seed", 42, "--out", pdir)
            ts[key] = {"lr": lr, "epochs": e, "checkpoint": str(ck), **score(pdir),
                       "val_loss": done.get("best_upto", {}).get(str(e), {}).get("val_loss", done["best_val"]),
                       "best_epoch": done.get("best_upto", {}).get(str(e), {}).get("epoch"),
                       "train_target_truncated_share": done.get("train_target_truncated_share"),
                       "train_source_truncated_share": done.get("train_source_truncated_share"),
                       "epoch_seconds": [h["train_seconds"] for h in done["history"]]}
            save_tuning()
            log(f"{key}: R2 {ts[key]['rouge2']:.2f} RL {ts[key]['rougeL']:.2f} val_loss {ts[key]['val_loss']:.4f}")
    best = max(ts, key=lambda k: (ts[k]["rouge2"], ts[k]["rougeL"]))
    lr_star, e_star, ck42 = ts[best]["lr"], int(ts[best]["epochs"]), Path(ts[best]["checkpoint"])
    bs = tuning.setdefault("budget_grid", {})
    for bud in a.budget_grid.split(","):
        pdir = work / "tune" / f"lr{lr_star}_e{e_star}_{bud}"
        run("21_predict_seq2seq.py", "--checkpoint", ck42, *gen_common, "--split", "validation",
            "--ids-file", ids_file, "--budget", bud, "--seed", 42, "--out", pdir)
        bs[bud] = score(pdir)
        save_tuning()
    bud_star = max(bs, key=lambda k: (bs[k]["rouge2"], bs[k]["rougeL"]))
    tuning["chosen"] = {"lr": lr_star, "epochs": e_star, "budget": bud_star, "beams": 2, "no_repeat_ngram": 3,
                        "src_len": a.src_len, "tgt_len": a.tgt_len,
                        "by": f"ROUGE-2 lemma on {len(tids)} validation docs, tie ROUGE-L"}
    save_tuning()
    log(f"chosen: {tuning['chosen']}")

    # ---------------------------------------------------------------- 2. seeds
    for seed in seeds:
        if seed == 42:
            ck = ck42
        else:
            out = work / f"final_seed{seed}"
            run("20_train_seq2seq.py", *train_common, "--lr", lr_star, "--epochs", e_star, "--seed", seed,
                "--out", out)
            ck = out / "best"
        for split in a.splits.split(","):
            pdir = runs_root / EXP / split / f"seed{seed}"
            run("21_predict_seq2seq.py", "--checkpoint", ck, *gen_common, "--split", split, "--budget", bud_star,
                "--seed", seed, "--out", pdir, *(["--limit", a.limit] if a.limit else []))
            cfg_p = pdir / "config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg.update({"chosen": tuning["chosen"], "train_frac": a.train_frac})
            data.write_json(cfg_p, cfg)
    tuning["wall_hours_this_session"] = round((time.time() - t_all) / 3600, 2)
    save_tuning()
    log("all done")


if __name__ == "__main__":
    main()
