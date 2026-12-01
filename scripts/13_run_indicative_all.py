"""Run every indicative (spoiler-free) unsupervised extractive variant (docs/EXTRACTIVE.md,
"Индикативные варианты") on validation and test, with --score.

  python scripts/13_run_indicative_all.py                 # all methods, validation + test, F = 0.5
  python scripts/13_run_indicative_all.py --dry-run       # print the commands only
  python scripts/13_run_indicative_all.py --evaluate      # also scripts/90_evaluate.py on every run (GPU metrics)
  python scripts/13_run_indicative_all.py --evaluate --eval-cpu-only   # ... with --no-bertscore --no-coherence

Jobs (each = scripts/10_run_extractive.py ... --indicative F --split <s> --score):
  ext_lead_ind       --method lead --from-tuning
  ext_random_ind     --method random --from-tuning --seed 13 / 42 / 2024
  ext_textrank_ind   --method textrank --from-tuning
  ext_lexrank_ind    --method lexrank --from-tuning
  ext_oracle_ind     --method oracle --budget ratio          (indicative extractive ceiling)
--from-tuning reads the PARENT method's runs/ext_<method>/tuning.json: the indicative
variants inherit the budget mode and hyper-parameters and are not tuned separately. The
script checks that these files exist before running anything (run
scripts/11_tune_extractive.py --method all first). Every job is idempotent (10 exits at once
if its predictions are complete).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (13, 42, 2024)                      # = data.SEEDS
TUNED = ("lead", "random", "textrank", "lexrank")


def jobs(methods):
    out = []
    for m in methods:
        if m == "random":
            out += [(m, ["--method", "random", "--from-tuning", "--seed", str(s)], s) for s in SEEDS]
        elif m == "oracle":
            out.append((m, ["--method", "oracle", "--budget", "ratio"], 0))
        else:
            out.append((m, ["--method", m, "--from-tuning"], 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac", type=float, default=0.5, help="indicative fraction F (default 0.5)")
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--methods", default="lead,random,textrank,lexrank,oracle")
    ap.add_argument("--workers", type=int, default=None, help="passed to 10_run_extractive.py")
    ap.add_argument("--evaluate", action="store_true", help="run scripts/90_evaluate.py on every run afterwards")
    ap.add_argument("--eval-cpu-only", action="store_true",
                    help="with --evaluate: pass --no-bertscore --no-coherence to 90_evaluate.py")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    a = ap.parse_args()
    methods = [m for m in a.methods.split(",") if m]
    splits = [s for s in a.splits.split(",") if s]
    bad = [m for m in methods if m not in TUNED + ("oracle",)]
    if bad:
        ap.error(f"unknown methods {bad}")

    if not a.dry_run:
        missing = [str(ROOT / "runs" / f"ext_{m}" / "tuning.json") for m in methods
                   if m in TUNED and not (ROOT / "runs" / f"ext_{m}" / "tuning.json").exists()]
        if missing:
            raise SystemExit("ERROR: the indicative variants reuse the parent tuning, but these files are "
                             "missing:\n  " + "\n  ".join(missing)
                             + "\nRun `python scripts/11_tune_extractive.py --method all` first.")

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT / "src"))
    py = sys.executable
    cmds = []
    for split in splits:
        for m, args, seed in jobs(methods):
            cmd = [py, str(ROOT / "scripts" / "10_run_extractive.py"), *args, "--split", split,
                   "--indicative", f"{a.frac:g}", "--score"]
            if a.workers:
                cmd += ["--workers", str(a.workers)]
            cmds.append(cmd)
            if a.evaluate:
                exp = "ext_oracle_ind" if m == "oracle" else f"ext_{m}_ind"
                run = ROOT / "runs" / exp / split / f"seed{seed}"
                cmds.append([py, str(ROOT / "scripts" / "90_evaluate.py"), "--run", str(run)]
                            + (["--no-bertscore", "--no-coherence"] if a.eval_cpu_only else []))
    for k, cmd in enumerate(cmds, 1):
        shown = " ".join(["python"] + [str(Path(c).relative_to(ROOT)) if c.startswith(str(ROOT)) else c
                                       for c in cmd[1:]])
        print(f"[13_indicative] ({k}/{len(cmds)}) {shown}", flush=True)
        if a.dry_run:
            continue
        r = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            raise SystemExit(f"[13_indicative] command failed with exit code {r.returncode}: {shown}")
    print(f"[13_indicative] {'listed' if a.dry_run else 'finished'} {len(cmds)} commands")


if __name__ == "__main__":
    main()
