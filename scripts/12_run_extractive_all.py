"""Run (or resume) every CPU extractive baseline on the current dataset.

Idempotent: tuning is skipped if runs/ext_<method>/tuning.json exists; 10_run_extractive.py
skips complete runs; 13_run_indicative_all.py does the same for the indicative variants.
Usage: python scripts/12_run_extractive_all.py [--skip-indicative] [--skip-refstats]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": "src"}


def run(args: list[str]) -> int:
    print(f"[{time.strftime('%H:%M:%S')}] RUN {' '.join(args)}", flush=True)
    return subprocess.call([PY] + args, cwd=ROOT, env=ENV)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-indicative", action="store_true")
    ap.add_argument("--skip-refstats", action="store_true")
    a = ap.parse_args()
    rc_all = 0
    methods = ("lead", "random", "textrank", "lexrank")
    if not all((ROOT / "runs" / f"ext_{m}" / "tuning.json").exists() for m in methods):
        rc_all |= run(["scripts/11_tune_extractive.py", "--method", "all"])
    for split in ("validation", "test"):
        rc_all |= run(["scripts/10_run_extractive.py", "--method", "lead", "--from-tuning", "--split", split, "--score"])
        for k in ("13", "42", "2024"):
            rc_all |= run(["scripts/10_run_extractive.py", "--method", "random", "--from-tuning",
                           "--seed", k, "--split", split, "--score"])
        rc_all |= run(["scripts/10_run_extractive.py", "--method", "textrank", "--from-tuning", "--split", split, "--score"])
        rc_all |= run(["scripts/10_run_extractive.py", "--method", "lexrank", "--from-tuning", "--split", split, "--score"])
        rc_all |= run(["scripts/10_run_extractive.py", "--method", "oracle", "--budget", "ratio", "--split", split, "--score"])
        rc_all |= run(["scripts/10_run_extractive.py", "--method", "oracle", "--budget", "oracle", "--split", split, "--score"])
    if not a.skip_indicative:
        rc_all |= run(["scripts/13_run_indicative_all.py"])
    if not a.skip_refstats:
        for split in ("validation", "test"):
            if not (ROOT / "results" / f"reference_stats_{split}.json").exists():
                rc_all |= run(["scripts/91_reference_stats.py", "--split", split, "--md"])
    print(f"[{time.strftime('%H:%M:%S')}] extractive pipeline finished rc={rc_all}", flush=True)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
