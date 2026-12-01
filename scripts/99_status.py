"""Write runs/PROGRESS.md: queue state, per-run completeness, latest log lines.

Usage: python scripts/99_status.py [--watch SECONDS]   (watch mode rewrites the file forever)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SPLIT_N: dict[str, int | None] = {}

RESUME_CMD = ('powershell -ExecutionPolicy Bypass -File '
              '"C:\\Users\\Azim\\Desktop\\брифли\\baselines\\scripts\\resume_all.ps1"')


def split_sizes() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from brifly import data
        for s in ("validation", "test"):
            p = data.DATA_DIR / f"{s}.jsonl"
            SPLIT_N[s] = sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else None
        return str(data.DATA_DIR)
    except Exception as e:  # noqa: BLE001
        return f"? ({e})"


def count_lines(p: Path) -> int:
    try:
        return sum(1 for _ in open(p, encoding="utf-8"))
    except OSError:
        return 0


def queue_state():
    q = RUNS / "queue.txt"
    if not q.exists():
        return [], [], []
    done, failed, pending = [], [], []
    for line in q.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("# DONE"):
            done.append(s)
        elif s.startswith("# FAILED"):
            failed.append(s)
        elif not s.startswith("#"):
            pending.append(s)
    return done, failed, pending


def runs_table():
    rows = []
    if not RUNS.is_dir():
        return rows
    for exp in sorted(p for p in RUNS.iterdir()
                      if p.is_dir() and not p.name.startswith("_") and p.name != "queue_jobs"):
        for split in ("validation", "test"):
            d = exp / split
            if not d.is_dir():
                continue
            for sd in sorted(d.glob("seed*")):
                n = count_lines(sd / "predictions.jsonl")
                part = count_lines(sd / "partial.jsonl")
                total = SPLIT_N.get(split)
                if (sd / "metrics.json").exists():
                    state = "metrics"
                elif n and (total is None or n >= total):
                    state = "predictions"
                elif n or part:
                    state = "partial"
                else:
                    state = "started"
                rows.append((exp.name, split, sd.name, n or part, total, state))
    return rows


def latest_log():
    jobs = RUNS / "queue_jobs"
    if not jobs.is_dir():
        return "", []
    logs = sorted(jobs.glob("*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return "", []
    p = logs[-1]
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
    except OSError:
        lines = []
    return p.name, lines


def render() -> str:
    data_dir = split_sizes()
    done, failed, pending = queue_state()
    rows = runs_table()
    log_name, log_tail = latest_log()
    out = [f"# Progress (auto-written {time.strftime('%Y-%m-%d %H:%M:%S')})", "",
           f"Dataset: `{data_dir}`  (validation {SPLIT_N.get('validation')}, test {SPLIT_N.get('test')})", "",
           f"## GPU queue: {len(done)} done, {len(failed)} failed, {len(pending)} pending", ""]
    if pending:
        out.append(f"Next/current: `{pending[0][:140]}`")
    for f in failed:
        out.append(f"- FAILED: `{f[:160]}`")
    out += ["", "## Runs", "", "| experiment | split | seed | docs | of | state |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
    out += ["", f"## Latest job log: `{log_name}`", "", "```"] + log_tail + ["```", "",
            "## How to resume after a reboot / power loss", "",
            "```powershell", RESUME_CMD, "```",
            "(registered as Windows scheduled task `BrieflyBaselinesResume`, runs at logon; "
            "every driver skips finished steps.)", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=0, help="rewrite every N seconds")
    a = ap.parse_args()
    while True:
        RUNS.mkdir(exist_ok=True)
        (RUNS / "PROGRESS.md").write_text(render(), encoding="utf-8")
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
