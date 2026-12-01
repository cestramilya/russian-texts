"""Sequential GPU job queue.

Usage: python scripts/run_queue.py [--queue runs/queue.txt] [--once]

Reads commands from the queue file (one per line; blank lines and lines starting
with '#' are ignored), runs them one at a time in the project root, and marks a
line as done by prefixing it with '# DONE <timestamp> rc=<code> | ' (or FAILED).
It re-reads the file after every job, so lines may be appended while it runs.
Stops when no pending line is left, unless --wait is given (then it polls every
60 s forever). Logs to runs/queue.log; each job's stdout+stderr goes to
runs/queue_jobs/<n>_<slug>.log.
"""
import argparse, datetime, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

def ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log(msg, f):
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    f.write(line + "\n"); f.flush()

def next_pending(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s and not s.startswith("#"):
            return i, lines
    return None, lines

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="runs/queue.txt")
    ap.add_argument("--wait", action="store_true", help="keep polling for new lines")
    a = ap.parse_args()
    q = Path(a.queue); q.touch()
    if os.name == "nt":  # ask Windows not to idle-sleep while the queue runs (per-process request, no settings change)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    jobs = ROOT / "runs" / "queue_jobs"; jobs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH="src",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
    n = 0
    with open(ROOT / "runs" / "queue.log", "a", encoding="utf-8") as lf:
        log("queue runner started", lf)
        while True:
            i, lines = next_pending(q)
            if i is None:
                if a.wait:
                    time.sleep(60); continue
                log("queue empty, exiting", lf); return
            cmd = lines[i].strip()
            n += 1
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", cmd)[:80]
            job_log = jobs / f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{slug}.log"
            log(f"START {cmd}  -> {job_log.name}", lf)
            t0 = time.time()
            with open(job_log, "w", encoding="utf-8") as jl:
                rc = subprocess.call(cmd, shell=True, stdout=jl, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            dt = (time.time() - t0) / 60
            status = "DONE" if rc == 0 else "FAILED"
            log(f"{status} rc={rc} {dt:.1f} min  {cmd}", lf)
            # re-read (file may have changed) and mark this exact line
            cur = q.read_text(encoding="utf-8").splitlines()
            for j, l in enumerate(cur):
                if l.strip() == cmd:
                    cur[j] = f"# {status} {ts()} rc={rc} {dt:.1f}min | {cmd}"
                    break
            q.write_text("\n".join(cur) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
