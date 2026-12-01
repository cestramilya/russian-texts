"""CPU pre-build of the seq2seq datasets (resumable, cached; no GPU).

  python scripts/22_build_seq2seq_data.py --model ai-forever/ruT5-base --stage1 --workers 16
  python scripts/22_build_seq2seq_data.py --model agemagician/mlong-t5-tglobal-base --direct 16384
"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
# scripts/queue.py would shadow the stdlib "queue" module (multiprocessing, datasets)
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
from brifly import seq2seq_data as sd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage1", action="store_true", help="stage-1 train+validation datasets, chunk caches of test")
    ap.add_argument("--direct", type=int, default=None, help="direct datasets with this source length")
    ap.add_argument("--max-target-len", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage1:
        for split in ("train", "validation"):
            sd.build_stage1(a.model, split, limit=a.limit, workers=a.workers)
            print(f"[{time.time() - t0:.0f}s] stage-1 {split} ready", flush=True)
        sd.prebuild_chunks(a.model, "test", limit=a.limit, workers=a.workers)
        print(f"[{time.time() - t0:.0f}s] test chunk cache ready", flush=True)
    if a.direct:
        for split in ("train", "validation", "test"):
            sd.build_direct(a.model, split, a.direct, a.max_target_len, limit=a.limit)
            print(f"[{time.time() - t0:.0f}s] direct {split} ready", flush=True)


if __name__ == "__main__":
    main()
