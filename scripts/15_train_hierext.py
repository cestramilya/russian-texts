"""Train one HierExt model (ext_hierext) on cached e5 sentence vectors + oracle labels.

Example:
  python scripts/15_train_hierext.py --seed 42 --lr 3e-4 --epochs 10 --window 512 \
      --out runs/ext_hierext/checkpoints/lr3e-4_ep10_w512_seed42.pt

Prerequisites (scripts/17_hierext_full.py --stages embed,labels does both):
cache/e5_sentences/{train,validation}/<id>.npy and cache/oracle_labels/{train,validation}/<id>.json.
The checkpoint keeps the epoch with the lowest validation BCE (early stopping, patience 2).
Idempotent: exits if --out exists (use --force to retrain).
"""
import sys as _sys, os as _os  # scripts/queue.py would shadow the stdlib "queue" module
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import hierext  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True, help="maximum epochs (early stopping may end sooner)")
    ap.add_argument("--window", type=int, required=True, help="sentences per window (256 or 512)")
    ap.add_argument("--out", required=True, help="checkpoint path (.pt); a .json with the history is written next to it")
    ap.add_argument("--limit", type=int, default=None, help="first N documents of train and validation (smoke test)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        print(f"{out} exists, nothing to do")
        return
    info = hierext.train(a.seed, a.lr, a.epochs, a.window, out, limit=a.limit,
                         batch_size=a.batch_size, patience=a.patience)
    print(f"best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f} "
          f"({info['train_seconds']} s) -> {out}")


if __name__ == "__main__":
    main()
