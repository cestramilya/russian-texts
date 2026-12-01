"""Build candidate sets for the two-stage selector (stage 1 of the method).

For every document: score all sentences with the HierExt checkpoint, keep the top K by score,
and store their embeddings, book features, score, position and the oracle-positive mask.
The selector (scripts/55_train_selector.py) then learns to pick a set inside this pool, which
is where the measured headroom is: oracle restricted to top-200 candidates reaches ~19.7 R2
against 11.1 for the current selection (scripts/53_recall.py).

  python scripts/54_build_candidates.py --split train --k 200
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import bookfeat, data, hierext  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = data.CACHE_DIR / "candidates"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--from-run", default=None)
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run = Path(a.from_run or ROOT / "runs" / "ext_hierext" / a.split / "seed42")
    if not (run / "config.json").exists():
        run = ROOT / "runs" / "ext_hierext" / "validation" / "seed42"
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model, _ = hierext.load_model(Path(cfg["checkpoint"]))
    device = next(model.parameters()).device
    window = int(cfg["hp_window"])

    out_dir = CACHE / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_done = 0
    for ex in data.load_split(a.split, a.limit):
        p = out_dir / f"{ex.id}.npz"
        if p.exists() and not a.force:
            n_done += 1
            continue
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            continue
        sc = hierext.score_document(model, emb, window, device)
        n = len(sc)
        order = np.argsort(-sc, kind="stable")[: min(a.k, n)]
        feats = bookfeat.features_for(ex)
        lp = hierext.label_path(a.split, ex.id)
        pos = set(json.loads(lp.read_text(encoding="utf-8"))["positives"]) if lp.exists() else set()
        mask = np.array([1.0 if int(i) in pos else 0.0 for i in order], dtype=np.float32)
        pos_feat = np.stack([order / max(n - 1, 1), sc[order],
                             np.ones(len(order)) * (n / 5000.0)], axis=1).astype(np.float32)
        np.savez_compressed(p, cand=order.astype(np.int32), emb=emb[order].astype(np.float16),
                            feats=feats[order].astype(np.float32) if len(feats) == n else np.zeros((len(order), 4), np.float32),
                            pos_feat=pos_feat, mask=mask, n_sentences=np.int32(n),
                            budget=np.int32(len(ex.summary.split())))
        n_done += 1
        if n_done % 50 == 0:
            print(f"{n_done} docs, {time.time() - t0:.0f} s", flush=True)
    print(f"built {n_done} candidate sets in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
