"""Cluster bootstrap on validation+test (289 documents) for the accepted variant.

Resampling unit is the document, not the (document, seed) pair: the five seeds share the same
documents, so treating pairs as independent inflates significance (pseudo-replication).

  python scripts/49_combined_ci.py
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ["7", "13", "42", "99", "2024"]
SPLITS = ["validation", "test"]


def load(run, split, seed):
    p = ROOT / run / split / f"seed{seed}" / "predictions.jsonl"
    return {r["id"]: r["summary"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def main():
    blocks = {}
    per_seed = {}
    for split in SPLITS:
        refs = data.load_references(split)
        base = {s: load("runs/ext_hierext", split, s) for s in SEEDS}
        var = {s: load("runs/ext_hierext_ranknb", split, s) for s in SEEDS}
        ids = sorted(refs)
        rows = np.zeros((len(SEEDS), len(ids)))
        for j, seed in enumerate(SEEDS):
            for i, doc in enumerate(ids):
                rb = metrics.rouge_all(base[seed][doc], refs[doc])["rouge2_lemma_f"]
                rv = metrics.rouge_all(var[seed][doc], refs[doc])["rouge2_lemma_f"]
                rows[j, i] = rv - rb
            per_seed[f"{split}/{seed}"] = float(rows[j].mean())
        blocks[split] = rows
        print(f"{split}: {len(ids)} docs, per-doc mean diff {rows.mean():+.4f}")

    allpairs = np.concatenate([blocks[s].ravel() for s in SPLITS])
    point = float(allpairs.mean())
    rng = np.random.default_rng(0)
    n = {s: blocks[s].shape[1] for s in SPLITS}
    boot = []
    for _ in range(2000):
        vals = []
        for s in SPLITS:
            B = blocks[s]
            idx = rng.integers(0, n[s], n[s])
            vals.append(B[:, idx].mean() * n[s])
        boot.append(sum(vals) / sum(n.values()))
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"pairs {allpairs.size}, documents {sum(n.values())}")
    print(f"mean difference {point:+.4f}, document-cluster 95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"share of document-seed pairs where variant wins {float((allpairs > 0).mean()):.3f}")
    print("per seed/split means:", {k: round(v, 3) for k, v in per_seed.items()})
    out = ROOT / "results" / "combined_ci.json"
    out.write_text(json.dumps({"mean": point, "ci": [float(lo), float(hi)],
                               "win_rate": float((allpairs > 0).mean()),
                               "per_seed": per_seed, "pairs": int(allpairs.size),
                               "documents": int(sum(n.values()))}, indent=2), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
