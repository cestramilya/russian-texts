"""Can the current scorer even reach the oracle? Recall@K and the oracle restricted to top-K.

If oracle sentences are inside the scorer's top-K, then the bottleneck is set-level selection
and a second-stage selector can recover part of the 17-point gap. If they are not, the scorer
itself is the bottleneck and no selector will help.

  python scripts/53_recall.py --split validation --from-run runs/ext_hierext/validation/seed42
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
from brifly import data, hierext, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KS = [20, 50, 100, 200, 400]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", default=str(ROOT / "runs" / "ext_hierext" / "validation" / "seed42"))
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.loads((Path(a.from_run) / "config.json").read_text(encoding="utf-8"))
    model, _ = hierext.load_model(Path(cfg["checkpoint"]))
    device = next(model.parameters()).device
    window = int(cfg["hp_window"])

    rows = []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            continue
        sc = hierext.score_document(model, emb, window, device)
        lp = hierext.label_path(a.split, ex.id)
        if not lp.exists():
            continue
        lab = json.loads(lp.read_text(encoding="utf-8"))
        oracle = set(int(i) for i in lab.get("positives", []))
        sents = data.doc_sentences(ex)
        if not oracle:
            continue
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        ref = data.lemmas(ex.summary)
        budget = len(ex.summary.split())
        order = np.argsort(-sc, kind="stable")
        row = {"id": ex.id, "n_oracle": len(oracle), "n_sentences": len(sents)}
        for K in KS:
            top = order[:K]
            row[f"recall@{K}"] = len(oracle & set(int(i) for i in top)) / len(oracle)
            sub = [sl[int(i)] for i in top]
            sel_sub, _ = hierext.greedy_oracle(sub, ref, budget)
            sel = [int(top[j]) for j in sel_sub]
            text = "\n".join(sents[i] for i in sel)
            row[f"r2_top{K}"] = metrics.rouge_all(text, ex.summary)["rouge2_lemma_f"]
        rows.append(row)
        print(f"{ex.id}: recall@100 {row['recall@100']:.2f} r2_top100 {row['r2_top100']:.1f} "
              f"r2_top400 {row['r2_top400']:.1f}", flush=True)

    agg = {"n_docs": len(rows), "wall_seconds": round(time.time() - t0, 1)}
    for K in KS:
        agg[f"recall@{K}"] = float(np.mean([r[f"recall@{K}"] for r in rows]))
        agg[f"r2_top{K}"] = float(np.mean([r[f"r2_top{K}"] for r in rows]))
    agg["r2_full_oracle"] = 28.35  # measured in scripts/51_oracle_ablations.py on validation
    out = Path(a.out or ROOT / "results" / f"recall_{a.split}.json")
    out.write_text(json.dumps({"aggregate": agg, "docs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("aggregate:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in agg.items()})
    print("->", out)


if __name__ == "__main__":
    main()
