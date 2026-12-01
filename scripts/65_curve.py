"""Learning curve: does HierExt still improve with more training data?

Trains the same model on 25, 50 and 100 % of the training split (seed 42) and evaluates on the
full validation split. A flat curve closes the "more data" direction; a rising one points to
RuBookSum or chapter-level pairs.

  python scripts/65_curve.py --fracs 0.25,0.5,1.0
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
N_TRAIN = 1100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", default="0.25,0.5,1.0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results" / "curve_validation.json"))
    a = ap.parse_args()
    fracs = [float(x) for x in a.fracs.split(",")]
    rows = []
    for fr in fracs:
        limit = max(50, int(N_TRAIN * fr))
        run = ROOT / "runs" / f"ext_hierext_curve{int(fr*100)}" / "validation" / f"seed{a.seed}"
        run.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        stats = hierext.train(seed=a.seed, lr=1e-4, epochs=10, window=512,
                              ckpt_path=run / "model.pt", limit=limit, patience=2)
        print(f"frac {fr}: trained on {limit} docs, best epoch {stats.get('best_epoch')}, "
              f"{time.time()-t0:.0f}s", flush=True)
        model, ck = hierext.load_model(run / "model.pt")
        window = int(ck["hparams"]["window"])
        preds = hierext.predict_scores(model, "validation", window)
        (run / "config.json").write_text(json.dumps({"checkpoint": str(run / "model.pt"),
                                                     "hp_window": window}), encoding="utf-8")
        r2 = []
        for ex in data.load_split("validation"):
            sc = preds[ex.id]
            sl = data.doc_sentence_lemmas(ex)
            sents = data.doc_sentences(ex)
            budget = data.length_budget(sum(len(s) for s in sl), "fixed")
            sel = hierext.select_sentences(sc, sl, budget)
            r2.append(metrics.rouge_all("\n".join(sents[i] for i in sel), ex.summary)["rouge2_lemma_f"])
        rows.append({"frac": fr, "docs": limit, "r2": float(np.mean(r2)), "sd": float(np.std(r2))})
        print(f"  validation R2 {np.mean(r2):.2f} (sd {np.std(r2):.2f})", flush=True)
    Path(a.out).write_text(json.dumps({"seed": a.seed, "points": rows}, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print("->", a.out)


if __name__ == "__main__":
    main()
