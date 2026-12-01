"""PlanSelect, soft variant: the plan as a prior on the score instead of a hard quota.

Hard per-segment budgets lost 0.38 R2 because the targets are only 14 % less entropic than uniform
and the alignment that produces them is noisy. The softer form adds lambda * log(plan share) to the
sentence score and keeps global selection, so the plan can only reorder, never force a segment to be
filled.

  python scripts/72_plan_soft.py --split validation --lams 0.5,1,2,4
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics  # noqa: E402
import importlib.util  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
_spec = importlib.util.spec_from_file_location("planner71", Path(__file__).resolve().parent / "71_planner.py")
planner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(planner)

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lams", default="0.5,1,2,4")
    ap.add_argument("--budget", type=int, default=900)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "plan_soft_validation.json"))
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(",")]

    import torch
    device = "cuda"
    model = planner.build_model().to(device)
    model.load_state_dict(torch.load(planner.CKPT, map_location=device)); model.eval()
    cfg = json.loads((ROOT / "runs" / "ext_hierext_ranknb" / "validation" / f"seed{a.seed}" / "config.json")
                     .read_text(encoding="utf-8"))
    hm, ck = hierext.load_model(Path(cfg["checkpoint"]))
    scores = hierext.predict_scores(hm, a.split, int(ck["hparams"]["window"]), log=lambda *_: None)

    base, res = [], {l: [] for l in lams}
    for ex in data.load_split(a.split, a.limit):
        if not (planner.PLAN / a.split / f"{ex.id}.npz").exists():
            continue
        sents = data.doc_sentences(ex); sl = data.doc_sentence_lemmas(ex)
        sc = scores[ex.id].astype(np.float64)
        seg, feat, share, blk, size, nb = planner.load_doc(a.split, ex.id)
        with torch.no_grad():
            lg = model(torch.tensor(seg, device=device)[None], torch.tensor(feat, device=device)[None])[0, :nb]
            ps = torch.softmax(lg, 0).cpu().numpy().astype(np.float64)
        ps = np.clip(ps, 1e-9, 1)
        base.append(metrics.rouge_all("\n".join(sents[i] for i in hierext.select_sentences(sc, sl, a.budget)),
                                      ex.summary)["rouge2_lemma_f"])
        for l in lams:
            sc2 = sc + l * np.log(ps)[blk]
            res[l].append(metrics.rouge_all("\n".join(sents[i] for i in hierext.select_sentences(sc2, sl, a.budget)),
                                            ex.summary)["rouge2_lemma_f"])
    print(f"n={len(base)} baseline {np.mean(base):.2f}")
    for l in lams:
        print(f"  lambda {l}: {np.mean(res[l]):.2f} (delta {np.mean(res[l])-np.mean(base):+.2f}, "
              f"wins {sum(1 for b,s in zip(base,res[l]) if s>b)}/{len(base)})")
    Path(a.out).write_text(json.dumps({"n": len(base), "baseline": float(np.mean(base)),
                                       "lam": {str(l): float(np.mean(v)) for l, v in res.items()}}, indent=2),
                           encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
