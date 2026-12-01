"""PlanSelect, step 2: budget planner + segment-wise selection.

Trains a small transformer over the 25 segment vectors (plus compression ratio, position and name
density) to predict the reference share of each segment with a KL objective, then allocates the
900-word budget by that share and ranks sentences inside each segment with the accepted ranker.
The comparison is against the same ranker allocating the budget globally, so the only difference is
the allocation.

  python scripts/71_planner.py --stage train
  python scripts/71_planner.py --stage eval --split validation --seed 42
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
PLAN = data.CACHE_DIR / "plan"
CKPT = ROOT / "runs" / "ext_planselect" / "planner.pt"


def build_model(nb_max=32, d=256):
    import torch
    from torch import nn

    class Planner(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(771, d)
            self.pos = nn.Embedding(nb_max, d)
            layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=4 * d,
                                               dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.head = nn.Linear(d, 1)

        def forward(self, seg, feat):
            h = self.proj(torch.cat([seg, feat], -1))
            h = h + self.pos(torch.arange(seg.shape[1], device=seg.device))[None]
            h = self.enc(h)
            return self.head(h).squeeze(-1)

    return Planner()


def load_doc(split, doc_id):
    z = np.load(PLAN / split / f"{doc_id}.npz")
    nb = int(z["nb"])
    feat = np.stack([z["names"][:nb],
                     np.linspace(0, 1, nb),
                     np.full(nb, float(z["compression"]))], -1).astype(np.float32)
    return z["seg"][:nb], feat, z["share"][:nb], z["block"], int(z["size"]), nb


def select_by_plan(sc, sl, block, share, budget, overshoot=0.2):
    nb = len(share)
    per = share * budget
    chosen, total = [], 0
    for b in range(nb):
        rows = np.where(block == b)[0]
        if not len(rows):
            continue
        order = rows[np.argsort(-sc[rows], kind="stable")]
        used, seen = 0, set()
        for i in order:
            w = len(sl[i])
            if w == 0:
                continue
            tri = set(zip(sl[i], sl[i][1:], sl[i][2:]))
            if tri & seen:
                continue
            if used + w > per[b] * (1 + overshoot):
                continue
            chosen.append(int(i)); seen |= tri; used += w; total += w
            if used >= per[b]:
                break
    return sorted(chosen), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "eval"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--budget", type=int, default=900)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from torch import nn
    device = "cuda"
    model = build_model().to(device)

    if a.stage == "train":
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        docs = [ex.id for ex in data.load_split("train")]
        t0 = time.time()
        model.train()
        for ep in range(a.epochs):
            tot, n = 0.0, 0
            for doc_id in docs:
                seg, feat, share, block, size, nb = load_doc("train", doc_id)
                x_seg = torch.tensor(seg, device=device)[None]
                x_feat = torch.tensor(feat, device=device)[None]
                logits = model(x_seg, x_feat)[0, :nb]
                pred = torch.log_softmax(logits, 0)
                tgt = torch.tensor(share, device=device)
                loss = -(tgt * pred).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); n += 1
            print(f"ep{ep} KL {tot/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT)
        print("->", CKPT)
        return

    model.load_state_dict(torch.load(CKPT, map_location=device)); model.eval()
    cfg = json.loads((ROOT / "runs" / "ext_hierext_ranknb" / "validation" / f"seed{a.seed}" / "config.json")
                     .read_text(encoding="utf-8"))
    hmodel, ck = hierext.load_model(Path(cfg["checkpoint"]))
    window = int(ck["hparams"]["window"])
    scores = hierext.predict_scores(hmodel, a.split, window, log=lambda *_: None)

    rows = []
    for ex in data.load_split(a.split, a.limit):
        if not (PLAN / a.split / f"{ex.id}.npz").exists():
            continue
        sents = data.doc_sentences(ex)
        sl = data.doc_sentence_lemmas(ex)
        sc = scores[ex.id]
        seg, feat, share, blk, size, nb = load_doc(a.split, ex.id)
        block = blk
        with torch.no_grad():
            logits = model(torch.tensor(seg, device=device)[None], torch.tensor(feat, device=device)[None])[0, :nb]
            pred_share = torch.softmax(logits, 0).cpu().numpy().astype(np.float64)
        pred_share = pred_share / pred_share.sum()
        idx_p, w_p = select_by_plan(sc, sl, block, pred_share, a.budget)
        idx_g = hierext.select_sentences(sc, sl, a.budget)
        r_plan = metrics.rouge_all("\n".join(sents[i] for i in idx_p), ex.summary)["rouge2_lemma_f"]
        r_glob = metrics.rouge_all("\n".join(sents[i] for i in idx_g), ex.summary)["rouge2_lemma_f"]
        r_orac = metrics.rouge_all("\n".join(sents[i] for i in np.where(np.isin(np.arange(len(sents)),
                                  json.loads((data.CACHE_DIR / "oracle_labels" / a.split / f"{ex.id}.json")
                                             .read_text(encoding="utf-8"))["positives"]))[0]), ex.summary)["rouge2_lemma_f"]
        rows.append({"id": ex.id, "plan": r_plan, "global": r_glob, "oracle": r_orac,
                     "words_plan": int(sum(len(sl[i]) for i in idx_p)), "words_global": int(sum(len(sl[i]) for i in idx_g))})
    m = {k: float(np.mean([r[k] for r in rows])) for k in ("plan", "global", "oracle", "words_plan", "words_global")}
    d = np.array([r["plan"] - r["global"] for r in rows])
    print(f"n={len(rows)} plan {m['plan']:.2f} vs global {m['global']:.2f} (delta {d.mean():+.2f}, "
          f"sd {d.std():.2f}, wins {int((d>0).sum())}/{len(d)}), words {m['words_plan']:.0f}/{m['words_global']:.0f}")
    out = Path(a.out or ROOT / "results" / f"planselect_{a.split}_seed{a.seed}.json")
    out.write_text(json.dumps({"summary": m, "delta": float(d.mean()), "sd": float(d.std()),
                               "wins": int((d > 0).sum()), "n": len(rows), "docs": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
