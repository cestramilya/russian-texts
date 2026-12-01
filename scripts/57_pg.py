"""Stage 3: policy-gradient set selection (directly optimising the metric).

The supervised selector imitated the oracle labels and reproduced the baseline (11.14 vs 11.11).
This script optimises the thing we actually measure: a stochastic policy over the candidate pool
samples a set, the reward is ROUGE-2 F of that set against the training reference, and REINFORCE
with a batch baseline updates the policy. Deterministic argmax selection is used at test time.

  python scripts/57_pg.py --stage train --epochs 8
  python scripts/57_pg.py --stage predict --split validation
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
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = data.CACHE_DIR / "candidates"
EXP = "ext_hierext_pg"


def load_set(split, doc_id, k):
    z = np.load(CACHE / split / f"{doc_id}.npz")
    emb = np.zeros((k, 768), dtype=np.float32)
    feat = np.zeros((k, 7), dtype=np.float32)
    cand = np.zeros(k, dtype=np.int64)
    m = min(k, len(z["cand"]))
    emb[:m] = z["emb"][:m].astype(np.float32)
    feat[:m, :4] = z["feats"][:m]
    feat[:m, 4:] = z["pos_feat"][:m]
    cand[:m] = z["cand"][:m]
    return emb, feat, cand, int(z["budget"]), m


def build_model(torch, nn):
    class Selector(nn.Module):
        def __init__(self, d=768, h=128, layers=2, heads=4):
            super().__init__()
            self.proj = nn.Linear(d, h)
            self.feat = nn.Linear(7, h)
            enc = nn.TransformerEncoderLayer(h, heads, 4 * h, batch_first=True, dropout=0.1,
                                             activation="gelu")
            self.enc = nn.TransformerEncoder(enc, layers)
            self.out = nn.Linear(h, 1)

        def forward(self, emb, feat):
            x = self.proj(emb) + self.feat(feat)
            x = self.enc(x)
            return self.out(x).squeeze(-1)
    return Selector()


def select(logits, cand, sl, budget, rng=None, overshoot=1.2, greedy=False, record=False):
    """Sample (or greedily pick) a set under trigram blocking and the word budget."""
    m = len(cand)
    alive = np.ones(m, dtype=bool)
    seen: set = set()
    chosen, total = [], 0
    picks, masks = [], []
    limit = budget * (1 + overshoot)
    while True:
        w = np.array([len(sl[int(c)]) for c in cand], dtype=np.float64)
        feasible = alive & (total + w <= limit)
        if not feasible.any():
            break
        z = np.where(feasible, logits, -1e9)
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        j = int(np.argmax(p)) if greedy else int(rng.choice(m, p=p))
        i = int(cand[j])
        tri = set(zip(sl[i], sl[i][1:], sl[i][2:]))
        if tri & seen:
            alive[j] = False
            continue
        chosen.append(i)
        seen |= tri
        total += len(sl[i])
        if record:
            picks.append(j)
            masks.append(feasible.copy())
        alive[j] = False
        if total >= budget:
            break
    return chosen, total, picks, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "predict"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default=str(ROOT / "runs" / "ext_hierext_sel" / "checkpoints" / "sel.pt"))
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / EXP / "checkpoints" / "pg.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = build_model(torch, nn).cuda()
    if Path(a.init).exists():
        model.load_state_dict(torch.load(a.init, map_location="cuda"))
        print(f"warm start from {a.init}", flush=True)

    if a.stage == "train":
        exs = [ex for ex in data.load_split("train", a.limit)
               if (CACHE / "train" / f"{ex.id}.npz").exists()]
        refs = data.load_references("train")
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
        t0 = time.time()
        for ep in range(a.epochs):
            order = rng.permutation(len(exs))
            buf, rews, nb = [], [], 0
            opt.zero_grad()
            for j in order:
                ex = exs[int(j)]
                emb, feat, cand, budget, m = load_set("train", ex.id, a.k)
                logits_t = model(torch.from_numpy(emb)[None].cuda(),
                                 torch.from_numpy(feat)[None].cuda())[0]
                logits_np = logits_t.detach().cpu().numpy()
                sl = data.doc_sentence_lemmas(ex)
                sents = data.doc_sentences(ex)
                sel, total, picks, masks = select(logits_np, cand, sl, budget, rng=rng, record=True)
                text = "\n".join(sents[i] for i in sel)
                r = metrics.rouge_all(text, refs[ex.id])["rouge2_lemma_f"]
                rews.append(r)
                lp = torch.zeros((), device=logits_t.device)
                for pj, feas in zip(picks, masks):
                    z = logits_t.masked_fill(~torch.tensor(feas, device=logits_t.device), -1e9)
                    lp = lp + torch.log_softmax(z, 0)[pj]
                buf.append((lp, r))
                nb += 1
                if len(buf) == a.batch:
                    base = float(np.mean([x[1] for x in buf]))
                    loss = -sum(lp * (rr - base) for lp, rr in buf) / len(buf)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
                    buf = []
                if nb % 50 == 0:
                    print(f"ep{ep} {nb}/{len(exs)} mean reward {np.mean(rews[-100:]):.2f} "
                          f"{time.time()-t0:.0f}s", flush=True)
            print(f"epoch {ep} mean reward {np.mean(rews):.2f}", flush=True)
            Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.ckpt)
        print("->", a.ckpt)
        return

    model.load_state_dict(torch.load(a.ckpt, map_location="cuda"))
    model.eval()
    out = Path(a.out or ROOT / "runs" / EXP / a.split / f"seed{a.seed}")
    rows = []
    for ex in data.load_split(a.split, a.limit):
        emb, feat, cand, budget, m = load_set(a.split, ex.id, a.k)
        with torch.no_grad():
            logits = model(torch.from_numpy(emb)[None].cuda(),
                           torch.from_numpy(feat)[None].cuda())[0].cpu().numpy()
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        sel, total, _, _ = select(logits, cand, sl, budget, greedy=True)
        sel.sort()
        text = "\n".join(sents[i] for i in sel)
        r = metrics.rouge_all(text, ex.summary)
        rows.append({"id": ex.id, "summary": text, "sentence_indices": sel,
                     "meta": {"budget": budget, "summary_words": int(total),
                              "rouge2_lemma_f": r["rouge2_lemma_f"], "rouge1_lemma_f": r["rouge1_lemma_f"]}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    print(f"{a.split}: {len(rows)} docs, R1 {np.mean([x['meta']['rouge1_lemma_f'] for x in rows]):.2f} "
          f"R2 {np.mean([x['meta']['rouge2_lemma_f'] for x in rows]):.2f} "
          f"words {np.mean([x['meta']['summary_words'] for x in rows]):.0f}")


if __name__ == "__main__":
    main()
