"""Stage 2: set-level selector over the candidate pool (the method's positive lever).

Trains a small transformer over the top-K candidates of a document to predict which of them
belong to the oracle selection, then selects greedily by predicted probability with the same
trigram blocking and word budget as the baseline. The objective is set-level (one decision per
document, all candidates in context), which is what the per-sentence scorer cannot do.

  python scripts/55_selector.py --stage train --epochs 6
  python scripts/55_selector.py --stage predict --split validation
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
CACHE = data.CACHE_DIR / "candidates"
EXP = "ext_hierext_sel"


def load_set(split, doc_id, k):
    z = np.load(CACHE / split / f"{doc_id}.npz")
    emb = np.zeros((k, 768), dtype=np.float32)
    feat = np.zeros((k, 7), dtype=np.float32)
    mask = np.zeros(k, dtype=np.float32)
    cand = np.zeros(k, dtype=np.int64)
    m = min(k, len(z["cand"]))
    emb[:m] = z["emb"][:m].astype(np.float32)
    feat[:m, :4] = z["feats"][:m]
    feat[:m, 4:] = z["pos_feat"][:m]
    mask[:m] = z["mask"][:m]
    cand[:m] = z["cand"][:m]
    return emb, feat, mask, cand, int(z["budget"]), int(z["n_sentences"])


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "predict"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / EXP / "checkpoints" / "sel.pt"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)

    if a.stage == "train":
        docs = [ex.id for ex in data.load_split("train", a.limit)
                if (CACHE / "train" / f"{ex.id}.npz").exists()]
        print(f"{len(docs)} training documents with candidate sets", flush=True)
        model = build_model(torch, nn).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
        pw = torch.tensor([9.0]).cuda()
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        t0 = time.time()
        for ep in range(a.epochs):
            rng = np.random.default_rng(a.seed + ep)
            order = rng.permutation(len(docs))
            tot = 0.0
            nb = 0
            for i in range(0, len(order), a.batch):
                batch = order[i:i + a.batch]
                E, F, M = [], [], []
                for j in batch:
                    emb, feat, mask, _, _, _ = load_set("train", docs[j], a.k)
                    E.append(emb); F.append(feat); M.append(mask)
                emb = torch.from_numpy(np.stack(E)).cuda()
                feat = torch.from_numpy(np.stack(F)).cuda()
                mask = torch.from_numpy(np.stack(M)).cuda()
                logits = model(emb, feat)
                loss = lossf(logits, mask)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nb += 1
                if nb % 20 == 0:
                    print(f"ep{ep} batch{nb}/{len(order)//a.batch} loss {tot/nb:.4f} "
                          f"{time.time()-t0:.0f}s", flush=True)
            print(f"epoch {ep} mean loss {tot/max(nb,1):.4f}", flush=True)
        Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), a.ckpt)
        print("->", a.ckpt)
        return

    model = build_model(torch, nn).cuda()
    model.load_state_dict(torch.load(a.ckpt, map_location="cuda"))
    model.eval()
    out = Path(a.out or ROOT / "runs" / EXP / a.split / f"seed{a.seed}")
    exs = list(data.load_split(a.split, a.limit))
    rows = []
    for ex in exs:
        emb, feat, _, cand, budget, n = load_set(a.split, ex.id, a.k)
        with torch.no_grad():
            logits = model(torch.from_numpy(emb)[None].cuda(), torch.from_numpy(feat)[None].cuda())
        p = torch.sigmoid(logits)[0].cpu().numpy()
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        sel = []
        seen = set()
        total = 0
        limit = budget * 1.2
        for j in np.argsort(-p, kind="stable"):
            i = int(cand[j])
            w = len(sl[i])
            if w == 0:
                continue
            tri = set(zip(sl[i], sl[i][1:], sl[i][2:]))
            if tri & seen:
                continue
            if total + w > limit:
                continue
            sel.append(i); seen |= tri; total += w
            if total >= budget:
                break
        sel.sort()
        text = "\n".join(sents[i] for i in sel)
        r = metrics.rouge_all(text, ex.summary)
        rows.append({"id": ex.id, "summary": text, "sentence_indices": sel,
                     "meta": {"budget": budget, "summary_words": int(total),
                              "rouge2_lemma_f": r["rouge2_lemma_f"], "rouge1_lemma_f": r["rouge1_lemma_f"]}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    r2 = float(np.mean([x["meta"]["rouge2_lemma_f"] for x in rows]))
    r1 = float(np.mean([x["meta"]["rouge1_lemma_f"] for x in rows]))
    print(f"{a.split}: {len(rows)} docs, R1 {r1:.2f} R2 {r2:.2f} "
          f"words {np.mean([x['meta']['summary_words'] for x in rows]):.0f}")
    (out / "config.json").write_text(json.dumps({"experiment": EXP, "split": a.split, "k": a.k,
                                                 "ckpt": a.ckpt, "r2": r2, "r1": r1,
                                                 "documents": len(rows)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
