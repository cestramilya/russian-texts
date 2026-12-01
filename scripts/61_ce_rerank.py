"""Cross-encoder re-ranking of the scorer's candidate pool (the last substantive lever).

The scorer ranks sentences almost like random (rho 0.79) because it sees a 512-sentence window and
nothing about the book as a whole. A cross-encoder scores (book summary draft, candidate sentence)
jointly, i.e. it asks "is this sentence about what the book's synopsis says", which is the question
the extractive pipeline never asks. Zero-shot first; optional pointwise fine-tuning on the oracle
labels of the training split.

  python scripts/61_ce_rerank.py --stage test --split validation --limit 10
  python scripts/61_ce_rerank.py --stage train --epochs 1
  python scripts/61_ce_rerank.py --stage predict --split validation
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
EXP = "ext_hierext_ce"


def select(scores, sl, cand, budget, overshoot=1.2):
    order = np.argsort(-scores, kind="stable")
    seen, chosen, total = set(), [], 0
    limit = budget * (1 + overshoot)
    for j in order:
        i = int(cand[j])
        w = len(sl[i])
        if w == 0:
            continue
        tri = set(zip(sl[i], sl[i][1:], sl[i][2:]))
        if tri & seen:
            continue
        if total + w > limit:
            continue
        chosen.append(i)
        seen |= tri
        total += w
        if total >= budget:
            break
    return chosen, total


def draft_chunks(text, n):
    """Split a draft into n roughly equal lemma chunks so the query keeps most of its content."""
    sents = data.sentences(text)
    if not sents:
        return [text]
    per = max(1, len(sents) // n + 1)
    out = []
    for i in range(0, len(sents), per):
        out.append(data.lemmatize(" ".join(sents[i:i + per]))[:1500])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["test", "train", "predict"])
    ap.add_argument("--model", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    ap.add_argument("--draft-run", default=str(ROOT / "runs" / "abs_mlongt5" / "validation" / "seed42"))
    ap.add_argument("--train-draft-run", default=str(ROOT / "runs" / "abs_mlongt5" / "train" / "seed42"))
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / EXP / "model"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if a.stage == "train":
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForSequenceClassification.from_pretrained(a.model).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        docs = [ex for ex in data.load_split("train", a.limit) if (CACHE / "train" / f"{ex.id}.npz").exists()]
        t0 = time.time()
        model.train()
        for ep in range(a.epochs):
            tot, nb = 0.0, 0
            for ex in docs:
                z = np.load(CACHE / "train" / f"{ex.id}.npz")
                cand = z["cand"].astype(np.int64)
                mask = z["mask"].astype(np.float32)
                sl = data.doc_sentence_lemmas(ex)
                sents = data.doc_sentences(ex)
                q = data.lemmatize(ex.summary)[:2000]
                pairs = [(q, sents[int(i)]) for i in cand]
                for k in range(0, len(pairs), a.batch):
                    chunk = pairs[k:k + a.batch]
                    enc = tok([p[0] for p in chunk], [p[1] for p in chunk], truncation=True,
                              max_length=256, padding=True, return_tensors="pt").to(device)
                    logits = model(**enc).logits.view(-1)
                    y = torch.from_numpy(mask[k:k + a.batch]).to(device)
                    loss = lossf(logits, y)
                    opt.zero_grad(); loss.backward(); opt.step()
                    tot += float(loss); nb += 1
                if nb % 50 == 0:
                    print(f"ep{ep} docs {nb} loss {tot/max(nb,1):.4f} {time.time()-t0:.0f}s", flush=True)
            print(f"epoch {ep} mean loss {tot/max(nb,1):.4f}", flush=True)
        Path(a.ckpt).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(a.ckpt)
        tok.save_pretrained(a.ckpt)
        print("->", a.ckpt)
        return

    src = a.ckpt if a.stage == "predict" else a.model
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).to(device).eval()
    drafts = {r["id"]: r["summary"] for r in map(json.loads,
              (Path(a.draft_run) / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    r2s, rows = [], []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        if ex.id not in drafts:
            continue
        z = np.load(CACHE / a.split / f"{ex.id}.npz")
        cand = z["cand"].astype(np.int64)
        sl = data.doc_sentence_lemmas(ex)
        sents = data.doc_sentences(ex)
        budget = len(ex.summary.split())
        qchunks = draft_chunks(drafts[ex.id], 8)
        sc = np.full(len(cand), -1e9)
        with torch.no_grad():
            for q in qchunks:
                pairs = [(q, sents[int(i)]) for i in cand]
                for k in range(0, len(pairs), a.batch):
                    chunk = pairs[k:k + a.batch]
                    enc = tok([p[0] for p in chunk], [p[1] for p in chunk], truncation=True,
                              max_length=256, padding=True, return_tensors="pt").to(device)
                    vals = model(**enc).logits.view(-1).float().cpu().numpy()
                    sc[k:k + len(vals)] = np.maximum(sc[k:k + len(vals)], vals)
        sel, _ = select(np.array(sc), sl, cand, budget)
        text = "\n".join(sents[i] for i in sel)
        r = metrics.rouge_all(text, ex.summary)
        r2s.append(r["rouge2_lemma_f"])
        rows.append({"id": ex.id, "r2": r["rouge2_lemma_f"], "n_sel": len(sel)})
        print(f"{ex.id}: R2 {r['rouge2_lemma_f']:.1f}", flush=True)
    print(f"{a.stage} {a.split}: {len(r2s)} docs, mean R2 {np.mean(r2s):.2f} ({time.time()-t0:.0f}s)")
    out = Path(a.out or ROOT / "results" / f"ce_rerank_{a.stage}_{a.split}.json")
    out.write_text(json.dumps({"stage": a.stage, "split": a.split, "model": src,
                               "mean_r2": float(np.mean(r2s)), "docs": rows}, indent=2), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
