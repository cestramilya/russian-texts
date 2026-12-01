"""PlanSelect, step 1: build plan supervision (reference share per book segment).

For every book we cut the source into 25 equal blocks, align each reference sentence to its best
matching source sentence with the frozen e5 embeddings, and record how many reference words land in
each block. That share is the target of the budget planner: it says, for this book, how much of the
synopsis is about each part of the plot.

  python scripts/70_plan_data.py --split train
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = data.CACHE_DIR / "plan"
CAP = re.compile(r"\b[А-ЯЁ][а-яё\-]{2,}\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=data.SPLITS)
    ap.add_argument("--blocks", type=int, default=25)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hierext.E5_MODEL)
    enc = AutoModel.from_pretrained(hierext.E5_MODEL, torch_dtype=torch.float16).cuda().eval()

    def encode(texts, batch=128):
        out = []
        for i in range(0, len(texts), batch):
            b = tok([hierext.E5_PREFIX + t for t in texts[i:i + batch]], padding=True,
                    truncation=True, max_length=hierext.E5_MAX_TOKENS, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    d = OUT / a.split
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    for ex in data.load_split(a.split, a.limit):
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            continue
        sents = data.doc_sentences(ex)
        nb = min(a.blocks, max(1, len(sents) // 10))
        size = max(1, len(sents) // nb)
        block = np.minimum(np.arange(len(sents)) // size, nb - 1)
        ref_sents = data.sentences(ex.summary)
        q = encode(ref_sents)
        sim = q @ emb.T
        best = sim.argmax(1)
        w = np.array([len(data.words(s)) for s in ref_sents], dtype=np.float32)
        share = np.zeros(nb, dtype=np.float32)
        np.add.at(share, block[best], w)
        share /= share.sum() + 1e-9
        seg = np.zeros((nb, emb.shape[1]), dtype=np.float32)
        for b in range(nb):
            rows = np.where(block == b)[0]
            if len(rows):
                v = emb[rows].astype(np.float32).mean(0)
                seg[b] = v / (np.linalg.norm(v) + 1e-9)
        names = np.zeros(nb, dtype=np.float32)
        for b in range(nb):
            rows = np.where(block == b)[0]
            names[b] = sum(len(CAP.findall(sents[i])) for i in rows)
        names /= names.sum() + 1e-9
        np.savez(d / f"{ex.id}.npz", seg=seg, share=share, names=names,
                 block=block.astype(np.int32), size=size, nb=nb,
                 compression=np.float32(len(ex.summary.split()) / max(sum(len(s) for s in data.doc_sentence_lemmas(ex)), 1)))
        n += 1
        if n % 100 == 0:
            print(f"{n} docs, {time.time()-t0:.0f}s", flush=True)
    print(f"{a.split}: {n} docs -> {d}")


if __name__ == "__main__":
    main()
