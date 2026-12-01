"""Encoder probe: does a stronger encoder find the oracle sentences better?

Cheap version of "replace the encoder": embed the validation split only, rank sentences by cosine
to the reference centroid, and compare recall@k against the frozen multilingual-e5-base numbers
(recall@200 = 0.567). If bge-m3 lifts recall substantially, re-embedding the training split and
retraining is worth the hours; if not, the encoder direction closes for the cost of one run.

  python scripts/68_encoder_probe.py --model BAAI/bge-m3 --split validation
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
from brifly import data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ks", default="50,200,400")
    ap.add_argument("--out", default=str(ROOT / "results" / "encoder_probe_validation.json"))
    a = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    ks = [int(x) for x in a.ks.split(",")]

    def encode(texts):
        out = []
        for i in range(0, len(texts), a.batch):
            b = tok(texts[i:i + a.batch], padding=True, truncation=True, max_length=128,
                    return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out)

    rec = {k: [] for k in ks}
    oracle_hit = []
    t0 = time.time()
    n = 0
    for ex in data.load_split(a.split, a.limit):
        lab = json.loads((data.CACHE_DIR / "oracle_labels" / a.split / f"{ex.id}.json")
                         .read_text(encoding="utf-8"))
        pos = set(lab["positives"])
        sents = data.doc_sentences(ex)
        ref_sents = data.sentences(ex.summary)
        q = encode(ref_sents).mean(0)
        q /= np.linalg.norm(q) + 1e-9
        e = encode(sents)
        sim = e @ q
        order = np.argsort(-sim)
        for k in ks:
            top = order[:k]
            rec[k].append(len(pos & set(top.tolist())) / max(len(pos), 1))
        n += 1
        if n % 10 == 0:
            print(f"{n} docs, {time.time()-t0:.0f}s", flush=True)
    res = {f"recall@{k}": float(np.mean(v)) for k, v in rec.items()}
    print(a.model, a.split, res)
    Path(a.out).write_text(json.dumps({"model": a.model, "split": a.split, "n": n, **res}, indent=2),
                           encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
