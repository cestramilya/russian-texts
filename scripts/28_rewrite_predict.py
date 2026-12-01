"""C5 prototype: extract with HierExt, then rewrite each selected sentence with the ruT5 rewriter.

The output keeps the extractive plan (same sentence indices, same budget), so any change in the
score comes from the rewording layer alone.

  python scripts/28_rewrite_predict.py --split validation --seed 42
  python scripts/28_rewrite_predict.py --split test --seed 42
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
from brifly import data, hierext  # noqa: E402

EXPERIMENT = "ext_hierext_rw"
ROOT = Path(__file__).resolve().parents[1]
CK_DIR = ROOT / "runs" / "ext_hierext" / "checkpoints"
RW = ROOT / "runs" / "rewriter_ruT5" / "final"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--beams", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--extract-mult", type=float, default=1.0,
                    help="extract this multiple of the word budget before rewriting (rewrites are shorter)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rw", default="runs/rewriter_ruT5/final", help="rewriter checkpoint dir")
    ap.add_argument("--rewrite-frac", type=float, default=1.0,
                    help="share of the selected sentences to rewrite; the rest stays verbatim")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    out = ROOT / "runs" / EXPERIMENT / a.split / f"seed{a.seed}{a.tag}"
    if (out / "predictions.jsonl").exists() and not a.force:
        print(f"{out} exists, nothing to do")
        return

    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(ROOT / a.rw if not Path(a.rw).is_absolute() else a.rw)
    rw = T5ForConditionalGeneration.from_pretrained(ROOT / a.rw if not Path(a.rw).is_absolute() else a.rw).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rw.to(device)

    model, ck = hierext.load_model(CK_DIR / f"lr0.0001_ep10_w512_seed{a.seed}.pt")
    hdev = next(model.parameters()).device

    def rewrite(batch):
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
        with torch.no_grad():
            ids = rw.generate(**enc, num_beams=a.beams, max_new_tokens=a.max_new,
                              no_repeat_ngram_size=3)
        return tok.batch_decode(ids, skip_special_tokens=True)

    rows = []
    t0 = time.time()
    for ex in data.load_split(a.split, a.limit):
        emb, idx = hierext.load_embeddings(a.split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{a.split}/{ex.id}: capped embeddings")
        sc = hierext.score_document(model, emb, ck["hparams"]["window"], hdev)
        sents, sl = data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(x) for x in sl), "fixed")
        sel = hierext.select_sentences(sc, sl, int(budget * a.extract_mult))
        texts = [sents[i] for i in sel]
        n_rw = int(round(len(texts) * a.rewrite_frac))
        new = list(texts[n_rw:])  # verbatim part stays as is
        rw_texts = texts[:n_rw]
        rw_out = []
        for i in range(0, len(rw_texts), a.batch_size):
            rw_out.extend(rewrite(rw_texts[i:i + a.batch_size]))
        new = rw_out + new
        # keep the budget: add rewritten sentences while they fit, skipping over-long ones
        kept, total = [], 0
        for s in new:
            w = len(data.words(s))
            if not w:
                continue
            if total + w > budget:
                continue
            kept.append(s)
            total += w
            if total >= budget:
                break
        rows.append({"id": ex.id, "summary": "\n".join(kept), "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": "fixed", "source_sentences": len(sents),
                              "summary_words": total, "extracted": len(sel), "kept": len(kept),
                              "source_text": "\n".join(texts)}})
        if len(rows) % 20 == 0:
            print(f"  {len(rows)} docs, {time.time() - t0:.0f}s")

    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": a.split, "seed": a.seed,
           "checkpoint": str(CK_DIR / f"lr0.0001_ep10_w512_seed{a.seed}.pt"),
           "rewriter": str(RW), "budget_mode": "fixed", "window": ck["hparams"]["window"],
           "component": "extract-then-rewrite (ruT5-base sentence rewriter, scripts/28_rewrite_predict.py)",
           "beams": a.beams, "documents": len(rows),
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} predictions to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
