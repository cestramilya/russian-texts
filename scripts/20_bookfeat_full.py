"""C2 prototype: HierExt + book-level features (chapters + character recurrence).

Stages:
  feats    build/caches the per-sentence features and reports throughput
  train    train one model with the baseline's hyperparameters (lr 1e-4, 10 epochs, W 512)
  predict  score with the trained checkpoint and write SPEC run layout

  python scripts/20_bookfeat_full.py --stage feats --limit 5
  python scripts/20_bookfeat_full.py --stage train --seed 42
  python scripts/20_bookfeat_full.py --stage predict --split validation --seed 42
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import bookfeat, data, hierext  # noqa: E402

EXPERIMENT = "ext_hierext_book"
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["feats", "train", "predict"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--split", default=None, choices=data.SPLITS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.stage == "feats":
        t0 = time.time()
        for ex in data.load_split("train", a.limit):
            bookfeat.features_for(ex)
        dt = time.time() - t0
        print(f"{a.limit} docs in {dt:.1f} s ({dt / max(a.limit, 1):.2f} s/doc) -> {bookfeat.CACHE}")
        return

    if a.stage == "train":
        ck = ROOT / "runs" / EXPERIMENT / "checkpoints" / f"book_lr{a.lr}_ep{a.epochs}_w{a.window}_seed{a.seed}.pt"
        if ck.exists() and not a.force:
            print(f"{ck} exists, nothing to do")
            return
        tr = hierext.DocStore("train", a.limit, feat_fn=bookfeat.features_for)
        va = hierext.DocStore("validation", a.limit, feat_fn=bookfeat.features_for)
        print(f"features: {tr.n_feats} per sentence, train docs {len(tr.docs)}")
        info = hierext.train(a.seed, a.lr, a.epochs, a.window, ck, limit=a.limit,
                             train_store=tr, val_store=va)
        print(f"best epoch {info['best_epoch']} val BCE {info['best_val_loss']:.4f} "
              f"({info['train_seconds']} s) -> {ck}")
        return

    # predict
    split = a.split
    ck = ROOT / "runs" / EXPERIMENT / "checkpoints" / f"book_lr{a.lr}_ep{a.epochs}_w{a.window}_seed{a.seed}.pt"
    model, meta = hierext.load_model(ck)
    device = next(model.parameters()).device
    out = ROOT / "runs" / EXPERIMENT / split / f"seed{a.seed}"
    if (out / "predictions.jsonl").exists() and not a.force:
        print(f"{out} exists, nothing to do")
        return
    budget_mode = "fixed"
    rows = []
    t0 = time.time()
    for ex in data.load_split(split, a.limit):
        emb, idx = hierext.load_embeddings(split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{split}/{ex.id}: capped embeddings")
        feats = bookfeat.features_for(ex)
        sc = hierext.score_document(model, emb, a.window, device, feats=feats)
        sents = data.doc_sentences(ex)
        sl = data.doc_sentence_lemmas(ex)
        budget = data.length_budget(sum(len(s) for s in sl), budget_mode)
        sel = hierext.select_sentences(sc, sl, budget)
        rows.append({"id": ex.id, "summary": "\n".join(sents[i] for i in sel), "sentence_indices": sel,
                     "meta": {"budget": budget, "budget_mode": budget_mode,
                              "source_sentences": len(sents),
                              "summary_words": int(sum(len(sl[i]) for i in sel))}})
    out.mkdir(parents=True, exist_ok=True)
    data.write_predictions(out / "predictions.jsonl", rows)
    cfg = {"experiment": EXPERIMENT, "split": split, "seed": a.seed, "checkpoint": str(ck),
           "budget_mode": budget_mode, "window": a.window, "n_feats": bookfeat.N_FEATS,
           "features": ["name centrality", "name chapter span", "local-character flag", "chapter index"],
           "component": "book-level features in the scorer (bookfeat.features_for)",
           "documents": len(rows), "limit": a.limit,
           "mean_summary_words": sum(r["meta"]["summary_words"] for r in rows) / len(rows),
           "predict_wall_seconds": round(time.time() - t0, 1)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} predictions to {out} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
