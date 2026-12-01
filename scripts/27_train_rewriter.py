"""Fine-tune ruT5-base as a sentence rewriter (extract-then-rewrite component, C5).

Input: an extracted source sentence. Target: the reference sentence it best aligns with.
Training data comes from scripts/26_build_pairs.py (train split only).

  python scripts/27_train_rewriter.py --pairs cache/rewrite_pairs_train.jsonl --out runs/rewriter_ruT5 --epochs 2
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from transformers import (AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,  # noqa: E402
                          Seq2SeqTrainingArguments, T5ForConditionalGeneration)

ROOT = Path(__file__).resolve().parents[1]


class Pairs(Dataset):
    def __init__(self, rows, tok, max_in, max_out):
        self.rows, self.tok, self.max_in, self.max_out = rows, tok, max_in, max_out

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.tok(r["source"], truncation=True, max_length=self.max_in)
        y = self.tok(text_target=r["target"], truncation=True, max_length=self.max_out)
        return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"],
                "labels": y["input_ids"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai-forever/ruT5-base")
    ap.add_argument("--pairs", default="cache/rewrite_pairs_train.jsonl")
    ap.add_argument("--out", default="runs/rewriter_ruT5")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-in", type=int, default=192)
    ap.add_argument("--max-out", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val", type=int, default=2000)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / a.pairs, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} pairs")
    val = rows[:a.val]
    tr = rows[a.val:]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = T5ForConditionalGeneration.from_pretrained(a.model)
    out = ROOT / a.out
    args = Seq2SeqTrainingArguments(
        output_dir=str(out / "hf"), per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, num_train_epochs=a.epochs, warmup_ratio=0.05, weight_decay=0.01,
        bf16=torch.cuda.is_available(), logging_steps=200, save_strategy="no",
        eval_strategy="no", report_to=[], remove_unused_columns=False, seed=42)
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=Pairs(tr, tok, a.max_in, a.max_out),
        eval_dataset=Pairs(val, tok, a.max_in, a.max_out),
        data_collator=DataCollatorForSeq2Seq(tok, model=model, padding=True),
        processing_class=tok)
    t0 = time.time()
    trainer.train()
    model.save_pretrained(out / "final")
    tok.save_pretrained(out / "final")
    (out / "final" / "meta.json").write_text(json.dumps(
        {"pairs_train": len(tr), "pairs_val": len(val), "epochs": a.epochs, "lr": a.lr,
         "max_in": a.max_in, "max_out": a.max_out, "seconds": round(time.time() - t0, 1)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {out / 'final'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
