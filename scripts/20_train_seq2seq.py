"""Fine-tune a seq2seq model (ruT5 SummN stage 1 / stage 2, or direct long-input mLongT5).

Plain PyTorch training loop (not Seq2SeqTrainer): constant learning rate after a
fixed linear warm-up, so the checkpoint after epoch k of a 5-epoch run is the same
model as a k-epoch run (used to tune epochs {3, 5} with one run, --snapshot-epochs).
Evaluation during training = validation loss only (token-weighted CE); the best
checkpoint by validation loss is kept in <out>/best, and the best checkpoint among
epochs <= k in <out>/best_e<k> for every k in --snapshot-epochs.

Resumable: <out>/done.json -> exit at once; otherwise resumes from <out>/last
(saved after every epoch: weights, optimizer state, history).

Examples
  python scripts/20_train_seq2seq.py --model ai-forever/ruT5-base --stage 1 --lr 5e-4 --epochs 5 \
      --out runs/abs_rut5_summn/_train/s1_lr5e-4_seed42 --bf16 --batch-size 8
  python scripts/20_train_seq2seq.py --model ai-forever/ruT5-base --stage 2 \
      --stage2-train-preds .../crossfit/predictions.jsonl --stage2-val-preds .../val/predictions.jsonl ...
  python scripts/20_train_seq2seq.py --model agemagician/mlong-t5-tglobal-base --stage direct \
      --max-source-len 16384 --max-target-len 1536 --bf16 --grad-ckpt --grad-accum 8 --batch-size 1 ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# scripts/queue.py would shadow the stdlib "queue" module (multiprocessing, datasets)
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from brifly import data  # noqa: E402
from brifly import seq2seq_data as sd  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or local checkpoint")
    ap.add_argument("--stage", required=True, choices=["1", "2", "direct"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-source-len", type=int, default=None, help="default 1024 (stages 1/2), 16384 (direct)")
    ap.add_argument("--max-target-len", type=int, default=None, help="default 512 (stage 1), 2048 (stage 2/direct; orchestrator override of SPEC 1536)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--optimizer", choices=["adafactor", "adamw"], default="adafactor")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast over fp32 master weights")
    ap.add_argument("--pure-bf16", action="store_true", help="bf16 weights too (NaN check in the first 20 steps)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N documents of train/validation")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (smoke tests)")
    ap.add_argument("--snapshot-epochs", default="", help="e.g. '3,5': keep best checkpoint among epochs <= k")
    ap.add_argument("--fold-exclude", type=int, default=None,
                    help="stage 1 cross-fit: drop train docs of this fold (fold_of(group_id) in {0,1})")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="use a fixed seeded (seed 0) share of the training rows (time budget)")
    ap.add_argument("--val-max-examples", type=int, default=800, help="cap validation rows (seeded subsample)")
    ap.add_argument("--stage2-train-preds", default=None, help="stage-1 cross-fit predictions.jsonl on train")
    ap.add_argument("--stage2-val-preds", default=None, help="stage-1 predictions.jsonl on validation")
    ap.add_argument("--stage2-tag", default=None, help="cache tag of the stage-2 datasets")
    ap.add_argument("--threshold", type=float, default=sd.ALIGN_THRESHOLD)
    ap.add_argument("--workers", type=int, default=16, help="CPU workers for stage-1 data construction")
    ap.add_argument("--keep-last", action="store_true", help="keep <out>/last after finishing")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- data
def load_rows(a, split: str, tok):
    """Returns list of dicts with input_ids / labels (lists of ints)."""
    limit = a.limit
    if a.stage == "1":
        ds = sd.build_stage1(a.model_base, split, limit=limit, workers=a.workers, threshold=a.threshold)
        rows = ds.to_list()
        if split == "train" and a.fold_exclude is not None:
            rows = [r for r in rows if sd.fold_of(r["group_id"]) != a.fold_exclude]
        texts = True
    elif a.stage == "2":
        path = a.stage2_train_preds if split == "train" else a.stage2_val_preds
        if not path:
            raise SystemExit(f"--stage2-{'train' if split == 'train' else 'val'}-preds is required for stage 2")
        preds = {k: v["summary"] for k, v in data.read_predictions(Path(path)).items()}
        tag = a.stage2_tag or Path(path).resolve().parent.name
        ds = sd.build_stage2(a.model_base, split, preds, tag, limit=limit)
        rows = ds.to_list()
        texts = True
    else:
        ds = sd.build_direct(a.model_base, split, a.max_source_len, a.max_target_len, limit=limit)
        rows = ds.to_list()
        texts = False
    if split == "train" and a.train_frac < 1.0:
        rng = random.Random(0)
        keep = sorted(rng.sample(range(len(rows)), max(1, round(a.train_frac * len(rows)))))
        rows = [rows[i] for i in keep]
    if split == "validation" and len(rows) > a.val_max_examples:
        rng = random.Random(0)
        rows = rng.sample(rows, a.val_max_examples)
    out = []
    if texts:
        B = 512
        for i in range(0, len(rows), B):
            part = rows[i:i + B]
            src = tok([r["source"] for r in part], max_length=a.max_source_len, truncation=True)["input_ids"]
            src_full = tok([r["source"] for r in part])["input_ids"]
            tgt_full = tok(text_target=[r["target"] for r in part])["input_ids"]
            for r, s, t in zip(part, src_full, tgt_full):
                s2 = s if len(s) <= a.max_source_len else s[:a.max_source_len - 1] + [tok.eos_token_id]
                t2 = t if len(t) <= a.max_target_len else t[:a.max_target_len - 1] + [tok.eos_token_id]
                out.append({"doc_id": r["doc_id"], "input_ids": s2, "labels": t2,
                            "src_trunc": len(s) > a.max_source_len, "tgt_trunc": len(t) > a.max_target_len})
    else:
        for r in rows:
            out.append({"doc_id": r["doc_id"], "input_ids": r["input_ids"][:a.max_source_len],
                        "labels": r["labels"][:a.max_target_len],
                        "src_trunc": r["n_src_tokens"] > a.max_source_len - 1,
                        "tgt_trunc": r["n_tgt_tokens"] > a.max_target_len - 1})
    return out


def batches(rows, batch_size, rng=None, shuffle=False):
    """Length-bucketed batches: shuffle, sort within pools of 50 batches by source length."""
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    pool = batch_size * 50
    out = []
    for i in range(0, len(idx), pool):
        p = sorted(idx[i:i + pool], key=lambda j: len(rows[j]["input_ids"]))
        out.extend(p[k:k + batch_size] for k in range(0, len(p), batch_size))
    if shuffle:
        rng.shuffle(out)
    return out


def collate(rows, ids, pad_id, device):
    import torch
    src = [rows[i]["input_ids"] for i in ids]
    tgt = [rows[i]["labels"] for i in ids]
    S, T = max(map(len, src)), max(map(len, tgt))
    inp = torch.full((len(ids), S), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids), S), dtype=torch.long)
    lab = torch.full((len(ids), T), -100, dtype=torch.long)
    for k, (s, t) in enumerate(zip(src, tgt)):
        inp[k, :len(s)] = torch.tensor(s); att[k, :len(s)] = 1
        lab[k, :len(t)] = torch.tensor(t)
    return inp.to(device), att.to(device), lab.to(device)


# --------------------------------------------------------------------------- training
def main(argv=None):
    a = parse_args(argv)
    import torch
    from transformers import AutoModelForSeq2SeqLM
    from transformers.optimization import Adafactor

    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    if (out / "done.json").exists():
        print(f"[skip] {out} already trained"); return 0
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    a.max_source_len = a.max_source_len or (16384 if a.stage == "direct" else 1024)
    a.max_target_len = a.max_target_len or (512 if a.stage == "1" else 2048)
    a.model_base = a.model
    if Path(a.model).exists() and (Path(a.model) / "brifly_train.json").exists():
        a.model_base = json.loads((Path(a.model) / "brifly_train.json").read_text(encoding="utf-8"))["base_model"]
    snaps = sorted(int(x) for x in a.snapshot_epochs.split(",") if x.strip())
    log(f"args: {json.dumps(vars(a), ensure_ascii=False)}")

    tok = sd.get_tokenizer(a.model_base)
    t0 = time.time()
    train_rows = load_rows(a, "train", tok)
    val_rows = load_rows(a, "validation", tok)
    log(f"data: train {len(train_rows)} rows, val {len(val_rows)} rows ({time.time() - t0:.0f}s); "
        f"mean src len {sum(len(r['input_ids']) for r in train_rows) / max(1, len(train_rows)):.0f}, "
        f"mean tgt len {sum(len(r['labels']) for r in train_rows) / max(1, len(train_rows)):.0f}")
    trunc = {"train_target_truncated_share": sum(r["tgt_trunc"] for r in train_rows) / max(1, len(train_rows)),
             "train_source_truncated_share": sum(r["src_trunc"] for r in train_rows) / max(1, len(train_rows)),
             "n_train_rows": len(train_rows), "n_val_rows": len(val_rows)}
    log(f"truncation: {trunc}")

    data.set_seed(a.seed)
    device = "cuda"
    last = out / "last"
    state = {"epoch_done": 0, "global_step": 0, "best_val": float("inf"), "history": [],
             "best_upto": {}}
    load_from = a.model
    if (last / "state.json").exists():
        state = json.loads((last / "state.json").read_text(encoding="utf-8"))
        load_from = str(last)
        log(f"resuming from {last} after epoch {state['epoch_done']}")
    dtype = torch.bfloat16 if a.pure_bf16 else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(load_from, torch_dtype=dtype).to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if a.optimizer == "adafactor":
        opt = Adafactor(model.parameters(), lr=a.lr, scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if (last / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(last / "optimizer.pt", map_location=device))
    warm = a.warmup_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if warm > 0 else 1.0)
    for _ in range(state["global_step"]):
        sched.step()                                    # replay the warm-up position
    use_amp = a.bf16 or a.pure_bf16
    pad_id = tok.pad_token_id

    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids in batches(val_rows, a.batch_size):
                inp, att, lab = collate(val_rows, ids, pad_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(input_ids=inp, attention_mask=att, labels=lab).logits
                loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                                         lab.view(-1), ignore_index=-100, reduction="sum")
                tot += loss.item(); n += int((lab != -100).sum())
        model.train()
        return tot / max(1, n)

    def save(path: Path, extra: dict):
        tmp = path.with_name(path.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        model.save_pretrained(tmp, safe_serialization=True)
        tok.save_pretrained(tmp)
        (tmp / "brifly_train.json").write_text(json.dumps(
            {"base_model": a.model_base, "args": {k: v for k, v in vars(a).items()}, **trunc, **extra},
            ensure_ascii=False, indent=2), encoding="utf-8")
        if path.exists():
            shutil.rmtree(path)
        os.replace(tmp, path)

    model.train()
    steps_per_epoch = math.ceil(len(batches(train_rows, a.batch_size)) / a.grad_accum)
    log(f"steps/epoch {steps_per_epoch}, total {steps_per_epoch * a.epochs}, "
        f"amp={'bf16' if use_amp else 'off'}, weights={'bf16' if a.pure_bf16 else 'fp32'}")
    torch.cuda.reset_peak_memory_stats()
    stop = False
    tokens_seen = 0
    for epoch in range(state["epoch_done"] + 1, a.epochs + 1):
        rng = random.Random(a.seed * 1000 + epoch)
        bl = batches(train_rows, a.batch_size, rng, shuffle=True)
        t_ep, run_loss, run_n, micro = time.time(), 0.0, 0, 0
        t_step = time.time()
        for bi, ids in enumerate(bl):
            inp, att, lab = collate(train_rows, ids, pad_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(input_ids=inp, attention_mask=att, labels=lab).loss
            (loss / a.grad_accum).backward()
            tokens_seen += int(att.sum()) + int((lab != -100).sum())
            run_loss += loss.item(); run_n += 1; micro += 1
            if state["global_step"] < 20 and not math.isfinite(loss.item()):
                log(f"NaN/inf loss at step {state['global_step']} (weights {'bf16' if a.pure_bf16 else 'fp32'})")
                if a.pure_bf16:
                    raise SystemExit("NaN in pure bf16: rerun without --pure-bf16 (fp32 weights + bf16 autocast)")
            if micro % a.grad_accum == 0 or bi == len(bl) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                state["global_step"] += 1
                gs = state["global_step"]
                if gs <= 20 or gs % 50 == 0:
                    dt = (time.time() - t_step) / (50 if gs > 20 else 1)
                    log(f"ep {epoch} step {gs} loss {run_loss / run_n:.4f} lr {sched.get_last_lr()[0]:.2e} "
                        f"{dt:.2f}s/step peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                    run_loss, run_n = 0.0, 0
                    t_step = time.time()
                if a.max_steps and gs >= a.max_steps:
                    stop = True; break
        ep_sec = time.time() - t_ep
        vl = evaluate()
        rec = {"epoch": epoch, "val_loss": vl, "train_seconds": round(ep_sec, 1),
               "global_step": state["global_step"],
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        state["history"].append(rec)
        log(f"epoch {epoch} done: val_loss {vl:.4f} ({ep_sec:.0f}s)")
        if vl < state["best_val"]:
            state["best_val"] = vl
            save(out / "best", {"epoch": epoch, "val_loss": vl})
            state["best_epoch"] = epoch
            log(f"  new best -> {out / 'best'}")
        for k in snaps:
            if epoch == k:
                if (out / f"best_e{k}").exists():
                    shutil.rmtree(out / f"best_e{k}")
                shutil.copytree(out / "best", out / f"best_e{k}")
                state["best_upto"][str(k)] = {"epoch": state.get("best_epoch"), "val_loss": state["best_val"]}
        state["epoch_done"] = epoch
        if not stop and epoch < a.epochs:
            save(last, {"epoch": epoch})
            torch.save(opt.state_dict(), last / "optimizer.pt")
            (last / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        if stop:
            break
    done = {"history": state["history"], "best_val": state["best_val"], "best_epoch": state.get("best_epoch"),
            "best_upto": state["best_upto"], "steps": state["global_step"], "tokens_seen_last_session": tokens_seen,
            **trunc,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "args": {k: v for k, v in vars(a).items()}}
    (out / "done.json").write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
    if last.exists() and not a.keep_last:
        shutil.rmtree(last)
    log(f"finished: best val_loss {state['best_val']:.4f} at epoch {state.get('best_epoch')}")
    del model, opt
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
