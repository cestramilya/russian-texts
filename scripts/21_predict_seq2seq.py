"""Generate summaries with a fine-tuned seq2seq checkpoint; writes the SPEC §3 run layout
(predictions.jsonl, config.json, log.txt) into --out.

Modes
  stage1  SummN stage 1: chunk every source (<= 1000 tokens, sentence boundaries), summarise
          every chunk (greedy unless --beams), drop "[пропуск]" outputs, concatenate in
          source order. --prefix-tokens N only generates chunks (in order, in waves) until
          the concatenation has >= N tokens: exact for building stage-2 inputs, which are
          truncated to the first 1024 tokens anyway (used for the train cross-fit).
  stage2  SummN stage 2: input = stage-1 concatenation (--stage1-preds), truncated to
          --max-source-len tokens from the start.
  direct  input = source truncated to --max-source-len tokens (mLongT5).

Length: stage2/direct use max_new_tokens = min(--max-new-cap, round(--tokens-per-word * budget_words))
(orchestrator override of SPEC: cap 2048; 2.0 tokens/word for ruT5, 2.4 for mLongT5) with
budget_words = data.length_budget(source_words, --budget); stage1 uses --stage1-max-new (512).
Resumable: finished docs are appended to <out>/partial.jsonl; a complete predictions.jsonl
means exit at once.
"""
from __future__ import annotations

import argparse
import json
import os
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
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", choices=["stage1", "stage2", "direct"], required=True)
    ap.add_argument("--split", required=True, choices=list(data.SPLITS))
    ap.add_argument("--out", required=True, help="run folder (runs/<exp>/<split>/seed<k>)")
    ap.add_argument("--experiment", default=None, help="experiment id for config.json")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--budget", choices=["ratio", "fixed"], default="ratio")
    ap.add_argument("--max-source-len", type=int, default=None, help="default 1024 (stage1/2), 16384 (direct)")
    ap.add_argument("--stage1-max-new", type=int, default=512)
    ap.add_argument("--max-new-cap", type=int, default=2048)
    ap.add_argument("--tokens-per-word", type=float, default=None, help="default 2.0 (ruT5), 2.4 (mT5 vocab)")
    ap.add_argument("--stage1-preds", default=None, help="stage-1 predictions.jsonl (stage2 mode)")
    ap.add_argument("--prefix-tokens", type=int, default=None, help="stage1: stop once concat >= N tokens")
    ap.add_argument("--ids-file", default=None, help="restrict to ids listed (one per line or JSON list)")
    ap.add_argument("--fold", type=int, default=None, help="restrict train docs to this cross-fit fold")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gen-batch", type=int, default=None, help="rows per generate() call")
    ap.add_argument("--bf16", action="store_true", help="bf16 weights for inference")
    return ap.parse_args(argv)


def is_skip(o: str) -> bool:
    o = (o or "").strip()
    return not o or o.strip(" .") == sd.SKIP_TARGET or (sd.SKIP_TARGET in o and len(o) <= len(sd.SKIP_TARGET) + 5)


def read_ids(path):
    t = Path(path).read_text(encoding="utf-8").strip()
    if t.startswith("["):
        return json.loads(t)
    return [x.strip() for x in t.splitlines() if x.strip()]


def source_words(ex) -> int:
    """Word count of the source via the cached per-sentence lemma lists (= data.words per sentence)."""
    return sum(len(l) for l in data.doc_sentence_lemmas(ex))


def max_new_for(ex, mode: str, cap: int, tpw: float) -> tuple[int, int]:
    b = data.length_budget(source_words(ex), mode)
    return b, int(min(cap, round(tpw * b)))


class Generator:
    def __init__(self, a, log):
        import torch
        from transformers import AutoModelForSeq2SeqLM
        self.torch = torch
        dtype = torch.bfloat16 if a.bf16 else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(a.checkpoint, torch_dtype=dtype).to("cuda").eval()
        self.model.config.use_cache = True
        base = a.checkpoint
        meta = Path(a.checkpoint) / "brifly_train.json"
        if meta.exists():
            base = json.loads(meta.read_text(encoding="utf-8"))["base_model"]
        self.base = base
        self.tok = sd.get_tokenizer(base)
        self.a = a
        self.log = log
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def generate(self, input_id_lists, max_new: int, beams: int, nrng: int):
        torch = self.torch
        pad = self.tok.pad_token_id
        S = max(map(len, input_id_lists))
        inp = torch.full((len(input_id_lists), S), pad, dtype=torch.long)
        att = torch.zeros_like(inp)
        for k, s in enumerate(input_id_lists):
            inp[k, :len(s)] = torch.tensor(s); att[k, :len(s)] = 1
        kw = dict(max_new_tokens=max_new, num_beams=beams, do_sample=False)
        if beams > 1:
            kw["early_stopping"] = True
        if nrng and nrng > 0:
            from transformers import LogitsProcessorList
            kw["logits_processor"] = LogitsProcessorList([sd.fast_no_repeat_ngram_processor(nrng)])
        with torch.no_grad():
            out = self.model.generate(input_ids=inp.cuda(), attention_mask=att.cuda(), **kw)
        self.calls += len(input_id_lists)
        self.tokens_in += int(att.sum())
        res = []
        for row in out.tolist():
            row = [t for t in row[1:] if t != pad]           # drop decoder start
            if self.tok.eos_token_id in row:
                row = row[:row.index(self.tok.eos_token_id)]
            self.tokens_out += len(row)
            res.append(row)
        return res

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True).strip()


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"

    exs = data.load_split(a.split, limit=a.limit)
    if a.ids_file:
        keep = set(read_ids(a.ids_file))
        exs = [ex for ex in exs if ex.id in keep]
    if a.fold is not None:
        exs = [ex for ex in exs if sd.fold_of(ex.group_id) == a.fold]
    want = [ex.id for ex in exs]
    if pred_path.exists():
        have = data.read_predictions(pred_path)
        if set(have) == set(want):
            print(f"[skip] {pred_path} complete ({len(have)} docs)"); return 0

    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    a.max_source_len = a.max_source_len or (16384 if a.mode == "direct" else 1024)
    a.gen_batch = a.gen_batch or {"stage1": 48, "stage2": 8, "direct": 4}[a.mode]
    log(f"args: {json.dumps(vars(a), ensure_ascii=False)}; {len(exs)} docs")
    t0 = time.time()
    G = Generator(a, log)
    tok = G.tok
    if a.tokens_per_word is None:
        a.tokens_per_word = 2.4 if len(tok) > 200000 else 2.0     # mT5-family vocab vs ruT5

    partial_path = out / "partial.jsonl"
    done = data.read_predictions(partial_path) if partial_path.exists() else {}
    todo = [ex for ex in exs if ex.id not in done]
    log(f"{len(done)} docs already in partial.jsonl, {len(todo)} to do")
    pf = open(partial_path, "a", encoding="utf-8")

    def emit(row):
        pf.write(json.dumps(row, ensure_ascii=False) + "\n"); pf.flush()
        done[row["id"]] = row

    stats = {"truncated": 0, "coverage": [], "n_src_tokens": []}
    torch = G.torch
    torch.cuda.reset_peak_memory_stats()

    if a.mode == "stage1":
        # group documents so that each group has ~2000 chunks, then generate sorted by length
        def run_group(group):
            plans = {}
            for ex in group:
                ch = sd.chunk_document(ex, G.base)
                texts = sd.chunk_texts(ex, ch)
                ids = tok(texts, add_special_tokens=True, max_length=a.max_source_len, truncation=True)["input_ids"]
                plans[ex.id] = {"ex": ex, "ids": ids, "outs": [None] * len(ids), "next": 0,
                                "concat_tokens": 0, "n_tokens": ch["n_tokens"]}
            wave = 24 if a.prefix_tokens else 10**9
            while True:
                tasks = []
                for did, p in plans.items():
                    if p["next"] >= len(p["ids"]):
                        continue
                    if a.prefix_tokens and p["concat_tokens"] >= a.prefix_tokens:
                        continue
                    hi = min(len(p["ids"]), p["next"] + wave)
                    tasks += [(did, k) for k in range(p["next"], hi)]
                    p["next"] = hi
                if not tasks:
                    break
                tasks.sort(key=lambda t: -len(plans[t[0]]["ids"][t[1]]))
                for i in range(0, len(tasks), a.gen_batch):
                    part = tasks[i:i + a.gen_batch]
                    res = G.generate([plans[d]["ids"][k] for d, k in part], a.stage1_max_new, a.beams,
                                     a.no_repeat_ngram)
                    for (d, k), r in zip(part, res):
                        plans[d]["outs"][k] = G.decode(r)
                if a.prefix_tokens:
                    for p in plans.values():
                        txt = [o for o in p["outs"][:p["next"]] if o is not None and not is_skip(o)]
                        p["concat_tokens"] = len(tok(" ".join(txt), add_special_tokens=False)["input_ids"])
            for did, p in plans.items():
                outs = p["outs"]
                kept = [o for o in outs if o is not None and not is_skip(o)]
                n_gen = sum(o is not None for o in outs)
                emit({"id": did, "summary": " ".join(kept),
                      "meta": {"n_chunks": len(outs), "n_generated": n_gen,
                               "n_skip": sum(1 for o in outs if o is not None and is_skip(o)),
                               "partial": n_gen < len(outs), "n_src_tokens": p["n_tokens"],
                               "chunk_outputs": outs}})
        group, gsize = [], 0
        for n, ex in enumerate(todo):
            ch = sd.chunk_document(ex, G.base)
            group.append(ex); gsize += len(ch["chunks"])
            if gsize >= 2000 or n == len(todo) - 1:
                run_group(group)
                log(f"  {len(done)}/{len(exs)} docs, {time.time() - t0:.0f}s, "
                    f"{G.calls} chunk calls, peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                group, gsize = [], 0
        for ex in exs:
            m = done[ex.id]["meta"]
            stats["n_src_tokens"].append(m["n_src_tokens"])
            stats["coverage"].append(m["n_generated"] / max(1, m["n_chunks"]))
    else:
        if a.mode == "stage2":
            if not a.stage1_preds:
                raise SystemExit("--stage1-preds is required in stage2 mode")
            s1 = data.read_predictions(Path(a.stage1_preds))
        items = []
        for ex in todo:
            budget, max_new = max_new_for(ex, a.budget, a.max_new_cap, a.tokens_per_word)
            if a.mode == "stage2":
                src_ids = tok(s1[ex.id]["summary"], add_special_tokens=False)["input_ids"]
            else:
                src_ids = tok(ex.source_text, add_special_tokens=False)["input_ids"]
            n_src = len(src_ids)
            ids = src_ids[:a.max_source_len - 1] + [tok.eos_token_id]
            items.append((ex, ids, n_src, budget, max_new))
        # sort by max_new then length so that batch neighbours share the cap
        items.sort(key=lambda t: (t[4], len(t[1])))
        for i in range(0, len(items), a.gen_batch):
            part = items[i:i + a.gen_batch]
            cap = max(t[4] for t in part)
            res = G.generate([t[1] for t in part], cap, a.beams, a.no_repeat_ngram)
            for (ex, ids, n_src, budget, max_new), r in zip(part, res):
                r = r[:max_new]
                emit({"id": ex.id, "summary": G.decode(r),
                      "meta": {"budget_words": budget, "max_new_tokens": max_new, "n_src_tokens": n_src,
                               "n_out_tokens": len(r), "truncated": n_src > a.max_source_len - 1}})
            log(f"  {len(done)}/{len(exs)} docs, {time.time() - t0:.0f}s, peak "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
        for ex in exs:
            m = done[ex.id]["meta"]
            n_src = m["n_src_tokens"]
            stats["n_src_tokens"].append(n_src)
            stats["truncated"] += int(n_src > a.max_source_len - 1)
            stats["coverage"].append(min(1.0, (a.max_source_len - 1) / max(1, n_src)))
    pf.close()

    rows = [done[i] for i in want]
    data.write_predictions(pred_path, rows)
    wall = time.time() - t0
    n = len(rows)
    ckpt_meta = {}
    mp = Path(a.checkpoint) / "brifly_train.json"
    if mp.exists():
        ckpt_meta = json.loads(mp.read_text(encoding="utf-8"))
    cfg = {"experiment": a.experiment, "split": a.split, "seed": a.seed, "mode": a.mode,
           "model": G.base, "checkpoint": str(a.checkpoint),
           "training": {k: ckpt_meta.get("args", {}).get(k) for k in
                        ("lr", "epochs", "optimizer", "seed", "max_source_len", "max_target_len",
                         "batch_size", "grad_accum", "bf16", "pure_bf16", "grad_ckpt", "warmup_steps",
                         "threshold", "fold_exclude")} | {k: ckpt_meta.get(k) for k in
                         ("train_target_truncated_share", "train_source_truncated_share", "n_train_rows")}
                       | {"best_epoch": ckpt_meta.get("epoch"),
                                                          "best_val_loss": ckpt_meta.get("val_loss")},
           "beams": a.beams, "no_repeat_ngram_size": a.no_repeat_ngram,
           "budget_mode": a.budget if a.mode != "stage1" else None,
           "max_new_tokens_rule": (f"min({a.max_new_cap}, round({a.tokens_per_word} * budget_words))"
                                   if a.mode != "stage1" else f"{a.stage1_max_new} per chunk"),
           "context_length": a.max_source_len, "n_docs": n,
           "inference_dtype": "bf16" if a.bf16 else "fp32",
           "wall_seconds": round(wall, 1), "seconds_per_doc": round(wall / max(1, n), 2),
           "model_calls": G.calls, "tokens_processed": G.tokens_in + G.tokens_out,
           "tokens_in": G.tokens_in, "tokens_out": G.tokens_out,
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "mean_src_tokens": sum(stats["n_src_tokens"]) / max(1, n)}
    if a.mode == "stage1":
        cfg.update({"chunk_tokens": sd.CHUNK_TOKENS, "prefix_tokens": a.prefix_tokens,
                    "truncation_rate": 0.0 if not a.prefix_tokens else None,
                    "input_coverage": sum(stats["coverage"]) / max(1, n),
                    "input_coverage_note": "share of chunks summarised (every chunk unless --prefix-tokens)"})
    elif a.mode == "stage2":
        cfg.update({"stage1_preds": str(a.stage1_preds),
                    "truncation_rate": stats["truncated"] / max(1, n),
                    "input_coverage": sum(stats["coverage"]) / max(1, n),
                    "coverage_note": "stage-2 truncation of the stage-1 concatenation (the source itself is "
                                     "fully covered by stage 1)"})
    else:
        cfg.update({"truncation_rate": stats["truncated"] / max(1, n),
                    "input_coverage": sum(stats["coverage"]) / max(1, n),
                    "coverage_note": "share of documents whose source exceeded the context; mean share of "
                                     "source tokens inside the context"})
    data.write_json(out / "config.json", cfg)
    log(f"wrote {pred_path} ({n} docs) in {wall:.0f}s; calls {G.calls}, tokens {G.tokens_in + G.tokens_out}")
    try:
        os.remove(partial_path)
    except OSError:
        pass
    del G
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
