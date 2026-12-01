"""Probe mLongT5: class/tokenizer check and seconds/peak memory of full training steps
(forward+backward+Adafactor) at a given input/target length, on real train documents.

  python scripts/23_probe_mlongt5.py --src-len 16384 --tgt-len 2048 --steps 4 [--pure-bf16]
Writes JSON to --out (default runs/abs_mlongt5/probe_<src>_<tgt>.json).
"""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from brifly import data  # noqa: E402
from brifly import seq2seq_data as sd  # noqa: E402

MODEL = "agemagician/mlong-t5-tglobal-base"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--src-len", type=int, default=16384)
    ap.add_argument("--tgt-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--pure-bf16", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForSeq2SeqLM, LongT5ForConditionalGeneration
    from transformers.optimization import Adafactor
    tok = sd.get_tokenizer(a.model)
    t0 = time.time()
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if a.pure_bf16 else torch.float32)
    info = {"model_class": type(model).__name__, "is_longt5": isinstance(model, LongT5ForConditionalGeneration),
            "tokenizer_class": type(tok).__name__, "tokenizer_vocab": len(tok),
            "model_vocab": model.config.vocab_size, "n_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "attention": model.config.encoder_attention_type, "load_seconds": round(time.time() - t0, 1)}
    print(info, flush=True)
    model.cuda()
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable(); model.config.use_cache = False
    opt = Adafactor(model.parameters(), lr=5e-4, scale_parameter=False, relative_step=False, warmup_init=False)
    docs = []
    for ex in data.iter_split("train"):
        if len(ex.source_text) > a.src_len * 4:
            s = tok(ex.source_text[: a.src_len * 8], add_special_tokens=False)["input_ids"]
            t = tok(ex.summary, add_special_tokens=False)["input_ids"]
            if len(s) >= a.src_len and len(t) >= a.tgt_len:
                docs.append((s[: a.src_len - 1] + [1], t[: a.tgt_len - 1] + [1]))
        if len(docs) >= a.steps:
            break
    model.train()
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    oom = False
    free0, total0 = torch.cuda.mem_get_info()
    for s, t in docs:
        torch.cuda.synchronize(); t1 = time.time()
        inp = torch.tensor([s]).cuda(); lab = torch.tensor([t]).cuda()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inp, attention_mask=torch.ones_like(inp), labels=lab).loss
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError:
            oom = True
            print("OOM", flush=True)
            break
        torch.cuda.synchronize(); times.append(time.time() - t1); losses.append(loss.item())
        print(f"step {len(times)}: {times[-1]:.2f}s loss {losses[-1]:.3f} peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
    info.update({"src_len": a.src_len, "tgt_len": a.tgt_len, "pure_bf16": a.pure_bf16, "grad_ckpt": not a.no_grad_ckpt,
                 "seconds_per_step": times, "seconds_per_step_steady": (round(sorted(times[1:])[len(times[1:]) // 2], 2) if len(times) > 1 else None),
                 "oom": oom, "gpu_free_gb_before_steps": round(free0 / 2**30, 2), "gpu_total_gb": round(total0 / 2**30, 2),
                 "losses": losses, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    out = Path(a.out or ROOT / "runs" / "abs_mlongt5" / f"probe_{a.src_len}_{a.tgt_len}{'_purebf16' if a.pure_bf16 else ''}.json")
    data.write_json(out, info)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
