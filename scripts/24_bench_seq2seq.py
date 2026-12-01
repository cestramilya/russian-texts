"""Throughput benchmark for the time projections in docs/SEQ2SEQ.md (real data, forced lengths).

  python scripts/24_bench_seq2seq.py --which rut5   -> runs/abs_rut5_summn/bench.json
  python scripts/24_bench_seq2seq.py --which mlongt5 --src-len 16384 -> runs/abs_mlongt5/bench_16384_2048.json

Training: seconds per optimizer micro-step (forward+backward+Adafactor step), peak memory.
Generation: decode lengths are forced (min_new_tokens = max_new_tokens) so that an untrained
model gives the same cost as a trained one producing outputs of that length.
"""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from brifly import data  # noqa: E402
from brifly import seq2seq_data as sd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--which", choices=["rut5", "mlongt5"], required=True)
    ap.add_argument("--src-len", type=int, default=16384)
    ap.add_argument("--tgt-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--gen-batch", type=int, default=4)
    ap.add_argument("--gen-reps", type=int, default=2)
    ap.add_argument("--only", default=None, help="comma list of bench names to run")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForSeq2SeqLM
    from transformers.optimization import Adafactor
    from transformers import LogitsProcessorList
    res = {"which": a.which, "gpu_mem_used_by_others_at_start_gb": None}
    try:
        free, total = torch.cuda.mem_get_info()
        res["gpu_mem_used_by_others_at_start_gb"] = round((total - free) / 2**30, 2)
    except Exception:
        pass
    model_id = "ai-forever/ruT5-base" if a.which == "rut5" else "agemagician/mlong-t5-tglobal-base"
    tok = sd.get_tokenizer(model_id)
    exs = [ex for ex in data.load_split("train", limit=300) if ex.source_characters > 400000][:max(a.steps * 2, 32)]

    def train_bench(name, batch, src_len, tgt_len, ckpt):
        if a.only and name not in a.only.split(","):
            return
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id).cuda().train()
        if ckpt:
            model.gradient_checkpointing_enable(); model.config.use_cache = False
        opt = Adafactor(model.parameters(), lr=1e-4, scale_parameter=False, relative_step=False, warmup_init=False)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(a.steps):
            ex = exs[i % len(exs)]
            s = tok(ex.source_text[: src_len * batch * 8], add_special_tokens=False)["input_ids"]
            t = tok(ex.summary, add_special_tokens=False)["input_ids"] * 3
            inp = torch.tensor([s[j * src_len:(j + 1) * src_len] for j in range(batch)]).cuda()
            lab = torch.tensor([t[:tgt_len]] * batch).cuda()
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inp, attention_mask=torch.ones_like(inp), labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t0)
            print(f"{name} step {i}: {times[-1]:.2f}s loss {loss.item():.3f}", flush=True)
        steady = sorted(times[2:])[len(times[2:]) // 2]
        res[name] = {"batch": batch, "src_len": src_len, "tgt_len": tgt_len, "grad_ckpt": ckpt,
                     "sec_per_step_median": round(steady, 3), "times": [round(x, 2) for x in times],
                     "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        print(name, res[name], flush=True)
        del model, opt; torch.cuda.empty_cache()

    def gen_bench(name, batch, src_len, new_tokens, beams, reps=2):
        if a.only and name not in a.only.split(","):
            return
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).cuda().eval()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for r in range(reps):
            rows = []
            for j in range(batch):
                ex = exs[(r * batch + j) % len(exs)]
                rows.append(tok(ex.source_text[: src_len * 8], add_special_tokens=False)["input_ids"][:src_len])
            inp = torch.tensor(rows).cuda()
            torch.cuda.synchronize(); t0 = time.time()
            with torch.no_grad():
                model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=new_tokens,
                               min_new_tokens=new_tokens, num_beams=beams, do_sample=False,
                               logits_processor=LogitsProcessorList([sd.fast_no_repeat_ngram_processor(3)]))
            torch.cuda.synchronize(); times.append(time.time() - t0)
        res[name] = {"batch": batch, "src_len": src_len, "new_tokens": new_tokens, "beams": beams,
                     "sec_per_batch": round(min(times), 2), "sec_per_row": round(min(times) / batch, 3),
                     "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        print(name, res[name], flush=True)
        del model; torch.cuda.empty_cache()

    if a.which == "rut5":
        train_bench("s1_train_b8", 8, 1000, 64, False)
        train_bench("s1_train_b8_ckpt", 8, 1000, 64, True)
        train_bench("s2_train_b4_ckpt", 4, 1024, 2048, True)
        if not a.skip_gen:
            gen_bench("s1_gen_b48_64tok", 48, 1000, 64, 1, reps=3)
            gen_bench("s2_gen_b16_1400tok_beam1", 16, 1024, 1400, 1)
            gen_bench("s2_gen_b8_1400tok_beam4", 8, 1024, 1400, 4)
        out = ROOT / "runs" / "abs_rut5_summn" / "bench.json"
    else:
        train_bench(f"train_{a.src_len}_{a.tgt_len}_ckpt", 1, a.src_len, a.tgt_len, True)
        if not a.skip_gen:
            gen_bench(f"gen_{a.src_len}_b{a.gen_batch}_1500tok_beam2", a.gen_batch, a.src_len, 1500, 2, reps=a.gen_reps)
        out = ROOT / "runs" / "abs_mlongt5" / f"bench_{a.src_len}_{a.tgt_len}.json"
    if out.exists():
        res = {**json.loads(out.read_text(encoding="utf-8")), **res}
    data.write_json(out, res)
    print("wrote", out)


if __name__ == "__main__":
    main()
