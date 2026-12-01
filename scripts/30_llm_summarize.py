"""LLM zero-shot summarisation (SPEC §5): llm_qwen7b_{hier,trunc32k,title_only,lead2k}.

Examples
  python scripts/30_llm_summarize.py --mode hier --split validation
  python scripts/30_llm_summarize.py --mode lead2k --split validation \
      --model Qwen/Qwen2.5-0.5B-Instruct --limit 3 --exp-name llm_smoke_q05b_lead2k

Writes runs/<exp>/<split>/seed0/{predictions.jsonl, config.json, log.txt,
intermediates/<id>.json}. predictions.jsonl is appended per document; a rerun skips
ids already present and exits immediately when the run is complete. A run started
with a different model / mode / prompt / hyper-parameters refuses to resume unless
--overwrite is given.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

# a scripts/queue.py once shadowed the stdlib `queue` module (torch imports it); keep scripts/ off sys.path
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != _HERE]
sys.path.insert(0, str(_HERE.parent / "src"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from brifly import data, llm  # noqa: E402

DEFAULT_HIER_CAP = 200_000   # see docs/LLM.md (projection); 0 disables the cap


def slug(model: str) -> str:
    if model == llm.DEFAULT_MODEL:
        return "qwen7b"
    return model.split("/")[-1].lower().replace("qwen2.5-", "q").replace("-instruct", "").replace(".", "")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=llm.MODES)
    ap.add_argument("--split", required=True, choices=data.SPLITS)
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--variant", default="v1", choices=llm.VARIANTS,
                    help="wording of the chunk/direct prompt (configs/prompts_ru.yaml)")
    ap.add_argument("--limit", type=int, default=None, help="first N documents (after --ids-file)")
    ap.add_argument("--ids-file", default=None, help="text file with one document id per line")
    ap.add_argument("--exp-name", default=None,
                    help="experiment id; default llm_<model-slug>_<mode> (llm_qwen7b_<mode> for the 7B)")
    ap.add_argument("--run-dir", default=None, help="override the output folder (used for tuning runs)")
    ap.add_argument("--prompts", default=str(llm.PROMPTS_PATH))
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--chunk-words-max", type=int, default=600)
    ap.add_argument("--merge-words", type=int, default=600)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--hier-max-input-tokens", type=int, default=DEFAULT_HIER_CAP,
                    help="hier only: process at most the first N source tokens (0 = no cap)")
    ap.add_argument("--no-top-merge-to-budget", action="store_true",
                    help="top-level merge targets merge-words (600) even when the budget is larger")
    ap.add_argument("--trunc-tokens", type=int, default=30000)
    ap.add_argument("--lead-tokens", type=int, default=2000)
    ap.add_argument("--budget-mode", default="ratio", choices=("ratio", "fixed"))
    ap.add_argument("--max-new-per-word", type=float, default=3.0,
                    help="max_new_tokens = min(cap, round(this * target_words))")
    ap.add_argument("--max-new-cap", type=int, default=4096, help="cap for final/direct/title-only outputs")
    ap.add_argument("--max-new-cap-intermediate", type=int, default=1800,
                    help="cap for chunk and <=600-word merge summaries")
    ap.add_argument("--max-batch", type=int, default=8, help="max prompts decoded together")
    ap.add_argument("--kv-budget-tokens", type=int, default=None,
                    help="batch x (prompt + max_new) token budget; default from --gpu-mem-limit-gib")
    ap.add_argument("--gpu-mem-limit-gib", type=float, default=17.0,
                    help="limit on this process's GPU allocations (weights + KV + activations); "
                         "17 GiB avoids WDDM paging while other apps hold VRAM, ~22 if the GPU is otherwise empty")
    ap.add_argument("--docs-per-group", type=int, default=32,
                    help="direct modes: documents handed to the batcher at once (resume granularity)")
    ap.add_argument("--hier-docs-per-group", type=int, default=8,
                    help="hier: documents advanced in lock-step so their calls share batches")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing run and start again")
    return ap.parse_args()


def main():
    a = parse()
    exp = a.exp_name or f"llm_{slug(a.model)}_{a.mode}"
    out = Path(a.run_dir) if a.run_dir else data.run_dir(exp, a.split, 0)
    out.mkdir(parents=True, exist_ok=True)
    inter_dir = out / "intermediates"
    inter_dir.mkdir(exist_ok=True)
    pred_path, cfg_path, log_path = out / "predictions.jsonl", out / "config.json", out / "log.txt"

    hier_cap = a.hier_max_input_tokens if (a.mode == "hier" and a.hier_max_input_tokens) else None
    signature = {
        "model": a.model, "mode": a.mode,
        "prompt_variant": a.variant if a.mode != "title_only" else None,
        "prompts_sha1": llm.prompts_sha1(a.prompts),
        "chunk_tokens": a.chunk_tokens if a.mode == "hier" else None,
        "chunk_words_max": a.chunk_words_max if a.mode == "hier" else None,
        "merge_words": a.merge_words if a.mode == "hier" else None,
        "group_size": a.group_size if a.mode == "hier" else None,
        "top_merge_to_budget": (not a.no_top_merge_to_budget) if a.mode == "hier" else None,
        "hier_max_input_tokens": hier_cap,
        "input_tokens": {"trunc32k": a.trunc_tokens, "lead2k": a.lead_tokens}.get(a.mode),
        "budget_mode": a.budget_mode,
        "max_new_per_word": a.max_new_per_word, "max_new_cap": a.max_new_cap,
        "max_new_cap_intermediate": a.max_new_cap_intermediate if a.mode == "hier" else None,
        "decoding": {"do_sample": False, "repetition_penalty": 1.05},
    }

    if a.overwrite:
        for p in [pred_path, cfg_path]:
            if p.exists():
                p.unlink()
        for p in inter_dir.glob("*.json"):
            p.unlink()
    if cfg_path.exists() and pred_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8")).get("signature")
        if old is not None and old != signature:
            diff = {k: (old.get(k), signature[k]) for k in signature if old.get(k) != signature[k]}
            sys.exit(f"[30_llm] {out}: existing run has a different configuration {diff}; "
                     "use --overwrite or another --exp-name")

    logf = open(log_path, "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    # ---- target documents
    want = None
    if a.ids_file:
        want = [l.strip() for l in Path(a.ids_file).read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")]
    exs = [ex for ex in data.iter_split(a.split) if want is None or ex.id in set(want)]
    if want is not None:
        order = {i: k for k, i in enumerate(want)}
        exs.sort(key=lambda e: order[e.id])
    if a.limit:
        exs = exs[:a.limit]
    done = data.read_predictions(pred_path) if pred_path.exists() else {}
    todo = [ex for ex in exs if ex.id not in done]
    target_ids = [ex.id for ex in exs]

    def write_config(wall_session: float, model_load_s: float | None):
        preds = data.read_predictions(pred_path) if pred_path.exists() else {}
        rows = [preds[i] for i in target_ids if i in preds]
        metas = [r.get("meta", {}) for r in rows]
        secs = [m.get("seconds", 0.0) for m in metas]
        words = [m.get("output_words", 0) for m in metas]
        trunc = [m.get("truncated") for m in metas if m.get("truncated") is not None]
        cov = [m.get("input_coverage") for m in metas if m.get("input_coverage") is not None]
        levels = {}
        for m in metas:
            if "merge_levels" in m:
                levels[str(m["merge_levels"])] = levels.get(str(m["merge_levels"]), 0) + 1
        prev = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        cfg = {
            "experiment": exp, "split": a.split, "seed": 0, "run_dir": str(out),
            "model": a.model, "mode": a.mode,
            "prompt_variant": signature["prompt_variant"], "prompts_file": a.prompts,
            "prompts_sha1": signature["prompts_sha1"],
            "chunk_tokens": signature["chunk_tokens"],
            "chunk_summary_words": ("min(600, max(150, round(0.2*chunk_words))); single-chunk docs: "
                                    "max(that, budget) capped at 600") if a.mode == "hier" else None,
            "merge_words": signature["merge_words"], "group_size": signature["group_size"],
            "top_merge_to_budget": signature["top_merge_to_budget"],
            "context_length": {"hier": a.chunk_tokens, "trunc32k": a.trunc_tokens,
                               "lead2k": a.lead_tokens, "title_only": 0}[a.mode],
            "hier_max_input_tokens": hier_cap,
            "budget_mode": a.budget_mode,
            "budget_rule": "data.length_budget(words(source), mode)",
            "max_new_tokens_rule": (f"final/direct/title-only: min({a.max_new_cap}, round({a.max_new_per_word} * budget)); "
                                    f"chunk/merge(<=600 words): min({a.max_new_cap_intermediate}, round({a.max_new_per_word} * target))"),
            "decoding": signature["decoding"], "dtype": "bfloat16", "attn_implementation": "sdpa",
            "batching": {"max_batch": a.max_batch, "kv_budget_tokens": a.kv_budget_tokens or f"auto ({a.gpu_mem_limit_gib} GiB limit - weights - 0.7 GiB)",
                         "note": "independent calls decoded together with left padding; greedy outputs "
                                 "can differ marginally from unbatched decoding (bf16 numerics)"},
            "signature": signature,
            "n_target_docs": len(target_ids), "n_done": len(rows),
            "complete": len(rows) == len(target_ids),
            "truncation_rate": round(sum(bool(t) for t in trunc) / len(trunc), 4) if trunc else None,
            "input_coverage_docs_fully_covered": (round(sum(not t for t in trunc) / len(trunc), 4)
                                                  if trunc else None),
            "input_coverage_mean_fraction": round(st.mean(cov), 4) if cov else None,
            "source_tokens_processed": sum(m.get("source_tokens_used") or 0 for m in metas),
            "prompt_tokens_total": sum(m.get("prompt_tokens", 0) for m in metas),
            "generated_tokens_total": sum(m.get("generated_tokens", 0) for m in metas),
            "model_calls_total": sum(m.get("model_calls", 0) for m in metas),
            "model_calls_per_doc_mean": round(st.mean([m.get("model_calls", 0) for m in metas]), 2) if metas else None,
            "hit_cap_calls": sum(m.get("hit_cap_calls", 0) for m in metas),
            "context_clamped_calls": sum(m.get("context_clamped_calls", 0) for m in metas),
            "context_clamp_rule": "max_new_tokens <= 32768 - prompt tokens (Qwen2.5 context window)",
            "seconds_per_doc_mean": round(st.mean(secs), 1) if secs else None,
            "seconds_per_doc_median": round(st.median(secs), 1) if secs else None,
            "seconds_per_doc_max": round(max(secs), 1) if secs else None,
            "wall_time_generation_s": round(sum(secs), 1),
            "wall_time_last_session_s": round(wall_session, 1),
            "model_load_s_last_session": model_load_s if model_load_s is not None else prev.get("model_load_s_last_session"),
            "output_words_mean": round(st.mean(words), 1) if words else None,
            "output_words_median": st.median(words) if words else None,
            "output_to_budget_ratio_mean": round(st.mean([m["output_words"] / m["budget_words"] for m in metas]), 3) if metas else None,
            "merge_levels_hist": levels or None,
            "docs_with_cjk_chars": sum(1 for m in metas if m.get("cjk_chars")),
            "deviations_from_spec": [
                "max_new_tokens: final/direct/title-only min(%d, round(%s x budget words)), chunk and "
                "<=600-word merge summaries min(%d, round(%s x target words)) -- orchestrator override of "
                "min(2048, round(1.8 x budget)) because Qwen2.5 needs ~2.6 tokens per Russian word"
                % (a.max_new_cap, a.max_new_per_word, a.max_new_cap_intermediate, a.max_new_per_word),
                *(["hier: input capped at the first %d source tokens (wall-time projection, docs/LLM.md)" % hier_cap]
                  if hier_cap else []),
                *(["hier: the top-level merge targets max(600, budget) words, not 600, so no pass has to "
                   "expand a 600-word summary to a larger budget; when budget > 600 that merge is the final "
                   "pass (a separate rewrite returned it verbatim in testing), otherwise a separate final "
                   "rewrite to the budget runs (meta.final_pass)"]
                  if a.mode == "hier" and not a.no_top_merge_to_budget else []),
                "budget mode not tuned for the LLM runs (ratio); only the prompt wording is tuned",
            ],
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        data.write_json(cfg_path, cfg)
        return cfg

    if not todo:
        log(f"{exp}/{a.split}: complete ({len(target_ids)} docs), nothing to do")
        write_config(0.0, None)
        return

    log(f"{exp}/{a.split}: mode={a.mode} model={a.model} variant={a.variant} "
        f"{len(todo)} to do, {len(target_ids) - len(todo)} already done -> {out}")
    import torch
    t_load = time.time()
    model = llm.LLM(a.model, max_batch=a.max_batch, kv_budget_tokens=a.kv_budget_tokens,
                    gpu_mem_limit_gib=a.gpu_mem_limit_gib)
    load_s = round(time.time() - t_load, 1)
    log(f"model loaded in {load_s}s; free GPU memory {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB; "
        f"KV budget {model.kv_budget_tokens} tokens, max batch {model.max_batch}")
    prompts = llm.load_prompts(a.prompts)
    summ = llm.Summarizer(
        model, prompts, a.mode, a.variant, chunk_tokens=a.chunk_tokens,
        chunk_words_max=a.chunk_words_max, merge_words=a.merge_words, group_size=a.group_size,
        trunc_tokens=a.trunc_tokens, lead_tokens=a.lead_tokens, hier_max_input_tokens=hier_cap,
        budget_mode=a.budget_mode, max_new_per_word=a.max_new_per_word, max_new_cap=a.max_new_cap,
        max_new_cap_intermediate=a.max_new_cap_intermediate,
        top_merge_to_budget=not a.no_top_merge_to_budget)

    t_session = time.time()
    write_config(0.0, load_s)

    def load_inter(ex):
        ipath = inter_dir / f"{ex.id}.json"
        inter = {}
        if ipath.exists():
            try:
                inter = json.loads(ipath.read_text(encoding="utf-8"))
                if inter.get("model") != a.model or inter.get("variant") != a.variant:
                    inter = {}
            except json.JSONDecodeError:
                inter = {}

        def save(d, _p=ipath):
            tmp = _p.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, _p)
        return ipath, inter, save

    # groups of documents of similar length (sorted by source size) are batched together;
    # hier advances a group round by round (chunks, merge levels, final)
    per = a.hier_docs_per_group if a.mode == "hier" else a.docs_per_group
    srt = sorted(todo, key=lambda e: e.source_characters)
    groups = [srt[i:i + per] for i in range(0, len(srt), per)]
    k = 0
    for grp in groups:
        t0 = time.time()
        loaded = [load_inter(ex) for ex in grp]
        run_group = summ.run_hier_many if a.mode == "hier" else summ.run_many
        results = run_group(grp, [l[1] for l in loaded], [l[2] for l in loaded])
        with open(pred_path, "a", encoding="utf-8") as f:
            for ex, (ipath, _, _), (summary, meta) in zip(grp, loaded, results):
                meta["intermediates"] = str(ipath.relative_to(out)).replace("\\", "/")
                f.write(json.dumps({"id": ex.id, "summary": summary, "meta": meta}, ensure_ascii=False) + "\n")
        wall = time.time() - t0
        for ex, (summary, meta) in zip(grp, results):
            k += 1
            log(f"[{k}/{len(todo)}] {ex.id} src_tok={meta.get('source_tokens')} "
                f"chunks={meta.get('n_chunks', '-')} levels={meta.get('merge_levels', '-')} "
                f"calls={meta['model_calls']} budget={meta['budget_words']} words={meta['output_words']} "
                f"gen_s={meta['seconds']} group_wall_s={wall:.1f} "
                f"peak_alloc_gib={torch.cuda.max_memory_allocated() / 2**30:.1f}")
        write_config(time.time() - t_session, load_s)
        torch.cuda.empty_cache()
    cfg = write_config(time.time() - t_session, load_s)
    log(f"done: {cfg['n_done']}/{cfg['n_target_docs']} docs, {cfg['seconds_per_doc_mean']} s/doc, "
        f"{cfg['output_words_mean']} words/doc, session wall {time.time() - t_session:.0f}s")
    model.free()


if __name__ == "__main__":
    main()
