"""LLM zero-shot summarisation baselines (SPEC §5, "Abstractive, LLM zero-shot").

Model: Qwen/Qwen2.5-7B-Instruct (bf16, SDPA, greedy, repetition_penalty 1.05),
Russian prompts from configs/prompts_ru.yaml. Four modes:

* hier       -- hierarchical merging: 8 192-token chunks cut at paragraph/sentence
                boundaries -> chunk summaries (<= 600 words) -> merge groups of <= 6
                summaries level by level until one remains -> final rewrite to the
                SPEC §3 word budget. Optionally the input is capped (hier_max_input_tokens).
* trunc32k   -- the first 30 000 source tokens in one direct prompt.
* title_only -- title + author only (contamination control).
* lead2k     -- the first 2 000 source tokens, direct prompt (input-withheld control).

The model name is a parameter, so Qwen/Qwen2.5-0.5B-Instruct can be used for smoke
tests. Every model call is logged into a per-document intermediates dict that the
caller saves to runs/<exp>/<split>/seed0/intermediates/<id>.json; the dict doubles
as a resume cache (a crashed long document restarts from its last finished call).
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Callable

import yaml

from . import data

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS_PATH = data.ROOT / "configs" / "prompts_ru.yaml"
MODES = ("hier", "trunc32k", "title_only", "lead2k")
VARIANTS = ("v1", "v2", "v3")

# Measured on validation+test reference summaries: Qwen2.5 tokens per data.words() word
# = 2.51 (mean and median); the orchestrator's train-based figure is ~2.6.
QWEN_TOKENS_PER_WORD = 2.51


# --------------------------------------------------------------------------- prompts
def load_prompts(path: Path | str = PROMPTS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def prompts_sha1(path: Path | str = PROMPTS_PATH) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def work_label(ex: data.Example) -> str:
    """«Title» (автор: Author) -- or just «Title» when the author is unknown."""
    title = (ex.title or "").strip() or "без названия"
    t = f"«{title}»"
    return f"{t} (автор: {ex.author})" if ex.author else t


def build_messages(prompts: dict, kind: str, variant: str | None = None, **kw) -> list[dict]:
    """kind in {chunk, direct, merge, final, title_only}; chunk/direct take a variant."""
    p = prompts[kind]
    if kind in ("chunk", "direct"):
        p = p[variant or "v1"]
    fmt = dict(kw, style=prompts.get("style", ""))
    return [{"role": "system", "content": p["system"].format(**fmt).strip()},
            {"role": "user", "content": p["user"].format(**fmt).strip()}]


# --------------------------------------------------------------------------- output cleaning
_PREAMBLE_RE = re.compile(
    r"^\s*(вот|конечно|ниже|хорошо|итак|разумеется|давайте|представляю|предлагаю|"
    r"краткое содержание|краткий пересказ|пересказ|содержание|summary|резюме)\b", re.I)
_HEADING_HINT_RE = re.compile(r"(пересказ|содержание|глава|часть|сюжет|резюме)", re.I)
_PART_LABEL_RE = re.compile(r"^(#+\s*)?Част[ьи]\s+\d+(\s*[–-]\s*\d+)?\s*[:.]?\s*$", re.I)
_SEPARATOR_RE = re.compile(r"^\s*([-*_=—]\s*){3,}$")
_OUTRO_RE = re.compile(r"^((этот|данный|такой)\s+(пересказ|текст|кратк\w+|вариант)|"
                       r"надеюсь|обратите внимание|примечание|если нужно|если вам)", re.I)
_REPEAT_RE = re.compile(r"(\w[^\n]{1,80}?)(?:[\s,;.]+\1){3,}", re.I)
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def clean_output(text: str) -> str:
    """Strip chat preambles ("Вот пересказ:"), headings, separators, trailing
    meta-commentary and markdown markup post hoc; collapse degenerate loops."""
    t = text.replace("\r\n", "\n").strip()
    t = re.sub(r"\*\*|__", "", t)
    t = _REPEAT_RE.sub(r"\1", t)                  # "в бурю, в бурю, в бурю, ..." -> "в бурю"
    lines = [ln for ln in t.split("\n") if not _SEPARATOR_RE.match(ln)]
    while lines and (not lines[-1].strip() or _OUTRO_RE.match(lines[-1].strip())):
        if sum(1 for ln in lines if ln.strip()) <= 1:
            break
        lines.pop()
    # drop leading preamble / heading lines (at most 2)
    for _ in range(2):
        while lines and not lines[0].strip():
            lines.pop(0)
        if len(lines) < 2:
            break
        first = lines[0].strip()
        is_md_heading = first.startswith("#")
        is_preamble = len(first) <= 160 and first.endswith(":") and _PREAMBLE_RE.search(first)
        is_title_line = (len(first) <= 100 and not re.search(r"[.!?…»\"]$", first)
                         and _HEADING_HINT_RE.search(first))
        if is_md_heading or is_preamble or is_title_line:
            lines.pop(0)
        else:
            break
    out = []
    for ln in lines:
        s = ln.strip()
        if _PART_LABEL_RE.match(s):                 # "Часть 3:" labels copied from merge input
            continue
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"^([-*•]|\d{1,2}[.)])\s+", "", s)
        out.append(s)
    t = "\n".join(out)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t


def trim_to_sentence(text: str) -> str:
    """When generation hit max_new_tokens, drop the unfinished last sentence."""
    m = list(re.finditer(r"[.!?…](?:[»\"”)]*)(?=\s|$)", text))
    if m and m[-1].end() > len(text) * 0.5:
        return text[:m[-1].end()].strip()
    return text.strip()


def cjk_count(text: str) -> int:
    return len(_CJK_RE.findall(text))


# --------------------------------------------------------------------------- model wrapper
class LLM:
    """Qwen2.5 chat model, bf16, SDPA, greedy decoding with repetition_penalty 1.05.

    generate_batch() decodes several prompts at once (left padding); on a single
    4090 decoding is bound by per-step overhead and weight reads, so a batch of B
    prompts costs little more per step than one. Long (batched) prompts are
    pre-filled in segments of <= prefill_tokens tokens to bound activation memory.
    kv_budget_tokens (batch x (prompt + max_new) tokens) is derived from a limit on
    this process's GPU allocations (gpu_mem_limit_gib) and bounds the batch size."""

    def __init__(self, model_name: str = DEFAULT_MODEL, prefill_tokens: int = 8192,
                 repetition_penalty: float = 1.05, max_batch: int = 8,
                 kv_budget_tokens: int | None = None, gpu_mem_limit_gib: float = 17.0,
                 reserve_gib: float = 0.7):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_name = model_name
        self.prefill_tokens = prefill_tokens
        self.repetition_penalty = repetition_penalty
        self.max_batch = max_batch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda")
        self.model.eval()
        c = self.model.config
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.kv_bytes_per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * 2
        if kv_budget_tokens is None:
            # On this Windows/WDDM machine other applications keep several GiB of VRAM, and
            # once our process allocates more than ~17-18 GiB the driver pages to system
            # memory (measured: 7B decode 52 ms/step at 16.7 GiB peak, 1 231 ms/step at
            # 18.6 GiB). So the KV budget is derived from a hard limit on our own
            # allocations, not from cudaMemGetInfo.
            room = min(gpu_mem_limit_gib * 2**30 - torch.cuda.memory_allocated(),
                       torch.cuda.mem_get_info()[0]) - reserve_gib * 2**30
            kv_budget_tokens = max(12288, int(room / self.kv_bytes_per_token))
        self.kv_budget_tokens = int(kv_budget_tokens)
        gc = self.model.generation_config.eos_token_id
        self.eos = set(gc if isinstance(gc, list) else [gc])
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else min(self.eos)
        self.calls = 0

    # -- tokens
    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def chat_ids(self, messages: list[dict]) -> list[int]:
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)

    def batch_size_for(self, prompt_tokens: int, max_new_tokens: int) -> int:
        return max(1, min(self.max_batch, self.kv_budget_tokens // max(1, prompt_tokens + max_new_tokens)))

    # -- generation
    def generate(self, messages: list[dict], max_new_tokens: int) -> dict:
        """Greedy chat completion of one prompt -> {"text","n_in","n_out","seconds","hit_cap"}."""
        return self.generate_batch([messages], max_new_tokens)[0]

    def generate_batch(self, batch: list[list[dict]], max_new_tokens: int | list[int]) -> list[dict]:
        """Greedy completion of several chat prompts in one left-padded batch. With a
        list of max_new_tokens the batch runs to the largest and each row is cut at
        its own cap afterwards. `seconds` is the batch wall time divided by B."""
        torch = self.torch
        t0 = time.time()
        caps = max_new_tokens if isinstance(max_new_tokens, list) else [max_new_tokens] * len(batch)
        ids_list = [self.chat_ids(m) for m in batch]
        # never generate past the model's context window (Qwen2.5: 32 768 positions)
        max_pos = int(getattr(self.model.config, "max_position_embeddings", 32768))
        caps = [max(16, min(int(c), max_pos - len(ids))) for c, ids in zip(caps, ids_list)]
        B, L = len(ids_list), max(len(x) for x in ids_list)
        x = torch.full((B, L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for b, ids in enumerate(ids_list):
            x[b, L - len(ids):] = torch.tensor(ids)
            mask[b, L - len(ids):] = 1
        x, mask = x.to(self.model.device), mask.to(self.model.device)
        kw = dict(max_new_tokens=max(caps), do_sample=False,
                  repetition_penalty=self.repetition_penalty,
                  temperature=None, top_p=None, top_k=None, pad_token_id=self.pad_id)
        with torch.inference_mode():
            if B * L > self.prefill_tokens:
                cache = self._prefill_rows(ids_list, L)
                out = self.model.generate(input_ids=x, attention_mask=mask,
                                          past_key_values=cache, **kw)
                del cache
            else:
                out = self.model.generate(input_ids=x, attention_mask=mask, **kw)
        out = out[:, L:].tolist()
        dt = (time.time() - t0) / B
        res = []
        for b in range(B):
            gen = out[b]
            stop = next((k for k, t in enumerate(gen) if t in self.eos), None)
            if stop is not None and stop < caps[b]:
                gen, hit = gen[:stop], False
            else:
                gen, hit = gen[:caps[b]], True
            res.append({"text": self.decode(gen), "n_in": len(ids_list[b]), "n_out": len(gen),
                        "seconds": round(dt, 2), "hit_cap": hit, "batch": B, "cap_used": caps[b]})
        self.calls += B
        del x, mask
        return res

    def _prefill_rows(self, ids_list: list[list[int]], L: int):
        """Pre-fill every prompt (all but its last token) on its own, unpadded, in
        segments of <= prefill_tokens (causal SDPA, no padded 4-D masks), and place
        the KV tensors left-padded into one batch cache of length L-1. Rotary
        positions start at 0 for every row, which matches the position ids that
        generate() derives from the left-padded attention mask."""
        torch = self.torch
        from transformers import DynamicCache
        dev = self.model.device
        B = len(ids_list)
        batch = DynamicCache()
        heads = self.model.config.num_attention_heads
        for b, ids in enumerate(ids_list):
            n = len(ids) - 1
            # a segment after the first attends through an explicit (seg x kv) mask that the
            # memory-efficient SDPA kernel expands over heads; keep heads*seg*kv*2 bytes < 2^30
            # (larger products triggered "illegal memory access" in testing)
            seg = int(max(256, min(4096, self.prefill_tokens, 2**30 // (heads * 2 * max(n, 1)))))
            row = DynamicCache()
            xr = torch.tensor([ids[:n]], device=dev)
            for s in range(0, n, seg):
                e = min(s + seg, n)
                self.model(input_ids=xr[:, s:e], past_key_values=row, use_cache=True,
                           cache_position=torch.arange(s, e, device=dev), logits_to_keep=1)
            if b == 0:
                for kc, vc in zip(row.key_cache, row.value_cache):
                    shape = (B, kc.shape[1], L - 1, kc.shape[3])
                    batch.key_cache.append(torch.zeros(shape, dtype=kc.dtype, device=dev))
                    batch.value_cache.append(torch.zeros(shape, dtype=vc.dtype, device=dev))
            for layer, (kc, vc) in enumerate(zip(row.key_cache, row.value_cache)):
                batch.key_cache[layer][b, :, L - 1 - n:] = kc[0]
                batch.value_cache[layer][b, :, L - 1 - n:] = vc[0]
            del row, xr
        batch._seen_tokens = L - 1
        return batch

    def free(self):
        import gc
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


# --------------------------------------------------------------------------- chunking
def _split_long(text: str, limit: int, enc: Callable[[str], list[int]], dec) -> list[str]:
    """Split one over-long paragraph into sentences, and over-long sentences by tokens."""
    pieces = []
    for s in data.sentences(text):
        ids = enc(s)
        if len(ids) <= limit:
            pieces.append(s)
        else:
            for i in range(0, len(ids), limit):
                pieces.append(dec(ids[i:i + limit]))
    return pieces


def split_chunks(text: str, chunk_tokens: int, enc, dec) -> list[dict]:
    """Greedy packing of whole paragraphs (blank-line or line separated) into chunks of
    <= chunk_tokens tokens; paragraphs that do not fit alone are split at razdel
    sentence boundaries. Returns [{"text", "tokens"}]."""
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    units: list[tuple[str, int]] = []
    for p in paras:
        n = len(enc(p))
        if n <= chunk_tokens:
            units.append((p, n))
        else:
            for s in _split_long(p, chunk_tokens, enc, dec):
                units.append((s, len(enc(s))))
    chunks, cur, cur_n = [], [], 0
    for u, n in units:
        add = n + (1 if cur else 0)          # newline joiner ~ 1 token
        if cur and cur_n + add > chunk_tokens:
            chunks.append({"text": "\n".join(cur), "tokens": cur_n})
            cur, cur_n = [], 0
            add = n
        cur.append(u)
        cur_n += add
    if cur:
        chunks.append({"text": "\n".join(cur), "tokens": cur_n})
    return chunks


def head_tokens(text: str, n_tokens: int, enc, dec) -> tuple[str, int, int]:
    """First n_tokens tokens of text, trimmed back to the last sentence/paragraph end
    when that costs < 10 % of the window. Returns (text, tokens_kept, total_tokens)."""
    ids = enc(text)
    total = len(ids)
    if total <= n_tokens:
        return text, total, total
    head = dec(ids[:n_tokens])
    m = list(re.finditer(r"([.!?…][»\"”)]*\s)|\n", head))
    if m and m[-1].end() > len(head) * 0.9:
        head = head[:m[-1].end()]
    head = head.rstrip()
    return head, len(enc(head)), total


# --------------------------------------------------------------------------- summariser
class Summarizer:
    """Runs one mode. Every model call is recorded in the document's intermediates
    dict `inter` under a key ("chunk:3", "merge:1:0", "final", "direct", "title_only");
    `save(inter)` persists it after every batch, and keys already present are reused
    on resume. Independent calls are batched: the chunk summaries of a document, the
    merges of one level, and (direct modes) the prompts of several documents."""

    def __init__(self, llm: LLM, prompts: dict, mode: str, variant: str = "v1",
                 chunk_tokens: int = 8192, chunk_words_max: int = 600, merge_words: int = 600,
                 group_size: int = 6, trunc_tokens: int = 30000, lead_tokens: int = 2000,
                 hier_max_input_tokens: int | None = None, budget_mode: str = "ratio",
                 max_new_per_word: float = 3.0, max_new_cap: int = 4096,
                 max_new_cap_intermediate: int = 1800, top_merge_to_budget: bool = True):
        assert mode in MODES, mode
        self.llm, self.prompts, self.mode, self.variant = llm, prompts, mode, variant
        self.chunk_tokens, self.chunk_words_max, self.merge_words = chunk_tokens, chunk_words_max, merge_words
        self.group_size, self.trunc_tokens, self.lead_tokens = group_size, trunc_tokens, lead_tokens
        self.hier_max_input_tokens = hier_max_input_tokens
        self.budget_mode = budget_mode
        self.max_new_per_word, self.max_new_cap = max_new_per_word, max_new_cap
        self.max_new_cap_intermediate = max_new_cap_intermediate
        self.top_merge_to_budget = top_merge_to_budget

    def max_new(self, words: int, intermediate: bool = False) -> int:
        """Output cap (orchestrator override of the brief, 2026-11-05): final / direct /
        title-only outputs min(4096, round(3.0 x words)); chunk and <= 600-word merge
        summaries additionally capped at 1800 tokens (Qwen2.5 ~ 2.6 tokens per word)."""
        cap = self.max_new_cap_intermediate if intermediate else self.max_new_cap
        return int(min(cap, round(self.max_new_per_word * words)))

    # -- batched calls with resume
    def _calls(self, jobs: list[dict]) -> list[str]:
        """jobs: {"inter", "save", "key", "messages", "target", "extra"?}. Returns the
        cleaned summary of every job (cached ones are not regenerated)."""
        pending = [j for j in jobs
                   if j["inter"].setdefault("calls", {}).get(j["key"], {}).get("summary") is None]
        for j in pending:
            j["n_prompt"] = len(self.llm.chat_ids(j["messages"]))
            j["cap"] = self.max_new(j["target"], j.get("intermediate", False))
        pending.sort(key=lambda j: (j["cap"], j["n_prompt"]))
        k = 0
        while k < len(pending):
            # grow the batch while the KV budget allows (sorted, so the last job is the largest)
            b = 1
            while k + b < len(pending):
                nxt = pending[k:k + b + 1]
                need = len(nxt) * (max(j["n_prompt"] for j in nxt) + max(j["cap"] for j in nxt))
                if len(nxt) > self.llm.max_batch or need > self.llm.kv_budget_tokens:
                    break
                b += 1
            grp = pending[k:k + b]
            try:
                res = self.llm.generate_batch([j["messages"] for j in grp], [j["cap"] for j in grp])
            except self.llm.torch.cuda.OutOfMemoryError:
                self.llm.torch.cuda.empty_cache()
                if b == 1:
                    raise
                # shrink the batch for the rest of the run and retry this position
                self.llm.max_batch = max(1, b // 2)
                self.llm.kv_budget_tokens = int(self.llm.kv_budget_tokens * 0.6)
                print(f"[llm] CUDA OOM at batch {b}; max_batch -> {self.llm.max_batch}, "
                      f"kv_budget -> {self.llm.kv_budget_tokens}", flush=True)
                continue
            k += b
            touched = {}
            for j, r in zip(grp, res):
                txt = clean_output(r["text"])
                if r["hit_cap"]:
                    txt = trim_to_sentence(txt)
                j["inter"]["calls"][j["key"]] = {
                    "target_words": j["target"], "max_new_tokens": j["cap"],
                    "max_new_tokens_used": r.get("cap_used", j["cap"]),
                    "n_in": r["n_in"], "n_out": r["n_out"], "seconds": r["seconds"],
                    "batch": r["batch"], "hit_cap": r["hit_cap"], "words": data.count_words(txt),
                    **(j.get("extra") or {}),
                    "raw": r["text"] if r["text"].strip() != txt else None, "summary": txt}
                touched[id(j["inter"])] = (j["inter"], j["save"])
            for inter, save in touched.values():
                save(inter)
        return [j["inter"]["calls"][j["key"]]["summary"] for j in jobs]

    def _start(self, ex: data.Example, inter: dict) -> dict:
        src_words = data.count_words(ex.source_text)
        budget = data.length_budget(src_words, self.budget_mode)
        inter.update({"id": ex.id, "mode": self.mode, "variant": self.variant,
                      "model": self.llm.model_name, "budget_words": budget})
        return {"mode": self.mode, "variant": self.variant if self.mode != "title_only" else None,
                "budget_words": budget, "source_words": src_words}

    def _finish(self, inter: dict, meta: dict, summary: str, save) -> tuple[str, dict]:
        calls = list(inter.get("calls", {}).values())
        meta.update(
            model_calls=len(calls),
            prompt_tokens=sum(c["n_in"] for c in calls),
            generated_tokens=sum(c["n_out"] for c in calls),
            hit_cap_calls=sum(bool(c["hit_cap"]) for c in calls),
            context_clamped_calls=sum(c.get("max_new_tokens_used", c["max_new_tokens"]) < c["max_new_tokens"]
                                      for c in calls),
            seconds=round(sum(c["seconds"] for c in calls), 1),
            output_words=data.count_words(summary),
            cjk_chars=cjk_count(summary),
        )
        inter["complete"] = True
        inter["final_summary"] = summary
        inter["meta"] = meta
        save(inter)
        return summary, meta

    # -- direct modes (title_only, trunc32k, lead2k): batched across documents
    def run_many(self, exs: list[data.Example], inters: list[dict], saves: list) -> list[tuple[str, dict]]:
        assert self.mode != "hier"
        enc, dec, p = self.llm.encode, self.llm.decode, self.prompts
        jobs, metas = [], []
        for ex, inter, save in zip(exs, inters, saves):
            meta = self._start(ex, inter)
            budget, work = meta["budget_words"], work_label(ex)
            if self.mode == "title_only":
                msgs = build_messages(p, "title_only", work=work, words=budget)
                meta.update(source_tokens=None, source_tokens_used=0, truncated=None, input_coverage=0.0)
                jobs.append({"inter": inter, "save": save, "key": "title_only", "messages": msgs,
                             "target": budget})
            else:
                n = self.trunc_tokens if self.mode == "trunc32k" else self.lead_tokens
                text, kept, total = head_tokens(ex.source_text, n, enc, dec)
                msgs = build_messages(p, "direct", self.variant, work=work, words=budget, text=text)
                meta.update(source_tokens=total, source_tokens_used=kept, truncated=total > kept,
                            input_coverage=round(kept / max(total, 1), 4))
                jobs.append({"inter": inter, "save": save, "key": "direct", "messages": msgs,
                             "target": budget, "extra": {"source_tokens_used": kept}})
            metas.append(meta)
        outs = self._calls(jobs)
        return [self._finish(inter, meta, summary, save)
                for inter, meta, summary, save in zip(inters, metas, outs, saves)]

    def run(self, ex: data.Example, inter: dict, save) -> tuple[str, dict]:
        if self.mode != "hier":
            return self.run_many([ex], [inter], [save])[0]
        return self.run_hier_many([ex], [inter], [save])[0]

    # -- hierarchical merging, several documents in lock-step (calls batched across them)
    def run_hier(self, ex: data.Example, inter: dict, save) -> tuple[str, dict]:
        return self.run_hier_many([ex], [inter], [save])[0]

    def run_hier_many(self, exs: list[data.Example], inters: list[dict], saves: list) -> list[tuple[str, dict]]:
        """Each document goes chunk summaries -> merge levels -> final rewrite; the
        documents of a group advance round by round so that the calls of one round
        (all chunk summaries, then every document's next merge level or final pass)
        are batched together. The per-document result equals running it alone,
        up to bf16 batching numerics."""
        enc, dec, p = self.llm.encode, self.llm.decode, self.prompts
        docs = []
        chunk_jobs = []
        for ex, inter, save in zip(exs, inters, saves):
            meta = self._start(ex, inter)
            d = {"ex": ex, "inter": inter, "save": save, "meta": meta, "budget": meta["budget_words"],
                 "work": work_label(ex), "level": 0, "summary": None}
            src_tokens = len(enc(ex.source_text))
            text = ex.source_text
            if self.hier_max_input_tokens and src_tokens > self.hier_max_input_tokens:
                text, _, _ = head_tokens(text, self.hier_max_input_tokens, enc, dec)
            chunks = split_chunks(text, self.chunk_tokens, enc, dec)
            used = sum(c["tokens"] for c in chunks)
            inter["n_chunks"] = len(chunks)
            meta.update(source_tokens=src_tokens, n_chunks=len(chunks), source_tokens_used=used,
                        truncated=used < src_tokens - 5,
                        input_coverage=round(min(1.0, used / max(src_tokens, 1)), 4))
            d["first_job"] = len(chunk_jobs)
            for i, c in enumerate(chunks):
                cw = data.count_words(c["text"])
                target = min(self.chunk_words_max, max(150, round(0.2 * cw)))
                if len(chunks) == 1:
                    target = min(self.chunk_words_max, max(target, d["budget"]))
                msgs = build_messages(p, "chunk", self.variant, work=d["work"], words=target,
                                      text=c["text"], part=i + 1, n_parts=len(chunks))
                chunk_jobs.append({"inter": inter, "save": save, "key": f"chunk:{i}", "messages": msgs,
                                   "target": target, "intermediate": True,
                                   "extra": {"chunk_tokens": c["tokens"], "chunk_words": cw}})
            d["n_chunks"] = len(chunks)
            d["spans"] = [(i + 1, i + 1) for i in range(len(chunks))]   # chunks covered by each summary
            docs.append(d)
        outs = self._calls(chunk_jobs)
        for d in docs:
            d["summaries"] = outs[d["first_job"]:d["first_job"] + d["n_chunks"]]

        while any(d["summary"] is None for d in docs):
            jobs, plans = [], []
            for d in docs:
                if d["summary"] is not None:
                    continue
                if len(d["summaries"]) == 1 and d.get("final_from_merge"):
                    # the top-level merge was already asked for the budget length; a separate
                    # rewrite returned it verbatim in testing (7B), so it is skipped
                    d["summary"] = d["summaries"][0]
                    continue
                if len(d["summaries"]) == 1:                     # final rewrite to the budget
                    msgs = build_messages(p, "final", work=d["work"], words=d["budget"],
                                          summary=d["summaries"][0])
                    plans.append((d, "final", len(jobs), None))
                    jobs.append({"inter": d["inter"], "save": d["save"], "key": "final",
                                 "messages": msgs, "target": d["budget"]})
                    continue
                d["level"] += 1
                level, summaries, spans = d["level"], d["summaries"], d["spans"]
                g = math.ceil(len(summaries) / self.group_size)
                size = math.ceil(len(summaries) / g)             # balanced group sizes
                target = (max(self.merge_words, d["budget"]) if (g == 1 and self.top_merge_to_budget)
                          else self.merge_words)
                if g == 1 and self.top_merge_to_budget and d["budget"] > self.merge_words:
                    d["final_from_merge"] = True
                groups = [list(range(j * size, min((j + 1) * size, len(summaries)))) for j in range(g)]
                slots = []
                for j, grp in enumerate(gr for gr in groups if gr):
                    first, last = spans[grp[0]][0], spans[grp[-1]][1]
                    if len(grp) == 1:                            # nothing to merge: carry over
                        slots.append(("carry", summaries[grp[0]], (first, last)))
                        continue
                    joined = "\n\n".join(
                        (f"Части {spans[k][0]}–{spans[k][1]}:" if spans[k][0] != spans[k][1]
                         else f"Часть {spans[k][0]}:") + "\n" + summaries[k] for k in grp)
                    msgs = build_messages(p, "merge", work=d["work"], words=target,
                                          summaries=joined, first=first, last=last)
                    slots.append(("merge", len(jobs), (first, last)))
                    jobs.append({"inter": d["inter"], "save": d["save"], "key": f"merge:{level}:{j}",
                                 "messages": msgs, "target": target,
                                 "intermediate": target <= self.merge_words,
                                 "extra": {"inputs": grp, "span": [first, last]}})
                plans.append((d, "merge", None, slots))
            outs = self._calls(jobs)
            for d, kind, idx, slots in plans:
                if kind == "final":
                    d["summary"] = outs[idx]
                else:
                    d["summaries"] = [x if k == "carry" else outs[x] for k, x, _ in slots]
                    d["spans"] = [sp for _, _, sp in slots]
        res = []
        for d in docs:
            d["meta"]["merge_levels"] = d["level"]
            d["meta"]["final_pass"] = "top_merge_to_budget" if d.get("final_from_merge") else "separate_rewrite"
            res.append(self._finish(d["inter"], d["meta"], d["summary"], d["save"]))
        return res
