# LLM zero-shot baselines (`llm_qwen7b_*`)

Owner: agent E. Code: `src/brifly/llm.py`, `scripts/30_llm_summarize.py`,
`scripts/31_llm_full.py`; prompts: `configs/prompts_ru.yaml`; tuning ids:
`configs/llm_tuning_ids.txt`.

## 1. What runs

| id | input given to `Qwen/Qwen2.5-7B-Instruct` | calls per document |
|---|---|---|
| `llm_qwen7b_title_only` | title + author only | 1 |
| `llm_qwen7b_lead2k` | first 2 000 source tokens, `direct` prompt | 1 |
| `llm_qwen7b_trunc32k` | first 30 000 source tokens, `direct` prompt | 1 |
| `llm_qwen7b_hier` | the whole source (capped, see §4) in 8 192-token chunks | chunks + merges + 1 |

All modes: bf16, SDPA, chat template, greedy (`do_sample=False`,
`repetition_penalty=1.05`), budget `data.length_budget(words(source), "ratio")`
stated in the prompt as "примерно N слов". Truncated inputs are cut at the token
limit and then trimmed back to the last sentence or paragraph end (never more than
10 % of the window).

**Hierarchical merging** (BooookScore / RuBookSum "Hierarchical"):
1. The source is split into chunks of at most 8 192 Qwen tokens by packing whole
   paragraphs; a paragraph that does not fit alone is split at razdel sentence
   boundaries (a sentence longer than a chunk is split by tokens).
2. Every chunk gets a summary of `min(600, max(150, round(0.2 × chunk words)))`
   words (a full chunk, about 3 300 words, gets 600). A one-chunk document gets
   `max(that, budget)` capped at 600, since the final pass then works from it alone.
3. Summaries are merged level by level in balanced groups of at most 6
   (e.g. 7 → 4 + 3 → 1); a merge asks for 600 words. The merge that produces the
   last remaining summary asks for `max(600, budget)` words (see deviations).
4. Final pass: a separate rewrite to the budget (single-chunk documents, and
   multi-chunk documents with a budget ≤ 600 words). When the budget exceeds 600
   words, the top-level merge already targets the budget and is the final pass:
   in the 7B test a separate rewrite returned it verbatim (1 385 words in and out,
   100 s wasted). `meta.final_pass` records which case applied.
Merge input labels each summary "Часть k:" / "Части i–j:" so the model sees the
order; the labels are stripped if the model copies them.

**Output cap** (orchestrator override, 2026-11-05; Qwen2.5 needs ~2.6 tokens per
Russian word): final / direct / title-only outputs
`max_new_tokens = min(4096, round(3.0 × budget))`; chunk summaries and ≤ 600-word
merges `min(1800, round(3.0 × target))`. A top-level merge that targets more than
600 words uses the final-output cap. When a call hits its cap, the unfinished last
sentence is dropped.

**Post-processing** (`llm.clean_output`): drops a leading preamble line ("Вот
пересказ…:"), markdown headings, title lines, `---` separators, trailing
meta-commentary ("Этот пересказ…", "Надеюсь…"), list markers and `**` markup,
"Часть k:" labels, and collapses degenerate loops (a phrase repeated ≥ 4 times in
a row). The raw text of every call is kept in the intermediates when it differs.

**Batching.** On one 4090 decoding is bound by per-step overhead and weight
reads, so independent calls are decoded together (left padding): the chunk
summaries of a document, the merges of one level, and, for the direct modes,
documents of similar length (sorted by source size, groups of 32 handed to the
batcher). The batch is limited to 8 and by a KV-cache budget
`batch × (prompt + max_new) ≤ (gpu_mem_limit − weights − 0.7 GiB) / KV bytes per token`
(7B: 57 344 B/token; `--gpu-mem-limit-gib 17` by default, see §4 "Memory cliff").
Prompts are pre-filled one by one, unpadded, in segments sized so that the
explicit attention mask stays below 1 GiB (a larger padded-batch pre-fill hit a
CUDA "illegal memory access"), and their KV is placed left-padded into one batch
cache for decoding. On CUDA OOM the batch is halved and retried. Greedy outputs in a
batch can differ marginally from unbatched decoding (bf16 numerics); this is
recorded in `config.json`.

## 2. Prompts and why they look like this

All prompts are Russian and live in `configs/prompts_ru.yaml`. The target is a
Briefly.ru synopsis: a plot retelling in the present tense, third person, neutral
register, named characters, chronological, with no evaluation or commentary, no
headings, no bullet points and no preamble. A shared `style` block lists exactly
these rules; it is used by `merge`, `final`, `title_only` and by the v2 variant.

* The budget is always phrased as "примерно N слов", a soft target, so the model
  is not pushed to cut the plot short to meet a hard limit. In the 7B test the
  final text landed at 0.92 × the budget, while 600-word chunk targets got only
  200–290 words.
* "Без вступлений … сразу начинай с событий" and the post-hoc filter together
  remove chat preambles, which otherwise cost ROUGE precision and inflate length.
* Merge and final prompts say "не добавляй ничего, чего нет в пересказах": the
  higher levels only see summaries, and the main failure of hierarchical merging is
  invented connective plot. Chunk prompt v2 also says "не додумывай событий".
* The direct prompt tells the model the text may be only the beginning of the work
  ("если произведение длинное, приведено только его начало"), so it does not
  present the beginning as the whole plot; it does not invite completing the plot
  from memory. The same prompt serves trunc32k and lead2k, as SPEC §5 requires.
* `title_only` explicitly says the text is not given and asks to retell the plot as
  the model knows it: this is the contamination control (review gap 4); its score
  is what the model knows about the book without reading it.
* Three wordings of the chunk/direct prompt (one label covers both) are tuned:
  - `v1` terse rule list, no role;
  - `v2` role "редактор сайта «Брифли»" + the full style block + "не додумывай";
  - `v3` plot-first: events, actions, relations between characters, skip
    descriptions and authorial digressions.
  `merge`, `final` and `title_only` have one wording each, so the tuning grid stays
  at three runs.

## 3. Tuning

`scripts/31_llm_full.py` runs `hier` with v1, v2, v3 on the 30 validation
documents with the shortest sources (Qwen tokens; `configs/llm_tuning_ids.txt`,
406–2 059 tokens each, all single-chunk: chunk summary + final rewrite) and picks
the variant with the best mean lemmatised ROUGE-2 F (`rouge_ru.rouge(norm="lemma")`),
tie-break ROUGE-L → `runs/llm_qwen7b_hier/tuning.json`. The winner is used by
trunc32k, lead2k and hier on full validation and test (title_only has no variant).
The 30 tuning outputs of the winner seed the hier validation run, so they are not
generated twice. Caveat: the shortest documents are mostly chapters of two works
(15 chapters of «Левша», 8 of «Дубровский», 7 short stories), so the tuning set
measures the chunk/direct wording on short inputs only; the merge and final
prompts are not tuned.

Budget mode is not tuned for the LLM runs (ratio mode throughout).

## 4. Wall-time projection and the input cap for `hier`

**Inputs.** Per-document Qwen2.5 token counts of validation (176) and test (154)
(`cache/llm/qwen_tokens.json`): mean 68.5 k / 77.4 k tokens, median 19.7 k / 28.2 k,
max 522 k / 551 k; 40 of 330 documents (12 %) exceed 200 k tokens, 79 (24 %)
exceed 100 k. A simulator (`project.py`, scratch, not in the repo) replays the
batching rules of §1 (groups of 8 documents, chunk round, merge rounds, final
round, batch ≤ 8 within the KV budget) with the timings below. It reproduces the
two measured 7B documents within 7 % (3eddbc…: 70 s simulated vs 69 s measured;
b42774…: 241 s vs 257 s).

**Measured, 7B** (2026-11-05 15:10–15:25, GPU otherwise idle except desktop apps):
* decode with 8 k-token contexts: **31–37 ms/step at batch 1**, 52 ms at batch 4
  (micro-benchmark), 56–72 ms at batch 3 (real chunk round); pre-fill of an 8 k
  prompt 1.5 s; a 30 k prompt + 128 new tokens 16.7 s (batch 1), 26.5 s (batch 2);
* hier on b42774dae5f98d0b9550 (53.5 k tokens, 7 chunks, budget 1 500): chunk
  round in batches of 3, **12.9 s per 8 192-token chunk** (38.6 s per batch of 3; a
  lone chunk 25.7 s); two merge levels; 257 s for the document without the
  redundant final rewrite that the code now skips (359 s with it);
* hier on 3eddbc4c7822e674da8f (11.3 k tokens, 2 chunks, budget 355): 69 s
  (chunks 12.5 s each at batch 2, merge 22 s, final 22 s);
* the 7B writes shorter than asked for intermediate summaries (≈ 0.45 × the
  600-word target, e.g. 209–289 words) and close to the target for the final
  text (1 385 of 1 500 words); 2.2–2.4 tokens per word.

**Memory cliff.** On this Windows (WDDM) machine other applications (ComfyUI,
desktop, browsers) hold ~6–9 GiB of VRAM. Once our process allocates more than
~17–18 GiB the driver silently pages to system memory: the same micro-benchmark
ran at 52 ms/step with a 16.7 GiB peak (batch 4) and 1 231 ms/step with an
18.6 GiB peak (batch 8). `cudaMemGetInfo` still reported 22.5 GiB free. Hence
`--gpu-mem-limit-gib 17` (default): the KV budget is `17 GiB − weights − 0.7 GiB`
≈ 38.8 k tokens for the 7B, i.e. 3 chunk summaries or 1 trunc32k prompt per batch.
If ComfyUI and other GPU apps are closed before the queue runs,
`--extra "--gpu-mem-limit-gib 22"` roughly triples the batch (105 k tokens).

**Measured, 0.5B** (smoke tests, mostly with other agents' GPU jobs running):
21 s per chunk at batch 8 (1 800 tokens), 32 s at batch 2; 25–40 ms/step at batch
1–2. The brief's fallback "0.5B × 10" would have been wrong here: decoding is
bound by per-step overhead, and the 7B is about as fast per step as the 0.5B
(31–37 vs 25–40 ms at batch 1).

**Projection of `31_llm_full.py`** (hours; tuning = 3 variants × 30 short documents;
200 k-token cap on hier):

| scenario | tuning | title_only | lead2k | trunc32k | hier, no cap | hier, 200 k cap | hier, 100 k cap | total (200 k cap) |
|---|---|---|---|---|---|---|---|---|
| default (17 GiB limit), output lengths as measured | 0.14 | 1.8 | 2.1 | 5.5 | 15.4 | **12.7** | 9.9 | **≈ 22 h** |
| default, every output at its full target (upper bound) | 0.2 | 1.9 | 2.2 | 6.0 | 31.4 | 25.6 | 19.5 | ≈ 36 h |
| GPU apps closed (`--gpu-mem-limit-gib 22`), lengths as measured | 0.14 | 1.8 | 1.8 | 3.3 | 10.2 | 8.4 | 6.7 | ≈ 15.5 h |
| other agents' jobs on the GPU at the same time | — | — | — | — | — | — | — | 2–3 × longer (contended decode measured at 76–105 ms/step) |

Hier call counts: 3 143 chunk summaries without a cap, 2 520 with the 200 k cap
(3 316 model calls in all), 1 865 with a 100 k cap.

**Decision.** Hier alone exceeds ~10 h at the default memory limit (15.4 h
uncapped), so, as the brief prescribes, **`hier` reads only the first 200 000
source tokens** (`--hier-max-input-tokens 200000`, the default of
`30_llm_summarize.py`). Expected truncation rate 11.9 % on validation (21/176) and
12.3 % on test (19/154); input coverage (documents read in full) 88 %; per-document
`input_coverage` and the run-level `truncation_rate`,
`input_coverage_docs_fully_covered`, `input_coverage_mean_fraction` go to
`config.json`. With the cap, hier is still projected at ~13 h. Further levers,
not applied: close GPU apps and pass `--extra "--gpu-mem-limit-gib 22"` (hier ≈ 8 h),
or `--extra "--hier-max-input-tokens 100000"` (hier ≈ 10 h, 24 % truncated).
The driver is resumable, so the queue line can be stopped and restarted at any time.

Generated tokens dominate the time, not the input: chunk summaries, and the
final/top-merge passes for budgets up to 1 500 words (≈ 3 300 tokens, ≈ 100 s at
batch 1). Batching across documents keeps title_only and lead2k near 2 h each
instead of ~6 h unbatched.

**trunc32k context limit.** Qwen2.5-7B has 32 768 positions; with a 30 000-token
input, generation is clamped to `32 768 − prompt` tokens (≈ 2 400 tokens ≈ 1 000
words). Every truncated document has a budget above ~970 words, so trunc32k
outputs of long documents can fall short of the budget; clamped calls are counted
in `config.json` (`context_clamped_calls`). YaRN rope scaling was not enabled:
in transformers 4.49 it is static and would also change the model on short inputs.

## 5. Deviations from SPEC / brief (also in every `config.json`)

1. Output caps: `min(4096, round(3.0 × budget))` for final/direct/title-only and
   `min(1800, round(3.0 × target))` for chunk and ≤ 600-word merge summaries
   (orchestrator override of `min(2048, round(1.8 × budget))`).
2. The top-level merge targets `max(600, budget)` words instead of 600 (otherwise
   the final pass would have to expand 600 words to as many as 1 500 for half of
   the documents); it then uses the final-output cap, and when the budget exceeds
   600 words it replaces the separate final rewrite (§1, step 4).
3. `hier` reads at most the first 200 000 source tokens (§4).
4. Calls are batched (§1); greedy outputs can differ marginally from unbatched
   decoding, so a resumed document whose remaining calls land in a different
   batch is not bit-identical to an uninterrupted run (observed in the resume
   test: chunk and merge calls were reused, the regenerated final differed in wording).
5. trunc32k generation clamped to the 32 768-token context (§4).
6. Budget mode not tuned (ratio).
7. Not a deviation, a prompt note: prompts ask for the present tense with an explicit example («приезжает», а не
   «приехал») and merge/final prompts ask to convert past-tense input: the first 7B
   test (v1 wording without the example) wrote the whole synopsis in the past tense.

## 6. Commands

```
# full run (queued in runs/queue.txt; resumable, idempotent)
python scripts/31_llm_full.py
# one mode / split by hand
python scripts/30_llm_summarize.py --mode hier --split validation --variant v2
# smoke test
python scripts/30_llm_summarize.py --mode hier --split validation \
    --model Qwen/Qwen2.5-0.5B-Instruct --limit 3 \
    --run-dir runs/_smoke/llm/llm_smoke_q05b_hier/validation/seed0
```
Outputs: `runs/llm_qwen7b_<mode>/<split>/seed0/{predictions.jsonl, config.json,
log.txt, intermediates/<id>.json}`, tuning in `runs/llm_qwen7b_hier/tuning/<variant>/`
and `runs/llm_qwen7b_hier/tuning.json`, driver log `runs/llm_qwen7b_driver_log.txt`.
Smoke-test and 7B-measurement runs are kept in `runs/_smoke/llm/` (outside the
experiment namespace, so the aggregator does not pick them up).
