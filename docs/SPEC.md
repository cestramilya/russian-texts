# Briefly baselines — project specification (v1, 2026-11-05)

Goal: run the baseline families named in the literature review
(*A Review of Automatic Summarization of Fiction in Russian*, Aubakirova et al.)
on the Briefly literary-summarization dataset v5, with tuned hyper-parameters and
several seeds, measure the review's metrics, and pick the strongest baseline as
the base for later architectural work (target: Q1–Q2 Scopus paper).

Everything below is binding for every script in this folder. If a builder has to
deviate, it writes the deviation into its run's `config.json` and its report.

---------------------------------------------------------------------------
## 1. Environment (fixed)

| Item | Value |
|---|---|
| Project root | `C:\Users\Azim\Desktop\брифли\baselines` |
| Data | `C:\Users\Azim\Desktop\брифли\датасет_саммаризатора_2026-11-04_v5\{train,validation,test}.jsonl` (1278 / 176 / 154 pairs) |
| Python | `python` = `C:\Users\Azim\AppData\Local\Python\pythoncore-3.11-64\python.exe` (3.11.9). Install with `python -m pip`. Always run with `PYTHONIOENCODING=utf-8` and `PYTHONPATH=src` (or `sys.path.insert(0, "src")`). |
| GPU | one RTX 4090, 24 GB. torch 2.13.0+cu130, transformers 4.49.0, peft 0.21.2, bitsandbytes 0.50.2, accelerate 1.14.0, sentence-transformers 3.4.1, bert-score 0.3.13, rouge-score 0.1.2, sacrebleu 2.6.0, razdel 0.5.0, pymorphy3 2.0.6 |
| CPU / RAM / disk | 32 logical cores, 203 GB RAM, 1.1 TB free |
| HF cache | default (`~/.cache/huggingface`). Network to huggingface.co works. |
| Shell | Windows. Use Python for file handling; paths may contain Cyrillic — always `encoding="utf-8"`. |

GPU etiquette (single GPU shared by several agents):
* Smoke tests: ≤ 4 GB VRAM, ≤ 20 documents, small models only
  (`ai-forever/ruT5-base` on short chunks, `Qwen/Qwen2.5-0.5B-Instruct`, `cointegrated/rubert-tiny2`, `intfloat/multilingual-e5-base`).
* Full runs are **queued, not launched directly**: append the exact command line
  to `runs/queue.txt` (one per line, `#` comments allowed). The orchestrator runs
  `scripts/run_queue.py`, which executes lines sequentially, one at a time, and writes
  `runs/queue.log`. A command must be idempotent/resumable: if its
  `predictions.jsonl` exists and is complete, it exits immediately.
* Call `torch.cuda.empty_cache()` and free models between stages; set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

---------------------------------------------------------------------------
## 2. Data facts (from `scripts/00_token_stats.py`, `results/token_stats.json`)

* Source length (chars): train median 76 k, p90 670 k, max 3.8 M. Summary: median 6.4 k chars (≈ 900 words), p90 11.9 k. Median summary/source ratio 0.081 (chars).
* Scopes: 88 % `whole_work`, rest aligned chapters/sections. Splits are grouped by work; test must never be used for tuning.
* Token lengths per tokenizer are in `results/token_stats.json` (mT5/mLongT5, ruT5, mBART-50, Qwen2.5, rubert). Read them before choosing context lengths; report the share of documents fully covered by the model's context (**input coverage**) and the truncation rate.
* The README of the dataset forbids pairing a random excerpt with the whole-book summary. Chunk-level training targets must be **aligned** (see A1).

---------------------------------------------------------------------------
## 3. Shared conventions (implemented in `src/brifly/data.py`, `src/brifly/rouge_ru.py`)

* **Word** = alphanumeric razdel token, lowercased: `data.words(text)`. All word counts, compression ratios and budgets use it.
* **Sentence** = razdel sentence after splitting on blank lines: `data.sentences`; cached per document by `data.doc_sentences(ex)` / `data.doc_sentence_lemmas(ex)`.
* **Lemma** = pymorphy3 normal form: `data.lemma`, `data.lemmas`, `data.lemmatize`.
* **Length budget** (words) for every system that needs a target length: `data.length_budget(source_words, mode)`.
  `ratio` mode (default): `clip(0.081 × source_words, 150, 1500)`. `fixed` mode: 900 words. Which mode a system uses is a tuned hyper-parameter chosen on validation; the chosen mode goes into `config.json`. Extractive systems fill the budget with whole sentences and stop at the first sentence that would exceed it by more than 20 %.
* **Seeds**: `data.SEEDS = (13, 42, 2024)`. Deterministic systems (Lead, TextRank, LexRank, Oracle, greedy LLM decoding) run once and are reported without SD; stochastic ones (Random, all trained models) run all three seeds.
* **Tuning protocol**: hyper-parameters are chosen on `validation` by lemmatised ROUGE-2 F (`rouge_ru.rouge(..., norm="lemma")["rouge2"]`), tie-break ROUGE-L; the chosen configuration is then run on `test` with the three seeds. The tuning grid and the per-configuration validation scores are saved to `runs/<exp>/tuning.json`.
* **Run layout**: `runs/<experiment>/<split>/seed<seed>/` containing
  `predictions.jsonl` (`{"id", "summary", "sentence_indices"?: [int], "meta"?: {...}}`, one line per document of the split, same ids as the split),
  `config.json` (experiment, model, every hyper-parameter, budget mode, context length, truncation/input-coverage stats, wall time, tokens processed, number of model calls),
  `metrics.json` (written by `scripts/90_evaluate.py`), and `log.txt`.
  Deterministic systems use `seed0`.
* **Experiment ids** (folder names): see §5. Use exactly these ids.

---------------------------------------------------------------------------
## 4. Metrics (`src/brifly/metrics.py`, `scripts/90_evaluate.py`, `scripts/95_aggregate.py`)

`python scripts/90_evaluate.py --run runs/<exp>/<split>/seed<k>` → `metrics.json` with per-document rows and corpus means. All scores ×100 except ratios/counts.

Reference-based (candidate vs reference summary):
1. ROUGE-1/2/L/Lsum F, **surface** and **lemma** normalisations side by side (`rouge_ru`). Primary headline metric: ROUGE-2 lemma; also report P and R.
2. **BERTScore F1** with `FacebookAI/xlm-roberta-large`, layer 17 (bert-score default for that model), no idf, no rescaling, **windowed**: both texts are embedded in 510-token windows (stride 510) so that nothing is truncated; greedy token matching over the full token sets (standard BERTScore equation). Also store P and R.
3. BLEU (sacrebleu, `tokenize="none"` on lemma strings) and chrF (surface) as secondary.

Reference-free, computed for the candidate **and, once per split, for the reference itself** (symmetric evaluation, review §6/§8; reference rows go to `results/reference_stats_<split>.json`):
4. Words in summary; compression ratio CR = words(source)/words(summary) (Eq. 1 of the review); candidate/reference length ratio.
5. Novel lemma n-grams (n = 1..4): share of candidate n-grams absent from the source.
6. Extractive fragment **coverage** and **density** (Grusky et al. 2018) on lemmas.
7. Jensen–Shannon divergence between unigram lemma distributions of source and summary.
8. **Absent-name rate**: proper-name lemmas of the summary (`data.is_proper_name`, token capitalised in the text) that never occur in the source; *lenient* = exact lemma match only; *strict* = also accept a source lemma sharing the first 5 characters, a 4-letter stem in the raw source, or a ё/е variant. Report share of summaries with ≥ 1 absent name and mean share of absent names (as Table 6 of the review).
9. **Coherence CV** (adapted from Akhmetova et al. 2026): embed summary sentences with `intfloat/multilingual-e5-base` (prefix `query: `), take cosine similarity of each adjacent pair, report mean adjacent similarity and its coefficient of variation (SD/mean). Mark as adapted in docs.

Indicative-summary measures (review §3 "Indicative and informative"):
10. **Character coverage**: share of the reference's proper-name lemmas (strict matching as in 8) that appear in the candidate.
11. **Resolution leakage**: ROUGE-1 lemma *recall* of the last 15 % of the reference's sentences against the candidate (how much of the ending the candidate reveals). For extractive systems with `sentence_indices`, also the share of selected sentences located in the last 10 % of the source.

Aggregation (`95_aggregate.py`): for every experiment and split, mean over documents per seed, then mean ± SD over seeds; 95 % bootstrap CI over documents (1000 resamples, seed 0) for ROUGE-2 lemma and BERTScore; paired bootstrap p-value of every system against a chosen reference system (`--against <exp>`). Writes `results/summary_<split>.csv` and `results/summary_<split>.md` (one row per experiment: R1/R2/RL/RLsum lemma, R1/R2/RL surface, BERTScore F1, words, CR, novel-4gram, coverage, density, absent-name strict, coherence CV, character coverage, resolution leakage, truncation rate, wall time) plus `results/all_rows.csv` (one row per experiment × split × seed × metric).

`90_evaluate.py` must run on CPU for everything except BERTScore and e5 embeddings (GPU if available, else CPU) and must finish a 154-document split in < 15 min on GPU. Cache source lemma lists via `data.doc_sentence_lemmas`.

---------------------------------------------------------------------------
## 5. Baselines

### Extractive, unsupervised (CPU) — `scripts/10_run_extractive.py --method <m> --split <s> [--seed k] [--limit n] [--budget ratio|fixed] ...`
| id | Method | Hyper-parameters tuned on validation |
|---|---|---|
| `ext_lead` | Lead-k: first sentences until the budget | budget mode {ratio, fixed}; ratio ∈ {0.06, 0.081, 0.10} |
| `ext_random` | random sentences (sorted by position) until the budget | budget mode; 3 seeds |
| `ext_textrank` | TextRank: nodes = sentences, edges = cosine of TF-IDF lemma vectors (sparse), PageRank d = 0.85 | similarity floor ∈ {0, 0.05, 0.1}; min sentence length ∈ {3, 6} words; lemma vs surface TF-IDF; budget mode |
| `ext_lexrank` | LexRank: same graph, continuous or thresholded degree centrality | threshold ∈ {continuous, 0.1, 0.2}; budget mode |
| `ext_oracle` | greedy extractive oracle maximising ROUGE-2 lemma against the reference (upper bound) | budget: ratio and `oracle` (= reference length), both reported |
Selected sentences are output in source order; store `sentence_indices`. Documents with > 30 000 sentences: build the graph in windows of 10 000 sentences with 500-sentence overlap and rank within windows, allocating budget proportionally — write what you did in `config.json`.

### Extractive, learned (GPU) — `scripts/15_train_hierext.py`, `scripts/16_predict_hierext.py`
| id | Method |
|---|---|
| `ext_hierext` | "HierExt" (BertSumExt adapted to books): frozen sentence encoder `intfloat/multilingual-e5-base` (mean pooled, cached to `cache/e5_sentences/`), 2-layer Transformer encoder (d = 768, 8 heads) over windows of 512 consecutive sentence vectors + sinusoidal position + relative document position feature, sigmoid per sentence; BCE against greedy-oracle labels (ROUGE-2 lemma, as `ext_oracle` with `oracle` budget). Inference: score all sentences, select top-scored in source order until the budget with trigram blocking. Tune lr ∈ {1e-4, 3e-4}, epochs ∈ {5, 10}, window ∈ {256, 512} on validation; 3 seeds on test. |

### Abstractive, fine-tuned seq2seq (GPU) — `scripts/20_train_seq2seq.py`, `scripts/21_predict_seq2seq.py`
| id | Method |
|---|---|
| `abs_rut5_summn` | SummN-style two-stage ruT5 (`ai-forever/ruT5-base`, 1024-token input, up to 512-token output per chunk). **Stage 1 data**: split the source into ≤ 1000-token chunks; align every reference sentence to the chunk with the highest ROUGE-1 lemma recall (unaligned if < 0.15 — tune on a train subset by eye, record the threshold); stage-1 target of a chunk = its aligned reference sentences in reference order; chunks with no aligned sentence get target `[пропуск]` with probability 0.1 and are otherwise dropped. **Stage 2 data**: concatenation of stage-1 *predictions on train* (produced with the stage-1 model in a 2-fold cross-fit so train chunks are not summarised by a model that saw them) → full reference; input truncated to 1024 tokens from the start if longer; output ≤ 1536 tokens. Inference: chunk → stage-1 → concatenate → stage-2 (if the concatenation is ≤ 1024 tokens, stage 2 still runs). Report both the stage-1 concatenation (`abs_rut5_summn_stage1`) and the final output. Tune lr ∈ {3e-4, 5e-4} (Adafactor or AdamW, state which), epochs ∈ {3, 5}, beams ∈ {1, 4}, `no_repeat_ngram_size` ∈ {0, 3}, length budget mapped to max_new_tokens ≈ 1.6 × budget words; 3 seeds. |
| `abs_mlongt5` | Direct long context: `agemagician/mlong-t5-tglobal-base`, input 16 384 tokens (fall back to 8 192 if a step takes > 6 s or OOMs; record which), target ≤ 1536 tokens, bf16, gradient checkpointing, Adafactor lr ∈ {5e-4, 1e-3}, epochs ∈ {3, 5}, batch 1 with gradient accumulation 8; generation beams 2, `no_repeat_ngram_size` 3, `max_new_tokens` by budget. Report truncation rate and input coverage; 3 seeds. If the large variant fits in time, add `abs_mlongt5_large` (1 seed first). |
| `abs_mbart_gazeta` (optional, after the two above) | `IlyaGusev/mbart_ru_sum_gazeta` zero-shot and fine-tuned on stage-1 pairs: the Russian news mBART from the review's Table 7 as a language-adaptation reference point. |

### Abstractive, LLM zero-shot (GPU) — `scripts/30_llm_summarize.py --mode <mode> ...`
Model: `Qwen/Qwen2.5-7B-Instruct`, bf16, SDPA attention, greedy decoding (`do_sample=False`, `repetition_penalty` 1.05), chat template, Russian prompts asking for a plot retelling in the style of a Briefly synopsis with the word budget stated. All prompts live in `configs/prompts_ru.yaml`. Count tokens processed, model calls, seconds per document.
| id | Mode |
|---|---|
| `llm_qwen7b_hier` | hierarchical merging (BooookScore / RuBookSum "Hierarchical"): chunks of 8 192 tokens → chunk summaries ≤ 600 words → merge level by level (groups of ≤ 6 summaries) until one summary remains → final pass that rewrites to the budget. Save every intermediate to `meta.intermediates` (a file per document under the run folder). |
| `llm_qwen7b_trunc32k` | direct long context: first 30 000 tokens of the source in one prompt. |
| `llm_qwen7b_title_only` | contamination control (review gap 4): prompt gives only title and author, no text, asks for the synopsis. |
| `llm_qwen7b_lead2k` | input-withheld control: only the first 2 000 tokens of the source, same prompt as trunc32k. |
Prompt variants (≤ 3) are tuned on 30 validation documents; the chosen prompt runs on the whole validation and test splits. Seeds not applicable (greedy); set `seed0`. Later (stage 2, after everything else): `llm_qwen7b_qlora` — QLoRA fine-tune on 12 k-token truncated inputs, 1 seed first.

---------------------------------------------------------------------------
## 6. Order of work and ownership

| Agent | Owns | Reads |
|---|---|---|
| A metrics | `src/brifly/metrics.py`, `scripts/90_evaluate.py`, `scripts/95_aggregate.py`, `scripts/91_reference_stats.py`, `docs/METRICS.md` | SPEC, data.py, rouge_ru.py |
| B extractive | `src/brifly/extractive.py`, `scripts/10_run_extractive.py`, `runs/ext_*` | SPEC, data.py, rouge_ru.py |
| C learned ext | `src/brifly/hierext.py`, `scripts/15_*`, `scripts/16_*`, `runs/ext_hierext` | SPEC, data.py, rouge_ru.py, B's oracle code if it exists (import, do not copy) |
| D seq2seq | `src/brifly/seq2seq_data.py`, `scripts/20_*`, `scripts/21_*`, `configs/seq2seq_*.yaml`, `runs/abs_*` | SPEC, data.py, rouge_ru.py |
| E LLM | `src/brifly/llm.py`, `scripts/30_llm_summarize.py`, `configs/prompts_ru.yaml`, `runs/llm_*` | SPEC, data.py |
| orchestrator | `scripts/run_queue.py`, `runs/queue.txt`, `README.md`, `results/` | everything |

Nobody edits `data.py` / `rouge_ru.py`; if something is missing there, write it in your own module and say so in the report.

---------------------------------------------------------------------------
## 7. Definition of done (per agent)

* Scripts have `--help`, run end to end on `--limit 5` for every split, and write the run layout of §3.
* Validation tuning done, `tuning.json` written, chosen config stated.
* Test predictions exist for all required seeds (or the commands are in `runs/queue.txt` with the expected wall time if a run exceeds ~1 h), and `90_evaluate.py` has been run on at least one finished run.
* Report (English): results table on validation and test (ROUGE-2 lemma, ROUGE-L lemma, BERTScore if available, words, time per document), what was tuned and chosen, deviations from this SPEC, what is untested.
