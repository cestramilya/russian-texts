# Fine-tuned seq2seq baselines (agent D): `abs_rut5_summn`, `abs_mlongt5`

Status 2026-11-05: code finished and smoke-tested end to end on both pipelines; the stage-1 train/validation
datasets are built; the two full drivers are queued in `runs/queue.txt` (ruT5 first) and have not run yet.

## Files

| File | Role |
|---|---|
| `src/brifly/seq2seq_data.py` | chunking, SummN stage-1 alignment, stage-2 / direct dataset builders, arrow cache, fast no-repeat-n-gram processor |
| `scripts/20_train_seq2seq.py` | generic trainer (`--stage 1/2/direct`) |
| `scripts/21_predict_seq2seq.py` | generation (`--mode stage1/stage2/direct`), writes the SPEC §3 run layout |
| `scripts/22_build_seq2seq_data.py` | CPU pre-build of the datasets |
| `scripts/23_probe_mlongt5.py` | mLongT5 class/tokenizer check and full training steps at a given length |
| `scripts/24_bench_seq2seq.py` | throughput benchmark behind the projections below |
| `scripts/25_rut5_summn_full.py` | full unattended protocol of `abs_rut5_summn` (+ `abs_rut5_summn_stage1`) |
| `scripts/26_mlongt5_full.py` | full unattended protocol of `abs_mlongt5` |

Every script removes `scripts/` from `sys.path`, because the old `scripts/queue.py` hid the stdlib `queue` module (it is now `run_queue.py`).
Every long step can be resumed: a trainer exits at once if `done.json` exists and otherwise resumes from `<out>/last` (saved after every epoch).
The predictor exits at once if `predictions.jsonl` is complete and otherwise resumes from `partial.jsonl`.
A driver re-run skips every finished step. In a smoke test, a re-run of the finished driver skipped all 17 steps in 50 s.

## Method

### Training (both models)
* Plain PyTorch loop, **not** `Seq2SeqTrainer`. Optimiser: **Adafactor** (`scale_parameter=False, relative_step=False`). The learning rate rises linearly during the warm-up (100 steps for ruT5, 20 for mLongT5), then stays constant. Gradient clipping at 1.0.
* Precision: **bf16 autocast over fp32 master weights** (`--bf16`). Pure bf16 weights (`--pure-bf16`) exist but are unused. The trainer aborts on a NaN in the first 20 steps. The SPEC's NaN concern did not show up: every logged loss in the probes and smoke runs was finite (mLongT5 at 8 192 tokens: 25.1, 15.3, 9.4, 7.6, 7.0, 6.6 over the first 6 steps).
* During training the only evaluation is token-weighted validation cross-entropy, after every epoch. The best checkpoint by validation loss goes to `best/`.
* **The epochs grid costs one run per learning rate.** The learning rate is constant after warm-up, and each epoch's data order depends only on (seed, epoch). So the best checkpoint among epochs ≤ k of a run with more epochs comes from the same procedure as a k-epoch run. It is not bitwise identical: GPU kernels are non-deterministic, and two fresh runs with the same seed differed by 0.3 in validation loss after 19 steps of a smoke run. `--snapshot-epochs 1,2` keeps `best_e1/` and `best_e2/`.
* Tuning reuses checkpoints. The seed-42 tuning checkpoint of the chosen configuration is the final seed-42 model, so only seeds 13 and 2024 are retrained.
* Training rows record the share of truncated targets and sources (`train_target_truncated_share`, `train_source_truncated_share`). It appears in `done.json`, in each checkpoint's `brifly_train.json` and in every prediction `config.json`.

### `abs_rut5_summn` (ai-forever/ruT5-base)
* **Chunks:** at most 1 000 ruT5 tokens of whole `data.doc_sentences` sentences, packed greedily. A sentence longer than 1 000 tokens is cut at token offsets. The chunk lists are cached in `cache/seq2seq_chunks/`.
* **Stage-1 alignment:** each reference sentence (`data.sentences(summary)`) goes to the chunk with the highest ROUGE-1 lemma recall |R ∩ C| / |R|. R is the lemma set of the sentence (`data.lemmas`); C is the union of the chunk's `data.doc_sentence_lemmas`.
  * **Threshold: 0.40, not the SPEC default 0.15** (see "Alignment check" below).
  * Ties go to the chunk with the higher IDF-weighted overlap, with IDF = log(n_chunks/df) over the chunks of the same document. If it is still tied, the sentence is left unaligned.
  * Target of a chunk: its aligned sentences in reference order.
  * A chunk with no aligned sentence gets the target `[пропуск]` with probability 0.1 (`random.Random(f"0:{doc_id}")`, one draw per chunk); otherwise it is dropped.
* **Stage-1 data.** Arrow files in `cache/seq2seq/ai-forever__ruT5-base/stage1_<split>_c1000_thr0.4_skip0.1/`; alignment statistics per document in `*_stats.json`.

  | Split | Docs | Chunks | Reference sentences aligned | Training rows (aligned + `[пропуск]`) | Build time |
  |---|---|---|---|---|---|
  | train | 1 278 | 81 556 | 80 817 / 98 655 (81.9 %) | 36 649 (31 515 + 5 134) | 161 s, 16 workers |
  | validation | 176 | 8 506 | 81.4 % | 4 076 | — |

  The test chunk cache is warm too: 8 405 chunks.
* **Stage-1 inference** runs on every chunk: greedy, `no_repeat_ngram_size` 3, at most 512 new tokens per chunk. Outputs equal to `[пропуск]` are dropped and the rest are concatenated in source order. This concatenation is reported as `abs_rut5_summn_stage1`.
* **Cross-fit:** 2 folds by `group_id` (sha1 mod 2). Each fold model is trained on the other fold with the chosen stage-1 settings.
  * Train documents are summarised in prefix mode: chunks go in order, in waves of 24, until the concatenation reaches 1 024 tokens. This gives exactly the stage-2 input, since stage 2 truncates its input to the first 1 024 tokens anyway, and it cuts the cross-fit generation from 81.6 k to about 20.5 k chunks.
* **Stage 2:** input = the stage-1 concatenation, truncated from the start to 1 024 tokens; target = the full reference, truncated to **2 048 tokens** (orchestrator override of the SPEC's 1 536).
  * Generation length: `max_new_tokens = min(2048, round(2.0 × budget_words))`.
  * Measured ruT5 tokens per word on validation references: 1.67.
* **Tuning:**
  * Stage-1 lr × epochs is chosen by ROUGE-2 lemma (tie: ROUGE-L) of the stage-1 concatenation on 40 fixed validation documents (`seq2seq_data.tuning_ids()`, seed 0, shared with mLongT5).
  * Stage 2 uses the same lr.
  * The generation grid beams {1, 4} × `no_repeat_ngram_size` {0, 3} × budget {ratio, fixed} applies to stage 2 and is tuned on the same 40 documents with the seed-42 stage-2 model.

### `abs_mlongt5` (agemagician/mlong-t5-tglobal-base)
* **Checks:** `LongT5ForConditionalGeneration` loads the checkpoint in transformers 4.49. It has 986 M parameters (two untied 256 k-row embeddings) and transient-global attention.
  * **The tokenizer is not the mT5 one.** It is a `T5TokenizerFast` with 256 300 pieces (the model has 256 384 rows), while mT5 has 250 100; `spiece.model` md5 `5b5462…` differs from mT5's `efd840…`.
  * So the mT5 rows of `results/token_stats.json` only approximate mLongT5. Exact figures, from the pre-tokenised datasets:

  | Split | Truncation rate @8 192 | Input coverage @8 192 | Truncation rate @16 384 | Input coverage @16 384 | Targets > 2 047 tokens |
  |---|---|---|---|---|---|
  | train | 0.710 | 0.479 | 0.578 | 0.609 | 41.5 % |
  | validation | 0.591 | 0.557 | 0.483 | 0.667 | 36.4 % |
  | test | 0.695 | 0.501 | 0.552 | 0.625 | 37.0 % |

  Reference median: 1 794 mLongT5 tokens (train). Tokens per word: 1.90, against the 2.4 used in the budget rule `min(2048, round(2.4 × budget_words))` (orchestrator rule; it gives headroom, and EOS ends generation).
* **Decoder breaks past about 1 000 output tokens (important).**
  * Off-the-shelf mLongT5 has a sane teacher-forced loss up to decoder position ≈ 1 000 (≈ 3.3). After that it explodes: 8.0 at 1 024–1 087, 15 at 1 088–1 151, and about 25 beyond.
  * The same happens on CPU in fp32, with or without bf16, for encoder lengths 512, 1 024 and 16 384, and with cached incremental decoding. It is a length-generalisation limit of the checkpoint, not a transformers code path.
  * ruT5-base shows no such break (flat loss up to 2 048).
  * Training on 2 048-token targets (the orchestrator override) has to teach the decoder these positions. The first training steps drop the loss quickly (25.1 → 6.6 in 6 steps at 8 192), but with ≈ 80–160 optimiser steps in total, outputs longer than about 1 000 tokens may still degrade. Check the length and quality of long outputs when the run finishes.
* **Training:** batch 1 × gradient accumulation 8, gradient checkpointing, Adafactor, bf16 autocast, target 2 048 tokens.
* **Context length — `--src-len auto` (SPEC rule):** the driver first runs 6 real training steps at 16 384 / 2 048 (`23_probe_mlongt5.py`, 15-minute timeout). It keeps 16 384 if the median step is ≤ 6 s and nothing went OOM; otherwise it falls back to 8 192. The decision and the probe numbers go to `tuning.json["context"]`.
* **Tuning:**
  * lr {5e-4, 1e-3} × epochs {1, 2}, seed 42.
  * Each configuration gets its validation loss and ROUGE-2 lemma on the 40 tuning documents (beams 2, `no_repeat_ngram_size` 3, ratio budget). The choice is by ROUGE-2 (tie: ROUGE-L).
  * The budget mode {ratio, fixed} is then chosen on the same 40 documents.

### Generation speed fix
The stock `NoRepeatNGramLogitsProcessor` is a Python loop per step over every beam, O(L²) per sequence. It dominated generation: ruT5 stage 2 with beams 4, batch 8 and 1 400 tokens did not finish 2 batches in about 25 minutes (≥ 95 s per document).
`seq2seq_data.fast_no_repeat_ngram_processor` is a vectorised GPU version. It matched the stock processor on 600 random cases (n = 2, 3, 4) and runs the same configuration at 3.6 s per document. The predictor always uses it.

## Alignment check (by eye, 20 random train docs among the first 60, 1 369 sentences)
* **0.15 does nothing here.** The best-chunk recall has a 5th percentile of 0.455, a median of 0.75 and a 75th percentile of 0.85; the second-best chunk is close behind (median 0.615). Function words occur in every 1 000-token chunk, so 99.4 % of sentences pass 0.15.
* **Ties were biased:** 34.8 % of sentences had tied best chunks, and "earliest chunk wins" sent them to chunk 0 (title pages, front matter).
* **What the samples showed:**
  * Content-rich sentences align correctly: Mara's attack on Siddhartha → the Mara chunk; the cemetery chase in *Rabbit, Run*; the major's stalled promotion in *The White Cloud of Genghis Khan*; the clinic in *The Box Man*.
  * Sentences below 0.40 were mostly junk: Zadonshchina 0.33 and 0.17, *Rabbit, Run* 0.20, *Brothers* 0.40 → title page.
  * Generic evaluative sentences tie ("Все зависит от зрителя", 0.67 = 0.67).
* **Resulting rule:** threshold 0.40, IDF tie-break, unresolved ties unaligned. On the probe, 15.8 % of sentences stay as unresolved ties and 82.1 % are aligned; on the full train split, 81.9 % are aligned.

## Measured speed and memory (RTX 4090, shared)
All numbers were measured **while other agents' jobs kept the GPU at 90–100 % utilisation**, so they are pessimistic. When another job held VRAM, a 16 k mLongT5 step spilled out of the 24 GB (WDDM paging) and took minutes.

| Model / step | Setting | Seconds | Peak allocated / reserved GB |
|---|---|---|---|
| ruT5 stage-1 training | batch 8 × 1 000 → 64 tokens, gradient checkpointing | 0.78 s/step | 4.0 / 4.9 |
| ruT5 stage-1 training | same, no gradient checkpointing | 0.59 s/step | 14.5 / 16.0 |
| ruT5 stage-2 training | batch 4 × 1 024 → 2 048 tokens, gradient checkpointing | 2.14 s/step | 7.6 / 9.6 |
| ruT5 stage-1 generation | 48 chunks × 64 tokens, greedy | 0.062 s/chunk | 7.3 |
| ruT5 stage-2 generation | 1 400 tokens, beams 4, batch 8, fast no-repeat-n-gram | 3.6 s/doc | 3.2 |
| ruT5 stage-2 generation | 1 400 tokens, beams 1, batch 16 | 1.4–4.1 s/doc (varied with contention) | 2.8 |
| mLongT5 training | 16 384 → 2 048 tokens | 479, 198, 90 s/step (VRAM spill, others held 6–8 GB) | 16.8 / 20.1 |
| mLongT5 training | 8 192 → 2 048 tokens | 2.80 s/step | 11.2 / 14.9 |
| mLongT5 generation | 8 192 tokens in, 1 500 out, beams 2, batch 4 | 22.7 s/doc | 6.7 |
| mLongT5 generation | same, batch 16 | did not finish in 25 min (VRAM spill) | — |

* The batch 16 spill is why mLongT5 generates with batch 4.
* Raw files: `runs/abs_rut5_summn/bench.json`, `runs/abs_mlongt5/bench_8192_2048.json`, `runs/_smoke/mlongt5_probe_16384_2048.json`.
* The SPEC smoke budget (≤ 4–6 GB) could not be kept for the mLongT5 step: that step needs ~17 GB by definition.

## Projections and the shrunk protocol

### `scripts/25_rut5_summn_full.py` — target ≤ ~8 GPU-hours
Shrinks, all recorded in `tuning.json["protocol"]` and in each run's `config.json`:
* Stage-1 training uses a fixed seeded **25 % subsample** of the 36 649 rows (`--s1-train-frac 0.25`, 9 162 rows).
* Stage-1 **epochs grid {1, 2}** instead of {3, 5}. The lr grid stays {3e-4, 5e-4}.
* Stage 2 trains **3 epochs** instead of 5.
* The cross-fit stage-2 training inputs are built **once (seed 42) and reused** for seeds 13 and 2024. The stage-1 and stage-2 models are still retrained for every seed.
* The generation grid stays full (8 configurations).

Projection (stage-1 epoch = 1 146 steps × 0.78 s + validation ≈ 15.4 min; 0.1 s per generated chunk; 4 s per stage-2 document):

| Step | Minutes |
|---|---|
| stage-1 tuning: 2 lr × 2 epochs | 62 |
| stage-1 tuning generation: 4 × 1 465 chunks | 10 |
| stage-1 retraining, seeds 13 and 2024 (≤ 2 epochs each) | 62 |
| cross-fit fold models (≈ 1 full-data model, ≤ 2 epochs) | 31 |
| cross-fit generation, ≈ 20.5 k chunks | 34 |
| stage-1 predictions on validation + test (16 911 chunks) × 3 seeds | 84 |
| stage-2 training: 3 epochs × (320 steps × 2.14 s + validation) × 3 seeds | 112 |
| generation tuning: 8 × 40 docs | 21 |
| stage-2 predictions on validation + test (330 docs) × 3 seeds | 66 |
| model loads and other overhead (~45 subprocesses) | 15 |
| **Total** | **≈ 497 min ≈ 8.3 h** |

The total is an upper bound if the GPU is less loaded than during measurement, and about 7.5 h if 1 epoch is chosen.

### `scripts/26_mlongt5_full.py` — target ≤ ~14 GPU-hours
Generation dominates: about 23 s per document at beams 2 and 1.5–2 k tokens, or 2.1 h per seed for validation + test.
Shrinks:
* **Epochs grid {1, 2}** instead of {3, 5}. The lr grid stays {5e-4, 1e-3}.
* Training uses a fixed seeded share of train documents: **50 % at 8 192**, **30 % at 16 384**.
* Batch 1 × accumulation 8 is unchanged.

Projection at **8 192** (expected: a 16 k step only fits when nothing else holds more than ~4 GB of VRAM). One epoch = 639 docs × 2.8 s + validation (100 docs) ≈ 31 min.

| Step | Minutes |
|---|---|
| probe | ≤ 10 |
| tuning: 2 lr × 2 epochs | 124 |
| tuning generation: 4 × 40 docs × 22.7 s, plus the budget-mode run | 76 |
| retraining, seeds 13 and 2024 (≤ 2 epochs each) | 124 |
| final generation: 3 seeds × 330 docs × 22.7 s | 375 |
| overhead | 15 |
| **Total** | **≈ 724 min ≈ 12.1 h** |

Projection at **16 384** (if the probe passes, assuming ≈ 5.5 s/step and ≈ 25 s per generated document). One epoch = 383 docs × 5.5 s + validation ≈ 40 min.

| Step | Minutes |
|---|---|
| tuning | 160 |
| retraining, 2 seeds | 160 |
| generation | 497 |
| probe and overhead | 25 |
| **Total** | **≈ 14.0 h** |

## Deviations from SPEC / brief (also in `tuning.json` / `config.json`)
1. **Alignment.** Threshold 0.40 instead of 0.15, plus the IDF tie-break and unresolved ties left unaligned.
2. **Target lengths** follow the orchestrator override:
   * ruT5 stage 2 targets 2 048 tokens, `max_new = min(2048, round(2.0 × budget))`;
   * mLongT5 targets 2 048 tokens, `max_new = min(2048, round(2.4 × budget))`.
3. **Grids and epochs shrunk** for the time budget (see above):
   * ruT5 stage-1 25 % row subsample, stage-1 epochs {1, 2}, stage-2 3 epochs, cross-fit shared across seeds;
   * mLongT5 epochs {1, 2} and a 50 % (8 k) or 30 % (16 k) document subsample.
4. **Stage-1 decoding is fixed.** Greedy with `no_repeat_ngram_size` 3, both in tuning and in the final runs. The beams / no-repeat-n-gram / budget grid applies to stage 2 only, because beams 4 over about 17 k chunks per seed would not fit the budget.
5. **Learning-rate schedule:** constant after warm-up (the SPEC names none). This enables the one-run-per-lr epochs grid.
6. **Source words for the budget** are summed over the cached per-sentence lemma lists. This is the same razdel word unit per sentence, used to avoid re-tokenising multi-MB sources.
7. **mLongT5 tokenizer** is not the mT5 one; coverage figures above are computed with the real tokenizer.
8. **Budget-mode choice for mLongT5** is made on the chosen (lr, epochs) checkpoint only.

## Smoke tests run (all passed; ROUGE numbers only prove the pipeline runs)
* **Stage-1 data, 20 train + 20 validation docs:** 439 train rows (1 088 / 1 404 sentences aligned, 31 `[пропуск]` rows). 3 aligned examples were printed and checked (bylina *Дюк Степанович*, chunks 3–5).
* **Stage-1 training:** 30 steps, batch 2, gradient checkpointing, 2.3 GB peak, ~0.57 s/step under contention; validation loss 5.96.
* **Stage-1 prediction, 20 validation docs:** 952 chunks in 38 s (64 new tokens); stage-1 concatenation lemma ROUGE-1/2/L = 3.91 / 0.02 / 3.90.
* **Cross-fit prefix mode:** train fold 0, 8 docs.
* **Stage-2 data + training:** 30 steps, 3.1 GB.
* **Stage-2 prediction, 20 validation docs:** beams 2, lemma ROUGE-1/2/L/Lsum = 20.28 / 1.97 / 12.08 / 20.09.
* **Full `25_rut5_summn_full.py`:** `--limit 6 --max-steps 10 --seeds 42,13` covered all steps including generation tuning; a re-run resumed by skipping all 17 steps. Final stage-2 validation lemma R1/R2/RL = 4.53 / 0.47 / 4.19; stage-1 concatenation = 19.92 / 2.18 / 13.27.
* **Full `26_mlongt5_full.py`:** `--src-len 2048 --tgt-len 256 --limit 6 --max-steps 4 --seeds 42,13` covered all steps; validation lemma R1/R2/RL = 4.39 / 0.88 / 3.32. The `--src-len auto` fallback path was tested with a forced probe timeout and selected 8 192.
* **mLongT5 load + full training steps at 16 384 / 2 048:** completed (numbers in the table above; contended).
* **Trainer resume:** a stage-1 training run was killed by `timeout` after epoch 2 of 4; the re-run resumed from `last/` after epoch 2 and finished.

## Not tested / open
* Neither full driver has run. Real stage-1 output lengths, skip rates and stage-2 behaviour are unknown, and so are the long-output quality of mLongT5 after fine-tuning (decoder break) and the real generation lengths.
* The clean, uncontended 16 k step time is unknown, so the auto probe decides at run time.
* `--pure-bf16` and the AdamW option are untested.
