# ext_hierext: HierExt, a learned extractive baseline

HierExt is BertSumExt adapted to books: a frozen sentence encoder, then a small Transformer that reads windows of consecutive sentence vectors. Code: `src/brifly/hierext.py`, `scripts/15_train_hierext.py` (train), `scripts/16_predict_hierext.py` (predict), `scripts/17_hierext_full.py` (the full resumable protocol).

**Sentence vectors.** Sentences come from `data.doc_sentences`, so their indices match every other baseline. Each sentence is encoded by `intfloat/multilingual-e5-base` with the prefix `query: `, cut to 128 tokens, mean-pooled over the last hidden layer and L2-normalised. The encoder runs in fp16 with batch 256. Vectors are cached as float16 in `cache/e5_sentences/<split>/<id>.npy`, and per-document counts (sentences, truncated sentences, seconds) go to `_stats.jsonl`. No sentence cap was needed, so every sentence of every split is embedded.

**Labels.** Labels come from the greedy extractive oracle used by `ext_oracle`, which is agent B's `extractive.greedy_oracle`. It maximises exact lemma ROUGE-2 F, counting the cross-sentence bigrams of the source-order concatenation. Its budget is the reference word count, and it stops at the first sentence that would exceed 1.2 × that budget. The selected sentences are the positives. Labels are cached in `cache/oracle_labels/<split>/<id>.json` for train and validation only: test labels are never built. A vectorised fallback oracle in `hierext.py` would run only if B's module failed to import; it was not used.

**Model.** Inputs are windows of W consecutive sentence vectors. Each vector goes through LayerNorm, which brings unit-norm e5 vectors to the scale of the position signals. Two signals are then added: a sinusoidal position within the window, and a learned embedding of the relative document position (10 bins, `floor(10·i/n)`). Next come a 2-layer `nn.TransformerEncoder` (d 768, 8 heads, ff 2048, dropout 0.1, post-norm, padding mask) and a linear layer giving one logit per sentence. The loss is BCE with `pos_weight` = #neg/#pos over all train sentences. Training uses AdamW (weight decay 0.01) with 5 % linear warm-up and linear decay over the maximum number of epochs, batches of 32 windows, bf16 autocast and gradient clipping at 1.0. Each epoch re-tiles every training document into windows from a random offset. Training stops early on validation BCE (patience 2), and the checkpoint is the epoch with the lowest validation BCE.

**Inference and selection.** Every sentence of the document is scored with sliding windows of size W and stride W/2, and the probabilities of overlapping windows are averaged. Every sentence is scored, so nothing is truncated at the document level and input coverage is 100 %. Sentences are then taken in descending score. A sentence that shares a lemma trigram with an already selected sentence is skipped. Selection stops at the SPEC §3 budget (`data.length_budget`, ratio or fixed mode), or at the first sentence that would exceed the budget by more than 20 %. One exception: while nothing is selected yet, an over-long sentence is skipped rather than ending the summary empty, which matches agent B's `fill`. The output keeps source order and stores `sentence_indices`.

**Tuning.** The grid is lr ∈ {1e-4, 3e-4} × max epochs ∈ {5, 10} × W ∈ {256, 512}, trained with seed 42. Each model is scored on validation with budget mode ∈ {ratio, fixed}. The selection criterion is lemma ROUGE-2 F (`rouge_ru.rouge`), with lemma ROUGE-L as the tie-break. The winner is retrained with seeds 13, 42 and 2024 and predicts validation and test. All scores are in `runs/ext_hierext/tuning.json`.

**Chosen configuration.** The winner is lr 3e-4, max 10 epochs, W 512, budget mode `fixed` (900 words). It reached validation lemma R2 10.60 and RL 19.27 with seed 42; its best epoch by validation BCE was 10 for all three seeds. The whole grid is flat: R2 ranges from 10.02 to 10.60 with the fixed budget and from 8.03 to 8.58 with the ratio budget. The budget mode matters far more than lr, epochs or window size.

**Results** (lemma F ×100, mean ± SD over seeds 13, 42 and 2024):

| split | R1 | R2 | RL |
|---|---|---|---|
| validation | 41.00 ± 0.08 | 10.63 ± 0.03 | 19.33 ± 0.06 |
| test | 40.82 ± 0.04 | 8.78 ± 0.02 | 17.18 ± 0.05 |

For comparison, on test with the same scorer: TextRank R2 7.37, LexRank 7.42, Lead 6.44, Random (seed 42) 6.20, and the oracle 25.98.

**Label statistics.** On train, the mean share of positive sentences per document is 7.4 % (median 4.9 %), and the pooled share is 2.3 %, which gives `pos_weight` 41.97. Validation: mean 9.9 %, pooled 2.7 %.

**Embedding cost.** Train has 3.98 M sentences and took 17.5 min at about 3.8 k sentences/s while the GPU was shared. Throughput on an idle GPU is about 9.8 k sentences/s. 0.4 % of sentences were cut to 128 tokens.

## Индикативные варианты

`ext_hierext_ind` — индикативный (без спойлеров) вариант HierExt. Он берёт три финальных
чекпойнта `ext_hierext` (seed 13, 42, 2024; `runs/ext_hierext/checkpoints/<config>_seed<K>.pt`,
где `<config>` — `chosen` из `runs/ext_hierext/tuning.json`) и выбранный там режим бюджета.
Оценки предложений те же. Перед отбором по убыванию оценки допустимы только предложения с
индексом i < 0,5 × n (`hierext.select_sentences(..., indicative_frac=0.5)`; маска
`extractive.eligible`, общая с неконтролируемыми методами, см. docs/EXTRACTIVE.md).
Трёхграммная блокировка, бюджет, правило 20 % и порядок источника не меняются. Ничего не
переобучается и не подбирается заново: настройки наследуются от `ext_hierext`.

Запуск после основного `python scripts/17_hierext_full.py` (стадии по умолчанию прежние:
`embed,labels,tune,final,report`; стадия `indicative` в них не входит):

```
python scripts/17_hierext_full.py --stages indicative
# -> runs/ext_hierext_ind/{validation,test}/seed{13,42,2024}/ и runs/ext_hierext_ind/scores.json (лемм. ROUGE)
```

Стадия читает `tuning.json` и чекпойнты с диска. Если их нет, она завершается с ошибкой и
ничего не обучает. Готовые прогоны пропускает, так что команду можно повторять. Доля задаётся
`--indicative-frac` (по умолчанию 0.5), выходная папка — `--ind-root` (по умолчанию соседняя
`<root>_ind`). Один прогон вручную:

```
python scripts/16_predict_hierext.py --from-run runs/ext_hierext/test/seed42 --split test --indicative 0.5
# чекпойнт и режим бюджета берутся из config.json родительского прогона -> runs/ext_hierext_ind/test/seed42
```

Затем `python scripts/90_evaluate.py --run runs/ext_hierext_ind/<split>/seed<K>` для шести прогонов.
`config.json` хранит `indicative_frac`, блок `indicative`, `parent_run` и `tuning_choice`.
