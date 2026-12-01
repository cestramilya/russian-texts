# Unsupervised extractive baselines (agent B)

Code: `src/brifly/extractive.py` (selectors, runner, scoring helpers),
`scripts/10_run_extractive.py` (one run), `scripts/11_tune_extractive.py` (validation grids).
Runs: `runs/ext_<method>/<split>/seed<k>/` with `predictions.jsonl`, `config.json`, `log.txt`,
`rouge.json` (lemma + surface ROUGE means from `rouge_ru`, written with `--score`) and
`metrics.json` (from `scripts/90_evaluate.py`). Tuning: `runs/ext_<method>/tuning.json`.

## Shared rules

* Sentences and lemmas: `data.doc_sentences` / `data.doc_sentence_lemmas` (disk cache). The
  word count of a sentence is the length of its lemma list (one lemma per `data.words` token).
* Budget: `data.length_budget(data.count_words(source), mode)`; `ratio` = clip(0.081 x words,
  150, 1500), `fixed` = 900, `oracle` = words in the reference (oracle only).
* Filling (SPEC §3): whole sentences in the method's preference order; add while the total is
  below the budget; stop at the first sentence that would push the total above 1.2 x budget.
  Clarification: while nothing is selected yet, an over-long sentence is skipped rather than
  ending the summary empty. Zero-word sentences ("***", "—") are never selected.
* Output: selected sentences in source order, joined by a single space; `sentence_indices`
  stored.

## Methods

| id | Method | Chosen on validation (lemma ROUGE-2 F, tie-break ROUGE-L) |
|---|---|---|
| `ext_lead` | first sentences until the budget | budget `fixed` (900 words). Grid: ratio {0.06, 0.081, 0.10}, fixed |
| `ext_random` | uniformly random permutation (numpy `default_rng(seed)`), filled, then sorted by position | budget `fixed`. Grid: ratio 0.081 / fixed, mean of seeds 13/42/2024 |
| `ext_textrank` | nodes = sentences with >= `min_len` words; TF-IDF vectors; edge weight = cosine, edges below `sim_floor` dropped; PageRank d = 0.85 | `sim_floor` 0.05, `min_len` 6, lemma TF-IDF, budget `fixed`. Grid: floor {0, 0.05, 0.1} x min_len {3, 6} x {lemma, surface} x {ratio, fixed} |
| `ext_lexrank` | same TF-IDF cosine graph (nodes >= 3 words, fixed); degree centrality: continuous = sum of cosines, thresholded = number of neighbours with cosine >= t | continuous, budget `fixed`. Grid: {continuous, 0.1, 0.2} x {ratio, fixed} |
| `ext_oracle` | greedy oracle, ratio budget | not tuned |
| `ext_oracle_reflen` | greedy oracle, budget = reference length | not tuned |

Fixed 900 words won for every method: it gives short sources a much longer summary than the
ratio rule (whose 150-word floor is well below the references of short sources).

### Graph details

* TF-IDF: scikit-learn `TfidfVectorizer` (smooth idf, L2-normalised rows, float32) fitted on
  the document's own sentences (per window when windowed), on lemma lists or on surface
  `data.words` lists. A fixed list of Russian function words (pronouns, prepositions,
  conjunctions, particles, *быть*; surface forms plus their lemmas) is removed first. This is
  not in the SPEC grid. It keeps the graph sparse and stops sentences from being linked
  through *и/в/он*.
* Floor-0 TextRank and continuous LexRank never build the N x N matrix: they use the implicit
  operator W v = X(X^T v) - diag(X X^T) v, which costs O(nnz(X)) per step. Thresholded graphs
  (floor > 0, LexRank t) are built as sparse matrices in blocks of 2 000 rows.
* PageRank: power iteration, tolerance 1e-6 (L1), at most 200 iterations; the mass of dangling
  nodes is spread uniformly. Ties in score are broken by source position.

### Windowing (SPEC §5)

Documents with more than 30 000 sentences are split into windows of 10 000 sentences. Window
starts are 9 500 sentences apart, so neighbouring windows overlap by 500. Each overlap is split
at its midpoint, so every sentence belongs to exactly one window. Each window gets its own
TF-IDF and graph and is ranked on its own. A window's share of the budget is proportional to
the words it owns, and it is filled with the same 20 % rule. No validation or test document
needs windowing (the largest have 16 079 and 20 350 sentences). Four train documents do
(30 979 to 50 695 sentences). `config.json` → `windowing` lists every windowed document.

### Greedy oracle

`greedy_oracle(sentences, lemma_lists, reference, budget_words, *, reference_lemmas=None)`.
At each step it adds the sentence that most increases ROUGE-2 F on lemmas, and it stops when
no sentence improves F or the total reaches the budget. Sentences that would push the total
above 1.2 x budget are skipped. ROUGE-2 is computed by exact incremental bigram counting,
including the bigrams that cross sentence boundaries in the space-joined source-order text
(the bigrams `rouge-score` sees). Candidates are the sentences with at least one internal
bigram that also occurs in the reference. `budget_words="oracle"` uses the reference word count.
Sanity check: on 12 validation documents the incremental F equals `rouge_ru.quick_r2` on the
joined summary to within 6e-17 (requirement: 1e-6). `fast_r2(selected, lemma_lists, ref_lemmas)`
recomputes the score from scratch. Agent C imports this function for HierExt labels.

## Commands

```
python scripts/11_tune_extractive.py --method all
python scripts/10_run_extractive.py --method lead --from-tuning --split test --score
python scripts/10_run_extractive.py --method random --from-tuning --seed 42 --split test --score
python scripts/10_run_extractive.py --method textrank --from-tuning --split test --score
python scripts/10_run_extractive.py --method lexrank --from-tuning --split test --score
python scripts/10_run_extractive.py --method oracle --budget ratio  --split test --score   # ext_oracle
python scripts/10_run_extractive.py --method oracle --budget oracle --split test --score   # ext_oracle_reflen
python scripts/10_run_extractive.py --warm-cache --split train
```

The scripts remove their own directory from `sys.path`, because `scripts/queue.py` would
otherwise shadow the stdlib `queue` module that `multiprocessing` imports.

## Индикативные варианты

Эталоны Briefly — информативные пересказы: они доводят сюжет до развязки. Индикативный
реферат описывает завязку и не раскрывает концовку. Индикативный вариант метода
(`ext_<method>_ind`) отличается от родительского одним правилом: выбирать можно только
предложения источника с индексом i < f × n, где n — число предложений источника. Мы берём
f = 0,5, то есть первые ⌈n/2⌉ предложений. Остальное не меняется: бюджет и правило 20 %,
пропуск слишком длинного предложения, пока ничего не выбрано, вывод в порядке источника,
`sentence_indices`.

* Код: `extractive.indicative_cut(n, f)` (число допустимых предложений, ⌈f·n⌉),
  `extractive.eligible(order, n, f)` (маска на набор или порядок кандидатов),
  `extractive.mask_plan` (то же для оконных планов TextRank/LexRank). Параметр
  `indicative_frac` есть у `lead`, `random_select`, `textrank`, `lexrank`, `greedy_oracle`;
  при `None` (по умолчанию) поведение прежнее.
* TextRank и LexRank: граф и оценки строятся по всему документу, маскируется только отбор.
  Центральность предложения из первой половины учитывает его связи со всей книгой.
* Random: перестановка строится по всем предложениям тем же генератором
  (`default_rng(seed)`), затем недопустимые индексы отбрасываются.
* Oracle: кандидаты — только предложения первой половины, цель — весь эталон.
  `ext_oracle_ind` (бюджет `ratio`, как у `ext_oracle`) — потолок индикативной экстракции.
  С `--budget oracle` получится `ext_oracle_reflen_ind`.
* Окна (> 30 000 предложений): доля бюджета окна считается по словам его допустимых
  предложений; окно целиком во второй половине получает 0. В validation и test таких
  документов нет.
* Настройки наследуются. `--from-tuning` читает `runs/ext_<method>/tuning.json`
  родительского метода: режим бюджета и гиперпараметры те же, отдельного подбора нет
  (подбор ведётся по ROUGE против полного эталона, и маска в него не входит). Если файла
  нет, скрипт сразу завершается с понятной ошибкой. `config.json` хранит `indicative_frac`
  и блок `indicative` (`parent_experiment`, правило, источник настроек), у обычных
  прогонов `indicative_frac: null`. В `meta` каждой строки — `indicative_cut`.
* Оценка: индикативный взгляд дают три столбца `95_aggregate.py` — `R2 lem 1st-half`
  (ROUGE-2 против первой половины эталона), `Char. cov. %` и `Res. leak %`
  (docs/METRICS.md, п. 10–12).

Команды (после `11_tune_extractive.py --method all`):

```
python scripts/13_run_indicative_all.py                # validation + test, --score: lead, random x3, textrank, lexrank, oracle
python scripts/13_run_indicative_all.py --dry-run      # только список команд
python scripts/13_run_indicative_all.py --evaluate     # плюс 90_evaluate.py для каждого прогона
```

То же по одной команде (для `--split validation` и `--split test`):

```
python scripts/10_run_extractive.py --method lead     --from-tuning --indicative 0.5 --split test --score
python scripts/10_run_extractive.py --method random   --from-tuning --indicative 0.5 --seed 13 --split test --score   # и 42, 2024
python scripts/10_run_extractive.py --method textrank --from-tuning --indicative 0.5 --split test --score
python scripts/10_run_extractive.py --method lexrank  --from-tuning --indicative 0.5 --split test --score
python scripts/10_run_extractive.py --method oracle   --budget ratio --indicative 0.5 --split test --score   # ext_oracle_ind
python scripts/90_evaluate.py --run runs/ext_textrank_ind/test/seed0                                        # и т. д.
```
