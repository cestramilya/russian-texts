# Бейзлайны саммаризации русской художественной литературы (датасет Briefly v5)

Папка с кодом для статьи: прогон базовых методов из лит. обзора
(*A Review of Automatic Summarization of Fiction in Russian*) на датасете
`датасет_саммаризатора_2026-11-04_v5` (1278 / 176 / 154 пар, разбиение по произведениям),
подбор гиперпараметров на validation, несколько сидов, метрики обзора.

Полная спецификация: `docs/SPEC.md`. Описание метрик: `docs/METRICS.md`.
Описание методов: `docs/EXTRACTIVE.md`, `docs/HIEREXT.md`, `docs/SEQ2SEQ.md`, `docs/LLM.md`.
Анализ ошибок и выбор основы: `docs/ERROR_ANALYSIS.md`. Пробел, литературная таблица и
предлагаемая архитектура: `docs/GAP_AND_PROPOSAL.md`. План статьи на английском:
`docs/PAPER_PLAN_EN.md`.

## Структура

```
baselines/
  docs/SPEC.md            спецификация (обязательна для всех скриптов)
  src/brifly/             общий код: data.py (данные, токены, леммы, бюджет длины),
                          rouge_ru.py (ROUGE surface/lemma), metrics.py, extractive.py,
                          hierext.py, seq2seq_data.py, llm.py
  scripts/                00_token_stats, 10_run_extractive, 11_tune_extractive,
                          13_run_indicative_all (индикативные варианты),
                          15–17 HierExt, 20–26 seq2seq, 30–31 LLM, 90_evaluate,
                          91_reference_stats, 95_aggregate, run_queue.py
  configs/                промпты, конфиги seq2seq
  runs/<exp>/<split>/seed<k>/   predictions.jsonl, config.json, metrics.json, log.txt
  runs/queue.txt          очередь GPU-задач (одна команда на строку; run_queue.py выполняет по очереди)
  results/                token_stats.json, reference_stats_*.json, summary_*.csv/.md, all_rows.csv
  cache/                  кэш предложений, лемм, эмбеддингов, arrow-датасетов
```

## Запуск

```powershell
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONPATH="src"
python scripts/10_run_extractive.py --method textrank --split test
python scripts/90_evaluate.py --run runs/ext_textrank/test/seed0
python scripts/95_aggregate.py --against ext_lead
python scripts/13_run_indicative_all.py         # индикативные ext_*_ind (после 11_tune_extractive)
python scripts/17_hierext_full.py --stages indicative   # ext_hierext_ind (после основного 17_hierext_full)
python scripts/run_queue.py            # выполняет runs/queue.txt последовательно
```

## Эксперименты (id папок в `runs/`)

| id | семейство (таблица 3 обзора) | модель |
|---|---|---|
| ext_lead, ext_random | базовые отсечки | — |
| ext_textrank, ext_lexrank | графовая экстракция | TF-IDF лемм, PageRank / degree centrality |
| ext_oracle, ext_oracle_reflen | верхняя граница экстракции | жадный оракул по ROUGE-2 (леммы) |
| ext_hierext | обучаемая экстракция (BertSumExt для книг) | multilingual-e5-base + Transformer над предложениями |
| ext_lead_ind, ext_random_ind, ext_textrank_ind, ext_lexrank_ind | индикативное реферирование (без спойлеров) | родительский метод и его настройки; отбор только из первой половины предложений источника |
| ext_oracle_ind | индикативное реферирование (без спойлеров), верхняя граница | жадный оракул (бюджет ratio) по первой половине источника |
| ext_hierext_ind | индикативное реферирование (без спойлеров) | чекпойнты и бюджет ext_hierext; отбор только из первой половины |
| abs_rut5_summn(_stage1) | иерархическое сжатие (SummN, 2 стадии) | ai-forever/ruT5-base |
| abs_mlongt5 | прямой длинный контекст (16k) | agemagician/mlong-t5-tglobal-base |
| llm_qwen7b_hier | иерархическое слияние (BooookScore / RuBookSum) | Qwen2.5-7B-Instruct |
| llm_qwen7b_trunc32k | прямой контекст с усечением | Qwen2.5-7B-Instruct |
| llm_qwen7b_title_only, llm_qwen7b_lead2k | контроль контаминации (gap 4 обзора) | Qwen2.5-7B-Instruct |

Индикативные варианты (`*_ind`): docs/EXTRACTIVE.md и docs/HIEREXT.md, раздел «Индикативные варианты»;
их оценивают по `R2 lem 1st-half`, `Char. cov. %` и `Res. leak %` (docs/METRICS.md, п. 10–12).

Сиды: 13, 42, 2024 для всех стохастических систем. Бюджет длины: `clip(0.081 × слов источника, 150, 1500)` слов
или фиксированные 900 слов (режим подбирается на validation).
