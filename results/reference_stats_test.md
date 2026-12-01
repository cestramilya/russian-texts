# Reference summaries, test split (n = 135)

Reference-free measures of the reference summaries against their sources (docs/SPEC.md §4 items 4-9, 11; definitions in docs/METRICS.md).

| Measure | Median [Q1–Q3] | Mean |
|---|---|---|
| Words in summary | 805 [552–1330] | 929 |
| Words in source | 11505 [3442–44664] | 33450 |
| Compression ratio CR = words(src)/words(sum) | 13.3 [6.05–38.0] | 28.7 |
| Novel lemma unigrams, % | 12.0 [7.64–17.6] | 12.9 |
| Novel lemma bigrams, % | 63.9 [57.9–69.6] | 62.9 |
| Novel lemma trigrams, % | 86.2 [80.1–90.7] | 84.3 |
| Novel lemma 4-grams, % | 91.1 [86.3–96.5] | 89.6 |
| Fragment coverage (0-1) | 0.880 [0.824–0.924] | 0.871 |
| Fragment density | 2.68 [1.83–3.86] | 3.32 |
| JSD source vs summary unigrams (bits) | 0.434 [0.385–0.472] | 0.432 |
| Proper-name lemmas per summary | 10 [4–20] | 13 |
| Absent names, lenient, % of names | 10.0 [0.00–17.9] | 14.7 |
| Absent names, strict, % of names | 0.00 [0.00–5.88] | 6.80 |
| Summaries with >= 1 absent name, lenient, % | — | 65.9 |
| Summaries with >= 1 absent name, strict, % | — | 34.8 |
| Coherence: mean adjacent cosine (e5, adapted) | 0.827 [0.821–0.832] | 0.827 |
| Coherence CV (adapted) | 0.036 [0.033–0.040] | 0.037 |
| Sentences aligned to last 10 % of source, % | 11.5 [7.56–16.5] | 12.5 |

Absent-name shares are averaged over summaries that contain at least one proper name (n = 131).
