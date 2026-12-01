# Reference summaries, validation split (n = 154)

Reference-free measures of the reference summaries against their sources (docs/SPEC.md §4 items 4-9, 11; definitions in docs/METRICS.md).

| Measure | Median [Q1–Q3] | Mean |
|---|---|---|
| Words in summary | 796 [326–1273] | 887 |
| Words in source | 7826 [1400–38480] | 30160 |
| Compression ratio CR = words(src)/words(sum) | 10.7 [3.52–31.6] | 24.6 |
| Novel lemma unigrams, % | 13.9 [8.06–22.4] | 15.6 |
| Novel lemma bigrams, % | 66.3 [58.1–72.9] | 64.5 |
| Novel lemma trigrams, % | 86.0 [79.8–91.3] | 83.8 |
| Novel lemma 4-grams, % | 91.1 [85.0–96.3] | 88.6 |
| Fragment coverage (0-1) | 0.861 [0.776–0.919] | 0.844 |
| Fragment density | 2.79 [1.77–4.18] | 3.82 |
| JSD source vs summary unigrams (bits) | 0.431 [0.385–0.479] | 0.429 |
| Proper-name lemmas per summary | 8 [4–16] | 12 |
| Absent names, lenient, % of names | 10.3 [0.00–25.0] | 15.6 |
| Absent names, strict, % of names | 0.00 [0.00–12.0] | 8.58 |
| Summaries with >= 1 absent name, lenient, % | — | 61.7 |
| Summaries with >= 1 absent name, strict, % | — | 44.2 |
| Coherence: mean adjacent cosine (e5, adapted) | 0.826 [0.821–0.832] | 0.826 |
| Coherence CV (adapted) | 0.036 [0.033–0.039] | 0.036 |
| Sentences aligned to last 10 % of source, % | 11.8 [8.19–15.7] | 12.5 |

Absent-name shares are averaged over summaries that contain at least one proper name (n = 150).
