# Paper plan (English): problem → insight → method → evidence → limitations

Target: a full paper in English. This document fixes the narrative, the claims, and the evidence
each claim needs. Numbers are from the v6 dataset and the runs in this repository; anything not yet
measured is marked **pending**.

## Working titles

1. *What Book Summarizers Miss: A Diagnostic Study of Russian Literary Summarization*
2. *Selection Without a Story: Why Extractive and Abstractive Baselines Fail on Book-Length
   Russian Fiction, and What to Add*
3. *Beyond Local Salience: Structure- and Character-Aware Selection for Russian Book Summarization*

Title 1 is the safest: the diagnostic study is complete, the method is partly validated.

## Abstract (draft)

Book-length summarization is usually evaluated with lexical overlap against a human synopsis, and
systems are compared on aggregate scores. We show that this comparison hides a structural failure.
On a leakage-controlled corpus of 1,389 Russian literary works with Briefly.ru synopses, the strongest
non-oracle baseline (a learned hierarchical extractor, HierExt) reaches ROUGE-2 F 9.06 against an
extractive oracle ceiling of 27.39, recovers only 12.0 % of the gap between random selection and that
ceiling, and ranks documents almost exactly like random selection (ρ = 0.85) rather than like the
oracle (ρ = 0.47). Slice analysis locates the failure: performance depends on the compression ratio
(5.65 → 17.84 from the first to the fourth quartile) while the ceiling barely moves (25.51 → 29.12);
reference names below rank 30 are missed in 54.3 % of cases, rising from 2.0 % on short texts to
37.9 % on books over 100k words; the final 10 % of long books contributes 5–6 % of selected sentences
against 11–13 % for the oracle. We trace these to one missing capability: baselines score sentences
locally, inside 512-sentence windows, with no representation of which events and characters matter for
the whole book. We formalise the requirement as three inductive biases (chapter hierarchy, character
graph, chronological plan) and test them as minimal interventions: book-level features restore the
reference chronology profile (finale share in the lowest compression quartile 5.0 % → 11.1 %, against
12.2 % in the references) without a significant change in ROUGE, a post-hoc finale quota hurts, and
semantic labels improve the training objective while lowering ROUGE — lexical metrics reward verbatim
overlap, not the generalisation the task needs. A ranking objective over hard negatives combined with
removing the trigram de-duplication raises ROUGE-2 F to 9.19 ± 0.06 against 9.08 ± 0.11 (+0.10,
p = 0.034, five seeds per system, matched budget) on test and to 11.29 against 11.11 on validation
(+0.18, p = 0.094), while ROUGE-L, BERTScore and character coverage stay within noise. We release the
dataset, the diagnostic protocol, and all slice tables.

## Contributions (as claims, not as modules)

1. **A diagnostic protocol** that separates what a summarizer can reach from what it selects: an
   extractive oracle ceiling, an unreachability decomposition of reference sentences, and slices by
   compression, length, chapter structure, translation, orthography, name rank and position in the book.
2. **A mechanistic account of baseline failure** on Russian book-length fiction, with numbers for
   each mechanism (local scoring, no character memory, no plan, no rewrite layer).
3. **A minimal intervention with a measured, statistically significant gain** (ranking objective over
   hard negatives + removal of trigram de-duplication: +0.10 ROUGE-2, p = 0.034 on test with five
   seeds per system and a matched budget; +0.18 on validation, p = 0.094), reported together with the
   negative results that locate where lexical metrics and the task disagree.
4. **A dataset and reference audit**: 1,389 pairs, grouped splits, 212 verse pairs removed, 49 sources
   orthographically normalised, and an automated check of reference support by the source.

## The insight (the paragraph reviewers will read first)

The failure is not capacity. HierExt sees every sentence of every book (100 % input coverage), is
stable across seeds (SD 0.13), and covers central characters better than the reference itself
(92.4 % of top-5 names against 73.0 %). It fails because it answers the wrong question: it asks
"which sentence looks like a summary sentence here", not "which events and characters does this book
need". Three measurements make this concrete: (i) it recovers 12.0 % of the random→oracle gap and
correlates with random selection, so its ranking carries almost no book-level signal; (ii) it selects
sentences whose linguistic profile matches the source (75.4 % past-tense verbs against 56.2 % in the
reference, 16.8 % first/second person against 5.8 %), because the training labels are oracle
sentences, not synopsis sentences; (iii) 30.3 % of reference sentences are unreachable by extraction
at all, 76.6 % of them because the synopsis paraphrases or introduces new lexicon. A system that
selects well but cannot rewrite is bounded; a system that rewrites without book-level selection is
what ruT5 is, and it collapses (82.1 % of chunks skipped, 58.9 % foreign names).

## Structure

### 1. Introduction (1.5 pages)
- The task and why Russian fiction is a hard case: name variation, reported speech, dream/reality,
  chronology (cite the review's §3).
- The gap: one Russian literary dataset (RuBookSum), no diagnostic protocol, no reference audit.
- The insight paragraph above, abbreviated to 200 words.
- Contributions, in the order above.

### 2. Dataset and reference audit (2 pages)
- Construction: 1,738 candidate pairs → 1,608 accepted → 1,389 after removal of verse (212),
  non-Russian source (1), split leaks (4); train 1,100 / validation 154 / test 135; grouped by work.
- Reference support check: 30.3 % of reference sentences unreachable by extraction; proper-name
  support; the RuBookSum comparison (25.2 % of its synopses mention a name absent from the book).
- Table: dataset properties (length distribution, CR, chapters, translation share).

### 3. Diagnostic protocol (2.5 pages)
- Oracle ceiling and its variants (ratio budget, reference-length budget).
- Unreachability decomposition: paraphrase 39.9 %, new lexicon 36.7 %, diffuse bigrams 19.3 %,
  meta-statements 4.1 %; a 3-sentence window recovers only 9.8 %.
- Slices: compression quartiles, length bins, chapter presence, translation, orthography, first
  person, dialogue, name rank, position in book, indicative mode.
- Statistics: ε² ranking of slices, OLS, paired bootstrap over documents.
- Table: slice effects (compression 0.535, length 0.446, names 0.325, chapters 0.151, translation 0.136).

### 4. What baselines do and why they fail (3 pages)
- Systems: Lead, Random, TextRank, LexRank, HierExt, ruT5 SummN, mLongT5; same budget, three seeds
  where stochastic; tuning on validation only.
- Results table (test): R2 9.06 / 7.83 / 7.78 / 6.77 / 6.43 / 4.89 / 3.11; oracle 27.39.
- Mechanism 1: local scoring without book-level signal (ρ with random 0.85; 12.0 % of the gap).
- Mechanism 2: no character memory (name miss 2.0 % → 37.9 %; rank > 30 54.3 %; oracle flat).
- Mechanism 3: no plan, no finale (5–6 % selection in the last decile; indicative cost 17 % vs 29 %).
- Mechanism 4: no rewrite layer (30.3 % unreachable; ruT5's collapse as the counter-example).
- Figure: selection density over book position, HierExt vs oracle, by length bin.

### 5. Method: structure- and character-aware selection (3 pages)
- Requirement table: each inductive bias tied to a measurement (chapter hierarchy → 97.9 % of long
  books have headings; chronology → ρ = 0.70; character graph → 62 nodes on long books; length →
  ρ(src, ref) = 0.84; rewrite → 30.3 % unreachable).
- Components, each stated as a falsifiable intervention:
  C1 character-coverage selection (tested), C2 event-chain centrality (**pending**),
  C3 chapter budget with finale quota (**pending**), C4 length predictor (**pending**),
  C5 extract-then-rewrite with name copying (**pending**).
- For C1: exact rule, the one hyperparameter, the tuning budget, and the reproduction check
  (μ = 0 reproduces the baseline: Δ R2 = 0.02, mean per-document symmetric difference 0.71
  sentences, max 6, from bf16 non-determinism in rescoring).

### 6. Experiments (3 pages)
- Matched budgets (words, tokens, wall time, calls), same checkpoint family, same tuning budget.
- Seeds 13/42/2024, paired bootstrap, SD.
- Ablations: C1 on/off, dose-response, peripheral-only variant.
- Results: C1 moves character coverage +5.9 pp and periphery miss −6.5 pp on test, at −0.20 R2
  (p = 0.001); the peripheral-only variant moves −4.2 pp at −0.13 R2. Neither improves ROUGE.
- C2 (book-level features in the scorer: character centrality, chapter span, local-character flag,
  chapter index): test R2 9.04 ± 0.03 vs 9.06 ± 0.13, Δ −0.015, p = 0.772; the finale share rises
  from 5.0 % to 11.1 % in the lowest compression quartile, against 12.2 % in the references, and
  rises in every quartile (11.9 → 16.9, 19.3 → 23.1). The predicted mechanism is confirmed; the
  headline metric is blind to it.
- C3 (finale quota in selection): monotone loss on validation (11.17 → 10.80 → 10.59 → 10.43 for
  quotas 0/0.1/0.15/0.2, same for a 25 % finale window); rejected without touching test.
- Accepted component (ranking objective over hard negatives + selection without the trigram block):
  five seeds per system, matched budget (891 vs 887 words). Test ROUGE-2 F 9.19 ± 0.06 vs 9.08 ± 0.11,
  Δ +0.10, p = 0.034; validation 11.29 ± 0.08 vs 11.11 ± 0.13, Δ +0.18, p = 0.094. The variant is
  higher on 4 of 5 test seeds and on all 5 validation seeds (one test seed regresses, 9.10 vs 9.20).
  Ablations: no-block alone +0.06 (p = 0.314), rank loss alone +0.05 on test; only the combination is
  significant. ROUGE-L, BERTScore, character coverage and coherence stay within noise; density rises
  from 45.2 to 62.8 because the summary stays closer to the source.
- Rejected: semantic labels (BCE −0.07, ROUGE-2 −1.4) and extract-then-rewrite (10.35 and 10.08 vs
  11.07 on validation; novel 4-gram 37–43 % vs 17.9).
- Interpretation: the metric and the task disagree; structure must be learned, not imposed post hoc;
  the only significant lexical gain comes from better ordering, not from generalisation.

### 7. Error analysis after the intervention (1.5 pages)
- Same slices as §3, before/after, so the reader can see whether the claimed cause moved.
- Figure 1 (`results/figures/fig1_positions_test.png`): mean selected position 0.465 baseline,
  0.468 variant, 0.473 reference; finale share (last 10 %) 15.1 / 16.2 / 12.7. The gain does not come
  from chronology — the no-block rule slightly overshoots at the end of the book.
- Figure 2 (`fig2_name_miss_test.png`): reference-name miss by rank 8.8/15.7/33.5/59.1 (baseline) vs
  8.5/16.4/34.0/60.1 (variant) for ranks 1–3, 4–10, 11–30, >30. Character coverage is unchanged: the
  gain is not a character effect.
- Figure 3 (`fig3_compression_test.png`): ROUGE-2 by compression quartile, 12.6/8.3/7.7/5.8 baseline vs
  13.2/8.0/7.8/5.9 variant, oracle 29.1/28.9/26.8/25.5. The gain sits in the least-compressed quartile
  (+0.57) and the most-compressed one (+0.11), not in the middle.
- Case study: one book where coverage rose and ROUGE fell, with the selected sentences shown.

### 8. Limitations and threats to validity (1 page)
- 135 test documents; slices with n < 10 are descriptive only.
- The reference audit is automated, not human; RuBookSum's own references are unverified.
- Extraction ceiling is measured against lemma ROUGE-2, which favours extractive systems.
- One language, one source of synopses (Briefly.ru), one genre family (fiction, plays, essays).
- No LLM baselines in this paper: numbers from the literature are on different datasets and metrics.
- The coverage intervention shows a trade-off, not a win; the accepted component gives a small but
  significant gain (+0.10 ROUGE-2, p = 0.034) that does not extend to ROUGE-L, BERTScore or coverage.

### 9. Related work (1.5 pages) — placed as section 2 in the draft
In the compiled draft (`paper/main.tex`) this section sits right after the introduction, because the
contribution is a gap: a reviewer must see what is missing before reading the diagnostic. The plan
numbering below is kept for reference only.
- Russian resources; hierarchical and LLM book summarization; planning and entity-driven methods;
  faithfulness and coherence evaluation; narrative event chains and entity grid as unused mechanisms.

## Claims → evidence matrix

| Claim | Evidence required | Where | Status |
|---|---|---|---|
| Baselines recover little of the attainable gap | oracle vs random vs HierExt, per-document ρ | §4, `H3_base_candidates.csv` | done |
| Failure scales with compression, not length | quartile table, OLS with compression | §3, `A2_compression_quartiles.csv` | done |
| Character periphery is lost with length | name miss by rank and length, oracle control | §4, `D2`, `D3` | done |
| Finale is under-selected | position deciles, indicative-mode cost | §4, `C1`, `C2`, `I2` | done |
| 30 % of references are unreachable | decomposition, 3-sentence window test | §3, `B2`, `B6` | done |
| A coverage constraint moves the targeted slice | before/after on validation and test, 3 seeds | §6, `coverage_slices_*.json` | done |
| The move costs lexical score | paired bootstrap, p = 0.001 | §6, `summary_test.csv` | done |
| Book-level features restore the reference chronology profile | finale share by compression quartile, before/after, 3 seeds | §6, `A2_compression_quartiles.csv` | done (5.0 → 11.1 % in Q1 at Δ R2 = −0.015, p = 0.772) |
| A post-hoc finale quota does not help | 2 × 4 validation grid, monotone loss | §6, `tuning_validation_plan.json` | done (rejected) |
| Ranking objective + no de-duplication raises ROUGE-2 | ablations, five seeds per system, both splits, paired bootstrap | §6, `summary_test.csv`, `summary_validation.csv` | done (+0.10, p = 0.034 test; +0.18, p = 0.094 validation) |
| Semantic labels improve the objective but lower ROUGE | threshold grid, BCE vs ROUGE | §6 | done (rejected, metric–task gap) |
| Rewriting reduces unreachable content | C5, unreachability after rewrite | §6 | done (rejected: 10.35 vs 11.07 on validation) |

## What must be run before submission

1. C2 (book-level features): done — 3 seeds, test R2 9.04 ± 0.03 (Δ −0.015, p = 0.772), finale share
   in Q1 5.0 → 11.1 % vs 12.2 % in references.
2. C3 (finale quota): done — rejected on validation (monotone loss, 11.17 → 10.43).
3. Accepted component (ranking objective + no de-duplication): done — five seeds per system, both
   splits, ablations, p = 0.034 / 0.094.
4. Figures: done — `scripts/33_figures.py` writes fig1–fig3 and `figure_numbers_test.json`; the
   numbers are in §7 above.
5. Human check: package ready — `scripts/34_human_sample.py` produced
   `results/human_check/human_check_test.csv` (30 documents, stratified by length, blind A/B) and
   `sheet_test.md` (rubric). Filling the sheet is the only manual step left.
6. Final formatting: TACL style file `tacl2021v1-submission-formatting-instructions.pdf`
   (C:\Users\Azim\Desktop\брифли\), applied after all experiments are frozen.

## Writing rules for this paper

- Every number in the abstract must appear in a table with its slice and seed count.
- Negative results stay in: the coverage intervention is reported with its cost, because it
  demonstrates the metric–task gap that motivates the rest.
- No architecture diagram before the diagnostic section. The reader must see the failure first.
- Limitations are stated with the measurement that bounds them, not as generic caveats.
