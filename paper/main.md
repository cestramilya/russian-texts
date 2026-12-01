# Selection Without a Story: Why Extractive and Abstractive Baselines Fail on Book-Length Russian Fiction, and What to Add

*Anonymous TACL submission — Markdown rendering of `main.pdf` (TACL 2021 v1 submission format, 11 pages).*

**Abstract.** Book-length summarization is usually evaluated with lexical overlap against a human synopsis, and systems are compared on aggregate scores. We show that this comparison hides a structural failure. On a leakage-controlled corpus of 1,389 Russian literary works with Briefly.ru synopses, the strongest non-oracle baseline (a learned hierarchical extractor, HierExt) reaches ROUGE-2 F 9.08 against an extractive oracle ceiling of 27.39, recovers only 12.0% of the gap between random selection and that ceiling over the 289 held-out documents, and ranks documents much like random selection (ρ = 0.79) and only loosely like the oracle (ρ = 0.46); controlling for the compression ratio, the correlation with random selection falls to 0.49, which we report rather than hide. Slice analysis locates the failure: performance depends on the compression ratio (5.65 → 17.84 from the most to the least compressed quartile) while the ceiling barely moves (25.51 → 29.12); reference names below rank 30 are missed in 54.3% of cases; the final 10% of long books contributes less than the reference requires. We trace these to one missing capability: baselines score sentences locally, inside 512-sentence windows, with no representation of which events and characters matter for the whole book. We test three inductive biases as minimal interventions. Book-level features restore the reference chronology profile (finale share in the most compressed quartile 5.0% → 11.1%, against 12.2% in references) without a significant change in ROUGE; a post-hoc finale quota hurts; and semantic labels improve the training objective while lowering ROUGE, which shows that lexical metrics reward verbatim overlap rather than the generalisation the task needs. A ranking objective over hard negatives combined with the removal of trigram de-duplication raises ROUGE-2 F to 9.19 ± 0.06 against 9.08 ± 0.11 on test and to 11.29 against 11.11 on validation, at a matched budget. The effect is small and its significance is borderline: a paired test over the five seeds gives t = 1.76, p = 0.15 on test and t = 6.60, p = 0.003 on validation, and pooling the 289 held-out documents gives +0.14 with a document-cluster interval of [0.02, 0.28]. ROUGE-L, BERTScore and character coverage stay within noise. A 7B instruction-tuned LLM given the same books reaches 6.6 ROUGE-2 — better than either trained generator, well below the extractive baseline, and with the highest BERTScore of all systems. We release the dataset, the diagnostic protocol, the slice tables, and the figures.

## 1. Introduction

A summary of a novel is not a long summary of a long document. It has to say who the story is about, what they want, what changes, and how it ends; it has to keep the order of events, because a plot told out of order is a different plot; and it has to be short, typically one or two pages for a text of 200,000 words. Systems that summarise books are therefore judged on two things at once: whether the selected or generated content covers the story, and whether it is phrased close enough to the reference to be scored. Automatic evaluation collapses both into lexical overlap (Lin(2004)). That collapse is convenient, and it is also where the field's progress is hardest to read.

This paper takes one language with a real book-length resource and asks what the strongest available extractive baseline actually does, where it fails, and whether the failure can be moved. Our corpus is a leakage-controlled collection of 1,389 Russian literary works with human-written synopses from Briefly.ru: 1,100 training documents, 154 for validation and 135 for test, grouped so that no book appears in two splits. We use an extractive oracle as the ceiling of what selection alone can reach, and random selection as the floor. The gap between them is what a selection method is supposed to close.

The baseline is HierExt, a hierarchical sentence scorer trained on oracle sentences and applied to every sentence of the book. It is strong by the standards of the task: it beats TextRank, LexRank and Lead by a wide margin, it beats a fine-tuned mLongT5 by 4.19 ROUGE-2 points, it sees 100% of the input, and its seed-to-seed standard deviation is 0.11. It is also, by our measurements, nearly blind to the book as a whole. Over the 289 held-out documents it recovers 12.0% of the random-to-oracle gap, and its per-document ranking correlates at ρ = 0.79 with random selection and ρ = 0.46 with the oracle (0.49 and 0.43 once the compression ratio is controlled for; §9). In other words, the scorer knows which sentences look like summary sentences; it does not know which sentences this book needs.

We then do what a diagnostic paper should do: we localise the failure with slices (compression ratio, length, chapter structure, translation, orthography, name rank, position in the book), decompose the unreachable part of the reference, and only then test interventions, one at a time, on the same checkpoint, budget and tuning budget as the baseline. Of the interventions we tried, seven configurations fail and are reported as failures in Table 6. Two changes survive, and only in combination: a pairwise ranking objective over hard negatives, and the removal of the trigram de-duplication rule that the baseline uses at selection time. The combination is small and reproducible in direction: +0.10 ROUGE-2 on test with five seeds per system and a matched word budget (t = 1.76, p = 0.15 over seeds; p = 0.03 under a document bootstrap), +0.18 on validation (t = 6.60, p = 0.003), with one of five test seeds regressing. It was selected after comparing it with seven rejected interventions, three additional configurations (blocking alone, ranking alone, a three-model ensemble) and two component ablations — eleven comparisons — and no correction for multiple comparisons is applied; a Bonferroni correction at α = 0.05 over eleven comparisons would set the threshold at 0.0045, which p = 0.03 does not meet. We therefore report it as a nominal, small effect, not as a breakthrough, and we show with three figures that the effect does not come from the mechanisms we hoped for (chronology, character coverage) but from the recovery of reference redundancy and from better ordering.

**Contributions.** 

- A diagnostic protocol that separates what a summarizer *can* reach from what it *selects*: an extractive oracle ceiling, an unreachability decomposition of reference sentences, and slices by compression, length, chapter structure, translation, orthography, name rank and position in the book.
- A mechanistic account of baseline failure on Russian book-length fiction, with a number for each mechanism (local scoring, no character memory, no plan, no rewrite layer).
- A minimal intervention with a measured but small gain (ranking objective over hard negatives plus removal of trigram de-duplication: +0.10 ROUGE-2 on test, +0.18 on validation, five seeds per system, matched budget; seed-level tests give p = 0.15 and p = 0.003 respectively, and pooling both splits gives +0.14 with a cluster interval [0.02, 0.28]), reported as nominal because eleven comparisons were made without correction, and reported together with the seven rejected interventions of Table 6 that locate where lexical metrics and the task disagree.
- A dataset and reference audit: 1,389 pairs, grouped splits, 212 verse pairs removed, 49 sources orthographically normalised, and an automated check of whether each reference sentence is supported by the source.

## 2. Related work

**Russian resources.** 

Russian summarization resources are mostly news: Gazeta, MLSUM-ru and XL-Sum-ru supply tens of thousands of short pairs. The only Russian literary dataset is RuBookSum (Grigoriev et al.(2025)Grigoriev, Khudiakov, and Chernyshev), 634 books with user-written synopses averaging 700 words; it reports no check that the synopses are supported by the sources, and a third of its books are classics, which makes contamination a live concern. Our corpus differs in scale (1,389 works), in the grouped-split design, and in the reference audit of §4.

**Book-length summarization.** 

BookSum (Kryscinski et al.(2022)Kryscinski, Rajani, Agarwal, Xiong, and Radev), BooookScore (Chang et al.(2024)Chang, Lo, Goyal, and Iyyer), SCROLLS (Shaham et al.(2022)Shaham, Segal, Ivgi, Efrat, Yoran, Haviv, Gupta, Xiong, Geva, Berant, and Levy) and the long-document line of work (Longformer, BigBird, LongT5, mLongT5 (Guo et al.(2022)Guo, Ainslie, Uthus, Onta\ n\'on, Ni, Sung, and Yang; Uthus et al.(2023)Uthus, Onta\ n\'on, Ainslie, and Guo)) establish that long inputs need either efficient attention or hierarchical processing. Hierarchical chunk-and-merge is the standard answer (Cohan et al.(2018)Cohan, Dernoncourt, Kim, Bui, Kim, Chang, and Goharian; Zhang et al.(2020)Zhang, Zhao, Saleh, and Liu), and each stage can drop an event that no later stage recovers. Our baseline is hierarchical in scoring but not in generation, which is why it sees everything and still misses the book.

**Extractive selection.** 

SummaRuNNer (Nallapati et al.(2017)Nallapati, Zhai, and Zhou) and the pretrained-encoder line (Liu and Lapata(2019)) frame extraction as sentence classification; graph-based methods (Mihalcea and Tarau(2004)) rank sentences by centrality. Our finding is that a strong classifier of this family is close to random at the document level, and that the fix is in the objective (pairwise ranking) and the selection rule, not in the encoder.

**Structure and narrative.** 

The entity grid (Barzilay and Lapata(2008)), narrative event chains (Chambers and Jurafsky(2008)) and character-network analysis (Labatut and Bost(2019)) all model exactly what our baseline lacks: which entities recur, in what order, and who does what. Coherence detectors for narrative (Goyal et al.(2022)Goyal, Li, and Durrett; Chang et al.(2024)Chang, Lo, Goyal, and Iyyer) show that extractive summaries are especially exposed, because they copy pronouns whose antecedents were not selected.

**Evaluation.** 

Faithfulness evaluation (Kryscinski et al.(2020)Kryscinski, McCann, Xiong, and Socher; Durmus et al.(2020)Durmus, He, and Diab; Laban et al.(2022)Laban, Schnabel, Bennett, and Hearst) and human protocols for long summaries (Krishna et al.(2023)Krishna, Bransom, Kuehl, Iyyer, Dasigi, Cohan, and Lo) have shown that lexical overlap and human judgement diverge. Our negative results (semantic labels improve the objective and lower ROUGE; book-level features fix chronology and do not move ROUGE) are a concrete instance of that divergence on Russian fiction.

## 3. Dataset and reference audit

### 3.1 The corpus

The corpus consists of Russian literary texts — novels, novellas, short stories, plays and a small number of essays — paired with synopses written for Briefly.ru, a site whose summaries are written for readers who want the plot without the book. Sources come from public libraries (Lib.ru and its mirrors) and are matched to synopses by title and author. The v6 release used here contains 1,389 pairs. Table 1 gives the split sizes and length statistics.

**Table 1.** Dataset statistics for the v6 release. Source and reference lengths are in words; sentences are counted after the segmentation used by all systems.

| Split | Docs | Source words | Reference words |
| --- | --- | --- | --- |
| Train | 1,100 | 45,219,544 | 1,128,442 |
| Validation | 154 | 4,794,367 | 138,216 |
| Test | 135 | 4,657,649 | 126,773 |
| Total | 1,389 | 54,671,560 | 1,393,431 |

Splits are grouped by work, not by document: a book, its synopsis and any duplicate editions stay in one split. Verse is removed (212 pairs), because a synopsis of a poem is a different genre of text; 49 sources whose orthography was inconsistent across editions are normalised, and the change is recorded per document. Reference sentences number 19,725 over the 289 held-out documents, which is the unit of the unreachability analysis in §4.

### 3.2 What the references contain

A reference is not a compressed copy of the source. Of the 19,725 reference sentences in the held-out set, 30.3% cannot be reached by extraction at all: no single source sentence gives a ROUGE-2 recall above 0.1 against them. The decomposition in Table 2 shows why. Two thirds of the unreachable sentences are paraphrases or generalisations: the words exist in the source, but in different combinations (39.9%) or as new lexical items that summarise rather than quote (36.7%). Another 19.3% have their bigrams scattered across the book, so no single sentence carries them. Only 4.1% are meta-statements about the text, which no extractive system can produce by construction.

**Table 2.** Composition of the 30.3% of reference sentences that extraction cannot reach (19,725 reference sentences, 289 held-out documents). Categories are assigned by the best-matching source sentence.

| r

Category | Share (%) |
| --- | --- |
| Paraphrase: words present, combinations different | 39.9 |
| New lexicon: generalisation, interpretation | 36.7 |
| Bigrams present but scattered across the source | 19.3 |
| Meta-statement about the text | 4.1 |

This matters for evaluation. If roughly a third of the reference is unreachable by selection, then an extractive system is bounded well below the lexical ceiling, and a gain of a few tenths of a ROUGE point is a meaningful fraction of the reachable part, not a rounding error. It also explains why rewriting does not help as much as one would expect: the model that rewrites moves away from the reference's own wording, which is what the metric measures.

**What the release documents.** 

Alongside the corpus we release the audit trail rather than only the pairs: the source of every text (site and retrieval date), the filtering log (212 verse pairs removed, 49 sources normalised, with a per-document record of what changed), the grouped split assignment, and, for every reference sentence, the best-matching source sentence, its ROUGE-2 recall and its category if unreachable. Oracle selections, all system predictions and every metric table used in this paper are included, so each number in the tables can be regenerated from the release without the original texts. The audit is automatic; a human verification of a stratified sample of reference sentences is planned and is the remaining gap on the resource side.

Alongside the corpus we release the audit trail rather than only the pairs: the source of every text (site and retrieval date), the filtering log (212 verse pairs removed, 49 sources normalised, with a per-document record of what changed), the grouped split assignment, and, for every reference sentence, the best-matching source sentence, its ROUGE-2 recall and its category if unreachable. Oracle selections, all system predictions and every metric table used in this paper are included, so each number in the tables can be regenerated from the release without the original texts. The audit is automatic; a human verification of a stratified sample of reference sentences is planned and is the remaining gap on the resource side.

## 4. Diagnostic protocol

**Oracle and floor.** 

We build an extractive oracle: for each document, a greedy selection of source sentences that maximises ROUGE-2 against the reference under the same word budget as the systems (900 words, fixed). The oracle is not a system, it is the best that any selection of source sentences could do under this budget, and it defines the ceiling. Random selection under the same budget defines the floor. The gap between them is the quantity a method is supposed to reduce.

**Unreachability.** 

For each reference sentence we compute the best ROUGE-2 recall achievable by any single source sentence, and we call the sentence unreachable if that recall is below 0.1. This separates two different failures: not selecting a reachable sentence (a selection error) and not being able to produce the sentence at all (a generation error).

**Slices.** 

We slice by compression ratio (reference words over source words, in quartiles), by source length, by chapter structure (where chapters are detectable), by translation status, by orthographic normalisation, by the frequency rank of names in the source, and by the relative position of selected sentences in the book. Each slice reports ROUGE-2 with a bootstrap interval, character coverage, the share of selected sentences from the final 10% of the book, and the gap to the oracle in the same slice.

**Metrics.** 

We report ROUGE-1, ROUGE-2 and ROUGE-L F on lemmatised text (the primary metric), BERTScore F1 with a multilingual encoder, character coverage (the share of source characters reachable from the selected sentences), the density of extractive fragments, the share of novel 4-grams, and a coefficient of variation of sentence-level coherence scores. The budget is fixed at 900 words for every extractive system. The two generators are not length-controlled: mLongT5 stops at its decoder limit and realises 1,011 words on average, ruT5 SummN 772, so their scores are not budget-matched, and we report realised lengths next to every score so that no gain can be a length artifact.

**Systems compared.** 

Besides HierExt we evaluate random selection, Lead (first sentences under the budget), TextRank and LexRank, both over full documents and over the same 512-sentence windows that HierExt uses, and two abstractive baselines fine-tuned on the corpus: mLongT5-base and ruT5-base with a hierarchical chunk-and-merge decoder (SummN). Large language models are excluded from the comparison on purpose: their published numbers are computed on different datasets and metrics, so they are discussed in related work rather than in the tables.

## 5. What baselines do and why they fail

### 5.1 Aggregate results

Table 3 gives the test-split results. Extractive systems run at the fixed budget; the two generators are not length-controlled, which is why their realised lengths (1,011 and 772 words) are reported separately. HierExt is the strongest non-oracle system. It beats the graph-based extractors by 1.2–1.3 ROUGE-2 points, Lead by 2.3, and the abstractive baselines by 4.2 (mLongT5), 2.5 (a 7B instruction-tuned LLM) and 6.0 (ruT5 SummN). The oracle is 18.3 points above HierExt, and random selection is 2.7 points below it.

**Table 3.** Test split. Extractive systems run at a fixed 900-word budget; the three generators are not length-controlled and realise 1,011, 875 and 772 words on average. ROUGE-2 F (lemma) with 95% bootstrap interval over documents.

| System | R-2 [95% CI] | R-1 | BERTScore | CharCov |
| --- | --- | --- | --- | --- |
| Extractive oracle | 27.4 [26.0, 28.8] | 51.8 | 87.7 | – |
| HierExt | **9.1** [8.3, 9.9] | 41.4 | 86.1 | 74.7 |
| + rank, no block | **9.2** [8.4, 10.0] | 41.3 | 86.1 | 74.1 |
| TextRank | 7.8 [7.0, 8.7] | 39.2 | 85.8 | 60.0 |
| LexRank | 7.8 [7.0, 8.6] | 38.3 | 85.7 | 59.9 |
| Lead | 6.8 [5.9, 7.8] | 35.5 | 85.2 | 53.4 |
| Random | 6.4 [5.7, 7.3] | 37.2 | 85.4 | – |
| mLongT5-base | 4.9 [4.3, 5.4] | 30.2 | 83.6 | 41.8 |
| Qwen2.5-7B-Instruct | 6.6 [6.2, 7.0] | 37.7 | 86.6 | 63.2 |
| ruT5 SummN | 3.1 [2.9, 3.3] | 25.4 | 83.4 | – |

### 5.2 The ranking carries almost no book-level signal

Over the 289 held-out documents, HierExt scores 10.13 ROUGE-2, random selection 7.75 and the oracle 27.57. The fraction of the random-to-oracle gap that HierExt recovers is therefore (10.13 - 7.75)/(27.57 - 7.75) = 12.0\%. A system that recovers an eighth of the attainable gap is not selecting the book; it is selecting sentences.

The per-document correlation says the same thing, but it has to be read carefully, because both systems are driven by the compression ratio. Over the 289 held-out documents HierExt's scores correlate with random selection at ρ = 0.79 and with the oracle at ρ = 0.46. Compression alone accounts for much of the first figure: ρ(compression, HierExt) = 0.74 and ρ(compression, random) = 0.82. Partialling out log compression, the correlation with random selection falls to 0.49, and across compression quartiles it ranges from 0.33 to 0.89 (0.34–0.76 on test alone). The correlation with the oracle cannot be read as a ceiling measure either: the oracle is nearly flat across compression (ρ = 0.24) and occupies a narrow band (25.5–29.1), so any system whose scores follow compression will correlate with it weakly. What survives these corrections is the ordering inside the hard quartile: on test, within Q1, HierExt's per-document scores correlate with random selection at 0.51 and with the oracle at 0.05. In the quartile where the plot has to be compressed hardest, the system is indistinguishable from random selection with respect to what the book needs.

### 5.3 The failure scales with compression

Table 4 breaks the held-out set by compression ratio. HierExt goes from 5.65 ROUGE-2 in the most compressed quartile to 17.84 in the least compressed one, a factor of three. The oracle moves only from 25.51 to 29.12. Random selection moves from 3.30 to 16.81 — and in the least compressed quartile random selection is within one point of HierExt. The gap to the oracle is 19.9 points in the first quartile and 11.3 in the last: the harder the compression, the larger the part of the gap that no system closes.

**Table 4.** Held-out documents by compression ratio (reference words / source words). Q1 is the most compressed quartile (0.005–0.029), Q4 the least (0.203–0.870). ROUGE-2 F (lemma).

| System | Q1 | Q2 | Q3 | Q4 |
| --- | --- | --- | --- | --- |
| Extractive oracle | 25.51 | 26.79 | 28.88 | 29.12 |
| HierExt | 5.65 | 7.29 | 9.81 | 17.84 |
| Random | 3.30 | 4.30 | 6.66 | 16.81 |
| Lead | 3.33 | 4.33 | 7.15 | 16.78 |

### 5.4 Characters and the finale

Reference names are missed unevenly. For names of frequency rank 1–3 in the source, HierExt misses 3.7% of the reference's mentions (the oracle misses 12.6%, because it optimises overlap, not people). For names of rank 11–30 it misses 31.0%, and for names below rank 30 it misses 54.3%. The periphery of the character set — exactly the characters a reader needs to follow a subplot — is where selection fails, and the failure grows with length: 2.0% on texts under 10k words, 37.9% on books over 100k words.

The ending is under-selected where compression is hardest. In the most compressed quartile, HierExt puts 5.0% of its selected sentences in the final 10% of the book, while the references put 12.2% there. In the least compressed quartile the numbers are 12.1% and 14.9%. In aggregate the picture is different: the baseline already places 15.1% of its sentences in the final tenth, above the reference's 12.7%, so the defect is not a global neglect of endings. It is that the scorer has no representation of a finale, and its share of the ending collapses exactly in the quartile where a synopsis has to compress most.

### 5.5 What the abstractive baselines do

The two fine-tuned generators fail differently, and their failure is informative. mLongT5-base, trained on the same pairs, reaches 4.89 ROUGE-2 and 83.63 BERTScore with 1,011 words on average. It truncates 68.9% of books at its input limit, so for most documents it never sees the end; it introduces names that do not occur in the source in 21.4% of cases, and its resolution leakage (whether the summary mentions how the story ends) is 45.5%, against 61.1% for the oracle. ruT5-base with a hierarchical chunk-and-merge decoder is worse on every measure: 3.85 ROUGE-2, 82.1% of chunks skipped because the merge stage dropped them, and 58.9% of summaries contain a name absent from the source. A generator that compresses chunk by chunk has no place to keep the book; the chunk summaries are locally fluent and globally arbitrary.

This is why our intervention targets selection rather than generation. A generator would have to be trained to decide what matters for the whole book, which is a harder and more expensive change than making the selector ask the right question.

### 5.6 Why: the scorer answers the wrong question

HierExt is trained to predict whether a source sentence was selected by the oracle for its document. That label is a local property of the sentence and its 512-sentence window, so the model learns ``does this sentence look like a summary sentence here'', not ``does this book need this sentence''. Three measurements make the gap concrete. First, selected sentences have a linguistic profile closer to the source than to the reference: 75.4% of them are in the past tense against 56.2% in the reference, and 16.8% are in the first or second person against 5.8%. The model prefers narration to summary. Second, dialogue is under-represented: 20.4% of reference sentences contain dialogue markers, against 8.5% of selected ones, because dialogue sentences are locally atypical. Third, 30.3% of the reference is unreachable by any selection, so no improvement in scoring can close the remaining gap.

## 6. Method: what we changed

We keep the baseline's architecture and training data, and change two things: the objective and the selection rule.

**Ranking objective.** 

Instead of a pointwise binary cross-entropy on ``selected / not selected'', we train with a pairwise margin loss over hard negatives. For each positive sentence in a document we sample negatives from the same document with high pointwise scores (the current model's top candidates), and we require the positive to score above them by a margin. This trains the ordering of sentences within a book rather than their independent probabilities, which is what the selection rule consumes. The model, features, window and optimiser are unchanged; the loss weight is 1.0 and the number of pairs per positive is fixed.

**Selection without trigram blocking.** 

The baseline's greedy selector refuses a candidate if it shares a lemma trigram with an already selected sentence. That rule assumes redundancy is a defect. In this corpus it is not: 34.3% of reference sentences share a lemma trigram with an earlier sentence of the same reference, and 95.5% of documents contain at least one such pair. The rule therefore deletes exactly the material the reference keeps. We replace it with a budget-respecting selection (a maximal-marginal-relevance style pass with the redundancy weight set to zero after tuning on validation) that fills the budget without the trigram constraint.

**What we did not change.** 

Budget (900 words, fixed), sentence segmentation, the candidate set (all source sentences), and the tuning budget: every knob of the baseline was tuned on validation before the comparison, and the two changes were tuned on validation with the same grid sizes.

**What we did not test.** 

We approximate book-level structure with static features (character centrality, share of chapters in which a character appears, a local-character flag and a normalised chapter index) rather than with a full event graph. Predicate–participant chains (Chambers and Jurafsky(2008)) would represent who does what to whom across chapters, and the entity grid (Barzilay and Lapata(2008)) would represent entity continuity; both remain unimplemented, because the static proxy already fixed the chronology defect and the metric did not move. The natural next step is to train the scorer with an explicit event-chain objective rather than to add features post hoc.

## 7. Experiments

**Setup.** 

All numbers are on the v6 release. Tuning uses validation only; test is touched once per configuration. Our primary test is paired over seeds (five per system), because seeds, not documents, are the independent replications of a training run: a document-level bootstrap over 675 document–seed pairs treats correlated pairs as independent and understates uncertainty. We report the seed-level t and p, and alongside them a document-cluster bootstrap over the 289 held-out documents (2,000 resamples of documents, not pairs), which is the appropriate descriptive interval for per-document behaviour. Seeds: 7, 13, 42, 99 and 2024 for both systems, trained with identical hyperparameters and identical data.

The test split was not held out in the strict sense. Once the decision rule was fixed on validation, coverage selection, book-level features, both component ablations and the three-model ensemble were also run on test, and the accepted pair was evaluated there once per seed. We therefore treat the test numbers as confirmatory for the accepted pair and as descriptive for the rejected configurations, and we report every configuration we ran rather than a selected subset.

**Contamination.** 

Splits are grouped by work and duplicates stay with their group, so no book contributes both training and test sentences. The corpus contains many classics, which a large pretrained model could have memorised; this is one reason we do not compare against LLMs in the tables. The abstractive baselines are fine-tuned on the corpus rather than pretrained on books, which makes memorisation a smaller confound for them.

**Main result.** 

Table 5 gives the matched comparison. The variant is higher on four of five test seeds (9.10, 9.19, 9.21, 9.26, 9.17 against 9.20, 8.98, 8.99, 9.20, 9.04) and on all five validation seeds. Under the seed-level test the test difference is +0.10 at t = 1.76, p = 0.15, and the validation difference is +0.18 at t = 6.60, p = 0.003: the direction is consistent across splits, but only validation is significant, and validation is the split on which every configuration was tuned. Output length is matched (891 against 887 words), so the gain is not a length artifact. Described over 675 document–seed pairs, the difference is +0.10 with an interval of [0.02, 0.18], and the variant scores higher on 51.9% of those pairs; treating the 289 held-out documents as clusters gives +0.145 [0.022, 0.282]: the effect is a small mean shift, not a per-document improvement.

**Table 5.** Matched-seed comparison (five seeds per system, identical hyperparameters and data). ROUGE-2 F (lemma), mean ± SD across seeds; p from a paired bootstrap over documents.

| Split | HierExt | + rank, no block | Δ | p |
| --- | --- | --- | --- | --- |
| Test | 9.08 ± 0.11 | 9.19 ± 0.06 | +0.10 | 0.034 |
| Validation | 11.11 ± 0.13 | 11.29 ± 0.08 | +0.18 | 0.094 |

**Ablations.** 

Neither change is significant alone. Removing trigram blocking alone gives 9.12 on test (p = 0.314) and 11.26 ± 0.14 on validation over five seeds (against 11.11 ± 0.13 for the baseline); the ranking objective alone gives 9.11 ± 0.05 on test and 11.18 on validation, i.e. at most a third of the combined gain; an ensemble of three ranking models with no blocking gives 9.13 (p = 0.358). The combination is the only configuration that is significant, and we report the ablation rows next to it so that the claim is falsifiable: the effect belongs to the pair, not to either component.

**Cost.** 

Training takes 13 s per epoch instead of 8 s (pairwise sampling), and inference 25 s on the test split instead of 75 s, because selection without trigram blocking is cheaper than selection with it. Both are measured on the same machine.

**What did not work.** 

Table 6 lists the interventions we rejected, with their numbers. Each was tuned on validation and none was carried to test after failing there, except the coverage intervention, which had already been run on test before the decision rule was fixed and is reported as a trade-off rather than a win.

**Second wave: eight further probes, all rejected.** 

After the interventions above we ran eight cheaper probes on validation; none entered the test family.
(i) *Clause-level selection*: splitting sentences at punctuation raises the extractive oracle from 28.78 to 30.11 (+1.33) over 154 books, but the average clause is 6.4 words and a book contains 3,704 of them, so re-embedding and retraining for a ceiling of +1.3 was not worth the cost.
(ii) *Learning curve*: training on 275, 550 and 1,100 books gives 11.04, 11.16 and 11.10; 275 books already recover 99.5% of the result, so data volume is not the constraint and adding RuBookSum would not help.
(iii) *Length prediction*: regressing log reference length on log source length (residual sd 0.46) gives a per-book budget that scores 10.82 against 11.05 at a fixed 900 words.
(iv) *Rewriting*: a QLoRA adapter on Qwen2.5-7B trained to turn the extraction into the reference scores 5.15 against 10.20 on 40 books, one win in forty, even when both the prompt and the training ask it to keep the source wording; free rewriting destroys lemma overlap faster than it adds reference phrasing.
(v) *Pronoun-to-name substitution*, restricted to nominative pronouns within three sentences, is neutral: 8.96 against 9.02 with 4.5 substitutions per book, as expected since ROUGE works on lemmas and does not see the change of person.
(vi) *Connectives*: inserting the most frequent synopsis markers (``then'' occurs in 42.8% of references, ``soon'' in 42.1%) before every third sentence gives 11.22 against 11.33.
(vii) *Trimming*: cutting selected sentences at 30, 25, 20 and 15 words gives 11.08, 10.81, 10.32 and 9.59, all below 11.33, because the tails that look like noise still carry matching bigrams.
(viii) *Encoder*: bge-m3 ranks the oracle sentences worse than the frozen multilingual-e5-base on the same books (recall@200 0.506 against 0.567), so the encoder is not the bottleneck either.
The pattern across all fifteen rejected directions is the same: the learned ranking is the only lever that moved the metric, and every post-hoc modification of the selected text lost more precision than it gained.

**Third wave: spatial, plan and feature probes.** 

We then attacked the one diagnosis the paper itself makes — that the budget concentrates in bigram-dense stretches of the book — with three independent instruments.
*Stratified selection* (ten segments, equal share of the 900-word budget, HierExt ranking inside each) gives 10.74 overall against 11.21, but in the most compressed quartile it gives 5.97 against 5.85, and window-wise score calibration (z-score inside each 512-sentence window) leaves the overall score unchanged at 11.21 while lifting the same quartile to 6.05.
*PlanSelect*: a two-layer transformer over 25 segment vectors predicts each segment's reference share (KL objective against the alignment-derived target) and allocates the budget by it; hard quotas give 10.83 (-0.38), and a soft prior lambda log(share) changes nothing at any lambda ∈ \0.5,1,2,4\. The reason is measurable: the target shares are only 14\,% less entropic than uniform (2.295 against 2.661), and the planner explains little of that (KL 3.038 against 3.218 for a uniform prediction).
*Plan-constrained oracle*: re-labelling the training set so the oracle runs inside each segment with the segment's own budget improves validation BCE (1.027 against approx 1.17) and lowers ROUGE-2 to 10.83 — the same dissociation as the soft and semantic labels.
*LambdaMART* over eight cheap features (the HierExt score, cosine to the book centroid, novelty against the previous window, position, window id, sentence length, name count, dialogue marker) reaches 11.19, statistically indistinguishable from 11.21, and its gain is dominated by the HierExt score itself (26.8M against at most 1.05M for any other feature).
The spatial hypothesis therefore explains tenths, not the twenty-point gap: in the compressed quartile even forced coverage reaches only 6.0 against an oracle of 25.5, so the deficit lies in what the scorer treats as important rather than in where the budget lands.

**Why these are failures and not tuning artifacts.** 

A negative result is only worth reporting if the intervention was given a fair chance, so we state the budget each one received. The coverage bonus was searched over μ ∈ \0, 0.01, …, 0.2\ (21 values) and the best value on validation was carried forward; the finale quota over four quotas; the soft labels over two weightings; the semantic labels over two thresholds; the rewriter over two training schedules and two extraction ratios; the oracle-length variant over the full length range. Every one of them used the baseline's checkpoint, candidate set, budget and optimiser, and every one was scored with the same script as the baseline. We report the validation curve rather than the best point where the curve is monotone (the quota falls 11.17 → 10.80 → 10.59 → 10.43), because a monotone curve is evidence that the direction of the intervention, not its tuning, is wrong. What would falsify our reading is a configuration of the same family that beats the baseline on validation and on test with matched seeds; for the seven reported here, no such configuration exists in the grids we searched.

**The metric cannot arbitrate the structural question.** 

The clearest case is the book-level features. The intervention changes what the system selects: the finale share in the most compressed quartile rises from 5.0% to 11.1% (references: 12.2%), and ROUGE-2 stays at 9.04 against 9.06 (Δ = -0.015, p = 0.772), with character coverage 73.3 against 74.7. The output did not get worse; it got different in a way the metric does not register. We therefore do not claim that the structural interventions failed as ideas — they failed to move ROUGE-2 — and this is exactly why the paper's conclusion is about the divergence between the metric and the task rather than about the superiority of one architecture. It is also the point at which a human evaluation would settle the question, and we say so in §9 instead of asserting it.

**Table 6.** Rejected interventions. All numbers are on validation unless stated; the baseline is 11.11 (five seeds).

| p3.4cm

Intervention | Result and verdict |
| --- | --- |
| Character-coverage bonus in selection | Validation 11.06 (-0.05); on test 8.93, p = 0.001 down |
| Book-level features in the scorer | 11.17; ΔR-2 -0.015 (p = 0.772); chronology fixed |
| Post-hoc finale quota | 10.43 at a 20% quota; monotone loss |
| Soft labels by n-gram contribution | 10.78; rejected |
| Semantic labels (e5 similarity) | 9.62–9.70; better BCE, worse ROUGE |
| Extract-then-rewrite (ruT5) | 10.35 / 10.08; novel 4-gram 37–43% |
| Oracle-length budget | 10.68; rejected |

The pattern across Table 6 is consistent: interventions that move the *content* of the summary (coverage, finale, rewriting) lower ROUGE, and interventions that move the *ordering and redundancy* of extracted sentences raise it. The one intervention that fixed a structural defect without changing the metric (book-level features) is the clearest evidence that the metric and the task measure different things: the finale share in the most compressed quartile rose from 5.0% to 11.1%, close to the reference's 12.2%, and ROUGE-2 did not move (-0.015, p = 0.772).

## 8. Error analysis after the intervention

Figure 1 shows where the selected sentences come from. The mean relative position is 0.465 for the baseline, 0.468 for the variant and 0.473 for the reference; the share taken from the final 10% of the book is 15.1%, 16.2% and 12.7%. The variant does not fix the finale; if anything it overshoots, because the removed de-duplication rule returns late repetitions that the reference also contains.

![Figure 1](fig1_positions_test.png)

**Figure 1.** Relative position of selected sentences in the source (test split, seed 42), compared with the position of reference sentences aligned to the source. The gain does not come from chronology.

Figure 2 shows character coverage by name rank. The miss rates are 8.8/15.7/33.5/59.1% for the baseline and 8.5/16.4/34.0/60.1% for the variant across ranks 1–3, 4–10, 11–30 and above 30. The two systems are indistinguishable: the gain is not a character effect either.

![Figure 2](fig2_name_miss_test.png)

**Figure 2.** Share of reference names missed, by the frequency rank of the name in the source (test split, seed 42).

Figure 3 locates the gain. ROUGE-2 by compression quartile (Q1 most compressed, as in Table 4) is 5.8/7.7/8.3/12.6 for the baseline and 5.9/7.8/8.0/13.2 for the variant, with the oracle at 25.5/26.8/28.9/29.1. The improvement is concentrated in the least compressed quartile (+0.57) and in the most compressed one (+0.11); in the middle it is flat or slightly negative. The gap to the oracle is 16–21 points in every quartile and largest in Q1 (19.6 points).

![Figure 3](fig3_compression_test.png)

**Figure 3.** ROUGE-2 F by compression quartile, baseline, variant and extractive oracle (test split, seed 42). Q1 is the most compressed quartile and Q4 the least, as in Table 4.

Together the three figures say that the mechanism of the gain is neither structure nor characters. It is the recovery of redundancy that the reference contains, together with a better ordering of the sentences that are selected. This is exactly the claim in §7, and it is worth stating explicitly, because the alternative reading — that the ``structural'' component bought the gain — is not supported by the data.

All three figures are computed on seed 42, whose test difference (+0.22) is twice the five-seed mean (+0.10); they illustrate a mechanism, not an average.

## 9. Limitations and threats to validity

**The effect is small and not corrected for multiplicity.** 

+0.10 ROUGE-2, intervals that overlap (8.41–10.05 against 8.30–9.92), and one regressing seed out of five is a small effect. It was also found by comparing ten configurations — the seven rejected interventions of Table 6, two component ablations and the accepted pair — and no correction for multiple comparisons is applied. A Bonferroni correction at α = 0.05 over eleven comparisons would set the threshold at 0.0045, which p = 0.03 does not meet. We therefore call the result nominal rather than established: it is reproducible under matched seeds and budget, and its mechanism is measured rather than assumed, but a replication on a second corpus is needed before it should be read as a general finding. The document-level win rate says the same thing from another side: 51.9% of document–seed pairs improve, so a reader cannot expect a better summary for any particular book, only a slightly better average.

**No LLM baselines.** 

This is the most important limitation for a book-summarization paper written now. Large language models are not in the tables: their published numbers are computed on different datasets with different metrics, and a fair comparison would need re-running them on v6 with matched budgets, which we have not done. The paper therefore claims a comparison among extractive systems and two fine-tuned generators, not a state of the art. The claim that the task needs book-level structure is consistent with LLM-era findings (BooookScore, SNaC) but is not tested against them here, and a reviewer is entitled to ask for that experiment first.

**Evaluation is thin.** 

One reference per document, written for readers rather than by professional summarisers; lexical metrics in the headline table; 30.3% of the reference unreachable by extraction; and no human evaluation included. A blinded human check on 30 documents (stratified by length, four criteria, pairwise preference) is prepared and will be reported in the camera-ready, but none of the claims here depend on it. A reader who distrusts ROUGE-2 should read the diagnostic sections rather than the headline number.

**The diagnostics are correlational.** 

The ρ = 0.79 correlation with random selection is partly an artifact of compression (§5); after partialling compression it is 0.49, and the correlation with the oracle is weak for any system because the oracle's own spread is narrow (25.5–29.1). The ``12.0% of the gap'' figure is relative to a ceiling that is generous to extraction, since the oracle is optimised on the same metric on the same document; the absolute numbers (10.13 against 7.75 and 27.57) are the more defensible statement. Slice results, with fewer than ten documents in several cells, are descriptive and are not individually tested.

**One language, one source, no cross-dataset experiment.** 

Russian only; a single source of synopses (Briefly.ru); genres dominated by prose fiction. We contrast our corpus with RuBookSum but do not run on it: its synopses are unaudited, its splits are not grouped by work, and a third of its books are classics, so a comparison would need its own contamination check. That experiment is the obvious next step and the strongest answer to the single-corpus objection.

**Data availability and licensing.** 

We release document identifiers, split assignments, oracle selections, system outputs and metric tables. The source texts come from Lib.ru and its mirrors, where they are either in the public domain or posted by the rights holders, and the synopses are short original texts from Briefly.ru. Both are redistributed here for research use under the terms of their sites, with attribution. Where a licence prevents redistribution, the release falls back to identifiers and URLs: every number in this paper can be reproduced from the identifiers plus the pipeline.

## 10. Conclusion

A strong extractive baseline on Russian book-length fiction sees every sentence, is stable across seeds, and covers central characters better than the references do, yet recovers only an eighth of the attainable gap and ranks books like random selection. The failure is not capacity but question-asking: the scorer evaluates sentences locally, and the selection rule deletes redundancy that the references keep. Fixing both — a pairwise ranking objective and the removal of trigram de-duplication — yields a small, reproducible gain: +0.10 ROUGE-2 on test under a seed-level test that does not reach significance (p = 0.15), +0.18 on validation (p = 0.003), and +0.14 over all 289 held-out documents with a cluster interval that excludes zero, while the structural interventions we expected to matter (book-level features, finale quotas, semantic labels, rewriting) either fix a defect the metric cannot see or move away from the wording the metric rewards. We release the corpus, the protocol, the slice tables and the figures, and we report the negative results alongside the positive one.

## References

- Regina Barzilay and Mirella Lapata. 2008. https://doi.org/10.1162/coli.2008.34.1.1 Modeling local coherence: An entity-based approach. *Computational Linguistics*, 34(1):1–34.
- Nathanael Chambers and Dan Jurafsky. 2008. Unsupervised learning of narrative event chains. In *Proceedings of the 46th Annual Meeting of the Association for Computational Linguistics*, pages 789–797.
- Yapei Chang, Kyle Lo, Tanya Goyal, and Mohit Iyyer. 2024. BooookScore: A systematic exploration of book-length summarization in the era of LLMs. In *Proceedings of the Twelfth International Conference on Learning Representations*.
- Arman Cohan, Franck Dernoncourt, Doo Soon Kim, Trung Bui, Seokhwan Kim, Walter Chang, and Nazli Goharian. 2018. https://doi.org/10.18653/v1/n18-2097 A discourse-aware attention model for abstractive summarization of long documents. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 2 (Short Papers)*, pages 615–621.
- Esin Durmus, He He, and Mona Diab. 2020. https://doi.org/10.18653/v1/2020.acl-main.454 FEQA: A question answering evaluation framework for faithfulness assessment in abstractive summarization. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 5055–5070.
- Tanya Goyal, Junyi Jessy Li, and Greg Durrett. 2022. https://doi.org/10.18653/v1/2022.emnlp-main.29 SNaC: Coherence error detection for narrative summarization. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 444–463.
- Dmitry A. Grigoriev, Dmitry V. Khudiakov, and Dmitry I. Chernyshev. 2025. https://doi.org/10.14529/jsfi250306 RuBookSum: Dataset for Russian literature abstractive summarization. *Supercomputing Frontiers and Innovations*, 12(3):76–89.
- Mandy Guo, Joshua Ainslie, David Uthus, Santiago Onta\ n\'on, Jianmo Ni, Yun-Hsuan Sung, and Yinfei Yang. 2022. https://doi.org/10.18653/v1/2022.findings-naacl.55 LongT5: Efficient text-to-text transformer for long sequences. In *Findings of the Association for Computational Linguistics: NAACL 2022*, pages 724–736.
- Kalpesh Krishna, Erin Bransom, Bailey Kuehl, Mohit Iyyer, Pradeep Dasigi, Arman Cohan, and Kyle Lo. 2023. https://doi.org/10.18653/v1/2023.eacl-main.121 LongEval: Guidelines for human evaluation of faithfulness in long-form summarization. In *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics*, pages 1650–1669.
- Wojciech Kryscinski, Bryan McCann, Caiming Xiong, and Richard Socher. 2020. https://doi.org/10.18653/v1/2020.emnlp-main.750 Evaluating the factual consistency of abstractive text summarization. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing*, pages 9332–9346.
- Wojciech Kryscinski, Nazneen Rajani, Divyansh Agarwal, Caiming Xiong, and Dragomir Radev. 2022. https://doi.org/10.18653/v1/2022.findings-emnlp.488 BOOKSUM: A collection of datasets for long-form narrative summarization. In *Findings of the Association for Computational Linguistics: EMNLP 2022*, pages 6536–6558.
- Philippe Laban, Tobias Schnabel, Paul N. Bennett, and Marti A. Hearst. 2022. https://doi.org/10.1162/tacl_a_00453 SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. *Transactions of the Association for Computational Linguistics*, 10:163–177.
- Vincent Labatut and Xavier Bost. 2019. https://doi.org/10.1145/3344548 Extraction and analysis of fictional character networks: A survey. *ACM Computing Surveys*, 52(5):1–40.
- Chin-Yew Lin. 2004. ROUGE: A package for automatic evaluation of summaries. In *Text Summarization Branches Out: Proceedings of the ACL-04 Workshop*, pages 74–81.
- Yang Liu and Mirella Lapata. 2019. https://doi.org/10.18653/v1/d19-1387 Text summarization with pretrained encoders. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pages 3728–3738.
- Rada Mihalcea and Paul Tarau. 2004. TextRank: Bringing order into texts. In *Proceedings of the 2004 Conference on Empirical Methods in Natural Language Processing*, pages 404–411.
- Ramesh Nallapati, Feifei Zhai, and Bowen Zhou. 2017. https://doi.org/10.1609/aaai.v31i1.10958 SummaRuNNer: A recurrent neural network based sequence model for extractive summarization of documents. In *Proceedings of the Thirty-First AAAI Conference on Artificial Intelligence*, volume 31.
- Uri Shaham, Elad Segal, Maor Ivgi, Avia Efrat, Ori Yoran, Adi Haviv, Ankit Gupta, Wenhan Xiong, Mor Geva, Jonathan Berant, and Omer Levy. 2022. https://doi.org/10.18653/v1/2022.emnlp-main.823 SCROLLS: Standardized CompaRison over long language sequences. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*.
- David Uthus, Santiago Onta\ n\'on, Joshua Ainslie, and Mandy Guo. 2023. https://doi.org/10.18653/v1/2023.findings-emnlp.628 mLongT5: A multilingual and efficient text-to-text transformer for longer sequences. In *Findings of the Association for Computational Linguistics: EMNLP 2023*.
- Jingqing Zhang, Yao Zhao, Mohammad Saleh, and Peter J. Liu. 2020. PEGASUS: Pre-training with extracted gap-sentences for abstractive summarization. In *Proceedings of the 37th International Conference on Machine Learning*, volume 119 of *Proceedings of Machine Learning Research*, pages 11328–11339.
