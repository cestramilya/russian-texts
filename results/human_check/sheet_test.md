# Human check — test, 30 documents

Sample: stratified by source length quartile, seed 42. Summaries are in
`human_check_test.csv` (columns: baseline, variant, reference). Rate each system
blind to its identity: rename columns A/B before opening, keep the key in a separate file.

Criteria (1–5 each, LongEval-style):
1. **Factual consistency** — nothing contradicts the source; names and events correct.
2. **Coverage of main events** — the central plot and the ending are present.
3. **Coherence** — the summary reads as a continuous narrative, no dangling references.
4. **Fluency** — grammatical, no broken sentences.

Also record **preference** (A / B / tie) and one sentence on **what is missing**.

| # | doc id | A: consistency | A: coverage | A: coherence | A: fluency | B: consistency | B: coverage | B: coherence | B: fluency | preference | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | dd26e89c79d5d0097cae |  |  |  |  |  |  |  |
| 2 | ed136a3921014e90a672 |  |  |  |  |  |  |  |
| 3 | 26e7b7a800df3b44d653 |  |  |  |  |  |  |  |
| 4 | 2b7578524a8b3bafd895 |  |  |  |  |  |  |  |
| 5 | 0caf3582d9f3bf620350 |  |  |  |  |  |  |  |
| 6 | 7cb0c40423f073379d2c |  |  |  |  |  |  |  |
| 7 | 0bf8cf30e6b82e714523 |  |  |  |  |  |  |  |
| 8 | 86f0f24d828fd9a07f70 |  |  |  |  |  |  |  |
| 9 | 3af469919cb4419fd071 |  |  |  |  |  |  |  |
| 10 | 65eb88598cf792c4234d |  |  |  |  |  |  |  |
| 11 | 494d707636bcfacee839 |  |  |  |  |  |  |  |
| 12 | ba774112787b10509df1 |  |  |  |  |  |  |  |
| 13 | 2b9a5ac9bce7555261d5 |  |  |  |  |  |  |  |
| 14 | 10f0b999a084404b49a9 |  |  |  |  |  |  |  |
| 15 | da0ea48b96d9aeb971dd |  |  |  |  |  |  |  |
| 16 | 39569285c6ac98622737 |  |  |  |  |  |  |  |
| 17 | 89c840dcc735438af22e |  |  |  |  |  |  |  |
| 18 | 6336040c287274f06d75 |  |  |  |  |  |  |  |
| 19 | e233af7d6aba773af64e |  |  |  |  |  |  |  |
| 20 | 52e57993d36a427f7185 |  |  |  |  |  |  |  |
| 21 | 2feaccde8fea2573a680 |  |  |  |  |  |  |  |
| 22 | d39669707f1d041c16f6 |  |  |  |  |  |  |  |
| 23 | 0f924b95ee35a0a38d60 |  |  |  |  |  |  |  |
| 24 | 953ab85215bfc8a31cb4 |  |  |  |  |  |  |  |
| 25 | 4cef22c4ead9ab78f9c2 |  |  |  |  |  |  |  |
| 26 | 924501cdb0f55c3d1bff |  |  |  |  |  |  |  |
| 27 | 45f912a571d6eb177044 |  |  |  |  |  |  |  |
| 28 | c5ccf44e6006d509a69e |  |  |  |  |  |  |  |
| 29 | ef2d789d3880fca8e077 |  |  |  |  |  |  |  |
| 30 | d9133884049276460a4d |  |  |  |  |  |  |  |
