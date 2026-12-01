"""C3 prototype: finale quota in selection (structure-aware budget allocation).

Measured in docs/ERROR_ANALYSIS.md §5: summaries take 5-6 % of their sentences from the last
10 % of the book, while the references take 11-13 %. C3 reserves part of the word budget for the
final part of the book instead of leaving it to a global score ranking:

    quota share of the budget is filled from sentences in the final `final_frac` of the book,
    the rest is filled by the baseline rule over the whole document.

Both parameters are selected on validation only; the component is a selection change, so no
retraining is involved and the comparison is against the same checkpoint.
"""
from __future__ import annotations

import numpy as np

from .hierext import OVERSHOOT, select_sentences


def select_mmr(scores, sent_lemmas, budget, lam):
    """Greedy selection discounted by the share of lemma bigrams already covered.

    lam = 0 is plain score order with the spec's budget rule (no trigram block); lam > 0 penalises
    redundancy, which is what the baseline's trigram block does implicitly and more harshly."""
    import numpy as np
    n = len(scores)
    bigr = [set(zip(sl, sl[1:])) if len(sl) > 1 else set() for sl in sent_lemmas]
    lens = np.array([len(sl) for sl in sent_lemmas])
    remaining = np.ones(n, dtype=bool)
    covered = set()
    chosen, total = [], 0
    limit = int(budget * (1 + OVERSHOOT))
    while total < budget and remaining.any():
        cand = np.flatnonzero(remaining)
        val = np.empty(len(cand))
        for j, i in enumerate(cand):
            b = bigr[i]
            share = len(b & covered) / len(b) if b else 0.0
            val[j] = scores[i] * (1.0 - lam * share)
        k = int(cand[int(np.argmax(val))])
        if lens[k] == 0:
            remaining[k] = False
            continue
        if total + lens[k] > limit:
            break
        chosen.append(k)
        total += int(lens[k])
        covered |= bigr[k]
        remaining[k] = False
    return sorted(chosen)


def select_with_finale_quota(scores: np.ndarray, sent_lemmas: list[list[str]], budget: int,
                             final_frac: float = 0.15, quota: float = 0.15,
                             overshoot: float = OVERSHOOT) -> list[int]:
    """Reserve `quota` of the budget for the final `final_frac` of the document."""
    n = len(scores)
    if n == 0 or quota <= 0:
        return select_sentences(scores, sent_lemmas, budget, overshoot=overshoot)
    start = int(np.floor((1.0 - final_frac) * n))
    reserve = int(round(quota * budget))
    tail_scores = scores.copy()
    tail_scores[:start] = -np.inf
    tail = select_sentences(tail_scores, sent_lemmas, reserve, overshoot=overshoot)
    taken = sum(len(sent_lemmas[i]) for i in tail)
    rest_scores = scores.copy()
    rest_scores[tail] = -np.inf
    rest = select_sentences(rest_scores, sent_lemmas, max(budget - taken, 1), overshoot=overshoot)
    return sorted(tail + rest)
