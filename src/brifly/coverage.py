"""Name-coverage aware selection for HierExt (prototype, step 7 of the plan).

One component on top of the strongest baseline: sentences that introduce a name not yet
mentioned in the summary get a bonus `mu` before the greedy score-ordered selection.
Everything else (scores, trigram blocking, budget, overshoot, source order) is unchanged,
so `mu = 0` reproduces `hierext.select_sentences` exactly.

Entities: lemmas of proper names per sentence (``data.is_proper_name``, the same rule as
``metrics.proper_names``), merged across morphological variants by a 5-character prefix
(``metrics.NameMatcher.strict`` uses the same rule). Entity ranks are computed inside the
document, so "rank > 30" means a name outside the 30 most frequent names of that book.

Rationale (docs/ERROR_ANALYSIS.md §5): HierExt misses 54.3 % of reference names below rank
30 and 37.9 % of all reference names on books > 100k words, because its selection has no
notion of what has already been covered except lemma trigrams.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from . import data, metrics

CACHE = data.CACHE_DIR / "name_entities"


def _key(name: str) -> str:
    import hashlib
    return hashlib.sha1(name.encode("utf-8")).hexdigest()


def _ent_key(lemma: str) -> str:
    return lemma[:5] if len(lemma) >= 5 else lemma


def doc_name_entities(split: str, doc_id: str, sentences: list[str]) -> list[list[str]]:
    """Per-sentence entity keys (cached). Sentence-initial tokens count only when the most
    probable parse is a name, as in ``metrics.proper_names``."""
    p = CACHE / split / f"{doc_id}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    out = []
    for s in sentences:
        keys = []
        for j, tok in enumerate(data.words(s, lowercase=False)):
            if not tok[:1].isupper():
                continue
            low = tok.lower()
            if not data.is_proper_name(low):
                continue
            if j == 0 and not metrics._first_parse_is_name(low):
                continue
            keys.append(_ent_key(data.lemma(low)))
        out.append(sorted(set(keys)))
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def entity_ranks(ents: list[list[str]]) -> dict[str, int]:
    """Rank of each entity by the number of sentences mentioning it (1 = most frequent)."""
    counts: dict[str, int] = {}
    for es in ents:
        for e in es:
            counts[e] = counts.get(e, 0) + 1
    order = sorted(counts, key=lambda e: (-counts[e], e))
    return {e: i + 1 for i, e in enumerate(order)}


def select_with_coverage(scores: np.ndarray, sent_lemmas: list[list[str]], ents: list[list[str]],
                         budget: int, mu: float = 0.0, trigram_block: bool = True,
                         overshoot: float = 0.2, ranks: dict[str, int] | None = None,
                         periph_only: bool = False, top_frac: float | None = None,
                         mode: str = "names", rng_seed: int = 0) -> list[int]:
    """Greedy selection identical to ``hierext.select_sentences`` plus a bonus `mu` for a
    sentence that introduces an entity not yet covered by the selection.

    `periph_only`: only entities with source rank > 30 get the bonus (H1′).
    `top_frac`: only sentences in the top `top_frac` share of base scores get the bonus.
    `mode`: "names" (default), "random" (pseudo-entities of the same count, control) or
    "centrality" (bonus only for top-30 characters, control)."""
    n = len(scores)
    base = np.asarray(scores, dtype=np.float64)
    if mode == "random" and mu > 0.0:
        rng = np.random.default_rng(rng_seed)
        n_ent = max(1, len({e for es in ents for e in es}))
        pe = rng.integers(0, n_ent, size=n)
        ents = [[f"r{int(e)}"] for e in pe]
    ent_sents: dict[str, list[int]] = {}
    for i, es in enumerate(ents):
        for e in es:
            ent_sents.setdefault(e, []).append(i)
    covered: set[str] = set()
    chosen: list[int] = []
    seen: set[tuple] = set()
    total = 0
    limit = budget * (1 + overshoot)
    alive = np.ones(n, dtype=bool)
    gate = None
    if top_frac is not None and 0.0 < top_frac <= 1.0 and mu > 0.0:
        gate = float(np.quantile(base, 1.0 - top_frac))
    while True:
        if mu > 0.0:
            has_new = np.zeros(n, dtype=bool)
            for e, idx in ent_sents.items():
                if e in covered:
                    continue
                if periph_only and ranks is not None and ranks.get(e, 10 ** 9) <= 30:
                    continue
                if mode == "centrality" and ranks is not None and ranks.get(e, 10 ** 9) > 30:
                    continue
                has_new[idx] = True
            if gate is not None:
                has_new &= base >= gate
            adj = base + mu * has_new
        else:
            adj = base
        cand = np.flatnonzero(alive)
        if cand.size == 0:
            break
        cand = cand[np.argsort(-adj[cand], kind="stable")]
        pick = -1
        for i in cand:
            sl = sent_lemmas[i]
            w = len(sl)
            if w == 0:
                alive[i] = False
                continue
            tri = set(zip(sl, sl[1:], sl[2:]))
            if trigram_block and tri & seen:
                alive[i] = False
                continue
            if total + w > limit:
                if chosen:
                    cand = None          # budget exhausted: stop, as in the baseline
                    break
                alive[i] = False         # nothing selected yet: skip an over-long sentence
                continue
            pick = int(i)
            break
        if cand is None or pick < 0:
            break
        chosen.append(pick)
        total += len(sent_lemmas[pick])
        sl = sent_lemmas[pick]
        seen |= set(zip(sl, sl[1:], sl[2:]))
        alive[pick] = False
        covered |= set(ents[pick])
        if total >= budget:
            break
    return sorted(chosen)
