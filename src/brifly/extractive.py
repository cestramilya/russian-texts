"""Unsupervised extractive baselines (SPEC §5 "Extractive, unsupervised").

Public selectors (each returns selected sentence indices in source order):

    lead(sentences, budget_words)
    random_select(sentences, budget_words, seed)
    textrank(sentences, lemma_lists, budget_words, *, sim_floor, min_len, use_lemmas, damping=0.85)
    lexrank(sentences, lemma_lists, budget_words, *, threshold)
    greedy_oracle(sentences, lemma_lists, reference, budget_words)

Every selector takes `indicative_frac` (default None). When it is a float f, only
sentences with index < f x n_sentences are eligible (indicative, spoiler-free
variant; helpers `indicative_cut` / `eligible` / `mask_plan`). TextRank/LexRank
graphs are still built on the whole document; only the selection is masked. Budget
rule, source-order output and over-long-sentence skipping are unchanged.

Conventions (SPEC §3):
* word = alphanumeric razdel token (`data.words`); the lemma list of a sentence
  (`data.doc_sentence_lemmas`) has exactly one lemma per word, so its length is
  the sentence's word count.
* Budget filling: whole sentences in the method's preference order; a sentence is
  added while the running total is below the budget; filling stops at the first
  sentence that would push the total above 1.2 x budget. Clarification: while
  nothing has been selected yet, an over-long sentence is skipped instead of
  stopping (otherwise a single run-on first sentence would give an empty summary).
  Sentences with zero words (e.g. "***", "—") are never selected.
* Graphs: TF-IDF (scikit-learn, fitted on the document's own sentences) over lemma
  or surface tokens with a fixed Russian function-word list removed, L2-normalised
  rows, cosine = dot product. Floor-0 TextRank and continuous LexRank use the
  implicit operator X(X^T v) (O(nnz), no N x N matrix); thresholded graphs are
  built as sparse matrices in row blocks. PageRank = power iteration.
* Documents with > 30 000 sentences: windows of 10 000 sentences with 500-sentence
  overlap; the overlap is split at its midpoint so every sentence is owned by one
  window; each window is ranked on its own graph and receives a share of the
  budget proportional to the words it owns.
"""
from __future__ import annotations

import bisect
import math
import time
from collections import Counter
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from . import data

TOLERANCE = 0.2                  # SPEC §3: stop at the first sentence exceeding budget by > 20 %
WINDOW_THRESHOLD = 30_000        # SPEC §5
WINDOW_SIZE = 10_000
WINDOW_OVERLAP = 500
BLOCK_ROWS = 2_000               # row block for explicit sparse similarity products
LEXRANK_MIN_LEN = 3              # fixed (not tuned): LexRank nodes need >= 3 words

# Russian function words (pronouns, prepositions, conjunctions, particles, auxiliaries).
# Surface forms; lemma forms are added at first use.
_STOP_SURFACE = """
и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по только ее её
мне было вот от меня еще ещё нет о об из ему теперь когда даже ну вдруг ли если уже или ни быть был
него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для
мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому
этого какой совсем ним здесь этом один почти мой тем чтобы нее неё сейчас были куда зачем всех никогда
можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая много
разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда
конечно всю между это эта эти этих этим этими свой своя своё свои своих своим своего своей своему
весь вся всё все всем всеми всего всей мой моя моё мои моего моей моему моим моих ваш ваша ваше ваши
наш наша наше наши твой твоя твоё твои его её их ему ей им ими нам нами вами тобой мной мною собой
ею ею нею ими ним ними нему ней нём нем тот та то те того той тому тем том тех теми
бы ли же ведь вон вот лишь пусть пускай либо зато также тоже притом причём причем однако хотя
ах ох эх ой о-о да нет не ни бывать стать являться весьма очень
""".split()

_STOP: set[str] | None = None


def stopwords() -> set[str]:
    global _STOP
    if _STOP is None:
        s = set(_STOP_SURFACE)
        s |= {data.lemma(w) for w in _STOP_SURFACE}
        _STOP = s
    return _STOP


# --------------------------------------------------------------------------- helpers
def word_counts(sentences: Sequence[str], lemma_lists: Sequence[Sequence[str]] | None = None) -> np.ndarray:
    if lemma_lists is not None:
        return np.fromiter((len(l) for l in lemma_lists), dtype=np.int64, count=len(lemma_lists))
    return np.fromiter((data.count_words(s) for s in sentences), dtype=np.int64, count=len(sentences))


def fill(order, lengths, budget: float, tol: float = TOLERANCE) -> list[int]:
    """SPEC §3 budget filling over `order` (preference order). Returns indices
    sorted in source order. `lengths` may be an array or a callable idx -> words."""
    get = lengths if callable(lengths) else (lambda i: int(lengths[i]))
    cap = budget * (1.0 + tol)
    total, chosen = 0, []
    for i in order:
        if total >= budget:
            break
        n = get(int(i))
        if n <= 0:
            continue
        if total + n > cap:
            if not chosen:
                continue        # clarification: skip over-long sentences until the first fits
            break
        chosen.append(int(i))
        total += n
    return sorted(chosen)


def indicative_cut(n: int, frac: float | None) -> int:
    """Number of eligible leading sentences: index i is eligible iff i < frac x n
    (equivalently i < ceil(frac x n)). frac=None -> n (no mask)."""
    if frac is None:
        return n
    frac = float(frac)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"indicative_frac must be in (0, 1], got {frac}")
    return min(n, int(math.ceil(frac * n - 1e-9)))


def eligible(order, n: int, frac: float | None):
    """Indicative position mask applied to a candidate index set / preference order:
    keeps the indices < frac x n in their given order. frac=None returns `order`
    unchanged (same object), so non-indicative runs are untouched."""
    if frac is None:
        return order
    cut = indicative_cut(n, frac)
    if isinstance(order, np.ndarray):
        return order[order < cut]
    if isinstance(order, range) and order.step == 1:
        return range(order.start, min(order.stop, max(order.start, cut)))
    return [i for i in order if int(i) < cut]


def mask_plan(plan, lengths, n: int, frac: float | None):
    """Indicative mask for a per-window plan [(ranked_indices, owned_words), ...]:
    ranked lists keep only eligible indices; each window's owned words are recounted
    over its eligible sentences, so the budget is spread over the eligible part."""
    if frac is None:
        return plan
    lengths = np.asarray(lengths)
    out = []
    for order, _ in plan:
        keep = eligible(np.asarray(order, dtype=np.int64), n, frac)
        out.append((keep, int(lengths[keep].sum()) if len(keep) else 0))
    return out


def windows(n: int):
    """Window plan for n sentences: list of (start, end, own_start, own_end)."""
    if n <= WINDOW_THRESHOLD:
        return [(0, n, 0, n)]
    step = WINDOW_SIZE - WINDOW_OVERLAP
    starts = list(range(0, max(1, n - WINDOW_OVERLAP), step))
    out = []
    for k, s in enumerate(starts):
        e = min(n, s + WINDOW_SIZE)
        own_s = 0 if k == 0 else s + WINDOW_OVERLAP // 2
        own_e = n if k == len(starts) - 1 else starts[k + 1] + WINDOW_OVERLAP // 2
        out.append((s, e, own_s, own_e))
        if e >= n:
            out[-1] = (s, e, own_s, n)
            break
    return out


def fill_ranked(plan, lengths, budget: float) -> list[int]:
    """plan: list of (ranked_indices, owned_words) per window."""
    if len(plan) == 1:
        return fill(plan[0][0], lengths, budget)
    total = sum(w for _, w in plan) or 1
    sel = []
    for order, w in plan:
        sel += fill(order, lengths, budget * w / total)
    return sorted(sel)


def _rank(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Indices sorted by descending score, ties broken by source position."""
    o = np.lexsort((idx, -scores))
    return idx[o]


def _tfidf(token_lists):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=_identity, lowercase=False, dtype=np.float32)
    try:
        return vec.fit_transform(token_lists).tocsr()
    except ValueError:          # empty vocabulary
        return None


def _identity(x):
    return x


def _strip(tokens, stop):
    return [t for t in tokens if t not in stop]


def _pagerank_implicit(X, damping: float, tol: float = 1e-6, max_iter: int = 200) -> np.ndarray:
    """PageRank on W = X X^T - diag(X X^T) without materialising W."""
    n = X.shape[0]
    XT = X.T.tocsr()
    selfsim = np.asarray(X.multiply(X).sum(axis=1)).ravel().astype(np.float64)
    deg = X @ (XT @ np.ones(n, dtype=np.float32))
    deg = np.asarray(deg, dtype=np.float64).ravel() - selfsim
    deg[deg < 1e-9] = 0.0
    dangling = deg == 0
    inv = np.zeros(n)
    inv[~dangling] = 1.0 / deg[~dangling]
    p = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        q = p * inv
        wq = np.asarray(X @ (XT @ q.astype(np.float32)), dtype=np.float64).ravel() - selfsim * q
        p_new = (1 - damping) / n + damping * (wq + p[dangling].sum() / n)
        if np.abs(p_new - p).sum() < tol:
            p = p_new
            break
        p = p_new
    return p


def _sim_matrix(X, floor: float):
    """Sparse cosine similarity with entries < floor (and the diagonal) removed,
    built in row blocks."""
    n = X.shape[0]
    XT = X.T.tocsc()
    blocks = []
    for s in range(0, n, BLOCK_ROWS):
        S = (X[s:s + BLOCK_ROWS] @ XT).tocoo()
        keep = (S.data >= floor) & (S.row + s != S.col) & (S.data > 0)
        blocks.append(sp.csr_matrix((S.data[keep], (S.row[keep], S.col[keep])),
                                    shape=(S.shape[0], n)))
    return sp.vstack(blocks).tocsr() if blocks else sp.csr_matrix((0, 0))


def _pagerank_explicit(W, damping: float, tol: float = 1e-6, max_iter: int = 200) -> np.ndarray:
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
    dangling = deg == 0
    inv = np.zeros(n)
    inv[~dangling] = 1.0 / deg[~dangling]
    WT = W.T.tocsr()
    p = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        p_new = (1 - damping) / n + damping * (np.asarray(WT @ (p * inv)).ravel() + p[dangling].sum() / n)
        if np.abs(p_new - p).sum() < tol:
            p = p_new
            break
        p = p_new
    return p


# --------------------------------------------------------------------------- tokens
def surface_lists(sentences: Sequence[str]) -> list[list[str]]:
    return [data.words(s) for s in sentences]


def _tokens(sentences, lemma_lists, use_lemmas: bool):
    if use_lemmas:
        return lemma_lists
    return surface_lists(sentences)


# --------------------------------------------------------------------------- rankings
def textrank_plan(sentences, lemma_lists, *, sim_floor: float, min_len: int, use_lemmas: bool,
                  damping: float = 0.85, token_lists=None, info: dict | None = None):
    """Per-window rankings for TextRank: list of (ranked_indices, owned_words)."""
    lengths = word_counts(sentences, lemma_lists)
    toks = token_lists if token_lists is not None else _tokens(sentences, lemma_lists, use_lemmas)
    stop = stopwords()
    plan = []
    wins = windows(len(sentences))
    for (s, e, os_, oe) in wins:
        idx = np.arange(s, e)
        idx = idx[lengths[idx] >= max(1, min_len)]
        own = idx[(idx >= os_) & (idx < oe)]
        if len(idx) == 0:
            plan.append((np.array([], dtype=np.int64), 0))
            continue
        X = _tfidf([_strip(toks[i], stop) for i in idx])
        if X is None or X.nnz == 0:
            scores = np.zeros(len(idx))
        elif sim_floor <= 0:
            scores = _pagerank_implicit(X, damping)
        else:
            scores = _pagerank_explicit(_sim_matrix(X, sim_floor), damping)
        mask = (idx >= os_) & (idx < oe)
        plan.append((_rank(scores[mask], idx[mask]), int(lengths[own].sum())))
    if info is not None:
        info["n_windows"] = len(wins)
    return plan


def lexrank_plan(sentences, lemma_lists, *, threshold, min_len: int = LEXRANK_MIN_LEN,
                 info: dict | None = None):
    """Degree centrality: threshold=None/'continuous' -> sum of cosines; float t ->
    number of neighbours with cosine >= t."""
    lengths = word_counts(sentences, lemma_lists)
    stop = stopwords()
    cont = threshold is None or threshold == "continuous"
    plan = []
    wins = windows(len(sentences))
    for (s, e, os_, oe) in wins:
        idx = np.arange(s, e)
        idx = idx[lengths[idx] >= max(1, min_len)]
        own = idx[(idx >= os_) & (idx < oe)]
        if len(idx) == 0:
            plan.append((np.array([], dtype=np.int64), 0))
            continue
        X = _tfidf([_strip(lemma_lists[i], stop) for i in idx])
        if X is None or X.nnz == 0:
            scores = np.zeros(len(idx))
        elif cont:
            selfsim = np.asarray(X.multiply(X).sum(axis=1)).ravel()
            scores = np.asarray(X @ (X.T @ np.ones(X.shape[0], dtype=np.float32))).ravel() - selfsim
        else:
            n = X.shape[0]
            XT = X.T.tocsc()
            scores = np.zeros(n)
            for b in range(0, n, BLOCK_ROWS):
                S = (X[b:b + BLOCK_ROWS] @ XT).tocoo()
                keep = (S.data >= float(threshold)) & (S.row + b != S.col)
                scores[b:b + S.shape[0]] = np.bincount(S.row[keep], minlength=S.shape[0])
        mask = (idx >= os_) & (idx < oe)
        plan.append((_rank(scores[mask], idx[mask]), int(lengths[own].sum())))
    if info is not None:
        info["n_windows"] = len(wins)
    return plan


# --------------------------------------------------------------------------- public selectors
def lead(sentences, budget_words, lengths=None, indicative_frac: float | None = None) -> list[int]:
    get = (lambda i: int(lengths[i])) if lengths is not None else (lambda i: data.count_words(sentences[i]))
    n = len(sentences)
    return fill(eligible(range(n), n, indicative_frac), get, budget_words)


def random_select(sentences, budget_words, seed, lengths=None,
                  indicative_frac: float | None = None) -> list[int]:
    """The permutation is drawn over all sentences (same rng stream as the
    non-indicative variant); the indicative mask then drops ineligible indices."""
    rng = np.random.default_rng(seed)
    n = len(sentences)
    order = eligible(rng.permutation(n), n, indicative_frac)
    get = (lambda i: int(lengths[i])) if lengths is not None else (lambda i: data.count_words(sentences[i]))
    return fill(order, get, budget_words)


def textrank(sentences, lemma_lists, budget_words, *, sim_floor, min_len, use_lemmas,
             damping=0.85, info: dict | None = None, indicative_frac: float | None = None) -> list[int]:
    lengths = word_counts(sentences, lemma_lists)
    plan = textrank_plan(sentences, lemma_lists, sim_floor=sim_floor, min_len=min_len,
                         use_lemmas=use_lemmas, damping=damping, info=info)
    plan = mask_plan(plan, lengths, len(sentences), indicative_frac)
    return fill_ranked(plan, lengths, budget_words)


def lexrank(sentences, lemma_lists, budget_words, *, threshold, info: dict | None = None,
            indicative_frac: float | None = None) -> list[int]:
    lengths = word_counts(sentences, lemma_lists)
    plan = lexrank_plan(sentences, lemma_lists, threshold=threshold, info=info)
    plan = mask_plan(plan, lengths, len(sentences), indicative_frac)
    return fill_ranked(plan, lengths, budget_words)


# --------------------------------------------------------------------------- greedy oracle
def r2_counts(cand_lemmas: Sequence[str], ref_bigrams: Counter, ref_total: int) -> float:
    """ROUGE-2 F of a lemma sequence against reference bigram counts."""
    cb = Counter(zip(cand_lemmas, cand_lemmas[1:]))
    ct = max(0, len(cand_lemmas) - 1)
    if ct == 0 or ref_total == 0:
        return 0.0
    ov = sum(min(c, ref_bigrams[g]) for g, c in cb.items() if g in ref_bigrams)
    p, r = ov / ct, ov / ref_total
    return 0.0 if ov == 0 else 2 * p * r / (p + r)


def fast_r2(selected: Sequence[int], lemma_lists, reference_lemmas: Sequence[str]) -> float:
    """ROUGE-2 lemma F of the concatenation of `selected` sentences (source order)
    against the reference lemmas; bigrams cross sentence boundaries exactly as
    rouge-score sees the space-joined text."""
    rb = Counter(zip(reference_lemmas, reference_lemmas[1:]))
    cand = [t for i in sorted(selected) for t in lemma_lists[i]]
    return r2_counts(cand, rb, max(0, len(reference_lemmas) - 1))


def greedy_oracle(sentences, lemma_lists, reference, budget_words, *, reference_lemmas=None,
                  info: dict | None = None, indicative_frac: float | None = None) -> list[int]:
    """Greedily add the sentence that most increases ROUGE-2 lemma F (exact, with
    cross-sentence bigrams of the source-order concatenation) until no sentence
    improves it or the budget is reached. `budget_words="oracle"` = reference words.

    Candidate pool: sentences with at least one internal bigram present in the
    reference (a sentence that can only gain through a boundary bigram is ignored).
    `indicative_frac` restricts the pool to sentences with index < f x n (indicative
    extractive ceiling); the target is still the full reference."""
    ref = list(reference_lemmas) if reference_lemmas is not None else data.lemmas(reference)
    if budget_words == "oracle":
        budget_words = len(ref)
    rb = Counter(zip(ref, ref[1:]))
    R = max(0, len(ref) - 1)
    lengths = word_counts(sentences, lemma_lists)
    cap = budget_words * (1.0 + TOLERANCE)
    # per-sentence matched bigram counts (internal)
    cand_bg = {}
    for i, l in enumerate(lemma_lists):
        if len(l) == 0:
            continue
        m = Counter(g for g in zip(l, l[1:]) if g in rb)
        if m:
            cand_bg[i] = m
    cand_occ: dict = {}              # occurrences of reference bigrams in the current candidate
    sel: list[int] = []
    ov, C, total_words = 0, 0, 0     # overlap, candidate bigram count, words
    best_f = 0.0

    def boundary(i):
        """Boundary bigrams added / removed when sentence i is inserted into `sel`."""
        l = lemma_lists[i]
        pos = bisect.bisect_left(sel, i)
        a = sel[pos - 1] if pos > 0 else None
        b = sel[pos] if pos < len(sel) else None
        add, rem = [], []
        if a is not None:
            add.append((lemma_lists[a][-1], l[0]))
        if b is not None:
            add.append((l[-1], lemma_lists[b][0]))
        if a is not None and b is not None:
            rem.append((lemma_lists[a][-1], lemma_lists[b][0]))
        return add, rem

    def gain(i):
        add, rem = boundary(i)
        dC = (len(lemma_lists[i]) - 1) + len(add) - len(rem)
        d = {}
        for g in add:
            if g in rb:
                d[g] = d.get(g, 0) + 1
        for g in rem:
            if g in rb:
                d[g] = d.get(g, 0) - 1
        d_ov = 0
        for g, c in cand_bg[i].items():
            c += d.pop(g, 0)
            o, r = cand_occ.get(g, 0), rb[g]
            d_ov += min(o + c, r) - min(o, r)
        for g, c in d.items():
            o, r = cand_occ.get(g, 0), rb[g]
            d_ov += min(o + c, r) - min(o, r)
        return d_ov, dC, add, rem

    if indicative_frac is None:
        pool = set(cand_bg)
    else:
        pool = set(eligible(sorted(cand_bg), len(lemma_lists), indicative_frac))
    while pool and R > 0:
        best = None
        for i in pool:
            if total_words + int(lengths[i]) > cap:
                continue
            d_ov, dC, add, rem = gain(i)
            nov, nC = ov + d_ov, C + dC
            f = 0.0 if nov <= 0 or nC <= 0 else 2 * nov / (nC + R)
            if f > best_f + 1e-12 and (best is None or f > best[0] or (f == best[0] and i < best[1])):
                best = (f, i, d_ov, dC, add, rem)
        if best is None:
            break
        f, i, d_ov, dC, add, rem = best
        for g in rem:
            if g in rb:
                cand_occ[g] = cand_occ.get(g, 0) - 1
        for g in add:
            if g in rb:
                cand_occ[g] = cand_occ.get(g, 0) + 1
        for g, c in cand_bg[i].items():
            cand_occ[g] = cand_occ.get(g, 0) + c
        bisect.insort(sel, i)
        pool.discard(i)
        ov, C, best_f = ov + d_ov, C + dC, f
        total_words += int(lengths[i])
        if total_words >= budget_words:
            break
    if info is not None:
        info["oracle_r2_fast"] = best_f
        info["oracle_budget"] = int(budget_words)
    return sel


# =========================================================================== runner
# Shared by scripts/10_run_extractive.py and scripts/11_tune_extractive.py.
METHODS = ("lead", "random", "textrank", "lexrank", "oracle")
MAX_WORKERS = 24


def load_doc(ex):
    """(sentences, lemma_lists) via the shared disk cache; retries on cache-write
    races with other agents and falls back to computing in memory."""
    import pickle
    for attempt in range(4):
        try:
            return data.doc_sentences(ex), data.doc_sentence_lemmas(ex)
        except (PermissionError, OSError, EOFError, pickle.UnpicklingError):
            time.sleep(1 + 2 * attempt)
    S = data.sentences(ex.source_text)
    return S, [data.lemmas(s) for s in S]


def source_words(ex) -> int:
    """data.count_words(source_text), disk-cached under cache/source_words."""
    try:
        p, v = data.cached("source_words", ("v1", ex.id, str(ex.source_characters)))
        if v is None:
            v = data.count_words(ex.source_text)
            try:
                data.cache_put(p, v)
            except OSError:
                pass
        return int(v)
    except OSError:
        return data.count_words(ex.source_text)


def budget_for(cfg: dict, src_words: int, ref_words: int) -> int:
    mode = cfg.get("budget_mode", "ratio")
    if mode == "ratio":
        return data.length_budget(src_words, "ratio", ratio=cfg.get("ratio", data.TRAIN_MEDIAN_RATIO))
    if mode == "fixed":
        return data.length_budget(src_words, "fixed")
    if mode == "oracle":
        return data.length_budget(src_words, "oracle", fixed=ref_words)
    raise ValueError(mode)


def _graph_key(method, cfg):
    if method == "textrank":
        return ("tr", float(cfg["sim_floor"]), int(cfg["min_len"]), bool(cfg["use_lemmas"]))
    if method == "lexrank":
        return ("lr", str(cfg["threshold"]))
    return None


def process_doc(task):
    """task = (example, method, [cfg, ...]) -> dict with one result per cfg."""
    ex, method, cfgs = task
    t0 = time.perf_counter()
    S, L = load_doc(ex)
    t_load = time.perf_counter() - t0
    lengths = word_counts(S, L)
    sw = source_words(ex)
    ref_lemmas = data.lemmas(ex.summary) if method == "oracle" else None
    ref_words = len(ref_lemmas) if ref_lemmas is not None else data.count_words(ex.summary)
    plans, surf, out = {}, None, []
    for cfg in cfgs:
        t1 = time.perf_counter()
        b = budget_for(cfg, sw, ref_words)
        ind = cfg.get("indicative_frac")
        info: dict = {}
        if method == "lead":
            sel = lead(S, b, lengths=lengths, indicative_frac=ind)
        elif method == "random":
            sel = random_select(S, b, int(cfg["seed"]), lengths=lengths, indicative_frac=ind)
        elif method in ("textrank", "lexrank"):
            key = _graph_key(method, cfg)
            if key not in plans:
                tg = time.perf_counter()
                if method == "textrank":
                    if not cfg["use_lemmas"] and surf is None:
                        surf = surface_lists(S)
                    plans[key] = (textrank_plan(
                        S, L, sim_floor=float(cfg["sim_floor"]), min_len=int(cfg["min_len"]),
                        use_lemmas=bool(cfg["use_lemmas"]), damping=float(cfg.get("damping", 0.85)),
                        token_lists=None if cfg["use_lemmas"] else surf, info=info), dict(info),
                        time.perf_counter() - tg)
                else:
                    th = cfg["threshold"]
                    th = "continuous" if th in (None, "continuous") else float(th)
                    plans[key] = (lexrank_plan(S, L, threshold=th, info=info), dict(info),
                                  time.perf_counter() - tg)
            plan, info, _ = plans[key]
            info = dict(info)
            sel = fill_ranked(mask_plan(plan, lengths, len(S), ind), lengths, b)
        elif method == "oracle":
            sel = greedy_oracle(S, L, ex.summary, b, reference_lemmas=ref_lemmas, info=info,
                                indicative_frac=ind)
        else:
            raise ValueError(method)
        dt = time.perf_counter() - t1
        if method in ("textrank", "lexrank"):
            # charge the graph time to every config that shares it
            dt += plans[_graph_key(method, cfg)][2]
        if ind is not None:
            info["indicative_cut"] = indicative_cut(len(S), ind)
        out.append({"sentence_indices": sel, "summary": " ".join(S[i] for i in sel),
                    "budget": b, "words": int(lengths[sel].sum()) if sel else 0,
                    "seconds": dt, "info": info})
    return {"id": ex.id, "n_sentences": len(S), "source_words": sw, "ref_words": ref_words,
            "load_seconds": t_load, "results": out}


def run_docs(examples, method, cfgs, workers: int = MAX_WORKERS, progress=None):
    """Run `process_doc` over examples in a process pool (largest documents first).
    Returns results keyed by id, in the split's order."""
    import multiprocessing as mp
    order = sorted(examples, key=lambda e: -e.source_characters)
    tasks = [(e, method, cfgs) for e in order]
    res = {}
    workers = max(1, min(workers, len(tasks)))
    if workers == 1:
        it = map(process_doc, tasks)
        for k, r in enumerate(it, 1):
            res[r["id"]] = r
            if progress:
                progress(k, len(tasks), r)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(process_doc, tasks, chunksize=1), 1):
                res[r["id"]] = r
                if progress:
                    progress(k, len(tasks), r)
    return [res[e.id] for e in examples]


def warm_doc(ex):
    t = time.perf_counter()
    S, L = load_doc(ex)
    source_words(ex)
    return ex.id, len(S), time.perf_counter() - t


# --------------------------------------------------------------------------- scoring
def _score_one(task):
    from . import rouge_ru
    cand, ref, norms = task
    out = {}
    for norm in norms:
        r = rouge_ru.rouge(cand, ref, norm=norm)
        for k, v in r.items():
            out[f"{k}_{norm}"] = v
    return out


def score_pairs(pairs, norms=("lemma",), workers: int = MAX_WORKERS):
    """pairs: list of (candidate, reference) -> list of score dicts (fractions)."""
    import multiprocessing as mp
    tasks = [(c, r, tuple(norms)) for c, r in pairs]
    if workers <= 1 or len(tasks) < 4:
        return [_score_one(t) for t in tasks]
    with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        return pool.map(_score_one, tasks, chunksize=1)


def mean_scores(rows):
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
