"""Evaluation measures of docs/SPEC.md §4 (items 1-11).

Conventions
-----------
* Scores are x100 (ROUGE, BERTScore, BLEU, chrF, every "share"/"rate"/"recall"),
  except ratios and counts: words, CR, length ratio, fragment coverage (0..1, as in
  Grusky et al. 2018), fragment density (mean squared fragment length), JSD (bits,
  0..1), coherence mean cosine (-1..1) and coherence CV.
* A value that is undefined for a document (e.g. absent-name share of a summary
  without names) is ``None``; corpus means skip ``None``.
* Words / lemmas / sentences come from ``brifly.data`` (razdel + pymorphy3); source
  lemmas are read from the disk cache ``data.doc_sentence_lemmas`` and never
  re-lemmatised.

Entry points
------------
``doc_metrics_cpu(ex, candidate, sentence_indices=None, mode="system")``
    every CPU measure for one document (items 1, 3-8, 10, 11). Picklable, used by a
    process pool in ``scripts/90_evaluate.py`` / ``scripts/91_reference_stats.py``.
``bertscore(cands, refs)``        item 2, windowed BERTScore (GPU if available).
``coherence(texts)``              item 9, adapted coherence CV (GPU if available).
Lower-level helpers (``matching_stats``, ``fragments``, ``novel_ngram_shares``,
``jsd``, ``proper_names``, ``NameMatcher`` ...) are public for reuse.
"""
from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

from . import data, rouge_ru

# --------------------------------------------------------------------------- constants
BERTSCORE_MODEL = "FacebookAI/xlm-roberta-large"
BERTSCORE_LAYER = 17            # bert-score default for xlm-roberta-large
BERTSCORE_WINDOW = 510          # content tokens per window (+ <s> and </s> = 512)
BERTSCORE_BATCH = 16
COHERENCE_MODEL = "intfloat/multilingual-e5-base"
COHERENCE_PREFIX = "query: "
TAIL_REF_SENT = 0.15            # resolution leakage: last 15 % of reference sentences
TAIL_SRC_SENT = 0.10            # last 10 % of source sentences
FIRSTHALF_REF_SENT = 0.5        # indicative view: first ceil(k/2) reference sentences
NOVEL_N = (1, 2, 3, 4)


def _f(x):
    return None if x is None else float(x)


# --------------------------------------------------------------------------- source index
def _retry(fn, *a, tries: int = 5):
    """Other agents share the lemma cache; a concurrent os.replace on Windows can
    raise PermissionError. Retry a few times."""
    for k in range(tries):
        try:
            return fn(*a)
        except (PermissionError, EOFError, OSError):
            if k == tries - 1:
                raise
            time.sleep(0.5 + k)


class SourceIndex:
    """Integer-coded lemma sequence of a source with a position index.

    ``ids``      np.int32 array of lemma ids (source sentences flattened)
    ``vocab``    lemma -> id
    ``sent_starts`` start offset of every sentence in ``ids``
    """

    def __init__(self, sent_lemmas: list[list[str]], raw_text: str):
        self.sent_lemmas = sent_lemmas
        vocab: dict[str, int] = {}
        flat: list[int] = []
        starts = []
        for s in sent_lemmas:
            starts.append(len(flat))
            for l in s:
                i = vocab.get(l)
                if i is None:
                    i = vocab[l] = len(vocab)
                flat.append(i)
        self.vocab = vocab
        self.ids = np.asarray(flat, dtype=np.int32)
        self.sent_starts = np.asarray(starts, dtype=np.int64)
        self.n_words = len(flat)
        self.n_sents = len(sent_lemmas)
        V = len(vocab)
        self.counts = np.bincount(self.ids, minlength=V) if V else np.zeros(0, int)
        self._order = np.argsort(self.ids, kind="stable")
        self._bounds = np.concatenate([[0], np.cumsum(self.counts)])
        self.raw_text = raw_text
        self._names: "NameMatcher | None" = None

    @classmethod
    def from_example(cls, ex: data.Example) -> "SourceIndex":
        return cls(_retry(data.doc_sentence_lemmas, ex), ex.source_text)

    def positions(self, t: int) -> np.ndarray:
        return self._order[self._bounds[t]:self._bounds[t + 1]]

    def encode(self, lem: Sequence[str]) -> np.ndarray:
        g = self.vocab.get
        return np.asarray([g(l, -1) for l in lem], dtype=np.int32)

    @property
    def names(self) -> "NameMatcher":
        if self._names is None:
            self._names = NameMatcher(self.vocab.keys(), self.raw_text)
        return self._names


# --------------------------------------------------------------------------- matching statistics
def _common_prefix(S: np.ndarray, i: int, A: np.ndarray, p: int) -> int:
    k = min(len(S) - i, len(A) - p)
    if k <= 0:
        return 0
    eq = S[i:i + k] == A[p:p + k]
    if eq.all():
        return k
    return int(np.argmin(eq))


def matching_stats(S: np.ndarray, src: SourceIndex) -> np.ndarray:
    """ms[i] = length of the longest prefix of S[i:] that occurs contiguously in the
    source. Exact; numpy candidate narrowing, direct extension when few candidates."""
    A = src.ids
    nA, nS = len(A), len(S)
    ms = np.zeros(nS, dtype=np.int64)
    for i in range(nS):
        t = int(S[i])
        if t < 0:
            continue
        cand = src.positions(t)
        L = 1
        while i + L < nS and cand.size:
            if cand.size <= 8:
                best = L
                for p in cand.tolist():
                    m = L + _common_prefix(S, i + L, A, p + L)
                    if m > best:
                        best = m
                L = best
                break
            c = cand[cand + L < nA]
            c = c[A[c + L] == S[i + L]]
            if c.size == 0:
                break
            cand = c
            L += 1
        ms[i] = L
    return ms


def novel_ngram_shares(ms: np.ndarray, ns: Iterable[int] = NOVEL_N) -> dict[int, float | None]:
    """Share (x100) of summary n-grams (with repetition) absent from the source:
    the n-gram at i is present iff ms[i] >= n."""
    out = {}
    for n in ns:
        m = len(ms) - n + 1
        out[n] = None if m <= 0 else 100.0 * float(np.mean(ms[:m] < n))
    return out


def fragments(ms: np.ndarray) -> list[int]:
    """Greedy extractive fragments of Grusky et al. (2018): from position i take the
    longest shared fragment starting there, jump past it; skip unmatched tokens."""
    out, i, n = [], 0, len(ms)
    while i < n:
        L = int(ms[i])
        if L > 0:
            out.append(L)
            i += L
        else:
            i += 1
    return out


def coverage_density(ms: np.ndarray) -> tuple[float | None, float | None]:
    n = len(ms)
    if n == 0:
        return None, None
    fr = fragments(ms)
    return sum(fr) / n, sum(f * f for f in fr) / n


def jsd_counts(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    p = p_counts / p_counts.sum()
    q = q_counts / q_counts.sum()
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kp = np.where(p > 0, p * np.log2(p / m), 0.0).sum()
        kq = np.where(q > 0, q * np.log2(q / m), 0.0).sum()
    return float(0.5 * kp + 0.5 * kq)


def jsd_lemmas(src: SourceIndex, summ_lemmas: Sequence[str]) -> float | None:
    if not summ_lemmas or src.n_words == 0:
        return None
    V = len(src.vocab)
    extra: dict[str, int] = {}
    ids = []
    for l in summ_lemmas:
        i = src.vocab.get(l)
        if i is None:
            i = extra.setdefault(l, V + len(extra))
        ids.append(i)
    W = V + len(extra)
    q = np.bincount(np.asarray(ids), minlength=W).astype(float)
    p = np.zeros(W)
    p[:V] = src.counts
    return jsd_counts(p, q)


# --------------------------------------------------------------------------- proper names
_WORD_SPLIT = re.compile(r"\w+", re.UNICODE)


def _yo(s: str) -> str:
    return s.replace("ё", "е")


_NAME_TAGS = {"Name", "Surn", "Patr", "Geox"}


def _first_parse_is_name(token: str) -> bool:
    p = data._morph().parse(token)
    return bool(p) and bool(_NAME_TAGS & set(p[0].tag.grammemes))


def proper_names(text: str) -> set[str]:
    """Lemmas of proper-name tokens: token capitalised in the text and its
    lowercase form tagged Name/Surn/Patr/Geox on any parse (``data.is_proper_name``).
    A sentence-initial token (capitalised anyway) counts only if its most probable
    pymorphy3 parse is a name, which drops "По", "Герой" etc."""
    out = set()
    for sent in data.sentences(text):
        for j, tok in enumerate(data.words(sent, lowercase=False)):
            if not tok[:1].isupper():
                continue
            low = tok.lower()
            if not data.is_proper_name(low):
                continue
            if j == 0 and not _first_parse_is_name(low):
                continue
            out.add(data.lemma(low))
    return out


class NameMatcher:
    """Lenient / strict presence of a name lemma in a target text (source or
    candidate). lenient: exact lemma. strict: also ё/е variant, a target lemma with
    the same first 5 characters, or a target word (raw text) starting with the
    name's first 4 characters."""

    def __init__(self, lemma_set: Iterable[str], raw_text: str):
        self.lemmas = set(lemma_set)
        self.lemmas_e = {_yo(l) for l in self.lemmas}
        self.p5 = {l[:5] for l in self.lemmas_e if len(l) >= 5}
        self.w4 = {w[:4] for w in _WORD_SPLIT.findall(_yo(raw_text.lower())) if len(w) >= 4}

    def lenient(self, name: str) -> bool:
        return name in self.lemmas

    def strict(self, name: str) -> bool:
        if name in self.lemmas:
            return True
        ne = _yo(name)
        if ne in self.lemmas_e:
            return True
        if len(ne) >= 5 and ne[:5] in self.p5:
            return True
        if len(ne) >= 4 and ne[:4] in self.w4:
            return True
        return False


def absent_names(names: set[str], target: NameMatcher) -> dict:
    n = len(names)
    al = sum(1 for x in names if not target.lenient(x))
    ast = sum(1 for x in names if not target.strict(x))
    return {
        "names_n": n,
        "absent_lenient_share": None if n == 0 else 100.0 * al / n,
        "absent_strict_share": None if n == 0 else 100.0 * ast / n,
        "absent_lenient_any": 100.0 if al else 0.0,
        "absent_strict_any": 100.0 if ast else 0.0,
    }


def character_coverage(ref_names: set[str], cand_lemmas: Sequence[str], cand_text: str) -> float | None:
    if not ref_names:
        return None
    m = NameMatcher(cand_lemmas, cand_text)
    return 100.0 * sum(1 for x in ref_names if m.strict(x)) / len(ref_names)


# --------------------------------------------------------------------------- endings
def resolution_leakage(ref_sents: list[str], cand_lemmas: Sequence[str]) -> float | None:
    """ROUGE-1 lemma recall (x100) of the last 15 % of reference sentences against
    the candidate (clipped unigram overlap / tail unigrams, as rouge-score)."""
    if not ref_sents:
        return None
    k = max(1, math.ceil(TAIL_REF_SENT * len(ref_sents)))
    tail = Counter(data.lemmas(" ".join(ref_sents[-k:])))
    tot = sum(tail.values())
    if tot == 0:
        return None
    c = Counter(cand_lemmas)
    return 100.0 * sum(min(v, c[t]) for t, v in tail.items()) / tot


def reference_first_half(ref_sents: list[str]) -> str:
    """First ceil(k/2) razdel sentences of the reference (k = its sentence count),
    space-joined. Empty string for an empty reference."""
    if not ref_sents:
        return ""
    h = math.ceil(FIRSTHALF_REF_SENT * len(ref_sents))
    return " ".join(ref_sents[:h])


def rouge_firsthalf(candidate: str, ref_sents: list[str], ref_words: int) -> dict:
    """Indicative view: lemma ROUGE-1/2/L F (x100) of the candidate against the FIRST
    HALF of the reference (``reference_first_half``), and the share (x100) of the
    reference's words that lie in that half."""
    half = reference_first_half(ref_sents)
    out = {"firsthalf_share_of_words": (100.0 * data.count_words(half) / ref_words) if ref_words else None}
    if not half:
        out.update({f"rouge{t}_lemma_firsthalf_f": None for t in ("1", "2", "L")})
        return out
    r = rouge_ru.rouge(candidate, half, norm="lemma")
    for t in ("1", "2", "L"):
        out[f"rouge{t}_lemma_firsthalf_f"] = 100.0 * r[f"rouge{t}"]
    return out


def tail_share_indices(indices: Sequence[int], n_src_sents: int) -> float | None:
    """Share (x100) of selected source sentences in the last 10 % of the source."""
    if not indices or n_src_sents == 0:
        return None
    thr = (1.0 - TAIL_SRC_SENT) * n_src_sents
    return 100.0 * sum(1 for i in indices if i >= thr) / len(indices)


def align_to_source(summ_sent_lemmas: list[list[str]], src: SourceIndex) -> np.ndarray:
    """Index of the best source sentence for every summary sentence: cosine of
    binary lemma vectors weighted by source-sentence idf."""
    from scipy import sparse
    V = len(src.vocab)
    nS = src.n_sents
    if nS == 0 or V == 0:
        return np.zeros(0, dtype=np.int64)
    # source sentence x lemma binary matrix
    row = np.repeat(np.arange(nS), np.diff(np.append(src.sent_starts, src.n_words)))
    M = sparse.csr_matrix((np.ones(len(src.ids), dtype=np.float32), (row, src.ids)), shape=(nS, V))
    M.sum_duplicates()
    M.data[:] = 1.0                                # binary bag of lemmas
    df = np.asarray(M.sum(axis=0)).ravel()
    idf = np.log((nS + 1) / (df + 1)) + 1.0
    Mw = M.multiply(idf[None, :]).tocsr()
    src_norm = np.sqrt(np.asarray(Mw.multiply(Mw).sum(axis=1)).ravel()) + 1e-9
    rows, cols = [], []
    for r, sl in enumerate(summ_sent_lemmas):
        for t in {src.vocab[l] for l in sl if l in src.vocab}:
            rows.append(r)
            cols.append(t)
    Q = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(summ_sent_lemmas), V))
    Qw = Q.multiply(idf[None, :]).tocsr()
    q_norm = np.sqrt(np.asarray(Qw.multiply(Qw).sum(axis=1)).ravel()) + 1e-9
    sim = (Qw @ Mw.T).toarray() / q_norm[:, None] / src_norm[None, :]
    best = sim.argmax(axis=1)
    best[np.asarray(Q.sum(axis=1)).ravel() == 0] = -1
    return best


def tail_share_aligned(summ_sent_lemmas: list[list[str]], src: SourceIndex) -> float | None:
    """Share (x100) of summary sentences whose best-aligned source sentence lies in
    the last 10 % of the source (reference-side / abstractive counterpart of
    ``tail_share_indices``)."""
    if not summ_sent_lemmas:
        return None
    best = align_to_source(summ_sent_lemmas, src)
    best = best[best >= 0]
    if best.size == 0:
        return None
    return 100.0 * float(np.mean(best >= (1.0 - TAIL_SRC_SENT) * src.n_sents))


# --------------------------------------------------------------------------- reference-based
def rouge_all(candidate: str, reference: str) -> dict:
    out = {}
    for norm in ("lemma", "surface"):
        prf = rouge_ru.rouge_prf(candidate, reference, norm=norm)
        for k, v in prf.items():
            for m in ("p", "r", "f"):
                out[f"{k}_{norm}_{m}"] = 100.0 * v[m]
    return out


_BLEU = None
_CHRF = None


def bleu_lemma(cand_lemma_str: str, ref_lemma_str: str) -> float:
    global _BLEU
    if _BLEU is None:
        from sacrebleu.metrics import BLEU
        _BLEU = BLEU(tokenize="none", effective_order=True)
    return float(_BLEU.sentence_score(cand_lemma_str, [ref_lemma_str]).score)


def chrf(candidate: str, reference: str) -> float:
    global _CHRF
    if _CHRF is None:
        from sacrebleu.metrics import CHRF
        _CHRF = CHRF()
    return float(_CHRF.sentence_score(candidate, [reference]).score)


def corpus_bleu_chrf(cand_lemma_strs, ref_lemma_strs, cands, refs) -> dict:
    from sacrebleu.metrics import BLEU, CHRF
    return {
        "bleu_lemma_corpus": float(BLEU(tokenize="none").corpus_score(list(cand_lemma_strs), [list(ref_lemma_strs)]).score),
        "chrf_corpus": float(CHRF().corpus_score(list(cands), [list(refs)]).score),
    }


# --------------------------------------------------------------------------- per-document CPU bundle
def doc_metrics_cpu(ex: data.Example, candidate: str, sentence_indices: Sequence[int] | None = None,
                    mode: str = "system") -> dict:
    """All CPU measures for one document.

    mode="system":    candidate vs reference (items 1, 3) + reference-free (4-8)
                      + indicative (10, 11, 12 = ROUGE vs the reference's first half).
    mode="reference": ``candidate`` is the reference summary itself; only the
                      reference-free items 4-8 and the source-tail alignment of 11.
    Returns a flat dict; keys starting with "_" are auxiliary (lemma strings for
    corpus BLEU) and are removed by the caller.
    """
    t0 = time.perf_counter()
    candidate = candidate or ""
    src = SourceIndex.from_example(ex)
    c_lem = data.lemmas(candidate)
    c_sents = data.sentences(candidate)
    S = src.encode(c_lem)
    ms = matching_stats(S, src)
    nw = len(c_lem)
    out: dict = {"id": ex.id}

    # 4. length
    out["words"] = nw
    out["src_words"] = src.n_words
    out["cr"] = (src.n_words / nw) if nw else None
    # 5. novel n-grams
    for n, v in novel_ngram_shares(ms).items():
        out[f"novel{n}"] = v
    # 6. fragments
    cov, den = coverage_density(ms)
    out["coverage"], out["density"] = cov, den
    # 7. JSD
    out["jsd"] = jsd_lemmas(src, c_lem)
    # 8. absent names
    c_names = proper_names(candidate)
    out.update(absent_names(c_names, src.names))
    # 11b. source-tail alignment (abstractive-friendly) + indices variant
    c_sent_lem = [data.lemmas(s) for s in c_sents]
    out["tail10_aligned"] = tail_share_aligned(c_sent_lem, src)
    if sentence_indices is not None:
        out["tail10_indices"] = tail_share_indices(list(sentence_indices), src.n_sents)

    if mode == "system":
        ref = ex.summary
        r_lem = data.lemmas(ref)
        r_sents = data.sentences(ref)
        out["ref_words"] = len(r_lem)
        out["len_ratio"] = (nw / len(r_lem)) if r_lem else None
        # 1. ROUGE
        out.update(rouge_all(candidate, ref))
        # 3. BLEU (lemma strings, tokenize=none) and chrF (surface)
        cls, rls = " ".join(c_lem), " ".join(r_lem)
        out["bleu_lemma"] = bleu_lemma(cls, rls) if c_lem else 0.0
        out["chrf"] = chrf(candidate, ref)
        out["_cand_lemma_str"], out["_ref_lemma_str"] = cls, rls
        # 10. character coverage
        out["char_coverage"] = character_coverage(proper_names(ref), c_lem, candidate)
        # 11. resolution leakage
        out["resolution_leakage"] = resolution_leakage(r_sents, c_lem)
        # 12. ROUGE against the first half of the reference (indicative view)
        out.update(rouge_firsthalf(candidate, r_sents, len(r_lem)))
    out["_cpu_s"] = time.perf_counter() - t0
    return out


def doc_metrics_cpu_star(args):
    return doc_metrics_cpu(*args)


# --------------------------------------------------------------------------- GPU models (lazy)
_MODELS: dict = {}


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _xlmr():
    if "xlmr" not in _MODELS:
        import torch
        from transformers import AutoModel, AutoTokenizer
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        dev = _device()
        tok = AutoTokenizer.from_pretrained(BERTSCORE_MODEL)
        model = AutoModel.from_pretrained(BERTSCORE_MODEL)
        model.encoder.layer = torch.nn.ModuleList(list(model.encoder.layer[:BERTSCORE_LAYER]))
        model.pooler = None
        dtype = torch.float16 if dev == "cuda" else torch.float32
        model = model.to(dev, dtype=dtype).eval()
        _MODELS["xlmr"] = (tok, model, dev, dtype)
    return _MODELS["xlmr"]


def _e5():
    if "e5" not in _MODELS:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = _device()
        m = SentenceTransformer(COHERENCE_MODEL, device=dev)
        if dev == "cuda":
            m = m.half()
        _MODELS["e5"] = m
    return _MODELS["e5"]


def free_models() -> None:
    _MODELS.clear()
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _embed_windowed(texts: list[str], batch_size: int = BERTSCORE_BATCH):
    """Token embeddings (layer 17, special tokens dropped, L2-normalised, float32 on
    the model device) of every text, embedded in non-overlapping 510-token windows."""
    import torch
    tok, model, dev, dtype = _xlmr()
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    ids_per_text = [tok(t, add_special_tokens=False, verbose=False)["input_ids"] if t else [] for t in texts]
    windows = []                      # (text_idx, window_idx, ids)
    for ti, ids in enumerate(ids_per_text):
        for wi, s in enumerate(range(0, len(ids), BERTSCORE_WINDOW)):
            windows.append((ti, wi, ids[s:s + BERTSCORE_WINDOW]))
    order = sorted(range(len(windows)), key=lambda k: -len(windows[k][2]))
    outs: dict[tuple[int, int], torch.Tensor] = {}
    with torch.inference_mode():
        for b in range(0, len(order), batch_size):
            batch = [windows[k] for k in order[b:b + batch_size]]
            Lmax = max(len(w[2]) for w in batch) + 2
            inp = torch.full((len(batch), Lmax), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), Lmax), dtype=torch.long)
            for r, (_, _, ids) in enumerate(batch):
                seq = [cls_id] + ids + [sep_id]
                inp[r, :len(seq)] = torch.tensor(seq)
                att[r, :len(seq)] = 1
            h = model(input_ids=inp.to(dev), attention_mask=att.to(dev)).last_hidden_state
            for r, (ti, wi, ids) in enumerate(batch):
                outs[(ti, wi)] = h[r, 1:1 + len(ids)].float()
    res = []
    for ti, ids in enumerate(ids_per_text):
        nwin = (len(ids) + BERTSCORE_WINDOW - 1) // BERTSCORE_WINDOW
        if nwin == 0:
            res.append(None)
            continue
        e = torch.cat([outs[(ti, wi)] for wi in range(nwin)], dim=0)
        res.append(e / e.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    return res


def _greedy(c, r, chunk: int = 4096) -> tuple[float, float, float]:
    import torch
    if c is None or r is None:
        return 0.0, 0.0, 0.0
    pmax = []
    rmax = torch.full((r.shape[0],), -2.0, device=r.device)
    for s in range(0, c.shape[0], chunk):
        sim = c[s:s + chunk] @ r.T
        pmax.append(sim.max(dim=1).values)
        rmax = torch.maximum(rmax, sim.max(dim=0).values)
    P = torch.cat(pmax).mean().item()
    R = rmax.mean().item()
    F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return P, R, F


def bertscore(cands: list[str], refs: list[str], docs_per_group: int = 16,
              batch_size: int = BERTSCORE_BATCH, progress: bool = False) -> list[dict]:
    """Windowed BERTScore (x100): xlm-roberta-large layer 17, 510-token windows with
    stride 510, special tokens dropped, greedy max-cosine matching over the full
    token sets, no idf, no baseline rescaling."""
    assert len(cands) == len(refs)
    out = []
    for g in range(0, len(cands), docs_per_group):
        cs, rs = cands[g:g + docs_per_group], refs[g:g + docs_per_group]
        emb = _embed_windowed(list(cs) + list(rs), batch_size=batch_size)
        k = len(cs)
        for j in range(k):
            P, R, F = _greedy(emb[j], emb[k + j])
            out.append({"bertscore_p": 100 * P, "bertscore_r": 100 * R, "bertscore_f": 100 * F})
        del emb
        if progress:
            print(f"  bertscore {min(g + docs_per_group, len(cands))}/{len(cands)}", flush=True)
    return out


def coherence(texts: list[str], batch_size: int = 64) -> list[dict]:
    """Adapted coherence CV (after Akhmetova et al. 2026): e5 embeddings of the
    summary's sentences ("query: " prefix), cosine of adjacent pairs; returns the
    mean adjacent similarity and its coefficient of variation (population SD /
    mean). Mean needs >= 2 sentences, CV >= 3."""
    model = _e5()
    sents = [data.sentences(t or "") for t in texts]
    flat = [COHERENCE_PREFIX + s for ss in sents for s in ss]
    if flat:
        E = model.encode(flat, batch_size=batch_size, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    else:
        E = np.zeros((0, 768), np.float32)
    out, k = [], 0
    for ss in sents:
        e = E[k:k + len(ss)]
        k += len(ss)
        if len(ss) < 2:
            out.append({"coh_mean": None, "coh_cv": None, "summary_sents": len(ss)})
            continue
        sims = (e[:-1] * e[1:]).sum(axis=1)
        mu = float(sims.mean())
        cv = float(sims.std() / mu) if (len(sims) >= 2 and mu > 0) else None
        out.append({"coh_mean": mu, "coh_cv": cv, "summary_sents": len(ss)})
    return out


# --------------------------------------------------------------------------- aggregation helpers
def corpus_means(rows: list[dict]) -> dict:
    keys = []
    for r in rows:
        for k, v in r.items():
            if k not in keys and k != "id" and not k.startswith("_") and isinstance(v, (int, float)) \
                    and not isinstance(v, bool):
                keys.append(k)
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and r.get(k) is not None]
        vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
        out[k] = float(np.mean(vals)) if vals else None
        out[f"{k}__n"] = len(vals)
    return out


def describe(rows: list[dict]) -> dict:
    """mean / median / Q1 / Q3 / n per numeric key."""
    keys = []
    for r in rows:
        for k, v in r.items():
            if k not in keys and k != "id" and not k.startswith("_") and isinstance(v, (int, float)):
                keys.append(k)
    out = {}
    for k in keys:
        vals = np.asarray([r[k] for r in rows if isinstance(r.get(k), (int, float))], dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            out[k] = {"n": 0}
            continue
        out[k] = {"n": int(vals.size), "mean": float(vals.mean()), "median": float(np.median(vals)),
                  "q1": float(np.percentile(vals, 25)), "q3": float(np.percentile(vals, 75))}
    return out
