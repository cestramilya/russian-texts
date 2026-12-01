"""Book-level features for the C2 prototype (chapter structure + character recurrence).

The failure measured in docs/ERROR_ANALYSIS.md §5 is that the scorer sees only a 512-sentence
window with 10 position bins: it has no representation of which characters matter for the whole
book. This module supplies four per-sentence features computed over the whole document:

  f1  max global centrality of a mentioned character: log1p(sentences mentioning it) / log1p(n)
  f2  max chapter span of a mentioned character: share of chapters in which it appears
  f3  1.0 if the sentence mentions a character confined to <= 20 % of the chapters (local/subplot)
  f4  chapter index / number of chapters (structural position, not linear position)

Names are detected with a capitalisation proxy (capitalised, non-sentence-initial tokens whose
lemma is not a stopword) to keep the pass cheap on 3.5 M training sentences; this is a feature,
not an evaluation metric, so the proxy is documented rather than tuned. Chapters are detected by
heading patterns at the start of a sentence.
"""
from __future__ import annotations

import pickle
import re

import numpy as np

from . import data

CACHE = data.CACHE_DIR / "bookfeat"
N_FEATS = 4
_HEAD = re.compile(
    r"^\s*(?:Глава|Часть|Книга|Действие|Явление|Акт|Сцена|Пролог|Эпилог|Отрывок|Раздел|Том)\b"
    r"|^\s*(?:[IVXLCDM]{1,7}|\d{1,3})[.)]?\s*$", re.I)
_STOP = {"он", "она", "они", "оно", "это", "тот", "та", "те", "все", "весь", "господин", "госпожа"}


def chapter_index(sentences: list[str]) -> np.ndarray:
    """Chapter id per sentence (0-based); a heading sentence starts a new chapter."""
    idx = np.zeros(len(sentences), dtype=np.int64)
    ch = 0
    for i, s in enumerate(sentences):
        if _HEAD.match(s[:60]):
            ch += 1
        idx[i] = ch
    return idx


def _name_keys(sentences: list[str]) -> list[list[str]]:
    out = []
    for s in sentences:
        keys = []
        for j, tok in enumerate(data.words(s, lowercase=False)):
            if not tok[:1].isupper() or len(tok) < 2:
                continue
            low = tok.lower()
            if j == 0 and low in _STOP:
                continue
            keys.append(data.lemma(low))
        out.append(sorted(set(keys)))
    return out


def features_for(ex) -> np.ndarray:
    p = CACHE / f"{ex.id}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    sents = data.doc_sentences(ex)
    n = len(sents)
    if n == 0:
        return np.zeros((0, N_FEATS), dtype=np.float32)
    ch = chapter_index(sents)
    n_ch = int(ch.max()) + 1
    names = _name_keys(sents)
    # document frequency and chapter span per name
    df: dict[str, int] = {}
    chapters: dict[str, set] = {}
    for i, ks in enumerate(names):
        for k in ks:
            df[k] = df.get(k, 0) + 1
            chapters.setdefault(k, set()).add(int(ch[i]))
    span = {k: len(v) / n_ch for k, v in chapters.items()}
    logn = np.log1p(n)
    F = np.zeros((n, N_FEATS), dtype=np.float32)
    for i, ks in enumerate(names):
        if ks:
            F[i, 0] = max(np.log1p(df[k]) / logn for k in ks)
            F[i, 1] = max(span[k] for k in ks)
            F[i, 2] = 1.0 if min(span[k] for k in ks) <= 0.2 else 0.0
        F[i, 3] = ch[i] / max(n_ch - 1, 1)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(F, f, protocol=pickle.HIGHEST_PROTOCOL)
    return F
