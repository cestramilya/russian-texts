"""Shared data access for the Briefly literary-summarization baselines.

Every script imports from here so that splitting, tokenisation, lemmatisation and
the length budget are identical across all baselines.

Dataset: version 5 (2026-11-04), splits train/validation/test, grouped by work
(group_id) so no book leaks between splits. Fields used: id, group_id, title,
authors, source_text, summary, scope.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import razdel

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]               # .../брифли/baselines
DATA_DIR = Path(os.environ.get(
    "BRIFLY_DATA_DIR",
    r"C:\Users\Azim\Desktop\брифли\датасет_саммаризатора_2026-11-09_v6"))
CACHE_DIR = Path(os.environ.get("BRIFLY_CACHE_DIR", ROOT / "cache"))
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
SPLITS = ("train", "validation", "test")
SEEDS = (13, 42, 2024)          # the three seeds used for every stochastic baseline

# --------------------------------------------------------------------------- records
@dataclass
class Example:
    id: str
    group_id: str
    title: str
    authors: list[str]
    source_text: str
    summary: str
    scope: str
    source_characters: int
    summary_characters: int
    meta: dict = field(default_factory=dict)

    @property
    def author(self) -> str:
        return ", ".join(self.authors) if self.authors else ""


def iter_split(split: str, data_dir: Path | None = None) -> Iterator[Example]:
    """Stream one split without loading everything into memory."""
    assert split in SPLITS, split
    path = (data_dir or DATA_DIR) / f"{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            yield Example(
                id=d["id"], group_id=d["group_id"], title=d.get("title", ""),
                authors=d.get("authors") or [], source_text=d["source_text"],
                summary=d["summary"], scope=d.get("scope", ""),
                source_characters=d.get("source_characters", len(d["source_text"])),
                summary_characters=d.get("summary_characters", len(d["summary"])),
                meta={k: v for k, v in d.items()
                      if k not in {"source_text", "summary"}},
            )


def load_split(split: str, limit: int | None = None, data_dir: Path | None = None) -> list[Example]:
    out = []
    for ex in iter_split(split, data_dir):
        out.append(ex)
        if limit and len(out) >= limit:
            break
    return out


def load_references(split: str) -> dict[str, str]:
    """id -> reference summary (summary text only, cheap)."""
    return {ex.id: ex.summary for ex in iter_split(split)}


# --------------------------------------------------------------------------- tokenisation
_WORD_RE = re.compile(r"\w", re.UNICODE)


def sentences(text: str) -> list[str]:
    """Sentence split with razdel; drops empty fragments. Paragraph breaks are
    respected because razdel treats a blank line as a boundary."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        for s in razdel.sentenize(para):
            t = s.text.strip()
            if t:
                out.append(t)
    return out


def words(text: str, lowercase: bool = True) -> list[str]:
    """Alphanumeric razdel tokens (punctuation dropped). This is the word unit of
    every word count, compression ratio and length budget in the project."""
    toks = [t.text for t in razdel.tokenize(text) if _WORD_RE.search(t.text)]
    return [t.lower() for t in toks] if lowercase else toks


def count_words(text: str) -> int:
    return len(words(text))


# --------------------------------------------------------------------------- lemmatisation
@functools.lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@functools.lru_cache(maxsize=2_000_000)
def lemma(token: str) -> str:
    """Normal form of a lowercase token via pymorphy3 (ё is kept distinct)."""
    return _morph().parse(token)[0].normal_form


def lemmas(text: str) -> list[str]:
    return [lemma(w) for w in words(text)]


def lemmatize(text: str) -> str:
    """Space-joined lemmas; use as input to surface-tokenising tools."""
    return " ".join(lemmas(text))


@functools.lru_cache(maxsize=500_000)
def is_proper_name(token: str) -> bool:
    """pymorphy3 tags Name / Surn / Patr / Geox on any parse of the token."""
    for p in _morph().parse(token):
        if {"Name", "Surn", "Patr", "Geox"} & set(p.tag.grammemes):
            return True
    return False


# --------------------------------------------------------------------------- disk cache
def _key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def cached(namespace: str, key_parts: Iterable[str]):
    """Decorator-free helper: returns (path, value_or_None). Use for per-document
    sentence splits, lemma lists, embeddings etc."""
    d = CACHE_DIR / namespace
    d.mkdir(parents=True, exist_ok=True)
    p = d / (_key(*key_parts) + ".pkl")
    if p.exists():
        with open(p, "rb") as f:
            return p, pickle.load(f)
    return p, None


def cache_put(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def doc_sentences(ex: Example) -> list[str]:
    """Cached sentence split of the source text."""
    p, v = cached("sentences", ("v1", ex.id, str(ex.source_characters)))
    if v is None:
        v = sentences(ex.source_text)
        cache_put(p, v)
    return v


def doc_sentence_lemmas(ex: Example) -> list[list[str]]:
    """Cached lemma lists, one per source sentence (aligned with doc_sentences)."""
    p, v = cached("sentence_lemmas", ("v1", ex.id, str(ex.source_characters)))
    if v is None:
        v = [lemmas(s) for s in doc_sentences(ex)]
        cache_put(p, v)
    return v


# --------------------------------------------------------------------------- length budget
# Median words(summary)/words(source) on train is computed once and frozen here so
# that every baseline uses the same budget; see docs/SPEC.md §3.
TRAIN_MEDIAN_RATIO = 0.081      # from summary_characters/source_characters, train, median
BUDGET_MIN_WORDS = 150
BUDGET_MAX_WORDS = 1500
BUDGET_FIXED_WORDS = 900        # ≈ median reference length (6.3k chars ≈ 900 words)


def length_budget(source_words: int, mode: str = "ratio", ratio: float = TRAIN_MEDIAN_RATIO,
                  fixed: int = BUDGET_FIXED_WORDS, lo: int = BUDGET_MIN_WORDS,
                  hi: int = BUDGET_MAX_WORDS) -> int:
    """Target summary length in words.

    mode="ratio": round(ratio * source_words) clipped to [lo, hi]  (default)
    mode="fixed": `fixed` words for every document
    mode="oracle": caller passes the reference length as `fixed` (analysis only,
                   never for a reported system)
    """
    if mode == "ratio":
        return int(min(hi, max(lo, round(ratio * source_words))))
    if mode in ("fixed", "oracle"):
        return int(fixed)
    raise ValueError(mode)


# --------------------------------------------------------------------------- predictions I/O
def run_dir(experiment: str, split: str, seed: int | str | None = None) -> Path:
    d = RUNS_DIR / experiment / split
    if seed is not None:
        d = d / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_predictions(path: Path, rows: Iterable[dict]) -> int:
    """rows: {"id": str, "summary": str, ...optional "sentence_indices": [int], "meta": {}}"""
    n = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            assert "id" in r and "summary" in r, r.keys()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_predictions(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
