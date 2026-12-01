"""ROUGE for Russian with two normalisations reported side by side (review §5):

* surface  — lowercased razdel alphanumeric tokens, no lemmatisation (Gazeta protocol)
* lemma    — the same tokens lemmatised with pymorphy3 (review recommendation)

Both use Google's rouge-score package with a pluggable tokenizer, F-measure,
ROUGE-1/2/L and ROUGE-Lsum (sentence-level LCS on razdel sentences).
"""
from __future__ import annotations

from rouge_score import rouge_scorer

from . import data

TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


class _SurfaceTok:
    def tokenize(self, text: str):
        return data.words(text)


class _LemmaTok:
    def tokenize(self, text: str):
        return data.lemmas(text)


_scorers: dict[str, rouge_scorer.RougeScorer] = {}


def scorer(norm: str) -> rouge_scorer.RougeScorer:
    if norm not in _scorers:
        tok = _SurfaceTok() if norm == "surface" else _LemmaTok()
        _scorers[norm] = rouge_scorer.RougeScorer(list(TYPES), use_stemmer=False, tokenizer=tok)
    return _scorers[norm]


def _with_newlines(text: str) -> str:
    """rougeLsum splits on newlines; feed it razdel sentences."""
    return "\n".join(data.sentences(text))


def rouge(candidate: str, reference: str, norm: str = "lemma") -> dict[str, float]:
    """Returns {"rouge1": f, "rouge2": f, "rougeL": f, "rougeLsum": f} as fractions (0..1)."""
    sc = scorer(norm).score(_with_newlines(reference), _with_newlines(candidate))
    return {k: sc[k].fmeasure for k in TYPES}


def rouge_prf(candidate: str, reference: str, norm: str = "lemma") -> dict[str, dict[str, float]]:
    sc = scorer(norm).score(_with_newlines(reference), _with_newlines(candidate))
    return {k: {"p": sc[k].precision, "r": sc[k].recall, "f": sc[k].fmeasure} for k in TYPES}


def quick_r2(candidate: str, reference: str, norm: str = "lemma") -> float:
    """Cheap ROUGE-2 F for tuning loops / oracle construction."""
    s = rouge_scorer.RougeScorer(["rouge2"], tokenizer=_LemmaTok() if norm == "lemma" else _SurfaceTok())
    return s.score(reference, candidate)["rouge2"].fmeasure
