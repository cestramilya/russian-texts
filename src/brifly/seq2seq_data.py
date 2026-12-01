"""Data construction for the fine-tuned seq2seq baselines (SPEC §5, agent D).

* token-based chunking of a source at sentence boundaries (``chunk_document``)
* SummN stage-1 alignment: every reference sentence -> the chunk with the highest
  ROUGE-1 lemma recall (lemma *sets*), unaligned below ``ALIGN_THRESHOLD``
  (``align_document``, ``stage1_rows``)
* stage-2 dataset from stage-1 predictions (``build_stage2``)
* direct long-input dataset for mLongT5 (``build_direct``)
* HF ``datasets`` objects cached under ``cache/seq2seq/<model>/...`` (arrow,
  ``save_to_disk``) and never recomputed when present.

Nothing here touches the GPU.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

from . import data

SKIP_TARGET = "[пропуск]"
CHUNK_TOKENS = 1000           # max tokens per stage-1 chunk (model context 1024 incl. EOS)
# SPEC default 0.15 is a no-op here (function words give every chunk recall >= 0.3;
# 99.4 % of sentences pass): raised to 0.40 after the by-eye check, see docs/SEQ2SEQ.md
ALIGN_THRESHOLD = 0.40
SKIP_KEEP_PROB = 0.10
SKIP_SEED = 0
SEQ2SEQ_CACHE = data.CACHE_DIR / "seq2seq"
N_TUNING_DOCS = 40


# --------------------------------------------------------------------------- helpers
def model_slug(model: str) -> str:
    """Folder-safe name of a model id or local path."""
    p = Path(model)
    if p.exists():                       # local checkpoint -> use its base model name if recorded
        meta = p / "brifly_train.json"
        if meta.exists():
            model = json.loads(meta.read_text(encoding="utf-8")).get("base_model", model)
        else:
            model = p.name
    return model.replace("/", "__").replace("\\", "__").replace(":", "")


@lru_cache(maxsize=4)
def get_tokenizer(model: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, use_fast=True, legacy=True)


def tuning_ids(n: int = N_TUNING_DOCS, seed: int = 0) -> list[str]:
    """The fixed subset of validation documents used for cheap generation tuning
    (shared by abs_rut5_summn and abs_mlongt5)."""
    ids = [ex.id for ex in data.iter_split("validation")]
    rng = random.Random(seed)
    return sorted(rng.sample(ids, min(n, len(ids))))


def fold_of(group_id: str, n_folds: int = 2) -> int:
    """Cross-fit fold of a work (grouped by group_id so a work never straddles folds)."""
    return int(hashlib.sha1(group_id.encode("utf-8")).hexdigest(), 16) % n_folds


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


# --------------------------------------------------------------------------- chunking
def _split_long_sentence(sent: str, tok, max_tokens: int) -> list[tuple[int, int]]:
    """Char spans of pieces of one sentence, each <= max_tokens tokens."""
    enc = tok(sent, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    spans, start_tok = [], 0
    while start_tok < len(offs):
        end_tok = min(start_tok + max_tokens, len(offs))
        a = offs[start_tok][0] if start_tok > 0 else 0
        b = offs[end_tok][0] if end_tok < len(offs) else len(sent)
        if b > a:
            spans.append((a, b))
        start_tok = end_tok
    return spans or [(0, len(sent))]


def chunk_document(ex: data.Example, model: str, max_tokens: int = CHUNK_TOKENS) -> dict:
    """Greedy packing of whole sentences into chunks of <= max_tokens tokens.

    Returns (cached under cache/seq2seq_chunks):
      units:  list of (sentence_idx, char_start, char_end) -- a unit is a sentence,
              or a piece of a sentence longer than max_tokens
      chunks: list of (unit_start, unit_end) half-open ranges
      unit_tokens: token count per unit
    """
    p, v = data.cached("seq2seq_chunks", ("v1", model_slug(model), str(max_tokens), ex.id,
                                          str(ex.source_characters)))
    if v is not None:
        return v
    tok = get_tokenizer(model)
    sents = data.doc_sentences(ex)
    lens = []
    B = 2048
    for i in range(0, len(sents), B):
        enc = tok(sents[i:i + B], add_special_tokens=False)["input_ids"]
        lens.extend(len(e) for e in enc)
    units, unit_tokens = [], []
    for i, (s, n) in enumerate(zip(sents, lens)):
        if n <= max_tokens:
            units.append((i, 0, len(s))); unit_tokens.append(n)
        else:
            for a, b in _split_long_sentence(s, tok, max_tokens):
                units.append((i, a, b))
                unit_tokens.append(len(tok(s[a:b], add_special_tokens=False)["input_ids"]))
    chunks, start, cur = [], 0, 0
    for j, n in enumerate(unit_tokens):
        if j > start and cur + n > max_tokens:
            chunks.append((start, j)); start, cur = j, 0
        cur += n
    if start < len(units):
        chunks.append((start, len(units)))
    v = {"units": units, "chunks": chunks, "unit_tokens": unit_tokens,
         "n_tokens": int(sum(unit_tokens))}
    data.cache_put(p, v)
    return v


def chunk_texts(ex: data.Example, ch: dict) -> list[str]:
    sents = data.doc_sentences(ex)
    out = []
    for a, b in ch["chunks"]:
        out.append(" ".join(sents[i][s:e] for i, s, e in ch["units"][a:b]))
    return out


def chunk_lemma_sets(ex: data.Example, ch: dict) -> list[set]:
    sl = data.doc_sentence_lemmas(ex)
    sents = data.doc_sentences(ex)
    out = []
    for a, b in ch["chunks"]:
        st: set = set()
        for i, s, e in ch["units"][a:b]:
            if s == 0 and e == len(sents[i]):
                st.update(sl[i])
            else:                              # piece of a very long sentence
                st.update(data.lemmas(sents[i][s:e]))
        out.append(st)
    return out


# --------------------------------------------------------------------------- alignment
def align_document(ex: data.Example, model: str, max_tokens: int = CHUNK_TOKENS,
                   threshold: float = ALIGN_THRESHOLD) -> dict:
    """SummN stage-1 alignment (SPEC §5): each reference sentence goes to the chunk
    with the highest ROUGE-1 lemma recall |R ∩ C| / |R| (lemma sets); unaligned if
    the best recall < threshold.

    Ties (35 % of sentences on a train probe, because function words occur in every
    chunk) are broken by IDF-weighted recall, with IDF computed over the chunks of
    the same document (log(n_chunks / df)); if still tied, the sentence carries no
    evidence for any particular chunk and is left unaligned (see docs/SEQ2SEQ.md)."""
    ch = chunk_document(ex, model, max_tokens)
    csets = chunk_lemma_sets(ex, ch)
    n = len(csets)
    inv: dict[str, list[int]] = defaultdict(list)
    for k, st in enumerate(csets):
        for l in st:
            inv[l].append(k)
    ref_sents = data.sentences(ex.summary)
    assign, recalls, second, tied = [], [], [], []
    for s in ref_sents:
        R = set(data.lemmas(s))
        cnt = Counter()
        for l in R:
            for k in inv.get(l, ()):
                cnt[k] += 1
        if not R or not cnt:
            assign.append(-1); recalls.append(0.0); second.append(0.0); tied.append(False)
            continue
        top2 = sorted(cnt.values(), reverse=True)[:2]
        best_c = top2[0]
        rec = best_c / len(R)
        recalls.append(rec)
        second.append(top2[1] / len(R) if len(top2) > 1 else 0.0)
        cands = sorted(k for k, c in cnt.items() if c == best_c)
        is_tied = False
        if len(cands) > 1:
            idf = {l: math.log(n / len(inv[l])) for l in R if l in inv}
            sc = {k: round(sum(w for l, w in idf.items() if l in csets[k]), 9) for k in cands}
            top = max(sc.values())
            winners = [k for k in cands if sc[k] == top]
            is_tied = len(winners) > 1
            best_k = winners[0]
        else:
            best_k = cands[0]
        tied.append(is_tied)
        assign.append(best_k if (rec >= threshold and not is_tied) else -1)
    return {"chunks": ch, "ref_sents": ref_sents, "assign": assign, "recalls": recalls,
            "second": second, "tied": tied}


def stage1_rows(ex: data.Example, model: str, max_tokens: int = CHUNK_TOKENS,
                threshold: float = ALIGN_THRESHOLD, skip_prob: float = SKIP_KEEP_PROB,
                seed: int = SKIP_SEED) -> tuple[list[dict], dict]:
    """Stage-1 (chunk -> aligned reference sentences) training rows of one document."""
    al = align_document(ex, model, max_tokens, threshold)
    ch = al["chunks"]
    texts = chunk_texts(ex, ch)
    per_chunk: dict[int, list[int]] = defaultdict(list)
    for j, k in enumerate(al["assign"]):
        if k >= 0:
            per_chunk[k].append(j)
    rng = random.Random(f"{seed}:{ex.id}")
    rows = []
    for k, text in enumerate(texts):
        u = rng.random()                       # drawn for every chunk -> stable stream
        if k in per_chunk:
            tgt = " ".join(al["ref_sents"][j] for j in per_chunk[k])
        elif u < skip_prob:
            tgt = SKIP_TARGET
        else:
            continue
        rows.append({"doc_id": ex.id, "group_id": ex.group_id, "chunk_idx": k,
                     "n_chunks": len(texts), "source": text, "target": tgt,
                     "n_aligned": len(per_chunk.get(k, []))})
    n_ref = len(al["ref_sents"])
    stats = {"doc_id": ex.id, "n_chunks": len(texts), "n_src_tokens": ch["n_tokens"],
             "n_ref_sents": n_ref, "n_aligned_sents": sum(1 for a in al["assign"] if a >= 0),
             "n_aligned_chunks": len(per_chunk), "n_rows": len(rows),
             "n_skip_rows": sum(1 for r in rows if r["target"] == SKIP_TARGET),
             "mean_best_recall": (sum(al["recalls"]) / n_ref) if n_ref else 0.0,
             "mean_second_recall": (sum(al["second"]) / n_ref) if n_ref else 0.0}
    return rows, stats


# --------------------------------------------------------------------------- multiprocessing
_W: dict = {}


def _init_worker(model, max_tokens, threshold, skip_prob, seed):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _W.update(model=model, max_tokens=max_tokens, threshold=threshold, skip_prob=skip_prob,
              seed=seed)


def _work_stage1(ex):
    return stage1_rows(ex, _W["model"], _W["max_tokens"], _W["threshold"], _W["skip_prob"],
                       _W["seed"])


def _work_chunks(ex):
    ch = chunk_document(ex, _W["model"], _W["max_tokens"])
    data.doc_sentence_lemmas(ex)
    return ex.id, len(ch["chunks"]), ch["n_tokens"]


def _map_docs(fn, exs, init_args, workers: int, log: Callable | None = None):
    if workers <= 1 or len(exs) <= 2:
        _init_worker(*init_args)
        for i, ex in enumerate(exs):
            yield fn(ex)
        return
    import multiprocessing as mp
    # longest first so stragglers start early
    order = sorted(range(len(exs)), key=lambda i: -exs[i].source_characters)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(workers, initializer=_init_worker, initargs=init_args,
                  maxtasksperchild=50) as pool:
        for n, res in enumerate(pool.imap_unordered(fn, (exs[i] for i in order), chunksize=1)):
            if log and (n + 1) % 100 == 0:
                log(f"  {n + 1}/{len(exs)} docs, {time.time() - t0:.0f}s")
            yield res


# --------------------------------------------------------------------------- cached datasets
def stage1_dir(model: str, split: str, threshold: float = ALIGN_THRESHOLD,
               max_tokens: int = CHUNK_TOKENS, skip_prob: float = SKIP_KEEP_PROB,
               limit: int | None = None) -> Path:
    name = f"stage1_{split}_c{max_tokens}_thr{threshold:g}_skip{skip_prob:g}"
    if limit:
        name += f"_limit{limit}"
    return SEQ2SEQ_CACHE / model_slug(model) / name


def _save_dataset(rows: list[dict], path: Path, columns: list[str] | None = None):
    import datasets
    if rows:
        ds = datasets.Dataset.from_list(rows)
    else:
        ds = datasets.Dataset.from_dict({c: [] for c in (columns or ["doc_id"])})
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    ds.save_to_disk(str(tmp))
    if path.exists():
        shutil.rmtree(path)
    os.replace(tmp, path)
    return ds


def load_dataset_dir(path: Path):
    import datasets
    return datasets.load_from_disk(str(path))


def build_stage1(model: str, split: str, limit: int | None = None, workers: int = 16,
                 threshold: float = ALIGN_THRESHOLD, max_tokens: int = CHUNK_TOKENS,
                 skip_prob: float = SKIP_KEEP_PROB, seed: int = SKIP_SEED,
                 log: Callable | None = print):
    """Stage-1 dataset of a split (arrow, cached). Columns: doc_id, group_id,
    chunk_idx, n_chunks, source, target, n_aligned. Alignment stats in stats.json."""
    out = stage1_dir(model, split, threshold, max_tokens, skip_prob, limit)
    if (out / "dataset_info.json").exists() or (out / "state.json").exists():
        return load_dataset_dir(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exs = data.load_split(split, limit=limit)
    if log:
        log(f"building stage-1 {split} ({len(exs)} docs, {workers} workers) -> {out}")
    rows, stats = [], []
    for r, s in _map_docs(_work_stage1, exs, (model, max_tokens, threshold, skip_prob, seed),
                          workers, log):
        rows.extend(r); stats.append(s)
    order = {ex.id: i for i, ex in enumerate(exs)}
    rows.sort(key=lambda r: (order[r["doc_id"]], r["chunk_idx"]))
    stats.sort(key=lambda s: order[s["doc_id"]])
    ds = _save_dataset(rows, out)
    tot = lambda k: sum(s[k] for s in stats)
    summary = {"model": model, "split": split, "n_docs": len(exs), "threshold": threshold,
               "max_tokens": max_tokens, "skip_keep_prob": skip_prob, "seed": seed,
               "n_rows": len(rows), "n_chunks": tot("n_chunks"),
               "n_ref_sents": tot("n_ref_sents"), "n_aligned_sents": tot("n_aligned_sents"),
               "share_ref_aligned": tot("n_aligned_sents") / max(1, tot("n_ref_sents")),
               "n_aligned_chunks": tot("n_aligned_chunks"), "n_skip_rows": tot("n_skip_rows"),
               "build_seconds": round(time.time() - t0, 1)}
    data.write_json(out.with_name(out.name + "_stats.json"), {"summary": summary, "docs": stats})
    if log:
        log(f"stage-1 {split}: {json.dumps(summary, ensure_ascii=False)}")
    return ds


def prebuild_chunks(model: str, split: str, limit: int | None = None, workers: int = 16,
                    max_tokens: int = CHUNK_TOKENS, log: Callable | None = print) -> dict:
    """Warm the chunk + sentence-lemma caches of a split; returns id -> (n_chunks, n_tokens)."""
    exs = data.load_split(split, limit=limit)
    out = {}
    for i, n, t in _map_docs(_work_chunks, exs, (model, max_tokens, 0, 0, 0), workers, log):
        out[i] = (n, t)
    return out


def build_stage2(model: str, split: str, stage1_preds: dict[str, str], tag: str,
                 limit: int | None = None, log: Callable | None = print):
    """Stage-2 dataset: source = concatenation of stage-1 predictions of a document,
    target = the full reference. Truncation (1024 / 1536 tokens) happens at
    tokenisation time in the trainer. Cached under cache/seq2seq/<model>/stage2_<split>_<tag>."""
    out = SEQ2SEQ_CACHE / model_slug(model) / f"stage2_{split}_{tag}" \
        if not limit else SEQ2SEQ_CACHE / model_slug(model) / f"stage2_{split}_{tag}_limit{limit}"
    if (out / "dataset_info.json").exists():
        return load_dataset_dir(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ex in data.load_split(split, limit=limit):
        if ex.id not in stage1_preds:
            continue
        rows.append({"doc_id": ex.id, "group_id": ex.group_id,
                     "source": stage1_preds[ex.id], "target": ex.summary})
    if log:
        log(f"stage-2 {split} [{tag}]: {len(rows)} docs -> {out}")
    return _save_dataset(rows, out)


def build_direct(model: str, split: str, max_source_len: int, max_target_len: int,
                 limit: int | None = None, log: Callable | None = print):
    """Pre-tokenised direct dataset (source truncated from the start, target truncated).
    Columns: doc_id, group_id, input_ids, labels, n_src_tokens, n_tgt_tokens."""
    name = f"direct_{split}_s{max_source_len}_t{max_target_len}" + (f"_limit{limit}" if limit else "")
    out = SEQ2SEQ_CACHE / model_slug(model) / name
    if (out / "dataset_info.json").exists():
        return load_dataset_dir(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(model)
    rows = []
    t0 = time.time()
    for ex in data.load_split(split, limit=limit):
        src = tok(ex.source_text, add_special_tokens=False)["input_ids"]
        tgt = tok(ex.summary, add_special_tokens=False)["input_ids"]
        rows.append({"doc_id": ex.id, "group_id": ex.group_id,
                     "input_ids": src[:max_source_len - 1] + [tok.eos_token_id],
                     "labels": tgt[:max_target_len - 1] + [tok.eos_token_id],
                     "n_src_tokens": len(src), "n_tgt_tokens": len(tgt)})
    if log:
        log(f"direct {split}: {len(rows)} docs in {time.time() - t0:.0f}s -> {out}")
    return _save_dataset(rows, out)


# --------------------------------------------------------------------------- generation helper
def fast_no_repeat_ngram_processor(n: int):
    """Vectorised (GPU) equivalent of transformers' NoRepeatNGramLogitsProcessor: bans every
    token that would complete an n-gram already present in the decoder sequence. The stock
    processor is a per-step Python loop over all beams, O(L^2) per sequence, and dominated the
    generation time for 1-2k-token outputs (measured, docs/SEQ2SEQ.md)."""
    import torch
    from transformers import LogitsProcessor

    class _P(LogitsProcessor):
        def __call__(self, input_ids, scores):
            B, L = input_ids.shape
            if L < n:
                return scores
            W = L - n + 1
            prefix = input_ids[:, L - (n - 1):]
            match = torch.ones((B, W), dtype=torch.bool, device=input_ids.device)
            for k in range(n - 1):
                match &= input_ids[:, k:k + W] == prefix[:, k:k + 1]
            r, c = match.nonzero(as_tuple=True)
            if r.numel():
                scores[r, input_ids[:, n - 1:L][r, c]] = -float("inf")
            return scores

    return _P()
