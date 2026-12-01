"""HierExt: a learned extractive summariser for books (BertSumExt adapted to long inputs).

Pipeline (docs/HIEREXT.md, SPEC section 5 "Extractive, learned"):

1. Sentence embeddings: frozen ``intfloat/multilingual-e5-base`` ("query: " prefix,
   mean pooling over the last hidden state, L2-normalised), fp16 on CUDA, batch 256,
   max 128 tokens per sentence; one float16 array per document under
   ``cache/e5_sentences/<split>/<id>.npy``, rows aligned with ``data.doc_sentences``.
2. Labels: greedy extractive oracle maximising lemma ROUGE-2 F against the reference,
   word budget = reference word count; ``cache/oracle_labels/<split>/<id>.json``.
3. Model: LayerNorm(sentence vector) + sinusoidal position within the window + learned
   embedding of the relative document position (10 bins) -> 2-layer Transformer encoder
   (d 768, 8 heads, ff 2048, dropout 0.1) -> linear -> sigmoid per sentence; weighted BCE.
4. Inference: sliding windows (stride W/2, overlapping probabilities averaged), then
   greedy selection by score with lemma-trigram blocking until the SPEC section 3 budget;
   output in source order.
5. Indicative variant (``ext_hierext_ind``): the same scores, but only sentences with
   index < f x n_sentences are eligible (``extractive.eligible``, the mask shared with
   the unsupervised baselines); everything else in the selection is unchanged.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import data

EXPERIMENT = "ext_hierext"
EXPERIMENT_IND = "ext_hierext_ind"      # indicative (spoiler-free) variant, same checkpoints
E5_MODEL = "intfloat/multilingual-e5-base"
E5_PREFIX = "query: "
E5_MAX_TOKENS = 128
E5_BATCH = 256
EMB_DIM = 768
N_POS_BINS = 10
EMB_DIR = data.CACHE_DIR / "e5_sentences"
LABEL_DIR = data.CACHE_DIR / "oracle_labels"
OVERSHOOT = 0.20            # SPEC section 3: stop at a sentence exceeding the budget by > 20 %


# =========================================================================== paths
def emb_path(split: str, doc_id: str) -> Path:
    return EMB_DIR / split / f"{doc_id}.npy"


def emb_index_path(split: str, doc_id: str) -> Path:
    """Only written when the per-document sentence cap is active: the sentence
    indices (into data.doc_sentences) of the rows of the .npy file."""
    return EMB_DIR / split / f"{doc_id}.idx.npy"


def label_path(split: str, doc_id: str) -> Path:
    return LABEL_DIR / split / f"{doc_id}.json"


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# =========================================================================== sentence cap
def capped_indices(n: int, cap: int | None, window: int = 512) -> np.ndarray | None:
    """Uniformly spaced blocks of `window` consecutive sentences totalling <= cap.
    Returns None when no cap applies."""
    if not cap or n <= cap:
        return None
    k = max(1, cap // window)
    starts = np.linspace(0, n - window, k).round().astype(int)
    idx = np.unique(np.concatenate([np.arange(s, s + window) for s in starts]))
    return idx


# =========================================================================== encoder
class E5Encoder:
    """Frozen multilingual-e5-base, mean pooling, fp16 on CUDA."""

    def __init__(self, device: str | None = None, batch_size: int = E5_BATCH,
                 max_tokens: int = E5_MAX_TOKENS):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(E5_MODEL)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(E5_MODEL, torch_dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.max_tokens = max_tokens

    def encode(self, sents: list[str]) -> tuple[np.ndarray, int]:
        """Returns (float16 array [n, 768], number of sentences truncated to max_tokens)."""
        torch = self.torch
        n = len(sents)
        out = np.zeros((n, EMB_DIM), dtype=np.float16)
        if n == 0:
            return out, 0
        order = np.argsort([-len(s) for s in sents], kind="stable")   # long first: less padding
        n_trunc = 0
        with torch.inference_mode():
            for i in range(0, n, self.batch_size):
                idx = order[i:i + self.batch_size]
                enc = self.tok([E5_PREFIX + sents[j] for j in idx], max_length=self.max_tokens,
                               truncation=True, padding=True, return_tensors="pt",
                               return_overflowing_tokens=False, return_length=False)
                if enc["input_ids"].shape[1] >= self.max_tokens:
                    n_trunc += int((enc["attention_mask"].sum(1) >= self.max_tokens).sum())
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1).float() / m.sum(1).float().clamp(min=1.0)
                v = torch.nn.functional.normalize(v, dim=-1)
                out[idx] = v.cpu().numpy().astype(np.float16)
        return out, n_trunc

    def close(self) -> None:
        del self.model
        self.torch.cuda.empty_cache()


def _split_worker(ex: data.Example):
    return ex.id, data.doc_sentences(ex)


def embed_split(split: str, limit: int | None = None, cap: int | None = None,
                cap_window: int = 512, procs: int = 10, log=print,
                encoder: E5Encoder | None = None) -> dict:
    """Embed every document of `split` that has no cache file yet. Returns throughput
    statistics of this call. Stats per document are appended to
    cache/e5_sentences/<split>/_stats.jsonl."""
    import multiprocessing as mp
    out_dir = EMB_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [ex for ex in data.load_split(split, limit) if not emb_path(split, ex.id).exists()]
    stats = {"split": split, "docs": 0, "sentences": 0, "truncated": 0, "seconds_gpu": 0.0,
             "seconds_total": 0.0, "capped_docs": 0}
    if not todo:
        log(f"[embed] {split}: all cached")
        return stats
    own = encoder is None
    enc = encoder or E5Encoder()
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool, \
            open(out_dir / "_stats.jsonl", "a", encoding="utf-8") as sf:
        for k, (doc_id, sents) in enumerate(pool.imap(_split_worker, todo, chunksize=1)):
            keep = capped_indices(len(sents), cap, cap_window) if split == "train" else None
            s_in = sents if keep is None else [sents[i] for i in keep]
            t1 = time.time()
            arr, ntr = enc.encode(s_in)
            if enc.device == "cuda":
                enc.torch.cuda.synchronize()
            dt = time.time() - t1
            if keep is not None:
                _save_npy_atomic(emb_index_path(split, doc_id), keep.astype(np.int32))
                stats["capped_docs"] += 1
            _save_npy_atomic(emb_path(split, doc_id), arr)
            stats["docs"] += 1
            stats["sentences"] += len(s_in)
            stats["truncated"] += ntr
            stats["seconds_gpu"] += dt
            sf.write(json.dumps({"id": doc_id, "n_sentences": len(sents), "n_embedded": len(s_in),
                                 "n_truncated": ntr, "seconds": round(dt, 3)}) + "\n")
            sf.flush()
            if (k + 1) % 50 == 0 or k + 1 == len(todo):
                el = time.time() - t0
                log(f"[embed] {split} {k + 1}/{len(todo)} docs, {stats['sentences']} sents, "
                    f"{stats['sentences'] / max(stats['seconds_gpu'], 1e-9):.0f} sent/s GPU, "
                    f"{stats['sentences'] / el:.0f} sent/s wall, {el / 60:.1f} min")
    stats["seconds_total"] = time.time() - t0
    if own:
        enc.close()
    return stats


def load_embeddings(split: str, doc_id: str) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.load(emb_path(split, doc_id))
    ip = emb_index_path(split, doc_id)
    return arr, (np.load(ip) if ip.exists() else None)


# =========================================================================== oracle labels
def greedy_oracle(sent_lemmas: list[list[str]], ref_lemmas: list[str], budget: int,
                  overshoot: float = OVERSHOOT) -> tuple[list[int], float]:
    """Fallback only (used when ``extractive.greedy_oracle`` of agent B cannot be
    imported; that module did not exist when this one was written). Greedy extractive oracle maximising lemma ROUGE-2 F (within-sentence bigrams,
    clipped counts, as rouge-score). Adds, at each step, the sentence with the largest
    F of the enlarged summary; stops when no sentence raises F, when the summary
    reaches `budget` words, or when no remaining sentence fits in budget*(1+overshoot).
    Vectorised over a sparse sentence x reference-bigram matrix. Returns (sorted
    indices, approximate ROUGE-2 F)."""
    ref_bg = Counter(zip(ref_lemmas, ref_lemmas[1:]))
    if not ref_bg or not sent_lemmas:
        return [], 0.0
    bid = {b: i for i, b in enumerate(ref_bg)}
    refc = np.array([ref_bg[b] for b in bid], dtype=np.float64)
    R = float(refc.sum())
    rows, cols, vals, cand = [], [], [], []
    for i, sl in enumerate(sent_lemmas):
        c = Counter(b for b in zip(sl, sl[1:]) if b in bid)
        if not c:
            continue
        r = len(cand)
        cand.append(i)
        for b, v in c.items():
            rows.append(r)
            cols.append(bid[b])
            vals.append(v)
    if not cand:
        return [], 0.0
    rows = np.array(rows, dtype=np.int64)
    cols = np.array(cols, dtype=np.int64)
    vals = np.array(vals, dtype=np.float64)
    cand = np.array(cand, dtype=np.int64)
    m = len(cand)
    wl = np.array([len(sent_lemmas[i]) for i in cand], dtype=np.float64)
    nb = np.maximum(wl - 1, 0)
    ref_at = refc[cols]
    cS = np.zeros(len(refc), dtype=np.float64)
    used = np.zeros(m, dtype=bool)
    overlap = cand_bg = words = 0.0
    best_f = 0.0
    limit = budget * (1 + overshoot)
    chosen = []
    while True:
        cur = cS[cols]
        new = np.minimum(ref_at, cur + vals) - np.minimum(ref_at, cur)
        gain = np.bincount(rows, weights=new, minlength=m)
        f = 2.0 * (overlap + gain) / (cand_bg + nb + R)
        f[used | (words + wl > limit)] = -1.0
        j = int(np.argmax(f))
        if f[j] <= best_f:
            break
        used[j] = True
        chosen.append(int(cand[j]))
        sel = rows == j
        cS[cols[sel]] += vals[sel]
        overlap += gain[j]
        cand_bg += nb[j]
        words += wl[j]
        best_f = float(f[j])
        if words >= budget:
            break
    return sorted(chosen), best_f


def _oracle_labels(ex: data.Example, sl: list[list[str]], ref: list[str]) -> tuple[list[int], float, str]:
    """Agent B's exact oracle (``extractive.greedy_oracle``, budget "oracle" = reference
    words; identical to ``ext_oracle``) when importable, else the vectorised fallback
    above (within-sentence bigrams only)."""
    try:
        from .extractive import greedy_oracle as b_oracle
    except Exception:            # B's module missing or broken: fall back, record it
        idx, f = greedy_oracle(sl, ref, len(ref))
        return idx, f, "hierext.greedy_oracle (fallback)"
    info: dict = {}
    idx = b_oracle(data.doc_sentences(ex), sl, ex.summary, "oracle", reference_lemmas=ref, info=info)
    return sorted(int(i) for i in idx), float(info.get("oracle_r2_fast", 0.0)), "extractive.greedy_oracle"


def _label_worker(ex: data.Example):
    split = ex.meta.get("_split")
    p = label_path(split, ex.id)
    sl = data.doc_sentence_lemmas(ex)
    ref = data.lemmas(ex.summary)
    t = time.time()
    idx, f, which = _oracle_labels(ex, sl, ref)
    rec = {"id": ex.id, "n_sentences": len(sl), "ref_words": len(ref),
           "positives": idx, "n_pos": len(idx),
           "selected_words": int(sum(len(sl[i]) for i in idx)),
           "oracle_r2_approx": round(f, 5), "oracle": which, "seconds": round(time.time() - t, 3)}
    _write_json_atomic(p, rec)
    return rec


def build_labels(split: str, limit: int | None = None, procs: int = 12, log=print) -> dict:
    import multiprocessing as mp
    todo = []
    for ex in data.load_split(split, limit):
        if not label_path(split, ex.id).exists():
            ex.meta["_split"] = split
            todo.append(ex)
    t0 = time.time()
    if todo:
        with mp.get_context("spawn").Pool(procs) as pool:
            for k, rec in enumerate(pool.imap_unordered(_label_worker, todo, chunksize=1)):
                if (k + 1) % 100 == 0 or k + 1 == len(todo):
                    log(f"[labels] {split} {k + 1}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    return label_stats(split, limit) | {"seconds": round(time.time() - t0, 1)}


def load_labels(split: str, doc_id: str) -> dict:
    return json.loads(label_path(split, doc_id).read_text(encoding="utf-8"))


def label_stats(split: str, limit: int | None = None) -> dict:
    ids = [ex.id for ex in data.load_split(split, limit)] if limit else \
        [json.loads(l)["id"] for l in open(data.DATA_DIR / f"{split}.jsonl", encoding="utf-8")]
    recs = [load_labels(split, i) for i in ids if label_path(split, i).exists()]
    if not recs:
        return {}
    share = [r["n_pos"] / max(r["n_sentences"], 1) for r in recs]
    n_pos = sum(r["n_pos"] for r in recs)
    n_all = sum(r["n_sentences"] for r in recs)
    return {"split": split, "docs": len(recs), "sentences": n_all, "positives": n_pos,
            "mean_share_positive_per_doc": float(np.mean(share)),
            "median_share_positive_per_doc": float(np.median(share)),
            "pooled_share_positive": n_pos / max(n_all, 1),
            "mean_positives_per_doc": n_pos / len(recs),
            "mean_oracle_r2_approx": float(np.mean([r["oracle_r2_approx"] for r in recs])),
            "neg_pos_ratio": (n_all - n_pos) / max(n_pos, 1)}


# =========================================================================== model
def _torch():
    import torch
    return torch


def sinusoid_table(n: int, d: int):
    torch = _torch()
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def build_model(window: int, d_model: int = EMB_DIM, heads: int = 8, ff: int = 2048,
                layers: int = 2, dropout: float = 0.1, n_bins: int = N_POS_BINS,
                n_feats: int = 0):
    torch = _torch()
    nn = torch.nn

    class HierExt(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_norm = nn.LayerNorm(d_model)
            self.register_buffer("pe", sinusoid_table(window, d_model), persistent=False)
            self.bin_emb = nn.Embedding(n_bins, d_model)
            self.n_feats = n_feats
            self.feat_proj = nn.Linear(n_feats, d_model) if n_feats > 0 else None
            if self.feat_proj is not None:
                nn.init.zeros_(self.feat_proj.weight)
                nn.init.zeros_(self.feat_proj.bias)
            self.drop = nn.Dropout(dropout)
            layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Linear(d_model, 1)

        def forward(self, x, bins, mask, feats=None):
            """x [B, W, d] float; bins [B, W] long; mask [B, W] bool (True = real sentence);
            feats [B, W, n_feats] float or None. Returns logits [B, W]."""
            w = x.size(1)
            h = self.in_norm(x) + self.pe[:w].unsqueeze(0) + self.bin_emb(bins)
            if self.feat_proj is not None and feats is not None:
                h = h + self.feat_proj(feats)
            h = self.enc(self.drop(h), src_key_padding_mask=~mask)
            return self.head(h).squeeze(-1)

    return HierExt()


def pos_bins(idx: np.ndarray, n: int) -> np.ndarray:
    return np.minimum((idx * N_POS_BINS) // max(n, 1), N_POS_BINS - 1).astype(np.int64)


class DocStore:
    """In-memory sentence vectors (+ labels) of one split."""

    def __init__(self, split: str, limit: int | None = None, with_labels: bool = True,
                 feat_fn=None, label_fn=None):
        self.split = split
        self.docs = []          # (id, emb fp16 [m, d], positions [m] (sentence index), n_total, labels [m])
        self.feats: dict[str, np.ndarray] = {}
        self.n_feats = 0
        for ex in data.load_split(split, limit):
            emb, idx = load_embeddings(split, ex.id)
            n_total = len(data.doc_sentences(ex)) if idx is not None else len(emb)
            if idx is None:
                idx = np.arange(len(emb))
            y = np.zeros(len(emb), dtype=np.float32)
            if with_labels:
                if label_fn is not None:
                    soft = label_fn(ex, idx)
                    if len(soft) != len(emb):
                        raise ValueError(f"{split}/{ex.id}: {len(soft)} labels for {len(emb)} sentences")
                    y = np.asarray(soft, dtype=np.float32)
                else:
                    pos = set(load_labels(split, ex.id)["positives"])
                    y = np.array([1.0 if int(i) in pos else 0.0 for i in idx], dtype=np.float32)
            self.docs.append((ex.id, emb, idx.astype(np.int64), n_total, y))
            if feat_fn is not None:
                f = feat_fn(ex)
                if len(f) != len(emb):
                    raise ValueError(f"{split}/{ex.id}: {len(f)} feature rows for {len(emb)} sentences")
                self.feats[ex.id] = np.asarray(f, dtype=np.float32)
                self.n_feats = int(self.feats[ex.id].shape[1])

    def n_sentences(self) -> int:
        return sum(len(d[1]) for d in self.docs)

    def n_pos(self) -> int:
        return int(sum(d[4].sum() for d in self.docs))

    def windows(self, window: int, rng: np.random.Generator | None = None) -> list[tuple[int, int, int]]:
        """(doc_index, start, end) over rows. With rng: random offset per document
        (training augmentation); rows that are not contiguous in the document (sentence
        cap) are split into separate segments first."""
        out = []
        for di, (_, emb, idx, _, _) in enumerate(self.docs):
            m = len(emb)
            if m == 0:
                continue
            breaks = np.flatnonzero(np.diff(idx) != 1) + 1
            segs = np.split(np.arange(m), breaks)
            for seg in segs:
                a, b = int(seg[0]), int(seg[-1]) + 1
                if b - a <= window:
                    out.append((di, a, b))
                    continue
                off = int(rng.integers(0, window)) if rng is not None else 0
                s = a + off - window if off else a
                while s < b:
                    out.append((di, max(s, a), min(s + window, b)))
                    s += window
        return out


def collate(store: DocStore, wins, window: int, device):
    torch = _torch()
    B = len(wins)
    nf = getattr(store, "n_feats", 0)
    x = np.zeros((B, window, EMB_DIM), dtype=np.float16)
    bins = np.zeros((B, window), dtype=np.int64)
    y = np.zeros((B, window), dtype=np.float32)
    mask = np.zeros((B, window), dtype=bool)
    F = np.zeros((B, window, nf), dtype=np.float32) if nf else None
    for k, (di, a, b) in enumerate(wins):
        doc_id, emb, idx, n_total, lab = store.docs[di]
        L = b - a
        x[k, :L] = emb[a:b]
        bins[k, :L] = pos_bins(idx[a:b], n_total)
        y[k, :L] = lab[a:b]
        mask[k, :L] = True
        if F is not None:
            F[k, :L] = store.feats[doc_id][a:b]
    t = lambda a: torch.from_numpy(a).to(device, non_blocking=True)
    return t(x).float(), t(bins), t(y), t(mask), (t(F) if F is not None else None)


def masked_bce(torch, logits, y, mask, pos_weight):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(), y, reduction="none", pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def evaluate_loss(model, store: DocStore, window: int, pos_weight, device, batch_size: int = 32) -> float:
    torch = _torch()
    model.eval()
    wins = store.windows(window)
    tot, cnt = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for i in range(0, len(wins), batch_size):
            x, bins, y, mask, feats = collate(store, wins[i:i + batch_size], window, device)
            logits = model(x, bins, mask, feats)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(), y, reduction="none", pos_weight=pos_weight)
            tot += float((loss * mask).sum())
            cnt += int(mask.sum())
    return tot / max(cnt, 1)


def train(seed: int, lr: float, epochs: int, window: int, ckpt_path: Path,
          limit: int | None = None, batch_size: int = 32, patience: int = 2,
          weight_decay: float = 0.01, warmup_frac: float = 0.05, log=print,
          train_store: DocStore | None = None, val_store: DocStore | None = None,
          pw_override: float | None = None, pair_weight: float = 0.0,
          pair_k: int = 16) -> dict:
    """Train one model; keeps the epoch with the lowest validation BCE (early stopping,
    patience `patience`). Saves {state_dict, hparams, history} to ckpt_path."""
    torch = _torch()
    data.set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tr = train_store or DocStore("train", limit)
    va = val_store or DocStore("validation", limit)
    n_s, n_p = tr.n_sentences(), tr.n_pos()
    pw = (n_s - n_p) / max(n_p, 1) if pw_override is None else pw_override
    pos_weight = torch.tensor(pw, device=device)
    log(f"[train] seed={seed} lr={lr} epochs={epochs} window={window} train docs={len(tr.docs)} "
        f"sents={n_s} pos={n_p} pos_weight={pw:.2f} val docs={len(va.docs)}")
    model = build_model(window, n_feats=getattr(tr, "n_feats", 0)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    steps_per_epoch = math.ceil(len(tr.windows(window, np.random.default_rng(0))) / batch_size)
    total = steps_per_epoch * epochs
    warm = max(1, int(warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    history, best, best_state, bad = [], float("inf"), None, 0
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        te = time.time()
        wins = tr.windows(window, rng)
        perm = rng.permutation(len(wins))
        run_loss, nb = 0.0, 0
        for i in range(0, len(perm), batch_size):
            batch = [wins[j] for j in perm[i:i + batch_size]]
            x, bins, y, mask, feats = collate(tr, batch, window, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x, bins, mask, feats)
            loss = masked_bce(torch, logits, y, mask, pos_weight)
            if pair_weight > 0:
                pair_terms = []
                for b in range(logits.size(0)):
                    pos_idx = torch.nonzero(y[b] > 0.5, as_tuple=False).flatten()
                    neg_idx = torch.nonzero(y[b] == 0, as_tuple=False).flatten()
                    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
                        continue
                    p = pos_idx[torch.randperm(pos_idx.numel(), device=device)[:pair_k]]
                    n = neg_idx[torch.randperm(neg_idx.numel(), device=device)[:pair_k]]
                    diff = logits[b][p].unsqueeze(1) - logits[b][n].unsqueeze(0)
                    pair_terms.append(torch.relu(1.0 - diff).mean())
                if pair_terms:
                    loss = loss + pair_weight * torch.stack(pair_terms).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item()
            nb += 1
        vl = evaluate_loss(model, va, window, pos_weight, device, batch_size)
        rec = {"epoch": ep, "train_loss": run_loss / max(nb, 1), "val_loss": vl,
               "seconds": round(time.time() - te, 1), "steps": step}
        history.append(rec)
        log(f"[train] epoch {ep}: train {rec['train_loss']:.4f} val {vl:.4f} ({rec['seconds']} s)")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"[train] early stop at epoch {ep}")
                break
    best_epoch = min(history, key=lambda r: r["val_loss"])["epoch"]
    hp = {"seed": seed, "lr": lr, "max_epochs": epochs, "window": window, "batch_size": batch_size,
          "patience": patience, "optimizer": "AdamW", "weight_decay": weight_decay,
          "warmup_frac": warmup_frac, "schedule": "linear warmup + linear decay over max_epochs",
          "grad_clip": 1.0, "precision": "bf16 autocast", "d_model": EMB_DIM, "heads": 8,
          "ff": 2048, "layers": 2, "dropout": 0.1, "pos_bins": N_POS_BINS,
          "n_feats": getattr(tr, "n_feats", 0), "pair_weight": pair_weight, "pair_k": pair_k,
          "pos_weight": pw, "train_docs": len(tr.docs), "train_sentences": n_s,
          "train_positives": n_p, "limit": limit}
    info = {"hparams": hp, "history": history, "best_epoch": best_epoch, "best_val_loss": best,
            "epochs_run": len(history), "train_seconds": round(time.time() - t0, 1)}
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
    torch.save({"state_dict": best_state, **info}, tmp)
    os.replace(tmp, ckpt_path)
    data.write_json(ckpt_path.with_suffix(".json"), info)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return info


def load_model(ckpt_path: Path, device: str | None = None):
    torch = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck["hparams"]["window"], n_feats=ck["hparams"].get("n_feats", 0))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


# =========================================================================== inference
def score_document(model, emb: np.ndarray, window: int, device, batch_size: int = 32,
                   feats: np.ndarray | None = None) -> np.ndarray:
    """Sentence probabilities by sliding windows (stride window//2), averaged over overlaps."""
    torch = _torch()
    n = len(emb)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    stride = max(1, window // 2)
    if n <= window:
        starts = [0]
    else:
        starts = list(range(0, n - window + 1, stride))
        if starts[-1] + window < n:
            starts.append(n - window)
    acc = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    bins_all = pos_bins(np.arange(n), n)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for i in range(0, len(starts), batch_size):
            ss = starts[i:i + batch_size]
            W = min(window, n)
            x = np.zeros((len(ss), W, EMB_DIM), dtype=np.float16)
            b = np.zeros((len(ss), W), dtype=np.int64)
            F = np.zeros((len(ss), W, feats.shape[1]), dtype=np.float32) if feats is not None else None
            for k, s in enumerate(ss):
                x[k] = emb[s:s + W]
                b[k] = bins_all[s:s + W]
                if F is not None:
                    F[k] = feats[s:s + W]
            xt = torch.from_numpy(x).to(device).float()
            bt = torch.from_numpy(b).to(device)
            mt = torch.ones((len(ss), W), dtype=torch.bool, device=device)
            ft = torch.from_numpy(F).to(device) if F is not None else None
            p = torch.sigmoid(model(xt, bt, mt, ft).float()).cpu().numpy()
            for k, s in enumerate(ss):
                acc[s:s + W] += p[k]
                cnt[s:s + W] += 1
    return (acc / np.maximum(cnt, 1)).astype(np.float32)


def select_sentences(scores: np.ndarray, sent_lemmas: list[list[str]], budget: int,
                     trigram_block: bool = True, overshoot: float = OVERSHOOT,
                     indicative_frac: float | None = None) -> list[int]:
    """Descending score; skip a sentence sharing a lemma trigram with an already selected
    one; stop when the budget is reached or at the first sentence that would exceed
    it by more than `overshoot` (SPEC section 3). Exception: if nothing is selected
    yet, an over-long sentence is skipped instead of ending the summary empty.
    `indicative_frac` f: only sentences with index < f x n are eligible (indicative
    variant; the mask of ``extractive.eligible``)."""
    chosen, total, seen = [], 0, set()
    limit = budget * (1 + overshoot)
    order = np.argsort(-scores, kind="stable")
    if indicative_frac is not None:
        from .extractive import eligible
        order = eligible(order, len(scores), indicative_frac)
    for i in order:
        sl = sent_lemmas[i]
        w = len(sl)
        if w == 0:
            continue
        tri = set(zip(sl, sl[1:], sl[2:]))
        if trigram_block and tri & seen:
            continue
        if total + w > limit:
            if chosen:
                break
            continue
        chosen.append(int(i))
        total += w
        seen |= tri
        if total >= budget:
            break
    return sorted(chosen)


def predict_scores(model, split: str, window: int, limit: int | None = None, device=None,
                   log=print) -> dict[str, np.ndarray]:
    """Per-document sentence probabilities for all sentences of the split. Documents
    whose embeddings were capped are scored on the embedded rows only (should not happen
    outside train)."""
    torch = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ex in data.load_split(split, limit):
        emb, idx = load_embeddings(split, ex.id)
        if idx is not None:
            raise RuntimeError(f"{split}/{ex.id}: capped embeddings cannot be used for inference")
        out[ex.id] = score_document(model, emb, window, device)
    return out


def build_predictions(split: str, scores: dict[str, np.ndarray], budget_mode: str,
                      limit: int | None = None, trigram_block: bool = True,
                      indicative_frac: float | None = None) -> list[dict]:
    rows = []
    for ex in data.load_split(split, limit):
        sents = data.doc_sentences(ex)
        sl = data.doc_sentence_lemmas(ex)
        src_words = sum(len(s) for s in sl)
        budget = data.length_budget(src_words, budget_mode)
        idx = select_sentences(scores[ex.id], sl, budget, trigram_block, indicative_frac=indicative_frac)
        summ = "\n".join(sents[i] for i in idx)
        meta = {"budget": budget, "budget_mode": budget_mode, "source_words": src_words,
                "source_sentences": len(sents),
                "summary_words": int(sum(len(sl[i]) for i in idx))}
        if indicative_frac is not None:
            from .extractive import indicative_cut
            meta["indicative_cut"] = indicative_cut(len(sents), indicative_frac)
        rows.append({"id": ex.id, "summary": summ, "sentence_indices": idx, "meta": meta})
    return rows


# =========================================================================== scoring
def _rouge_worker(args):
    from . import rouge_ru
    cand, ref = args
    return rouge_ru.rouge(cand, ref, norm="lemma")


def rouge_means(rows: list[dict], refs: dict[str, str], procs: int = 12, pool=None) -> dict:
    """Corpus means of lemma ROUGE-1/2/L/Lsum F (x100)."""
    import multiprocessing as mp
    pairs = [(r["summary"], refs[r["id"]]) for r in rows]
    if pool is not None:
        res = pool.map(_rouge_worker, pairs, chunksize=1)
    else:
        with mp.get_context("spawn").Pool(procs) as p:
            res = p.map(_rouge_worker, pairs, chunksize=1)
    keys = res[0].keys()
    return {k: 100.0 * float(np.mean([r[k] for r in res])) for k in keys} | {"n": len(res)}
