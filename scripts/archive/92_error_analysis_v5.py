#!/usr/bin/env python
"""Error analysis of the finished baselines (CPU only).

Slices the per-document results of the finished baselines by document properties,
measures what extraction can and cannot reach, where systems pick sentences,
which characters they miss, how the length budget behaves, how ruT5 SummN fails,
how systems agree, and which structural properties of the data no baseline uses.

    python scripts/92_error_analysis.py [--workers 16] [--no-cache]

Reads   runs/<exp>/<split>/seed<k>/{metrics.json,predictions.jsonl}, the dataset,
        the project caches (data.doc_sentences / doc_sentence_lemmas),
        cache/seq2seq/ai-forever__ruT5-base/stage1_*_stats.json (CPU json only).
Writes  results/error_analysis/*.csv, fig_*.png, tables.md, key_numbers.json;
        per-document feature cache in cache/error_analysis/.
Never imports torch; CUDA is hidden before any import.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: the GPU queue must not be touched
import argparse
import functools
import hashlib
import json
import math
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                   # noqa: E402
from scipy import sparse, stats                      # noqa: E402

from brifly import data                               # noqa: E402
from brifly import metrics as M                       # noqa: E402  (CPU-safe at import)

OUT = ROOT / "results" / "error_analysis"
CACHE = ROOT / "cache" / "error_analysis"
FEAT_VERSION = "v5"
HELDOUT = ("validation", "test")

# (experiment id, seeds, short name)
SYSTEMS = [
    ("ext_hierext", (13, 42, 2024), "hierext"),
    ("ext_oracle", (0,), "oracle"),
    ("ext_oracle_reflen", (0,), "oracle_reflen"),
    ("ext_lead", (0,), "lead"),
    ("ext_random", (13, 42, 2024), "random"),
    ("ext_textrank", (0,), "textrank"),
    ("ext_lexrank", (0,), "lexrank"),
    ("abs_rut5_summn", (42,), "rut5"),
]
SHORT = {e: s for e, _, s in SYSTEMS}
SYS_ORDER = [s for _, _, s in SYSTEMS]
EXTRACTIVE = ["hierext", "oracle", "oracle_reflen", "lead", "random", "textrank", "lexrank"]
# one seed per system for sentence-level features (positions use all seeds)
SENT_SEED = {"hierext": 42, "oracle": 0, "lead": 0, "textrank": 0, "lexrank": 0, "random": 42}
COLORS = {"hierext": "#1f77b4", "oracle": "#2ca02c", "oracle_reflen": "#98df8a", "lead": "#ff7f0e",
          "random": "#7f7f7f", "textrank": "#9467bd", "lexrank": "#8c564b", "rut5": "#d62728",
          "reference": "#000000", "source": "#bcbd22"}

UNREACH = 0.10            # best single-sentence lemma R-2 recall below this = unreachable by extraction
RAND_SENTS = 300          # random source sentences per document as the "all sentences" baseline
NONEVENT_VERBS = {"быть", "являться", "иметься", "казаться", "мочь", "хотеть", "стать", "оказаться"}

# --------------------------------------------------------------------------- slice rules
# Translated vs Russian-language original: explicit author mapping (held-out set).
FOREIGN_AUTHORS = {
    "Адам Мицкевич", "Александр Дюма", "Альфонс Доде", "Альфред де Мюссе", "Анатоль Франс",
    "Аристофан", "Артур Конан Дойл", "Бертольт Брехт", "Вальтер Скотт", "Виктор Гюго",
    "Г. К. Честертон", "Ганс Андерсен", "Гектор Мало", "Генри Джеймс", "Генрик Ибсен",
    "Генрик Сенкевич", "Генрих Гейне", "Ги де Мопассан", "Гримм", "Грэм Грин", "Гюстав Флобер",
    "Джакомо Казанова", "Джек Лондон", "Джон Ле Карре", "Джон Пристли", "Еврипид", "Жак Казот",
    "Жан Ануй", "Жан Расин", "Жан-Поль Сартр", "Жюль Верн", "Карел Чапек", "Карло Гольдони",
    "Кобо Абэ", "Кристофер Марло", "Кэндзабуро Оэ", "Лион Фейхтвангер", "Лопе де Вега",
    "Майн Рид", "Менандр", "Мишель де Монтень", "Мольер", "Морис Дрюон", "Морис Метерлинк",
    "Норман Мейлер", "О. Генри", "Оноре де Бальзак", "Оскар Уайльд", "Педро Кальдерон", "Платон",
    "Проспер Мериме", "Пьер Корнель", "Робер Мерль", "Рюноскэ Акутагава", "Синклер Льюис",
    "Сомерсет Моэм", "Софокл", "Стендаль", "Стефан Цвейг", "Сэмюэл Ричардсон", "Сёрен Кьеркегор",
    "Тирсо де Молина", "Тобайас Смоллетт", "Томас Манн", "Томас Элиот", "Торквато Тассо",
    "Уильям Фолкнер", "Уильям Шекспир", "Ф. Э. Бёрнетт", "Франсиско де Кеведо", "Франсуа Мориак",
    "Франсуа Рабле", "Фридрих Дюрренматт", "Фридрих Шиллер", "Харитон", "Чарльз Диккенс",
    "Шарль Перро", "Шолом-Алейхем", "Эдгар По", "Эдмон Ростан", "Эмиль Золя", "Эрве Базен",
    "Эрнест Сетон-Томпсон", "Эрнст Гофман", "Этель Войнич", "Юкио Мисима",
    # non-Russian originals of writers from the former Empire / USSR
    "Василь Быков",        # Belarusian original (self-translated)
    "Михаил Старицкий",    # the held-out comedy is a Ukrainian original
}
RUSSIAN_AUTHORS = {
    "А. К. Толстой", "А. Н. Толстой", "А. С. Серафимович", "А. Т. Твардовский", "Александр Блок",
    "Александр Герцен", "Александр Грин", "Александр Куприн", "Александр Пушкин",
    "Александр Солженицын", "Александр Яшин", "Алексей Ремизов", "Алексей Свирский",
    "Анатолий Мариенгоф", "Андрей Вознесенский", "Андрей Платонов", "Антон Чехов",
    "Аркадий Аверченко", "Борис Житков", "Борис Зайцев", "Валентин Катаев", "Виктор Некрасов",
    "Виталий Губарев", "Владимир Киселёв", "Владимир Короленко", "Владимир Лукин",
    "Владимир Набоков", "Владимир Соллогуб", "Всеволод Гаршин", "Гарин-Михайловский",
    "Евгений Баратынский", "Иван Бунин", "Иван Гончаров", "Иван Крылов", "Иван Тургенев",
    "Иван Шмелёв", "Илья Эренбург", "Ипполит Богданович", "Исаак Бабель", "К. М. Станюкович",
    "Константин Вагинов", "Лев Толстой", "Леонид Андреев", "Лидия Чарская", "Максим Горький",
    "Мамин-Сибиряк", "Михаил Арцыбашев", "Михаил Булгаков", "Михаил Загоскин", "Михаил Зощенко",
    "Михаил Лермонтов", "Михаил Пришвин", "Михаил Херасков", "Михаил Шолохов", "Надежда Тэффи",
    "Николай Гоголь", "Николай Карамзин", "Николай Лесков", "Николай Некрасов", "Николай Новиков",
    "Николай Помяловский", "Николай Чернышевский", "Николай Эрдман", "Павел Бажов",
    "Пётр Боборыкин", "Салтыков-Щедрин", "Сергей Довлатов", "Сухово-Кобылин", "Фазиль Искандер",
    "Фёдор Достоевский", "Фёдор Решетников", "Юз Алешковский", "Юрий Нагибин",
}
# Verse signal: a capitalised common (non-name) word right after a lowercase word or , ; : and
# whitespace ("…исчез, И на…"). Verse lines start with a capital whatever the punctuation,
# prose sentences do not. Rule: (>= 30 lines, >= 75 % of lines shorter than 60 chars and
# >= VERSE_INLINE_MIN per 1k words) or >= VERSE_INLINE_STRONG per 1k words (verse run
# together into a few long lines).
VERSE_MIN_LINES = 30
VERSE_MIN_SHORT_SHARE = 0.75
VERSE_INLINE_MIN = 36.0   # set on borderline cases: prose comedies 30-35, shortest verse ballads 37-38
VERSE_INLINE_STRONG = 60.0
# Pre-reform orthography: ѣ/і/ѳ/ѵ per 1000 letters, or word-final hard sign after a consonant.
PREREFORM_LETTERS_PER_1K = 1.0
PREREFORM_FINAL_HARD_PER_WORD = 0.02

HEADING_RE = re.compile(
    r"^(?:(?:глава|часть|книга|том|песнь|песня|действие|акт|явление|сцена|картина|эпилог|пролог|"
    r"отдел|раздел|день|ночь|письмо)\b[^\n]{0,50}"
    r"|[IVXLCDMІ]{1,7}\s*[.)]?(?:\s+[^\n]{0,50})?|\d{1,3}\s*[.)]?)$", re.I)
SEPARATOR_RE = re.compile(r"^[*\s•·#-]{3,}$")
TOK_RE = re.compile(r"\w+(?:-\w+)*")
INLINE_CAP_RE = re.compile(r"(?<=[а-яё,;:])\s+([А-ЯЁ][а-яё]+)")
PREREFORM_RE = re.compile(r"[ѣѢіІѳѲѵѴ]")
FINAL_HARD_RE = re.compile(r"[бвгджзклмнпрстфхцчшщ]ъ(?![а-яё])")
DIALOGUE_START = ("—", "–", "-", "«", "„", "\"")
DIALOGUE_IN_RE = re.compile(r"[:,]\s*[—–]\s|:\s*[«„\"]|[»\"]\s*,?\s*[—–]\s")


# --------------------------------------------------------------------------- per-token morphology
@functools.lru_cache(maxsize=2_000_000)
def tok_morph(tok: str):
    p = data._morph().parse(tok)[0]
    t = p.tag
    return t.POS, t.tense, t.person, p.normal_form


def is_dialogue(text: str) -> bool:
    s = text.lstrip()
    return s.startswith(DIALOGUE_START) or bool(DIALOGUE_IN_RE.search(text))


def sent_names(text: str) -> list[str]:
    """Proper-name lemmas of one sentence, with the rule of metrics.proper_names
    (capitalised token, Name/Surn/Patr/Geox on any parse; sentence-initial token only if its
    first parse is a name). Tokens: regex \\w+(-\\w+)* instead of razdel (speed)."""
    out = []
    for j, m in enumerate(TOK_RE.finditer(text)):
        tok = m.group()
        if not tok[:1].isupper():
            continue
        low = tok.lower()
        if not data.is_proper_name(low):
            continue
        if j == 0 and not M._first_parse_is_name(low):
            continue
        out.append(data.lemma(low))
    return out


def sent_feats(text: str) -> dict:
    toks = data.words(text)
    fin = pres = past = futr = p12 = p3 = 0
    event = False
    for w in toks:
        pos, tense, person, nf = tok_morph(w)
        if pos == "VERB":
            fin += 1
            if tense == "pres":
                pres += 1
            elif tense == "past":
                past += 1
            elif tense == "futr":
                futr += 1
            if person in ("1per", "2per"):
                p12 += 1
            elif person == "3per":
                p3 += 1
            if nf not in NONEVENT_VERBS:
                event = True
        elif pos == "NPRO" and person in ("1per", "2per"):
            p12 += 1
    return {"words": len(toks), "fin": fin, "pres": pres, "past": past, "futr": futr,
            "p12": p12, "p3": p3, "event": int(event), "dialogue": int(is_dialogue(text)),
            "names": len(sent_names(text))}


# --------------------------------------------------------------------------- best match (B)
def bigram_matrix(lemma_lists, vocab):
    """Internal bigrams of every sentence as (row, key) arrays; OOV lemmas get id -1."""
    V = len(vocab) + 1
    rows, keys = [], []
    for i, ls in enumerate(lemma_lists):
        if len(ls) < 2:
            continue
        ids = np.fromiter((vocab.get(l, -1) for l in ls), dtype=np.int64, count=len(ls))
        k = (ids[:-1] + 1) * V + (ids[1:] + 1)
        rows.append(np.full(len(k), i, dtype=np.int64))
        keys.append(k)
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(rows), np.concatenate(keys)


def best_match(src_lemmas, ref_lemmas):
    """For every reference sentence: best lemma-bigram-type recall / F against a single
    source sentence and recall against a window of 3 consecutive source sentences, plus the
    index of the best single sentence by F. Bigram *types* (set overlap), internal bigrams.
    Bigrams containing a lemma absent from the source can never match but count in the
    reference denominator."""
    nS, nR = len(src_lemmas), len(ref_lemmas)
    vocab = {}
    for ls in src_lemmas:
        for l in ls:
            if l not in vocab:
                vocab[l] = len(vocab)
    sr, sk = bigram_matrix(src_lemmas, vocab)
    rr, rk = bigram_matrix(ref_lemmas, vocab)
    nref = np.zeros(nR)
    if len(rr):
        u = np.unique(np.stack([rr, rk], 1), axis=0)
        nref = np.bincount(u[:, 0], minlength=nR).astype(float)
    res = {"best_rec": np.zeros(nR), "best_f": np.zeros(nR), "best_rec3": np.zeros(nR),
           "arg_f": np.full(nR, -1), "nref_bigrams": nref}
    if not len(sk) or not len(rk):
        return res
    ukeys, sinv = np.unique(sk, return_inverse=True)
    S = sparse.csr_matrix((np.ones(len(sk), np.float32), (sr, sinv)), shape=(nS, len(ukeys)))
    S.sum_duplicates(); S.data[:] = 1.0
    pos = np.clip(np.searchsorted(ukeys, rk), 0, len(ukeys) - 1)
    ok = ukeys[pos] == rk
    R = sparse.csr_matrix((np.ones(int(ok.sum()), np.float32), (rr[ok], pos[ok])), shape=(nR, len(ukeys)))
    R.sum_duplicates(); R.data[:] = 1.0
    nsrc = np.asarray(S.sum(1)).ravel()
    ov = (R @ S.T).toarray()                                  # nR x nS overlap counts
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(nref[:, None] > 0, ov / nref[:, None], 0.0)
        prec = np.where(nsrc[None, :] > 0, ov / nsrc[None, :], 0.0)
        f = np.where(rec + prec > 0, 2 * rec * prec / (rec + prec), 0.0)
    res["best_rec"] = rec.max(1)
    res["best_f"] = f.max(1)
    res["arg_f"] = np.where(res["best_f"] > 0, f.argmax(1), -1)
    del ov, rec, prec, f
    if nS >= 3:
        W = (S[:-2] + S[1:-1] + S[2:]).tocsr()
        W.data[:] = 1.0
    else:
        W = S
    ov3 = (R @ W.T).toarray()
    with np.errstate(divide="ignore", invalid="ignore"):
        res["best_rec3"] = np.where(nref > 0, ov3.max(1) / np.maximum(nref, 1), 0.0)
    return res


def block_align(src_lemmas, ref_lemmas, n_blocks: int = 100):
    """Robust coarse alignment: the source is cut into n_blocks blocks of equal sentence
    count; every reference sentence goes to the block with the highest idf-weighted overlap
    of distinct lemmas (idf over blocks, log((nb+1)/(df+1)), so lemmas present in every block
    weigh ~0). Returns block index per reference sentence (-1 if no overlap) and nb."""
    nS = len(src_lemmas)
    nb = min(n_blocks, nS)
    nR = len(ref_lemmas)
    if nb == 0:
        return np.full(nR, -1), 0
    block_of = (np.arange(nS) * nb) // nS
    vocab, rows, cols = {}, [], []
    for i, ls in enumerate(src_lemmas):
        b = block_of[i]
        for l in set(ls):
            j = vocab.get(l)
            if j is None:
                j = vocab[l] = len(vocab)
            rows.append(b); cols.append(j)
    if not vocab:
        return np.full(nR, -1), nb
    B = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(nb, len(vocab)))
    B.sum_duplicates(); B.data[:] = 1.0
    df = np.asarray(B.sum(0)).ravel()
    idf = np.log((nb + 1) / (df + 1)).astype(np.float32)
    qr, qc = [], []
    for k, ls in enumerate(ref_lemmas):
        for j in {vocab[l] for l in ls if l in vocab}:
            qr.append(k); qc.append(j)
    Q = sparse.csr_matrix((idf[qc] if qc else np.zeros(0, np.float32), (qr, qc)), shape=(nR, len(vocab)))
    sc = (Q @ B.T).toarray()
    best = sc.argmax(1) if nR else np.zeros(0, int)
    best = np.where(sc.max(1) > 0, best, -1) if nR else best
    return best, nb


# --------------------------------------------------------------------------- document worker
def _rng_for(doc_id: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1(doc_id.encode()).hexdigest()[:8], 16))


def _rho(pairs):
    if len(pairs) < 5:
        return float("nan")
    a, b = zip(*pairs)
    if len(set(b)) < 2:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def doc_worker(task):
    ex, split, sel, cands, use_cache = task
    path = CACHE / f"doc_{FEAT_VERSION}_{ex.id}.pkl"
    if use_cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    sents = data.doc_sentences(ex)
    sl = data.doc_sentence_lemmas(ex)
    nS = len(sents)
    src_words = sum(len(x) for x in sl)
    text = ex.source_text
    d = {"id": ex.id, "split": split, "title": ex.title, "authors": list(ex.authors),
         "scope": ex.scope, "src_words": src_words, "n_sents": nS, "src_chars": len(text)}

    # ---- form: verse / orthography
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    ll = np.array([len(l) for l in lines]) if lines else np.zeros(1)
    d["n_lines"] = len(lines)
    d["line_median"] = float(np.median(ll))
    d["short_line_share"] = float((ll < 60).mean())
    n_inline = 0
    for m in INLINE_CAP_RE.finditer(text):
        if not data.is_proper_name(m.group(1).lower()):
            n_inline += 1
    d["inline_caps_per1k"] = 1000.0 * n_inline / max(1, src_words)
    letters = sum(1 for c in text if c.isalpha()) or 1
    d["prereform_per1k"] = 1000.0 * len(PREREFORM_RE.findall(text)) / letters
    d["final_hard_per_word"] = len(FINAL_HARD_RE.findall(text)) / max(1, src_words)

    # ---- structure: headings, dialogue, names per sentence
    first_lines = [s.split("\n", 1)[0].strip() for s in sents]
    heading = np.array([bool(HEADING_RE.match(fl)) and len(fl) <= 60 for fl in first_lines], bool)
    sep = np.array([bool(SEPARATOR_RE.match(fl)) for fl in first_lines], bool)
    chapter = np.cumsum(heading) if nS else np.zeros(0, int)     # chapter id of every sentence
    d["n_headings"] = int(heading.sum())
    d["n_separators"] = int(sep.sum())
    d["heading_examples"] = [fl for fl, h in zip(first_lines, heading) if h][:5]
    d["heading_idx"] = np.flatnonzero(heading).tolist()
    dlg = np.array([is_dialogue(s) for s in sents], bool) if nS else np.zeros(0, bool)
    d["dialogue_share"] = float(dlg.mean()) if nS else 0.0
    names_per_sent = [sent_names(s) for s in sents]
    name_cnt = Counter(n for ns in names_per_sent for n in ns)
    d["n_names_all"] = len(name_cnt)
    chars = [n for n, c in name_cnt.items() if c >= 3]
    d["n_names3"] = len(chars)
    cset = set(chars)
    # co-occurrence graph (same sentence), nodes = names with >= 3 mentions
    wdeg = Counter(); deg = Counter(); edges = Counter()
    for ns in names_per_sent:
        u = sorted(set(ns) & cset)
        for i in range(len(u)):
            for j in range(i + 1, len(u)):
                edges[(u[i], u[j])] += 1
    for (a, b), w in edges.items():
        deg[a] += 1; deg[b] += 1; wdeg[a] += w; wdeg[b] += w
    d["graph_nodes"] = len(chars)
    d["graph_edges"] = len(edges)
    degs = np.array([deg[c] for c in chars]) if chars else np.zeros(0)
    d["graph_mean_degree"] = float(degs.mean()) if len(degs) else 0.0
    d["graph_max_degree"] = int(degs.max()) if len(degs) else 0
    d["graph_isolated_share"] = float((degs == 0).mean()) if len(degs) else float("nan")
    d["degree_list"] = degs.tolist()
    central = sorted(chars, key=lambda c: (-wdeg[c], -name_cnt[c], c))[:5]
    frequent = sorted(chars, key=lambda c: (-name_cnt[c], c))[:10]
    d["central5"] = central
    d["frequent10"] = [(c, name_cnt[c]) for c in frequent]
    # name curves: 20 position bins for the 10 most frequent names; deciles for recurrence
    fset = set(frequent)
    pos_of = defaultdict(list)
    for i, ns in enumerate(names_per_sent):
        for n in ns:
            if n in fset:
                pos_of[n].append(i)
    curves, deciles_present = {}, []
    for n in frequent:
        p = np.asarray(pos_of[n]) / max(1, nS)
        curves[n] = np.histogram(p, bins=20, range=(0, 1))[0].tolist()
        deciles_present.append(len(set(np.minimum((p * 10).astype(int), 9).tolist())))
    d["name_curves"] = curves
    d["top10_deciles_present"] = deciles_present
    nch = int(chapter.max()) + 1 if nS else 1
    d["n_chapters"] = nch
    if nch >= 3 and frequent:
        chs = {int(chapter[i]) for i in pos_of[frequent[0]]}
        d["top1_chapter_share"] = len(chs) / nch
    else:
        d["top1_chapter_share"] = float("nan")
    # formulaic repetition: sentences (>= 4 lemmas) whose lemma sequence occurs again
    tup = Counter(tuple(x) for x in sl if len(x) >= 4)
    n4 = sum(tup.values())
    d["dup_sentence_share"] = (sum(c for c in tup.values() if c >= 2) / n4) if n4 else 0.0
    top = max(tup.items(), key=lambda kv: kv[1]) if n4 else ((), 0)
    d["top_repeated_line"] = " ".join(top[0])[:120] if top[1] >= 2 else ""
    d["top_repeated_count"] = int(top[1])

    # ---- reference side
    ref_sents = data.sentences(ex.summary)
    ref_lem = [data.lemmas(s) for s in ref_sents]
    d["ref_words"] = sum(len(x) for x in ref_lem)
    d["n_ref_sents"] = len(ref_sents)
    bm = best_match(sl, ref_lem)
    srcidx = M.SourceIndex(sl, text)
    align = M.align_to_source(ref_lem, srcidx) if nS else np.full(len(ref_lem), -1)
    blk, nb = block_align(sl, ref_lem)
    mid_sent = lambda b: min(nS - 1, int((b + 0.5) * nS / nb))      # noqa: E731
    ref_rows = []
    for k, s in enumerate(ref_sents):
        r = sent_feats(s)
        r.update({"k": k, "k_pct": k / max(1, len(ref_sents) - 1),
                  "best_rec": float(bm["best_rec"][k]), "best_f": float(bm["best_f"][k]),
                  "best_rec3": float(bm["best_rec3"][k]), "nref_bigrams": int(bm["nref_bigrams"][k]),
                  "arg_f": int(bm["arg_f"][k]), "align": int(align[k]) if len(align) else -1})
        r["pos_f"] = r["arg_f"] / max(1, nS - 1) if r["arg_f"] >= 0 else float("nan")
        r["pos_align"] = r["align"] / max(1, nS - 1) if r["align"] >= 0 else float("nan")
        b = int(blk[k]) if len(blk) else -1
        r["block"] = b
        r["pos_block"] = (b + 0.5) / nb if b >= 0 else float("nan")
        r["chapter_block"] = int(chapter[mid_sent(b)]) if b >= 0 else -1
        ref_rows.append(r)
    d["ref_rows"] = ref_rows
    d["n_blocks"] = nb
    d["chrono_rho_align"] = _rho([(r["k"], r["align"]) for r in ref_rows if r["align"] >= 0])
    d["chrono_rho_r2"] = _rho([(r["k"], r["arg_f"]) for r in ref_rows
                               if r["arg_f"] >= 0 and r["best_rec"] >= UNREACH])
    d["chrono_rho_block"] = _rho([(r["k"], r["block"]) for r in ref_rows if r["block"] >= 0])
    al = [r for r in ref_rows if r["block"] >= 0]
    d["ref_jumps"] = [abs(al[i + 1]["pos_block"] - al[i]["pos_block"]) for i in range(len(al) - 1)]
    d["ref_forward_share"] = (float(np.mean([al[i + 1]["block"] >= al[i]["block"]
                                             for i in range(len(al) - 1)])) if len(al) > 1 else float("nan"))
    if nch >= 3 and len(al) > 1:
        d["ref_same_chapter_share"] = float(np.mean([al[i + 1]["chapter_block"] == al[i]["chapter_block"]
                                                    for i in range(len(al) - 1)]))
        d["ref_chapter_rho"] = _rho([(r["k"], r["chapter_block"]) for r in al])
        d["ref_chapters_touched"] = len({r["chapter_block"] for r in al}) / nch
    else:
        d["ref_same_chapter_share"] = d["ref_chapter_rho"] = d["ref_chapters_touched"] = float("nan")

    # ---- names: reference names, their source frequency, and coverage by systems
    ref_names = M.proper_names(ex.summary)
    src_matcher = srcidx.names
    lem_cnt = Counter(l for x in sl for l in x)
    name_freqs_sorted = np.array(sorted(name_cnt.values(), reverse=True) or [0])
    cand_match = {}
    for sysname, lst in cands.items():
        ms = []
        for seed, summ, idx in lst:
            if idx is not None:
                cl = [l for i in idx if 0 <= i < nS for l in sl[i]]
                ct = " ".join(sents[i] for i in idx if 0 <= i < nS)
            else:
                cl, ct = data.lemmas(summ), summ
            ms.append(M.NameMatcher(cl, ct))
        cand_match[sysname] = ms
    ref_matcher = M.NameMatcher(data.lemmas(ex.summary), ex.summary)
    rn_rows = []
    for n in sorted(ref_names):
        freq = max(name_cnt.get(n, 0), lem_cnt.get(n, 0))
        rank = int((name_freqs_sorted > freq).sum()) + 1
        row = {"name": n, "src_freq": freq, "src_rank": rank, "n_src_names": len(name_cnt),
               "in_src": int(src_matcher.strict(n))}
        for sysname, ms in cand_match.items():
            row["hit_" + sysname] = float(np.mean([m.strict(n) for m in ms]))
        rn_rows.append(row)
    d["refname_rows"] = rn_rows
    d["n_ref_names"] = len(ref_names)
    cent = {"in_ref": [int(ref_matcher.strict(c)) for c in central]}
    for sysname, ms in cand_match.items():
        cent[sysname] = [float(np.mean([m.strict(c) for m in ms])) for c in central]
    d["central_hits"] = cent

    # ---- sentence features of what systems select, and of random source sentences
    sel_rows = []
    for sysname, idx in sel.items():
        for i in idx:
            if 0 <= i < nS:
                r = sent_feats(sents[i]); r.update({"sys": sysname, "pos": i / max(1, nS - 1)})
                sel_rows.append(r)
    rng = _rng_for(ex.id)
    pick = np.sort(rng.choice(nS, size=min(RAND_SENTS, nS), replace=False)) if nS else []
    for i in pick:
        r = sent_feats(sents[int(i)]); r.update({"sys": "source", "pos": int(i) / max(1, nS - 1)})
        sel_rows.append(r)
    d["sel_rows"] = sel_rows
    d["seconds"] = time.time() - t0
    with open(path, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    return d


# --------------------------------------------------------------------------- pre-reform experiment
PREREFORM_MAP = str.maketrans({"ѣ": "е", "Ѣ": "Е", "і": "и", "І": "И", "ѳ": "ф", "Ѳ": "Ф", "ѵ": "и", "Ѵ": "И"})


def normalise_prereform(text: str) -> str:
    """Minimal modernisation: ѣ→е, і→и, ѳ→ф, ѵ→и, word-final ъ after a consonant dropped.
    Old endings (-аго, -ыя) and other spelling differences are left as they are."""
    t = text.translate(PREREFORM_MAP)
    return re.sub(r"([бвгджзклмнпрстфхцчшщБВГДЖЗКЛМНПРСТФХЦЧШЩ])[ъЪ](?![а-яёА-ЯЁ])", r"\1", t)


def prereform_worker(ex):
    """Reachability of the reference before / after normalising a pre-reform source."""
    ref_lem = [data.lemmas(x) for x in data.sentences(ex.summary)]
    before = best_match(data.doc_sentence_lemmas(ex), ref_lem)
    norm = [data.lemmas(x) for x in data.sentences(normalise_prereform(ex.source_text))]
    after = best_match(norm, ref_lem)
    t = ex.source_text
    marks = [m.start() for m in PREREFORM_RE.finditer(t)] + [m.start() for m in FINAL_HARD_RE.finditer(t)]
    second = float(np.mean(np.asarray(marks) >= len(t) / 2)) if marks else float("nan")
    return {"id": ex.id, "title": ex.title, "marks_second_half": 100 * second,
            "unreach_before": float((before["best_rec"] < UNREACH).mean()),
            "unreach_after": float((after["best_rec"] < UNREACH).mean()),
            "rec_before": float(np.median(before["best_rec"])),
            "rec_after": float(np.median(after["best_rec"]))}


# =========================================================================== analysis helpers
pd = None
plt = None
KEY: dict = {}
TABLES: list[str] = []
ISSUES: list[str] = []
LABEL = {"hierext": "HierExt", "oracle": "Oracle", "oracle_reflen": "Oracle-reflen", "lead": "Lead",
         "random": "Random", "textrank": "TextRank", "lexrank": "LexRank", "rut5": "ruT5 SummN",
         "reference": "Эталон", "source": "Источник (случайные предл.)"}
METRICS_A = [("rouge2_lemma_f", "R2"), ("rouge1_lemma_f", "R1"), ("rougeL_lemma_f", "RL"),
             ("bertscore_f", "BS"), ("char_coverage", "CharCov"), ("resolution_leakage", "Leak"),
             ("novel4", "Novel4"), ("absent_strict_any", "AbsName"), ("words", "Words"),
             ("len_ratio", "LenRatio"), ("rouge2_lemma_p", "R2_P"), ("rouge2_lemma_r", "R2_R"),
             ("tail10_indices", "Tail10")]
LEN_EDGES = [0, 2000, 8000, 30000, 100000, np.inf]
LEN_LABELS = ["≤2k", "2–8k", "8–30k", "30–100k", ">100k"]
REF_EDGES = [0, 400, 900, 1500, np.inf]
REF_LABELS = ["<400", "400–900", "900–1500", ">1500"]


def _f(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return "да" if x else "нет"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def fp(p):
    if p is None or not np.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md(df, nd=2):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_f(r[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def save(key, title, df, nd=2, note="", csv_df=None):
    (csv_df if csv_df is not None else df).to_csv(OUT / f"{key}.csv", index=False, encoding="utf-8")
    TABLES.append(f"### {key}: {title}\n\n" + (note + "\n\n" if note else "") + md(df, nd) + "\n")


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def boot_ci(v, n=1000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def kw(groups):
    g = [np.asarray(x, float) for x in groups]
    g = [x[np.isfinite(x)] for x in g]
    g = [x for x in g if len(x) >= 2]
    if len(g) < 2:
        return float("nan"), float("nan")
    try:
        H, p = stats.kruskal(*g)
    except ValueError:
        return float("nan"), float("nan")
    n = sum(len(x) for x in g)
    return float(H / (n - 1)), float(p)          # epsilon^2 = H / (n - 1)


def spear(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan"), float("nan")
    r = stats.spearmanr(a[ok], b[ok])
    return float(r.statistic), float(r.pvalue)


def ols(y, X, names):
    """OLS with HC1 robust standard errors."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    X1 = np.column_stack([np.ones(len(y)), X])
    n, k = X1.shape
    XtXi = np.linalg.pinv(X1.T @ X1)
    beta = XtXi @ X1.T @ y
    e = y - X1 @ beta
    cov = XtXi @ (X1.T * e ** 2) @ X1 @ XtXi * n / (n - k)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return pd.DataFrame({"Предиктор": ["const"] + names, "Коэф.": beta, "SE (HC1)": se,
                         "t": t, "p": [fp(x) for x in p]}), float(r2), int(n)


def kfmt(x):
    return f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


def rep_n(ws, n):
    """1 - distinct n-grams / all n-grams of a word list (share of repeated n-grams)."""
    g = [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else float("nan")


def rep4(ws):
    return rep_n(ws, 4)


def local_rep(ws, window: int = 10):
    """Share of words (>= 4 letters) that repeat one of the previous `window` words:
    catches "в Петербурге, в Петербурге, и в Петербурге", which no_repeat_ngram_size=3
    decoding does not block."""
    hits = tot = 0
    for i, w in enumerate(ws):
        if len(w) < 4:
            continue
        tot += 1
        if w in ws[max(0, i - window):i]:
            hits += 1
    return hits / tot if tot else float("nan")


# =========================================================================== loading
def load_inputs():
    exs = {sp: data.load_split(sp) for sp in HELDOUT}
    rows, preds = [], {}
    for exp, seeds, short in SYSTEMS:
        for sp in HELDOUT:
            for sd in seeds:
                rd = ROOT / "runs" / exp / sp / f"seed{sd}"
                mp_, pp = rd / "metrics.json", rd / "predictions.jsonl"
                if not mp_.exists():
                    ISSUES.append(f"нет файла {mp_.relative_to(ROOT)}")
                    continue
                m = json.loads(mp_.read_text(encoding="utf-8"))
                if m.get("limit") or m.get("n") != m.get("n_split") or m.get("missing_ids"):
                    ISSUES.append(f"{exp}/{sp}/seed{sd}: неполная оценка (n={m.get('n')}, "
                                  f"n_split={m.get('n_split')}, limit={m.get('limit')})")
                for r in m["per_doc"]:
                    rr = dict(r); rr.update(sys=short, seed=sd, split=sp)
                    rows.append(rr)
                if pp.exists():
                    preds[(short, sp, sd)] = data.read_predictions(pp)
                else:
                    ISSUES.append(f"нет файла {pp.relative_to(ROOT)}")
    per = pd.DataFrame(rows)
    num = [c for c in per.columns if c not in ("id", "sys", "split", "seed") and
           pd.api.types.is_numeric_dtype(per[c])]
    MT = per.groupby(["sys", "split", "id"], as_index=False)[num].mean()
    for short in SYS_ORDER:
        for sp in HELDOUT:
            if "bertscore_f" in per.columns:
                sub = per[(per.sys == short) & (per.split == sp)]
                if len(sub) and sub["bertscore_f"].isna().all():
                    ISSUES.append(f"{short}/{sp}: в metrics.json нет BERTScore")
    stage1 = {}
    for sp in HELDOUT:
        p = ROOT / "runs" / "abs_rut5_summn_stage1" / sp / "seed42" / "predictions.jsonl"
        if p.exists():
            stage1[sp] = data.read_predictions(p)
        else:
            ISSUES.append(f"нет файла {p.relative_to(ROOT)}")
    return exs, per, MT, preds, stage1


def run_workers(exs, preds, workers, use_cache):
    import multiprocessing as mp
    tasks = []
    for sp in HELDOUT:
        for ex in exs[sp]:
            sel = {}
            for s in ("hierext", "oracle", "lead", "textrank", "lexrank"):
                r = preds.get((s, sp, SENT_SEED[s]), {}).get(ex.id)
                if r and r.get("sentence_indices") is not None:
                    sel[s] = r["sentence_indices"]
            cands = {}
            for exp, seeds, short in SYSTEMS:
                if short in ("random", "oracle_reflen"):
                    continue
                lst = []
                for sd in seeds:
                    r = preds.get((short, sp, sd), {}).get(ex.id)
                    if r is not None:
                        lst.append((sd, r["summary"], r.get("sentence_indices")))
                if lst:
                    cands[short] = lst
            tasks.append((ex, sp, sel, cands, use_cache))
    tasks.sort(key=lambda t: -t[0].source_characters)
    out = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, d in enumerate(pool.imap_unordered(doc_worker, tasks, chunksize=1)):
            out.append(d)
            if (i + 1) % 50 == 0:
                print(f"  features: {i + 1}/{len(tasks)} documents", flush=True)
    return out


def origin_of(authors):
    if not authors:
        return "ru"
    if any(a in FOREIGN_AUTHORS for a in authors):
        return "translated"
    if all(a in RUSSIAN_AUTHORS for a in authors):
        return "ru"
    return "unmatched"


def build_frames(docs):
    scal = []
    RR, SR, NR = [], [], []
    for d in docs:
        scal.append({k: v for k, v in d.items() if not isinstance(v, (list, dict))})
        for r in d["ref_rows"]:
            RR.append(dict(r, id=d["id"], split=d["split"]))
        for r in d["sel_rows"]:
            SR.append(dict(r, id=d["id"], split=d["split"]))
        for r in d["refname_rows"]:
            NR.append(dict(r, id=d["id"], split=d["split"]))
    D = pd.DataFrame(scal).set_index("id").sort_index()
    D["authors"] = [", ".join(d["authors"]) for d in sorted(docs, key=lambda x: x["id"])]
    auth = {d["id"]: d["authors"] for d in docs}
    D["origin"] = [origin_of(auth[i]) for i in D.index]
    unmatched = sorted({a for i in D.index for a in auth[i]
                        if a not in FOREIGN_AUTHORS and a not in RUSSIAN_AUTHORS})
    print("  authors not in either list:", unmatched or "none")
    KEY["authors_unmatched"] = unmatched
    KEY["authors_empty_titles"] = sorted(D.loc[[i for i in D.index if not auth[i]], "title"].tolist())
    D["verse_lines"] = ((D.n_lines >= VERSE_MIN_LINES) & (D.short_line_share >= VERSE_MIN_SHORT_SHARE) &
                        (D.inline_caps_per1k >= VERSE_INLINE_MIN))
    D["verse_inline"] = D.inline_caps_per1k >= VERSE_INLINE_STRONG
    D["verse"] = D.verse_lines | D.verse_inline
    D["prereform"] = ((D.prereform_per1k >= PREREFORM_LETTERS_PER_1K) |
                      (D.final_hard_per_word >= PREREFORM_FINAL_HARD_PER_WORD))
    D["section"] = D.scope != "whole_work"
    D["compr"] = D.ref_words / D.src_words.clip(lower=1)
    D["log_src"] = np.log10(D.src_words.clip(lower=1))
    RR = pd.DataFrame(RR); SR = pd.DataFrame(SR); NR = pd.DataFrame(NR)
    D["unreach_share"] = (RR.best_rec < UNREACH).groupby(RR.id).mean()
    D["len_bin"] = pd.cut(D.src_words, LEN_EDGES, labels=LEN_LABELS, right=True).astype(str)
    D["ref_bin"] = pd.cut(D.ref_words, REF_EDGES, labels=REF_LABELS, right=False).astype(str)
    extra = {d["id"]: d for d in docs}
    return D, RR, SR, NR, extra


def quant_labels(x, q, fmtf, prefix):
    edges = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
    labels = [f"{prefix}{i + 1}: {fmtf(edges[i])}–{fmtf(edges[i + 1])}" for i in range(len(edges) - 1)]
    cat = pd.cut(x, edges, include_lowest=True, labels=labels).astype(str)
    return cat, labels, edges


def make_families(D):
    fams = []
    lab, lv, ed = quant_labels(D.src_words, 4, kfmt, "Q")
    fams.append(("A1a_length_quartiles", "Длина источника, квартили (слов)", lab, lv, D.log_src))
    KEY["len_quartile_edges"] = ed.tolist()
    fams.append(("A1b_length_bins", "Длина источника, фиксированные интервалы (слов)",
                 D.len_bin, LEN_LABELS, D.log_src))
    lab, lv, ed = quant_labels(D.compr, 4, lambda v: f"{v:.3f}", "Q")
    fams.append(("A2_compression_quartiles", "Сжатие эталона ref_words/src_words, квартили", lab, lv, D.compr))
    KEY["compr_quartile_edges"] = ed.tolist()
    fams.append(("A3_scope", "Объём: целое произведение vs глава/раздел",
                 D.section.map({False: "целое произведение", True: "глава / раздел"}),
                 ["целое произведение", "глава / раздел"], None))
    fams.append(("A4_verse", "Стихи vs проза", D.verse.map({True: "стихи", False: "проза"}),
                 ["проза", "стихи"], None))
    fams.append(("A5_translated", "Перевод vs русский оригинал",
                 D.origin.map({"translated": "перевод", "ru": "русский оригинал", "unmatched": "не определено"}),
                 ["русский оригинал", "перевод"], None))
    fams.append(("A6_prereform", "Дореформенная орфография",
                 D.prereform.map({True: "дореформенная", False: "современная"}),
                 ["современная", "дореформенная"], None))
    lab, lv, ed = quant_labels(D.n_names3, 3, lambda v: f"{v:.0f}", "T")
    fams.append(("A7a_names_tertiles", "Число имён собственных в источнике (≥3 упоминаний), терцили",
                 lab, lv, D.n_names3))
    KEY["names_tertile_edges"] = ed.tolist()
    lab, lv, ed = quant_labels(D.dialogue_share, 3, lambda v: f"{v:.2f}", "T")
    fams.append(("A7b_dialogue_tertiles", "Доля диалоговых предложений, терцили", lab, lv, D.dialogue_share))
    KEY["dialogue_tertile_edges"] = ed.tolist()
    return fams


# =========================================================================== A: slices
def slice_rows(fam, D, WM, mask):
    key, title, lab, levels, cont = fam
    rows = []
    r2 = WM["rouge2_lemma_f"]
    for lev in levels:
        ids = D.index[(lab == lev) & mask]
        for s in SYS_ORDER:
            row = {"family": key, "level": lev, "sys": s}
            for mkey, short in METRICS_A:
                if mkey in WM and s in WM[mkey].columns:
                    v = WM[mkey].reindex(ids)[s]
                    row[short] = float(v.mean()) if v.notna().any() else float("nan")
                    if mkey == "bertscore_f":
                        row["n_BS"] = int(v.notna().sum())
                else:
                    row[short] = float("nan")
            v = r2.reindex(ids)[s]
            row["n"] = int(v.notna().sum())
            row["R2_lo"], row["R2_hi"] = boot_ci(v.values)
            g = (r2.reindex(ids)["oracle"] - v)
            row["gap_oracle"] = float(g.mean()) if g.notna().any() else float("nan")
            row["small_n"] = row["n"] < 10
            rows.append(row)
    return pd.DataFrame(rows)


def slice_tests(fam, D, WM, mask):
    key, title, lab, levels, cont = fam
    r2 = WM["rouge2_lemma_f"]
    out = {}
    for s in SYS_ORDER:
        groups = [r2.reindex(D.index[(lab == lev) & mask])[s].values for lev in levels]
        out[(s, "kw")] = kw(groups)
        if cont is not None:
            ids = D.index[mask]
            out[(s, "rho")] = spear(cont.reindex(ids).values, r2.reindex(ids)[s].values)
    gap = r2["oracle"] - r2["hierext"]
    out[("gap", "kw")] = kw([gap.reindex(D.index[(lab == lev) & mask]).values for lev in levels])
    if cont is not None:
        ids = D.index[mask]
        out[("gap", "rho")] = spear(cont.reindex(ids).values, gap.reindex(ids).values)
    return out


def compact_table(rows, levels):
    out = []
    for lev in levels:
        r = rows[rows.level == lev].set_index("sys")
        h = r.loc["hierext"]
        out.append({
            "Срез": lev + (" *" if h.n < 10 else ""), "n": int(h.n),
            "HierExt R2 [95% ДИ]": f"{h.R2:.2f} [{h.R2_lo:.2f}; {h.R2_hi:.2f}]",
            "Oracle R2": r.loc["oracle"].R2, "Разрыв Oracle−HierExt": h.gap_oracle,
            "Lead": r.loc["lead"].R2, "TextRank": r.loc["textrank"].R2, "LexRank": r.loc["lexrank"].R2,
            "Random": r.loc["random"].R2, "ruT5": r.loc["rut5"].R2,
            "HierExt R1": h.R1, "HierExt RL": h.RL,
            "HierExt BS (n)": (f"{h.BS:.2f} ({int(h.n_BS)})" if np.isfinite(h.BS) else "—"),
            "HierExt CharCov": h.CharCov, "HierExt Leak": h.Leak, "HierExt слов": h.Words,
            "HierExt len_ratio": h.LenRatio, "ruT5 Novel4": r.loc["rut5"].Novel4,
            "ruT5 ≥1 чужое имя, %": r.loc["rut5"].AbsName})
    return pd.DataFrame(out)


def analysis_A(D, WM, fams):
    allmask = pd.Series(True, index=D.index)
    testmask = D.split == "test"
    long_test, comp_test = [], []
    effects = []
    for fam in fams:
        key, title, lab, levels, cont = fam
        rows = slice_rows(fam, D, WM, allmask)
        tests = slice_tests(fam, D, WM, allmask)
        comp = compact_table(rows, levels)
        tl = []
        for s in ("hierext", "oracle", "lead", "rut5", "gap"):
            nm = "разрыв Oracle−HierExt" if s == "gap" else LABEL[s]
            e, p = tests[(s, "kw")]
            txt = f"{nm}: Краскел–Уоллис p = {fp(p)}, ε² = {_f(e, 3)}"
            if (s, "rho") in tests:
                rho, pr = tests[(s, "rho")]
                txt += f", Спирмен ρ = {_f(rho, 2)} (p = {fp(pr)})"
            tl.append(txt)
        note = ("Метрики ×100, среднее по документам (для HierExt и Random сначала среднее по 3 сидам). "
                "Разрыв = среднее по документам (Oracle R2 − HierExt R2). * — ячейка с n < 10. "
                "Тесты: " + "; ".join(tl) + ".")
        save(key, title + " (validation + test, 330 док.)", comp, note=note, csv_df=rows)
        e_h, p_h = tests[("hierext", "kw")]
        e_g, p_g = tests[("gap", "kw")]
        hm = rows[rows.sys == "hierext"].set_index("level").reindex(levels)
        gm = hm.gap_oracle
        om = rows[rows.sys == "oracle"].set_index("level").reindex(levels).R2
        effects.append({"Срез": title, "ε² HierExt R2": e_h, "p HierExt": fp(p_h),
                        "Размах HierExt R2 (max−min уровней)": hm.R2.max() - hm.R2.min(),
                        "Уровень min HierExt": hm.R2.idxmin(), "Уровень max HierExt": hm.R2.idxmax(),
                        "ε² разрыва": e_g, "p разрыва": fp(p_g),
                        "Размах разрыва": gm.max() - gm.min(),
                        "Размах Oracle R2": om.max() - om.min()})
        KEY[key] = {lev: {"n": int(hm.loc[lev].n), "hierext_r2": float(hm.loc[lev].R2),
                          "oracle_r2": float(om.loc[lev]), "gap": float(gm.loc[lev]),
                          "rut5_r2": float(rows[(rows.sys == "rut5") & (rows.level == lev)].R2.iloc[0])}
                    for lev in levels}
        KEY[key + "_tests"] = {f"{a}_{b}": list(v) for (a, b), v in tests.items()}
        rt = slice_rows(fam, D, WM, testmask)
        long_test.append(rt)
        ct = compact_table(rt, levels)[["Срез", "n", "HierExt R2 [95% ДИ]", "Oracle R2",
                                         "Разрыв Oracle−HierExt", "Lead", "TextRank", "ruT5"]]
        ct.insert(0, "Семейство", key)
        comp_test.append(ct)
    save("A_slices_test", "Все срезы, только test (154 док.), приложение",
         pd.concat(comp_test, ignore_index=True), csv_df=pd.concat(long_test, ignore_index=True),
         note="Те же границы срезов, что и для 330 документов. * — n < 10.")
    eff = pd.DataFrame(effects).sort_values("ε² HierExt R2", ascending=False)
    save("H1_effect_ranking", "Ранжирование срезов по величине эффекта на HierExt R2 и на разрыв с Oracle",
         eff, nd=3, note="ε² = H/(n−1) из критерия Краскела–Уоллиса; размах — разница средних R2 "
                         "между лучшим и худшим уровнем среза (пункты ×100).")
    # counts of the categorical slices
    cnt = []
    for fam in fams:
        key, title, lab, levels, cont = fam
        for lev in levels:
            m = lab == lev
            cnt.append({"Срез": key, "Уровень": lev, "n (330)": int(m.sum()),
                        "validation": int((m & (D.split == "validation")).sum()),
                        "test": int((m & (D.split == "test")).sum()),
                        "Медиана слов источника": float(D.src_words[m].median()) if m.any() else float("nan"),
                        "Медиана слов эталона": float(D.ref_words[m].median()) if m.any() else float("nan")})
    save("A0_slice_counts", "Распределение документов по срезам", pd.DataFrame(cnt), nd=0)
    return eff


def analysis_ols(D, WM):
    r2 = WM["rouge2_lemma_f"]
    X = pd.DataFrame({
        "log10 слов источника": D.log_src,
        "log10 сжатия (ref/src)": np.log10(D.compr),
        "стихи": D.verse.astype(float), "перевод": (D.origin == "translated").astype(float),
        "дореформ. орфография": D.prereform.astype(float), "глава/раздел": D.section.astype(float),
        "доля диалога": D.dialogue_share, "log10(1+имён)": np.log10(1 + D.n_names3)})
    res = {}
    for nm, y in (("HierExt R2", r2["hierext"]), ("Oracle R2", r2["oracle"]),
                  ("Разрыв Oracle−HierExt", r2["oracle"] - r2["hierext"])):
        tab, rsq, n = ols(y.reindex(D.index).values, X.values, list(X.columns))
        res[nm] = (tab, rsq, n)
        KEY[f"ols_{nm}"] = {"r2": rsq, "n": n,
                            "coef": dict(zip(tab["Предиктор"], tab["Коэф."].astype(float))),
                            "p": dict(zip(tab["Предиктор"], tab["p"]))}
    tab = res["HierExt R2"][0][["Предиктор"]].copy()
    for nm, (t, rsq, n) in res.items():
        tab[f"{nm}: коэф."] = t["Коэф."].values
        tab[f"{nm}: p"] = t["p"].values
    save("H2_ols", "Множественная регрессия (МНК, робастные SE HC1) по 330 документам", tab, nd=2,
         note="R² моделей: " + "; ".join(f"{k} — {v[1]:.2f}" for k, v in res.items()) +
              f". n = {res['HierExt R2'][2]}.")
    corr = X.corr(method="spearman")
    KEY["predictor_spearman_len_names"] = float(corr.loc["log10 слов источника", "log10(1+имён)"])
    KEY["predictor_spearman_len_compr"] = float(corr.loc["log10 слов источника", "log10 сжатия (ref/src)"])


def fig_length(D, WM):
    r2 = WM["rouge2_lemma_f"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    for s in ("oracle", "hierext", "textrank", "lead", "rut5"):
        y = r2.reindex(D.index)[s]
        ax.scatter(D.log_src, y, s=7, alpha=0.25, color=COLORS[s])
        bins = pd.cut(D.src_words, LEN_EDGES, labels=LEN_LABELS)
        g = pd.DataFrame({"x": D.log_src, "y": y, "b": bins}).groupby("b", observed=True).mean()
        ax.plot(g.x, g.y, "-o", color=COLORS[s], label=LABEL[s])
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("ROUGE-2 lemma F ×100")
    ax.set_title("R-2 по документам и средние по интервалам длины"); ax.legend(fontsize=8)
    ax = axes[1]
    gap = (r2["oracle"] - r2["hierext"]).reindex(D.index)
    ax.scatter(D.log_src, gap, s=8, alpha=0.4, color=COLORS["hierext"])
    g = pd.DataFrame({"x": D.log_src, "y": gap, "b": pd.cut(D.src_words, LEN_EDGES, labels=LEN_LABELS)}
                     ).groupby("b", observed=True).mean()
    ax.plot(g.x, g.y, "-o", color="k", label="среднее по интервалу")
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("Oracle R2 − HierExt R2")
    ax.set_title("Разрыв с экстрактивным потолком"); ax.legend(fontsize=8)
    savefig(fig, "fig_r2_vs_length.png")


def fig_slices(fams, D, WM):
    sel = [f for f in fams if f[0] in ("A1b_length_bins", "A2_compression_quartiles", "A3_scope", "A4_verse",
                                       "A5_translated", "A6_prereform", "A7a_names_tertiles",
                                       "A7b_dialogue_tertiles")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    r2 = WM["rouge2_lemma_f"]
    for ax, fam in zip(axes.ravel(), sel):
        key, title, lab, levels, cont = fam
        x = np.arange(len(levels))
        for j, s in enumerate(("hierext", "oracle", "lead", "rut5")):
            m = [r2.reindex(D.index[lab == lev])[s].mean() for lev in levels]
            ax.bar(x + (j - 1.5) * 0.2, m, 0.2, color=COLORS[s], label=LABEL[s])
        ax.set_xticks(x)
        ax.set_xticklabels([l.split(":")[0] if ":" in l else l for l in levels], fontsize=8, rotation=20)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("R-2 ×100", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    savefig(fig, "fig_slices_r2.png")


# =========================================================================== B: extractive ceiling
def sent_profile(df, pos_col):
    fin = df.fin.sum()
    return {"n предл.": len(df), "Слов": df.words.mean(),
            "Наст.+буд. вр., % глаголов": 100 * (df.pres.sum() + df.futr.sum()) / max(1, fin),
            "Прош. вр., % глаголов": 100 * df.past.sum() / max(1, fin),
            "С 1/2 лицом, % предл.": 100 * (df.p12 > 0).mean(),
            "Без 1/2 лица (3-е лицо), % предл.": 100 * (df.p12 == 0).mean(),
            "Имён на предл.": df.names.mean(), "Событийные, %": 100 * df.event.mean(),
            "Диалог, %": 100 * df.dialogue.mean(),
            "Позиция в источнике (0–1)": df[pos_col].mean() if pos_col else float("nan")}


def analysis_B(D, RR, SR, WM, fams):
    r2 = WM["rouge2_lemma_f"]
    br = RR.best_rec
    dist = {"Ref-предложений": len(RR),
            "Медиана лучшего R-2 recall": br.median(), "Q1": br.quantile(.25), "Q3": br.quantile(.75),
            "Медиана лучшего R-2 F": RR.best_f.median(),
            "Доля R-2 recall = 0, %": 100 * (br == 0).mean(),
            "Доля недостижимых (recall < 0.1), %": 100 * (br < UNREACH).mean(),
            "Доля recall < 0.2, %": 100 * (br < 0.2).mean(),
            "Доля recall ≥ 0.5, %": 100 * (br >= 0.5).mean(),
            "Доля недостижимых по F (< 0.1), %": 100 * (RR.best_f < UNREACH).mean(),
            "Медиана доли недостижимых в документе, %": 100 * D.unreach_share.median()}
    save("B1_bestmatch_distribution", "Лучшее совпадение предложения эталона с одним предложением источника",
         pd.DataFrame([dist]),
         note="Лемматизированный ROUGE-2 по типам биграмм внутри предложения (без повторов); "
              "recall = доля биграмм предложения эталона, найденных в одном предложении источника. "
              "Без ограничения числа предложений источника (выборка не понадобилась).")
    KEY["B1"] = {k: float(v) for k, v in dist.items()}
    # by slices
    rows = []
    for fam in fams:
        key, title, lab, levels, cont = fam
        for lev in levels:
            ids = D.index[lab == lev]
            sub = RR[RR.id.isin(ids)]
            rows.append({"Срез": key, "Уровень": lev, "n док.": len(ids),
                         "Недостижимые, % (среднее по док.)": 100 * D.unreach_share.reindex(ids).mean(),
                         "Недостижимые, % (по всем предл.)": 100 * (sub.best_rec < UNREACH).mean(),
                         "Медиана лучшего recall": sub.best_rec.median(),
                         "Oracle R2": r2.reindex(ids)["oracle"].mean(),
                         "HierExt R2": r2.reindex(ids)["hierext"].mean()})
    save("B2_unreachable_by_slice", "Доля недостижимых для экстракции предложений эталона по срезам",
         pd.DataFrame(rows))
    rho_o = spear(D.unreach_share, r2.reindex(D.index)["oracle"])
    rho_h = spear(D.unreach_share, r2.reindex(D.index)["hierext"])
    rho_l = spear(D.unreach_share, D.log_src)
    KEY["B_rho_unreach_oracle"] = rho_o; KEY["B_rho_unreach_hierext"] = rho_h; KEY["B_rho_unreach_len"] = rho_l
    # characterisation
    prof = []
    prof.append(dict(Группа="Эталон: достижимые (recall ≥ 0.1)",
                     **sent_profile(RR[RR.best_rec >= UNREACH], "pos_block")))
    prof.append(dict(Группа="Эталон: недостижимые (recall < 0.1)",
                     **sent_profile(RR[RR.best_rec < UNREACH], "pos_block")))
    prof.append(dict(Группа="Эталон: все", **sent_profile(RR, "pos_block")))
    for s in ("hierext", "oracle", "lead", "textrank", "lexrank", "source"):
        sub = SR[SR.sys == s]
        if len(sub):
            prof.append(dict(Группа=f"Выбор {LABEL[s]}" if s != "source" else LABEL[s], **sent_profile(sub, "pos")))
    prof = pd.DataFrame(prof)
    save("B3_sentence_profiles", "Профиль предложений: эталон (достижимые/недостижимые) vs выбранные системами",
         prof, note="Глаголы — личные формы (pymorphy3 POS=VERB, первый разбор); «наст.+буд.» включает формы "
                    "совершенного вида на -ет/-ит (исторический презенс пересказа). 1/2 лицо — личный глагол "
                    "или местоимение 1/2 лица. Событийное предложение — есть личный глагол кроме "
                    "быть/являться/иметься/казаться/мочь/хотеть/стать/оказаться. Диалог — предложение "
                    "начинается с тире/кавычки или содержит «: —», «: «», «» —». Позиция эталона — по "
                    "блочному выравниванию (100 блоков). Выбор систем: HierExt сид 42, остальные seed0; "
                    "источник — до 300 случайных предложений на документ.")
    KEY["B3"] = prof.set_index("Группа").to_dict(orient="index")
    # multi-sentence content
    gain = RR.best_rec3 - RR.best_rec
    multi = (RR.best_rec < 0.2) & (RR.best_rec3 >= 0.3)
    KEY["B_multi"] = {"median_gain_3win": float(gain.median()), "mean_gain_3win": float(gain.mean()),
                      "share_multi_pct": float(100 * multi.mean()),
                      "share_unreach_single_reach3_pct": float(100 * ((RR.best_rec < UNREACH) &
                                                                     (RR.best_rec3 >= UNREACH)).mean())}
    # figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for lb in LEN_LABELS:
        ids = D.index[D.len_bin == lb]
        v = RR[RR.id.isin(ids)].best_rec
        ax.hist(v, bins=np.linspace(0, 1, 26), histtype="step", density=True, label=f"{lb} (n={len(v)})", lw=1.5)
    ax.axvline(UNREACH, color="k", ls="--", lw=1)
    ax.set_xlabel("лучший R-2 recall против одного предложения источника")
    ax.set_ylabel("плотность"); ax.set_title("Предложения эталона: достижимость экстракцией"); ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(D.log_src, 100 * D.unreach_share, s=9, alpha=0.5,
               c=np.where(D.prereform, "#d62728", np.where(D.verse, "#ff7f0e", "#1f77b4")))
    g = pd.DataFrame({"x": D.log_src, "y": 100 * D.unreach_share, "b": D.len_bin}).groupby("b").mean().reindex(LEN_LABELS)
    ax.plot(g.x, g.y, "-ko", label="среднее по интервалу")
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("недостижимые предложения эталона, %")
    ax.set_title("Синие — проза, оранжевые — стихи, красные — дореформ. орф.", fontsize=9); ax.legend(fontsize=8)
    savefig(fig, "fig_unreachable.png")


def analysis_B4(D, SR, exs, workers, WM):
    import multiprocessing as mp
    ids = set(D.index[D.prereform])
    todo = [ex for sp in HELDOUT for ex in exs[sp] if ex.id in ids]
    with mp.get_context("spawn").Pool(min(workers, max(1, len(todo)))) as pool:
        res = pool.map(prereform_worker, todo, chunksize=1)
    T = pd.DataFrame(res).sort_values("unreach_before", ascending=False)
    T["unreach_before"] *= 100; T["unreach_after"] *= 100
    tab = T.rename(columns={"title": "Название", "unreach_before": "Недостижимые до, %",
                            "unreach_after": "Недостижимые после нормализации, %",
                            "rec_before": "Медиана лучшего recall до", "rec_after": "Медиана после",
                            "marks_second_half": "Дореформ. знаков во 2-й половине текста, %"}).drop(columns=["id"])
    mixed = T.marks_second_half < 10          # pre-reform edition followed by a modern one
    Tp = T[~mixed]
    wp = stats.wilcoxon(Tp.unreach_before, Tp.unreach_after) if len(Tp) >= 5 else None
    w = stats.wilcoxon(T.unreach_before, T.unreach_after) if len(T) >= 5 else None
    save("B4_prereform_normalisation",
         "Проверка объяснения: нормализация дореформенной орфографии источника (15 док.)", tab,
         note="Нормализация: ѣ→е, і→и, ѳ→ф, ѵ→и, удаление ъ на конце слова после согласной; источник заново "
              "разбит на предложения и лемматизирован. Эталон не менялся. Средняя доля недостижимых: "
              f"{T.unreach_before.mean():.1f} % → {T.unreach_after.mean():.1f} % "
              f"(у современной орфографии {100 * D.unreach_share[~D.prereform].mean():.1f} %); "
              f"Уилкоксон p = {fp(w.pvalue) if w is not None else '—'}. Документов, где дореформенные знаки "
              f"есть только в первой половине (источник содержит два издания — дореформенное и современное): "
              f"{int(mixed.sum())} ({', '.join(T.title[mixed])}); без них {len(Tp)} док.: "
              f"{Tp.unreach_before.mean():.1f} % → {Tp.unreach_after.mean():.1f} % "
              f"(Уилкоксон p = {fp(wp.pvalue) if wp is not None else '—'}).")
    KEY["B4"] = {"before": float(T.unreach_before.mean()), "after": float(T.unreach_after.mean()),
                 "modern": float(100 * D.unreach_share[~D.prereform].mean()),
                 "p": float(w.pvalue) if w is not None else None, "n": len(T),
                 "mixed_titles": T.title[mixed].tolist(), "pure_before": float(Tp.unreach_before.mean()),
                 "pure_after": float(Tp.unreach_after.mean()),
                 "pure_p": float(wp.pvalue) if wp is not None else None, "pure_n": len(Tp)}
    # narrator person: share of 1st/2nd-person sentences among random source sentences
    src = SR[SR.sys == "source"]
    p12 = (src.p12 > 0).groupby(src.id).mean()
    D["src_p12_share"] = p12.reindex(D.index)
    prose = ~D.verse & ~D.prereform
    r_u = spear(D.src_p12_share[prose], D.unreach_share[prose])
    r_h = spear(D.src_p12_share[prose], WM["rouge2_lemma_f"].reindex(D.index)["hierext"][prose])
    r_o = spear(D.src_p12_share[prose], WM["rouge2_lemma_f"].reindex(D.index)["oracle"][prose])
    lab, lv, ed = quant_labels(D.src_p12_share[prose], 3, lambda v: f"{v:.2f}", "T")
    rows = []
    for l in lv:
        ii = lab.index[lab == l]
        rows.append({"Доля предл. источника с 1/2 лицом": l, "n док.": len(ii),
                     "Недостижимые, %": 100 * D.unreach_share[ii].mean(),
                     "Oracle R2": WM["rouge2_lemma_f"].reindex(ii)["oracle"].mean(),
                     "HierExt R2": WM["rouge2_lemma_f"].reindex(ii)["hierext"].mean(),
                     "Доля диалога источника": D.dialogue_share[ii].mean()})
    save("B5_narrator_person", "Лицо повествования источника и достижимость эталона (проза, совр. орфография)",
         pd.DataFrame(rows),
         note=f"Спирмен по документам: доля предложений с 1/2 лицом vs недостижимые ρ = {r_u[0]:.2f} "
              f"(p = {fp(r_u[1])}); vs Oracle R2 ρ = {r_o[0]:.2f} (p = {fp(r_o[1])}); vs HierExt R2 "
              f"ρ = {r_h[0]:.2f} (p = {fp(r_h[1])}). 1/2 лицо включает реплики диалога.")
    KEY["B5"] = {"rho_unreach": r_u, "rho_oracle": r_o, "rho_hierext": r_h}


# =========================================================================== C: positions
def analysis_C(D, RR, preds, WM, extra):
    systems = ["oracle", "hierext", "textrank", "lexrank", "lead", "random"]
    pos, wts = {}, {}
    for s in systems:
        P, Wt = [], []
        seeds = [sd for (ss, sp, sd) in preds if ss == s and sp == "test"]
        for (ss, sp, sd), pr in preds.items():
            if ss != s:
                continue
            nseeds = len(set(seeds)) or 1
            for i, r in pr.items():
                idx = r.get("sentence_indices") or []
                n = D.n_sents.get(i, 0)
                if not idx or n < 2:
                    continue
                P.extend(np.asarray(idx) / (n - 1)); Wt.extend([1.0 / (len(idx) * nseeds)] * len(idx))
        pos[s], wts[s] = np.asarray(P), np.asarray(Wt)
    ref = RR[RR.pos_block.notna()]
    pos["reference"] = ref.pos_block.values
    wts["reference"] = (1.0 / ref.groupby("id").id.transform("size")).values
    rows = []
    for s in systems + ["reference"]:
        p, w = pos[s], wts[s]
        row = {"Система": LABEL[s], "Средняя позиция": np.average(p, weights=w),
               "В первых 10 %, %": 100 * np.average(p < 0.1, weights=w),
               "В последних 10 %, %": 100 * np.average(p >= 0.9, weights=w),
               "W1 до Oracle": stats.wasserstein_distance(p, pos["oracle"], w, wts["oracle"])}
        if s in WM["rouge2_lemma_f"].columns:
            row["tail10_indices (metrics)"] = WM["tail10_indices"][s].mean() if s in WM["tail10_indices"] else float("nan")
            row["Resolution leakage"] = WM["resolution_leakage"][s].mean()
            row["R2"] = WM["rouge2_lemma_f"][s].mean()
        rows.append(row)
    tab = pd.DataFrame(rows)
    save("C1_positions", "Позиции выбранных предложений (доля длины источника), 330 док.", tab,
         note="Каждый документ имеет общий вес 1 (для многосидовых систем — поровну между сидами). "
              "Эталон — позиция блока, с которым выровнено предложение эталона (100 блоков). "
              "W1 — расстояние Вассерштейна до распределения Oracle.")
    KEY["C1"] = tab.set_index("Система").to_dict(orient="index")
    # by length bin, hierext vs oracle vs reference
    rows = []
    for lb in LEN_LABELS:
        ids = set(D.index[D.len_bin == lb])
        for s in ("oracle", "hierext", "lead", "reference"):
            if s == "reference":
                sub = ref[ref.id.isin(ids)]
                p = sub.pos_block.values
                w = (1.0 / sub.groupby("id").id.transform("size")).values
            else:
                P, Wt = [], []
                for (ss, sp, sd), pr in preds.items():
                    if ss != s:
                        continue
                    ns = 3 if s == "hierext" else 1
                    for i, r in pr.items():
                        if i in ids and r.get("sentence_indices") and D.n_sents[i] > 1:
                            idx = r["sentence_indices"]
                            P.extend(np.asarray(idx) / (D.n_sents[i] - 1))
                            Wt.extend([1.0 / (len(idx) * ns)] * len(idx))
                p, w = np.asarray(P), np.asarray(Wt)
            rows.append({"Длина": lb, "Система": LABEL[s], "Средняя позиция": np.average(p, weights=w),
                         "Первые 10 %, %": 100 * np.average(p < 0.1, weights=w),
                         "Последние 10 %, %": 100 * np.average(p >= 0.9, weights=w)})
    save("C2_positions_by_length", "Позиции выбора по интервалам длины источника", pd.DataFrame(rows))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(0, 1, 21)
    for s in ("oracle", "hierext", "textrank", "lexrank", "lead", "reference"):
        h, _ = np.histogram(np.clip(pos[s], 0, 1), bins=bins, weights=wts[s])
        h = h / h.sum()
        ax.stairs(h, bins, color=COLORS[s], lw=2.2 if s in ("oracle", "reference") else 1.4,
                  ls="--" if s == "reference" else "-", label=LABEL[s])
    ax.set_yscale("log"); ax.set_xlabel("позиция в источнике (доля длины)")
    ax.set_ylabel("доля выбранных предложений (log)")
    ax.set_title("Откуда берётся содержание: системы vs Oracle и эталон"); ax.legend(fontsize=8)
    savefig(fig, "fig_positions.png")
    # chapter coverage by systems vs reference (documents with >= 3 chapters)
    rows = []
    for i in D.index[D.n_chapters >= 3]:
        hi = np.asarray(extra[i]["heading_idx"])
        nch = D.n_chapters[i]
        row = {"id": i, "ref": D.ref_chapters_touched[i]}
        for s in ("oracle", "hierext", "lead", "textrank"):
            vals = []
            for (ss, sp, sd), pr in preds.items():
                if ss == s and i in pr and pr[i].get("sentence_indices"):
                    ch = np.searchsorted(hi, np.asarray(pr[i]["sentence_indices"]), side="right")
                    vals.append(len(set(ch.tolist())) / nch)
            row[s] = np.mean(vals) if vals else float("nan")
        rows.append(row)
    ch = pd.DataFrame(rows)
    KEY["chapters_touched"] = {k: float(ch[k].median()) for k in ("ref", "oracle", "hierext", "lead", "textrank")}
    KEY["chapters_touched_n"] = len(ch)
    return ch


# =========================================================================== D: characters
def analysis_D(D, NR):
    systems = [s for s in ("oracle", "hierext", "lead", "textrank", "lexrank", "rut5") if "hit_" + s in NR]
    ins = NR[NR.in_src == 1].copy()
    KEY["D_ref_names_total"] = len(NR)
    KEY["D_ref_names_in_src_pct"] = float(100 * NR.in_src.mean())
    rows = [{"Система": LABEL[s], "Пропуск имён эталона (по именам), %": 100 * (1 - ins["hit_" + s]).mean(),
             "Пропуск (среднее по док.), %": 100 * (1 - ins.groupby("id")["hit_" + s].mean()).mean()}
            for s in systems]
    save("D1_name_miss", "Пропуск имён эталона, присутствующих в источнике", pd.DataFrame(rows),
         note=f"Имена эталона — metrics.proper_names; присутствие — строгое правило NameMatcher. "
              f"Имён эталона всего {len(NR)}, из них в источнике {int(NR.in_src.sum())} "
              f"({100 * NR.in_src.mean():.1f} %); отсутствующие в источнике не учитываются.")
    KEY["D1"] = {r["Система"]: r["Пропуск имён эталона (по именам), %"] for r in rows}
    fb = pd.cut(ins.src_freq, [0, 1, 5, 20, 100, np.inf], labels=["1", "2–5", "6–20", "21–100", ">100"])
    rows = []
    for b in ["1", "2–5", "6–20", "21–100", ">100"]:
        sub = ins[fb == b]
        row = {"Частота имени в источнике": b, "n имён": len(sub)}
        for s in systems:
            row[LABEL[s]] = 100 * (1 - sub["hit_" + s]).mean()
        rows.append(row)
    tabf = pd.DataFrame(rows)
    save("D2_name_miss_by_frequency", "Пропуск имён эталона по их частоте в источнике, %", tabf)
    KEY["D2"] = tabf.set_index("Частота имени в источнике").to_dict(orient="index")
    rank_b = pd.cut(ins.src_rank, [0, 3, 10, 30, np.inf], labels=["1–3", "4–10", "11–30", ">30"])
    rows = []
    for b in ["1–3", "4–10", "11–30", ">30"]:
        sub = ins[rank_b == b]
        row = {"Ранг имени по частоте в источнике": b, "n имён": len(sub)}
        for s in systems:
            row[LABEL[s]] = 100 * (1 - sub["hit_" + s]).mean()
        rows.append(row)
    save("D3_name_miss_by_rank", "Пропуск имён эталона по рангу частоты в источнике, %", pd.DataFrame(rows))
    # per-document miss vs number of characters and source length
    doc = ins.groupby("id").agg(n=("name", "size"), **{s: ("hit_" + s, "mean") for s in systems})
    for s in systems:
        doc[s] = 100 * (1 - doc[s])
    doc = doc.join(D[["log_src", "len_bin", "n_names3"]])
    lab, lv, ed = quant_labels(doc.n, 3, lambda v: f"{v:.0f}", "T")
    rows = []
    for nm, labs, levels in (("Имён в эталоне (терцили)", lab, lv), ("Длина источника", doc.len_bin, LEN_LABELS)):
        for l in levels:
            sub = doc[labs == l]
            row = {"Разрез": nm, "Уровень": l, "n док.": len(sub)}
            for s in systems:
                row[LABEL[s]] = sub[s].mean()
            rows.append(row)
    tests = []
    for s in systems:
        r1 = spear(doc.n, doc[s]); r2_ = spear(doc.log_src, doc[s])
        tests.append(f"{LABEL[s]}: ρ(число имён) = {r1[0]:.2f} (p = {fp(r1[1])}), ρ(log длины) = {r2_[0]:.2f} (p = {fp(r2_[1])})")
        KEY[f"D_rho_{s}"] = {"names": r1, "len": r2_}
    save("D4_name_miss_by_doc", "Пропуск имён эталона (% на документ) по числу имён и длине", pd.DataFrame(rows),
         note="Спирмен по документам: " + "; ".join(tests) + ".")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(tabf))
    for j, s in enumerate(systems):
        ax.plot(x, tabf[LABEL[s]], "-o", color=COLORS[s], label=LABEL[s])
    ax.set_xticks(x); ax.set_xticklabels(tabf["Частота имени в источнике"])
    ax.set_xlabel("сколько раз имя встречается в источнике"); ax.set_ylabel("пропущено системой, %")
    ax.set_title("Чем реже имя в источнике, тем чаще его теряют"); ax.legend(fontsize=8)
    savefig(fig, "fig_name_miss.png")


# =========================================================================== E: length budget
def analysis_E(D, WM):
    rows = []
    for s in SYS_ORDER:
        v = WM["len_ratio"][s].dropna()
        rows.append({"Система": LABEL[s], "Медиана len_ratio": v.median(), "Q1": v.quantile(.25),
                     "Q3": v.quantile(.75), "Доля > 1.5, %": 100 * (v > 1.5).mean(),
                     "Доля < 0.67, %": 100 * (v < 2 / 3).mean(), "Слов (среднее)": WM["words"][s].mean()})
    save("E1_len_ratio", "Длина выхода / длина эталона по системам", pd.DataFrame(rows))
    KEY["E1"] = pd.DataFrame(rows).set_index("Система").to_dict(orient="index")
    rows = []
    for lb in REF_LABELS:
        ids = D.index[D.ref_bin == lb]
        for s in ("hierext", "lead", "oracle", "oracle_reflen", "rut5"):
            rows.append({"Слов в эталоне": lb, "n": len(ids), "Система": LABEL[s],
                         "R2 P": WM["rouge2_lemma_p"].reindex(ids)[s].mean(),
                         "R2 R": WM["rouge2_lemma_r"].reindex(ids)[s].mean(),
                         "R2 F": WM["rouge2_lemma_f"].reindex(ids)[s].mean(),
                         "len_ratio (медиана)": WM["len_ratio"].reindex(ids)[s].median()})
    tab = pd.DataFrame(rows)
    rh = spear(D.ref_words, WM["rouge2_lemma_f"].reindex(D.index)["hierext"])
    rp = spear(D.ref_words, WM["rouge2_lemma_p"].reindex(D.index)["hierext"])
    rr = spear(D.ref_words, WM["rouge2_lemma_r"].reindex(D.index)["hierext"])
    save("E2_budget_by_ref_length", "Компромисс точность/полнота R-2 при фиксированном бюджете 900 слов", tab,
         note=f"HierExt: Спирмен ref_words с R2 F ρ = {rh[0]:.2f} (p = {fp(rh[1])}), с P ρ = {rp[0]:.2f} "
              f"(p = {fp(rp[1])}), с R ρ = {rr[0]:.2f} (p = {fp(rr[1])}). Oracle — бюджет ratio, "
              f"Oracle-reflen — бюджет = длина эталона.")
    KEY["E2"] = {f"{r['Слов в эталоне']}|{r['Система']}": {k: r[k] for k in ("n", "R2 P", "R2 R", "R2 F", "len_ratio (медиана)")}
                 for _, r in tab.iterrows()}
    KEY["E_rho_hierext"] = {"F": rh, "P": rp, "R": rr}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    x = np.arange(len(REF_LABELS))
    for ax, col in zip(axes, ("R2 P", "R2 R", "len_ratio (медиана)")):
        for s in ("hierext", "lead", "oracle_reflen", "rut5"):
            ax.plot(x, tab[tab["Система"] == LABEL[s]][col].values, "-o", color=COLORS[s], label=LABEL[s])
        ax.set_xticks(x); ax.set_xticklabels(REF_LABELS); ax.set_xlabel("слов в эталоне"); ax.set_title(col)
    axes[2].axhline(1, color="k", lw=0.8, ls="--")
    axes[0].legend(fontsize=8)
    savefig(fig, "fig_length_budget.png")


# =========================================================================== F: ruT5 SummN
def analysis_F(D, WM, preds, stage1, exs):
    s1stats = {}
    for sp in ("train", "validation"):
        p = ROOT / "cache" / "seq2seq" / "ai-forever__ruT5-base" / f"stage1_{sp}_c1000_thr0.4_skip0.1_stats.json"
        if p.exists():
            s1stats[sp] = json.loads(p.read_text(encoding="utf-8"))
        else:
            ISSUES.append(f"нет {p.relative_to(ROOT)}")
    refs = {ex.id: ex.summary for sp in HELDOUT for ex in exs[sp]}
    rows = []
    for sp in HELDOUT:
        p2 = preds.get(("rut5", sp, 42), {})
        ph = preds.get(("hierext", sp, 42), {})
        for i, r in p2.items():
            ws = data.words(r["summary"])
            s1 = stage1.get(sp, {}).get(i)
            wr = data.words(refs[i])
            wh = data.words(ph[i]["summary"]) if i in ph else []
            row = {"id": i, "split": sp, "words": len(ws), "rep4": rep4(ws),
                   "rep4_ref": rep4(wr), "rep4_hierext": rep4(wh) if wh else float("nan"),
                   "rep2": rep_n(ws, 2), "rep2_ref": rep_n(wr, 2),
                   "rep2_hierext": rep_n(wh, 2) if wh else float("nan"),
                   "lrep": local_rep(ws), "lrep_ref": local_rep(wr),
                   "lrep_hierext": local_rep(wh) if wh else float("nan"),
                   "open4": " ".join(ws[:4]), "open4_ref": " ".join(wr[:4]),
                   "s2_in_tokens": r.get("meta", {}).get("n_src_tokens"),
                   "s2_truncated": bool(r.get("meta", {}).get("truncated"))}
            if s1:
                m = s1["meta"]
                co = m.get("chunk_outputs") or []
                skip = [c.strip() in ("", data_skip) for c in co]
                cw = [0 if sk else len(c.split()) for c, sk in zip(co, skip)]
                row.update({"n_chunks": m.get("n_chunks"), "n_skip": m.get("n_skip"),
                            "skip_rate": m["n_skip"] / max(1, m["n_chunks"]),
                            "s1_src_tokens": m.get("n_src_tokens"), "s1_words": sum(cw), "_cw": cw})
            rows.append(row)
    F = pd.DataFrame(rows).set_index("id")
    ok = (~F.s2_truncated) & (F.s1_words > 0)
    tpw = float((F.s2_in_tokens[ok] / F.s1_words[ok]).median())
    KEY["F_tokens_per_word_stage1"] = tpw
    reach = []
    for i, r in F.iterrows():
        cw = r["_cw"] if isinstance(r["_cw"], list) else []
        if not r.s2_truncated or not cw:
            reach.append(1.0)
            continue
        fed = 1024 / tpw
        c = np.cumsum(cw)
        k = int(np.searchsorted(c, fed))
        reach.append(min(1.0, (k + 1) / len(cw)))
    F["reach"] = reach
    F = F.drop(columns=["_cw"]).join(D[["src_words", "log_src", "len_bin", "title"]])
    F["R2"] = WM["rouge2_lemma_f"].reindex(F.index)["rut5"]
    F["absent_share"] = WM["absent_strict_share"].reindex(F.index)["rut5"]
    F["names_n"] = WM["names_n"].reindex(F.index)["rut5"]
    F["novel4"] = WM["novel4"].reindex(F.index)["rut5"]
    F.to_csv(OUT / "F0_rut5_per_doc.csv", encoding="utf-8")
    over = {"Документов": len(F), "Выход < 50 слов, %": 100 * (F.words < 50).mean(),
            "Пустой выход, %": 100 * (F.words == 0).mean(),
            "Повтор 4-грамм ruT5, % (среднее)": 100 * F.rep4.mean(),
            "Повтор 4-грамм эталона, %": 100 * F.rep4_ref.mean(),
            "Повтор 4-грамм HierExt (сид 42), %": 100 * F.rep4_hierext.mean(),
            "Повтор биграмм ruT5, %": 100 * F.rep2.mean(), "Повтор биграмм эталона, %": 100 * F.rep2_ref.mean(),
            "Повтор биграмм HierExt, %": 100 * F.rep2_hierext.mean(),
            "Локальный повтор слова (окно 10) ruT5, %": 100 * F.lrep.mean(),
            "Локальный повтор эталона, %": 100 * F.lrep_ref.mean(),
            "Локальный повтор HierExt, %": 100 * F.lrep_hierext.mean(),
            "Самое частое начало ruT5 (4 слова), % выходов": 100 * F.open4.value_counts().iloc[0] / len(F),
            "Самое частое начало эталона (4 слова), %": 100 * F.open4_ref.value_counts().iloc[0] / len(F),
            "Доля чужих имён (strict), %": F.absent_share.mean(),
            "Пропуск чанков на этапе 1, % (среднее по док.)": 100 * F.skip_rate.mean(),
            "Вход этапа 2 обрезан, % док.": 100 * F.s2_truncated.mean(),
            "Этап 2 видит источник до (медиана доли)": F.reach.median(),
            "ruT5 R2": F.R2.mean()}
    save("F1_rut5_overview", "ruT5 SummN (сид 42): типы сбоев, 330 док.", pd.DataFrame([over]),
         note="Повтор n-грамм = 1 − (уникальные n-граммы слов / все n-граммы) внутри текста; 4-граммы "
              "ruT5 почти не повторяются, потому что декодирование шло с no_repeat_ngram_size = 3 (по токенам). "
              "Локальный повтор — доля слов длиной ≥ 4 букв, совпадающих с одним из 10 предыдущих слов. "
              f"«Этап 2 видит источник до» — доля чанков источника, чьи выходы этапа 1 попали в первые "
              f"1024 токена входа этапа 2 (оценка: {tpw:.2f} токена ruT5 на слово, откалибровано по "
              f"необрезанным документам по meta.n_src_tokens этапа 2).")
    KEY["F1"] = {k: float(v) for k, v in over.items()}
    KEY["F_top_opening_rut5"] = F.open4.value_counts().index[0]
    KEY["F_top_opening_ref"] = F.open4_ref.value_counts().index[0]
    rows = []
    for lb in LEN_LABELS:
        sub = F[F.len_bin == lb]
        rows.append({"Длина": lb, "n": len(sub), "ruT5 R2": sub.R2.mean(), "Слов": sub.words.mean(),
                     "Повтор 4-грамм, %": 100 * sub.rep4.mean(), "Локальный повтор, %": 100 * sub.lrep.mean(),
                     "Чужие имена, %": sub.absent_share.mean(),
                     "Пропуск чанков, %": 100 * sub.skip_rate.mean(), "Чанков (медиана)": sub.n_chunks.median(),
                     "Вход этапа 2 обрезан, %": 100 * sub.s2_truncated.mean(),
                     "Этап 2 видит до (медиана)": sub.reach.median()})
    t_abs = spear(F.log_src, F.absent_share); t_skip = spear(F.log_src, F.skip_rate)
    t_rep = spear(F.log_src, F.lrep); t_reach = spear(F.log_src, F.reach)
    KEY["F_rho"] = {"absent_len": t_abs, "skip_len": t_skip, "rep_len": t_rep, "reach_len": t_reach}
    save("F2_rut5_by_length", "ruT5 SummN по интервалам длины источника", pd.DataFrame(rows),
         note=f"Спирмен с log длины: чужие имена ρ = {t_abs[0]:.2f} (p = {fp(t_abs[1])}); пропуск чанков "
              f"ρ = {t_skip[0]:.2f} (p = {fp(t_skip[1])}); локальный повтор ρ = {t_rep[0]:.2f} (p = {fp(t_rep[1])}); "
              f"доля источника, видимая этапу 2, ρ = {t_reach[0]:.2f} (p = {fp(t_reach[1])}).")
    # [пропуск] imbalance: train rows vs reality; validation predicted vs gold no-alignment share
    imb = {}
    if "train" in s1stats:
        sm = s1stats["train"]["summary"]
        imb = {"train: чанков": sm["n_chunks"], "train: чанков с выровненным предложением": sm["n_aligned_chunks"],
               "train: доля чанков без выровненного предложения, %": 100 * (1 - sm["n_aligned_chunks"] / sm["n_chunks"]),
               "train: строк обучения": sm["n_rows"], "train: строк [пропуск]": sm["n_skip_rows"],
               "train: доля [пропуск] в обучении, %": 100 * sm["n_skip_rows"] / sm["n_rows"]}
    if "validation" in s1stats:
        g = {d_["doc_id"]: d_ for d_ in s1stats["validation"]["docs"]}
        V = F[F.split == "validation"].copy()
        V["gold_noalign"] = [1 - g[i]["n_aligned_chunks"] / g[i]["n_chunks"] if i in g and g[i]["n_chunks"] else np.nan
                             for i in V.index]
        V["chunks_match"] = [i in g and g[i]["n_chunks"] == V.n_chunks[i] for i in V.index]
        rho = spear(V.gold_noalign, V.skip_rate)
        gtot = sum(g[i]["n_chunks"] for i in V.index if i in g)
        galn = sum(g[i]["n_aligned_chunks"] for i in V.index if i in g)
        imb["validation: доля чанков без выровненного предложения, % (по всем чанкам)"] = 100 * (1 - galn / gtot)
        imb["validation: доля [пропуск] в выходе этапа 1, % (по всем чанкам)"] = 100 * V.n_skip.sum() / V.n_chunks.sum()
        imb.update({"validation: доля чанков без выровненного предложения, % (среднее по док.)": 100 * V.gold_noalign.mean(),
                    "validation: доля [пропуск] в выходе этапа 1, % (среднее по док.)": 100 * V.skip_rate.mean(),
                    "validation: Спирмен (эталонная vs предсказанная доля)": rho[0],
                    "validation: p": rho[1],
                    "validation: совпадает число чанков, % док.": 100 * V.chunks_match.mean()})
    tok = {sp: [] for sp in HELDOUT}
    for sp in HELDOUT:
        for i, r in stage1.get(sp, {}).items():
            tok[sp].append(r["meta"].get("n_src_tokens", 0))
    allt = np.asarray(tok["validation"] + tok["test"], float)
    imb["held-out: доля док. > 200k токенов ruT5, %"] = 100 * float((allt > 200_000).mean()) if len(allt) else float("nan")
    imb["held-out: медиана токенов ruT5"] = float(np.median(allt)) if len(allt) else float("nan")
    save("F3_skip_imbalance", "Дисбаланс [пропуск] на этапе 1 SummN",
         pd.DataFrame([{"Показатель": k, "Значение": v} for k, v in imb.items()]))
    KEY["F3"] = {k: float(v) for k, v in imb.items()}
    # qualitative examples
    ex_rows = []
    a = F[F.words >= 50].sort_values("lrep", ascending=False).index[0]
    ex_rows.append(("повторы", a))
    b = F[(F.names_n >= 5)].sort_values("absent_share", ascending=False).index[0]
    ex_rows.append(("выдуманные/искажённые имена", b))
    c = F.sort_values(["skip_rate", "src_words"], ascending=False).index[0]
    ex_rows.append(("коллапс этапа 1 в [пропуск]", c))
    out = []
    for kind, i in ex_rows:
        sp = F.split[i]
        txt = preds[("rut5", sp, 42)][i]["summary"]
        s1w = len(data.words(stage1[sp][i]["summary"])) if i in stage1.get(sp, {}) else 0
        out.append({"Тип сбоя": kind, "id": i, "Название": F.title[i], "Слов в источнике": int(F.src_words[i]),
                    "Локальный повтор, %": 100 * F.lrep[i], "Чужие имена, %": F.absent_share[i],
                    "Слов на выходе этапа 1": s1w,
                    "Пропуск чанков, %": 100 * F.skip_rate[i], "ruT5 R2": F.R2[i],
                    "Фрагмент (≤300 знаков)": " ".join(txt.split())[:300].replace("|", "/")})
    save("F4_rut5_examples", "Типичные сбои ruT5 SummN: фрагменты", pd.DataFrame(out))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    for col, s in (("lrep", "rut5"), ("lrep_ref", "reference"), ("lrep_hierext", "hierext")):
        ax.hist(100 * F[col].dropna(), bins=np.linspace(0, 40, 41), histtype="step", lw=1.6,
                color=COLORS[s], label=LABEL[s], density=True)
    ax.set_xlabel("слова, повторяющие одно из 10 предыдущих, %"); ax.set_title("Локальные повторы")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(F.log_src, 100 * F.skip_rate, s=9, alpha=0.5, color=COLORS["rut5"])
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("чанков с выходом [пропуск], %")
    ax.set_title("Этап 1: доля пропущенных чанков")
    ax = axes[2]
    ax.scatter(F.log_src, 100 * F.reach, s=9, alpha=0.5, color=COLORS["rut5"])
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("доля источника, видимая этапу 2, %")
    ax.set_title("Этап 2: обрезка входа 1024 токена")
    savefig(fig, "fig_rut5_failures.png")
    return F


data_skip = "[пропуск]"


# =========================================================================== G: agreement
def analysis_G(D, WM, RR):
    r2 = WM["rouge2_lemma_f"].reindex(D.index)[SYS_ORDER]
    rho = r2.corr(method="spearman")
    tab = rho.copy(); tab.insert(0, "Система", [LABEL[s] for s in rho.index])
    tab.columns = ["Система"] + [LABEL[s] for s in rho.columns]
    save("G1_spearman_r2", "Спирмен по документам между системами (R2 lemma F, 330 док.)", tab)
    off = rho.where(~np.eye(len(rho), dtype=bool)).stack()
    KEY["G_rho_min"] = float(off.min()); KEY["G_rho_median"] = float(off.median())
    KEY["G_rho_hierext_oracle"] = float(rho.loc["hierext", "oracle"])
    KEY["G_rho_hierext_lead"] = float(rho.loc["hierext", "lead"])
    KEY["G_rho_rut5_hierext"] = float(rho.loc["rut5", "hierext"])
    pct = r2.rank(pct=True)
    bottom = (r2 <= r2.quantile(0.10))
    D2 = D.copy()
    D2["mean_pct"] = pct.mean(axis=1)
    D2["n_bottom_decile"] = bottom.sum(axis=1)
    KEY["G_n_all_bottom"] = int((D2.n_bottom_decile == len(SYS_ORDER)).sum())
    KEY["G_n_bottom_ge6"] = int((D2.n_bottom_decile >= 6).sum())
    worst = D2.sort_values("mean_pct").head(10)
    exs = {}
    for sp in HELDOUT:
        for ex in data.iter_split(sp):
            if ex.id in worst.index:
                exs[ex.id] = ex.summary
    rows = []
    for i, r in worst.iterrows():
        rows.append({"id": i, "Название": r.title, "Автор": r.authors, "Слов источника": int(r.src_words),
                     "Слов эталона": int(r.ref_words), "scope": r.scope, "Стихи": bool(r.verse),
                     "Дореформ.": bool(r.prereform), "Перевод": r.origin == "translated",
                     "Недостижимые, %": 100 * r.unreach_share, "Хронология ρ": r.chrono_rho_block,
                     "HierExt R2": r2.loc[i, "hierext"], "Oracle R2": r2.loc[i, "oracle"],
                     "Систем в нижнем дециле": int(r.n_bottom_decile),
                     "Начало эталона": " ".join(exs.get(i, "").split())[:220].replace("|", "/")})
    save("G2_hardest_docs", "10 документов с наименьшим средним перцентилем R2 по всем системам",
         pd.DataFrame(rows),
         note=f"Документов в нижнем дециле у всех {len(SYS_ORDER)} систем: {KEY['G_n_all_bottom']}; "
              f"у ≥ 6 систем: {KEY['G_n_bottom_ge6']}.")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(rho.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(rho))); ax.set_xticklabels([LABEL[s] for s in rho.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(rho))); ax.set_yticklabels([LABEL[s] for s in rho.index])
    for a in range(len(rho)):
        for b in range(len(rho)):
            ax.text(b, a, f"{rho.values[a, b]:.2f}", ha="center", va="center", fontsize=8,
                    color="w" if rho.values[a, b] < 0.6 else "k")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Согласие систем: ρ Спирмена по документам (R-2)")
    savefig(fig, "fig_agreement.png")


# =========================================================================== S: data structure
def analysis_S(D, RR, SR, extra, fams, ch_cov, F):
    S = {}
    # hierarchy
    hasch = D.n_chapters >= 3
    S["Документов с ≥ 2 заголовками глав/частей/сцен, %"] = 100 * hasch.mean()
    S["Медиана заголовков (среди таких)"] = D.n_headings[hasch].median()
    S["Целые произведения с заголовками, %"] = 100 * hasch[~D.section].mean()
    S["Хронология эталона: медиана ρ(порядок предл., блок источника)"] = D.chrono_rho_block.median()
    S["Хронология: доля док. с ρ > 0.5, %"] = 100 * (D.chrono_rho_block > 0.5).mean()
    S["Хронология: доля док. с ρ > 0.8, %"] = 100 * (D.chrono_rho_block > 0.8).mean()
    S["Хронология (R-2 совпадения, достижимые): медиана ρ"] = D.chrono_rho_r2.median()
    S["Доля шагов эталона вперёд по источнику, % (медиана)"] = 100 * D.ref_forward_share.median()
    S["Соседние предл. эталона в той же главе, % (медиана, док. с главами)"] = 100 * D.ref_same_chapter_share[hasch].median()
    S["ρ(порядок эталона, номер главы), медиана"] = D.ref_chapter_rho[hasch].median()
    S["Доля глав, затронутых эталоном (медиана)"] = ch_cov["ref"].median() if len(ch_cov) else float("nan")
    for s in ("oracle", "hierext", "lead", "textrank"):
        S[f"Доля глав, затронутых {LABEL[s]} (медиана)"] = ch_cov[s].median() if len(ch_cov) else float("nan")
    # chronology by length
    chr_rows = []
    for lb in LEN_LABELS:
        sub = D[D.len_bin == lb]
        chr_rows.append({"Длина": lb, "n": len(sub), "Медиана ρ хронологии": sub.chrono_rho_block.median(),
                         "ρ > 0.5, %": 100 * (sub.chrono_rho_block > 0.5).mean(),
                         "Медиана скачка между соседними предл. эталона": np.median(
                             [j for i in sub.index for j in extra[i]["ref_jumps"]] or [np.nan]),
                         "Скачков > 0.25 длины, %": 100 * np.mean(
                             [j > 0.25 for i in sub.index for j in extra[i]["ref_jumps"]] or [np.nan]),
                         "С главами, %": 100 * (sub.n_chapters >= 3).mean()})
    save("S2_chronology_by_length", "Хронологичность эталона и скачки по источнику, по длине", pd.DataFrame(chr_rows))
    # graph
    S["Узлов графа персонажей (имён ≥3 упоминаний), медиана"] = D.graph_nodes.median()
    S["Узлов графа, медиана для > 30k слов"] = D.graph_nodes[D.src_words > 30000].median()
    S["Средняя степень, медиана"] = D.graph_mean_degree.median()
    S["Максимальная степень, медиана"] = D.graph_max_degree.median()
    S["Изолированных узлов, % (медиана)"] = 100 * D.graph_isolated_share.median()
    cent_rows = []
    hits = defaultdict(list)
    for i in D.index:
        ch = extra[i]["central_hits"]
        if not ch["in_ref"]:
            continue
        hits["reference"].extend(ch["in_ref"])
        for s in ("oracle", "hierext", "lead", "textrank", "lexrank", "rut5"):
            if s in ch:
                hits[s].extend(ch[s])
    for s, v in hits.items():
        cent_rows.append({"Текст": LABEL[s], "Топ-5 центральных имён источника найдено, %": 100 * np.mean(v),
                          "n пар (док.×имя)": len(v)})
    save("S3_central_characters", "Топ-5 центральных (по взвешенной степени) имён источника: эталон vs системы",
         pd.DataFrame(cent_rows))
    S["Топ-5 центральных имён в эталоне, %"] = 100 * np.mean(hits["reference"]) if hits["reference"] else np.nan
    for s in ("oracle", "hierext", "lead", "rut5"):
        S[f"Топ-5 центральных имён в {LABEL[s]}, %"] = 100 * np.mean(hits[s]) if hits[s] else np.nan
    # locality
    jumps = np.asarray([j for i in D.index for j in extra[i]["ref_jumps"]])
    S["Скачок между соседними предл. эталона, медиана (доля длины)"] = float(np.median(jumps))
    S["Скачков > 0.1 длины, %"] = 100 * float((jumps > 0.1).mean())
    S["Скачков > 0.25 длины, %"] = 100 * float((jumps > 0.25).mean())
    S["Предл. эталона: прирост recall от окна 3 предл., медиана"] = KEY["B_multi"]["median_gain_3win"]
    S["Предл. эталона, требующие нескольких предл. (recall<0.2 → окно≥0.3), %"] = KEY["B_multi"]["share_multi_pct"]
    # periodicity
    dec = [x for i in D.index if D.src_words[i] > 8000 for x in extra[i]["top10_deciles_present"]]
    S["Топ-10 имён (док. > 8k слов) присутствуют в ≥ 7 из 10 децилей, %"] = 100 * float(np.mean(np.asarray(dec) >= 7)) if dec else np.nan
    S["Главный персонаж присутствует в доле глав (медиана)"] = D.top1_chapter_share.median()
    S["Повторяющиеся предложения (≥4 лемм), % — стихи (медиана)"] = 100 * D.dup_sentence_share[D.verse].median()
    S["Повторяющиеся предложения, % — проза (медиана)"] = 100 * D.dup_sentence_share[~D.verse].median()
    S["Повторяющиеся предложения, % — стихи (среднее)"] = 100 * D.dup_sentence_share[D.verse].mean()
    S["Повторяющиеся предложения, % — проза (среднее)"] = 100 * D.dup_sentence_share[~D.verse].mean()
    # imbalance
    sw = D.src_words
    S["Слов в источнике: p10"] = sw.quantile(.1); S["p50"] = sw.median(); S["p90"] = sw.quantile(.9)
    S["max"] = sw.max(); S["max/min"] = sw.max() / sw.min()
    S["Асимметрия log10 длины"] = float(stats.skew(D.log_src))
    S["Асимметрия длины (слова)"] = float(stats.skew(sw))
    cr = D.src_words / D.ref_words
    S["CR = src/ref: p10"] = cr.quantile(.1); S["CR p50"] = cr.median(); S["CR p90"] = cr.quantile(.9)
    # genre rules
    fin = RR.fin.sum()
    S["Эталон: наст.+буд. время, % личных глаголов"] = 100 * (RR.pres.sum() + RR.futr.sum()) / fin
    gg = RR.groupby("id")[["pres", "futr", "fin"]].sum()
    per_doc = (gg.pres + gg.futr) / gg.fin.clip(lower=1)
    S["Эталон: док. с наст.+буд. > 50 %, %"] = 100 * float((per_doc > 0.5).mean())
    src = SR[SR.sys == "source"]
    S["Источник: наст.+буд. время, % личных глаголов"] = 100 * (src.pres.sum() + src.futr.sum()) / max(1, src.fin.sum())
    S["Эталон: предложения без 1/2 лица, %"] = 100 * (RR.p12 == 0).mean()
    S["Источник: предложения без 1/2 лица, %"] = 100 * (src.p12 == 0).mean()
    S["Эталон: диалоговые предложения, %"] = 100 * RR.dialogue.mean()
    S["Источник: диалоговые предложения, %"] = 100 * src.dialogue.mean()
    S["Эталон: имён на предложение"] = RR.names.mean()
    S["Источник: имён на предложение"] = src.names.mean()
    rr_ = spear(D.src_words, D.ref_words)
    S["Спирмен ρ(слов источника, слов эталона)"] = rr_[0]
    S["Слов эталона, медиана для ≤ 2k"] = D.ref_words[D.len_bin == "≤2k"].median()
    S["Слов эталона, медиана для > 100k"] = D.ref_words[D.len_bin == ">100k"].median()
    S["Эталон: медиана слов"] = D.ref_words.median()
    tab = pd.DataFrame([{"Показатель": k, "Значение": v} for k, v in S.items()])
    save("S1_data_structure", "Структурные свойства данных (330 док.)", tab)
    KEY["S1"] = {k: float(v) for k, v in S.items()}
    # plateau table
    rows = []
    for lb in LEN_LABELS:
        sub = D[D.len_bin == lb]
        rows.append({"Длина источника": lb, "n": len(sub), "Слов эталона: медиана": sub.ref_words.median(),
                     "Q1": sub.ref_words.quantile(.25), "Q3": sub.ref_words.quantile(.75),
                     "CR медиана": (sub.src_words / sub.ref_words).median()})
    save("S4_ref_length_plateau", "Длина эталона в зависимости от длины источника", pd.DataFrame(rows), nd=1)
    # figures: plateau, chronology, degree, name curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.scatter(D.src_words, D.ref_words, s=9, alpha=0.5)
    xs = np.logspace(np.log10(D.src_words.min()), np.log10(D.src_words.max()), 50)
    ax.plot(xs, np.clip(0.081 * xs, 150, 1500), "r--", label="бюджет ratio: clip(0.081·n, 150, 1500)")
    ax.axhline(900, color="k", ls=":", label="фиксированный бюджет 900")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("слов в источнике"); ax.set_ylabel("слов в эталоне")
    ax.set_title(f"Плато длины эталона (ρ = {rr_[0]:.2f})"); ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(D.log_src, D.chrono_rho_block, s=9, alpha=0.5,
               c=np.where(D.section, "#ff7f0e", "#1f77b4"))
    g = D.groupby("len_bin").agg(x=("log_src", "mean"), y=("chrono_rho_block", "median")).reindex(LEN_LABELS)
    ax.plot(g.x, g.y, "-ko", label="медиана по интервалу")
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("ρ(порядок в эталоне, позиция в источнике)")
    ax.set_title("Хронологичность эталона (оранжевые — главы/разделы)"); ax.legend(fontsize=8)
    savefig(fig, "fig_ref_structure.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    degs = np.asarray([x for i in D.index for x in extra[i]["degree_list"]])
    vals, cnts = np.unique(degs, return_counts=True)
    ax.loglog(vals[vals > 0], cnts[vals > 0] / cnts.sum(), "o", ms=4)
    ax.set_xlabel("степень узла (число соседей по совместной встречаемости)")
    ax.set_ylabel("доля узлов"); ax.set_title(f"Граф имён: распределение степеней ({len(degs)} узлов, 330 док.)")
    ax = axes[1]
    # a character-driven novel (top "names" of e.g. memoirs are mostly places)
    pref = [t for t in ("Красное и чёрное", "Утраченные иллюзии", "Униженные и оскорблённые") if t in set(D.title)]
    if pref:
        i = D.index[D.title == pref[0]][0]
    else:
        cand = D[(~D.section) & (D.n_names3 >= 5)].sort_values("src_words", ascending=False)
        i = cand.index[0] if len(cand) else D.index[0]
    curves = extra[i]["name_curves"]
    for n in list(curves)[:6]:
        ax.plot(np.linspace(0.025, 0.975, 20), curves[n], "-", label=n)
    ax.set_xlabel("позиция в источнике (20 равных частей)"); ax.set_ylabel("упоминаний")
    ax.set_title(f"Кривые упоминаний: «{D.title[i][:40]}»", fontsize=10); ax.legend(fontsize=7)
    KEY["S_name_curve_doc"] = {"id": i, "title": D.title[i], "src_words": int(D.src_words[i])}
    savefig(fig, "fig_graph_and_names.png")
    # verse repeated lines
    rep = D[D.verse & (D.top_repeated_count >= 2)].sort_values("dup_sentence_share", ascending=False).head(5)
    save("S5_repeated_lines_verse", "Повторяющиеся строки в стихотворных источниках (топ-5 по доле повторов)",
         pd.DataFrame({"Название": rep.title, "Доля повторяющихся предл., %": 100 * rep.dup_sentence_share,
                       "Самая частая (леммы)": rep.top_repeated_line, "Повторов": rep.top_repeated_count}))


# =========================================================================== slice sanity checks
def slice_checks(D):
    rows = []
    v = D[D.verse].sort_values("src_words")
    pick = v.iloc[np.linspace(0, len(v) - 1, min(5, len(v))).astype(int)] if len(v) else v
    for i, r in pick.iterrows():
        rows.append({"Проверка": "стихи", "Название": r.title, "Автор": r.authors,
                     "Медиана строки": r.line_median, "Короткие строки, %": 100 * r.short_line_share,
                     "Заглавные внутри строки /1k слов": r.inline_caps_per1k, "Правило": "строки" if r.verse_lines else "заглавные"})
    p = D[~D.verse].sort_values("inline_caps_per1k", ascending=False).head(3)
    for i, r in p.iterrows():
        rows.append({"Проверка": "проза, ближайшие к порогу", "Название": r.title, "Автор": r.authors,
                     "Медиана строки": r.line_median, "Короткие строки, %": 100 * r.short_line_share,
                     "Заглавные внутри строки /1k слов": r.inline_caps_per1k, "Правило": "—"})
    for i, r in D[D.prereform].iterrows():
        rows.append({"Проверка": "дореформенная", "Название": r.title, "Автор": r.authors,
                     "Медиана строки": r.prereform_per1k, "Короткие строки, %": r.final_hard_per_word * 100,
                     "Заглавные внутри строки /1k слов": float("nan"), "Правило": "ѣ/і/ѳ на 1000 букв | ъ на конце, %"})
    save("A_slice_sanity", "Проверка правил «стихи» и «дореформенная орфография» на примерах", pd.DataFrame(rows))
    KEY["verse_titles"] = D[D.verse].title.tolist()
    KEY["prereform_titles"] = D[D.prereform].title.tolist()
    KEY["counts"] = {"docs": len(D), "validation": int((D.split == "validation").sum()),
                     "test": int((D.split == "test").sum()), "verse": int(D.verse.sum()),
                     "verse_by_lines": int(D.verse_lines.sum()), "verse_by_inline": int(D.verse_inline.sum()),
                     "prereform": int(D.prereform.sum()), "translated": int((D.origin == "translated").sum()),
                     "ru": int((D.origin == "ru").sum()), "unmatched": int((D.origin == "unmatched").sum()),
                     "section": int(D.section.sum())}


# =========================================================================== main
def main():
    global pd, plt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-cache", action="store_true", help="recompute per-document features")
    args = ap.parse_args()
    import pandas as _pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    pd, plt = _pd, _plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.random.seed(0)
    t0 = time.time()
    print("loading inputs ...", flush=True)
    exs, per, MT, preds, stage1 = load_inputs()
    print(f"  {len(per)} per-document metric rows, {len(preds)} prediction files ({time.time() - t0:.0f} s)")
    print("per-document features (multiprocessing) ...", flush=True)
    docs = run_workers(exs, preds, args.workers, not args.no_cache)
    print(f"  done ({time.time() - t0:.0f} s)")
    D, RR, SR, NR, extra = build_frames(docs)
    WM = {}
    for col in set(m for m, _ in METRICS_A) | {"absent_strict_share", "names_n"}:
        if col in MT.columns:
            WM[col] = MT.pivot_table(index="id", columns="sys", values=col, dropna=False).reindex(columns=SYS_ORDER)
    D["split"] = D["split"].astype(str)
    D.drop(columns=[]).to_csv(OUT / "doc_features.csv", encoding="utf-8")
    RR.to_csv(OUT / "B0_reference_sentences.csv", index=False, encoding="utf-8")
    fams = make_families(D)
    slice_checks(D)
    print("A slices ...", flush=True)
    analysis_A(D, WM, fams)
    analysis_ols(D, WM)
    fig_length(D, WM)
    fig_slices(fams, D, WM)
    print("B extractive ceiling ...", flush=True)
    analysis_B(D, RR, SR, WM, fams)
    analysis_B4(D, SR, exs, args.workers, WM)
    print("C positions ...", flush=True)
    ch_cov = analysis_C(D, RR, preds, WM, extra)
    print("D characters ...", flush=True)
    analysis_D(D, NR)
    print("E length budget ...", flush=True)
    analysis_E(D, WM)
    print("F ruT5 ...", flush=True)
    F = analysis_F(D, WM, preds, stage1, exs)
    print("G agreement ...", flush=True)
    analysis_G(D, WM, RR)
    print("S data structure ...", flush=True)
    analysis_S(D, RR, SR, extra, fams, ch_cov, F)
    KEY["issues"] = ISSUES
    KEY["corpus_means"] = {s: float(WM["rouge2_lemma_f"][s].mean()) for s in SYS_ORDER}
    KEY["runtime_seconds"] = time.time() - t0

    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    (OUT / "key_numbers.json").write_text(json.dumps(_clean(KEY), ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "tables.md").write_text("# Error analysis: generated tables\n\nGenerated by scripts/92_error_analysis.py.\n\n"
                                   + "\n".join(TABLES), encoding="utf-8")
    print("issues:", ISSUES or "none")
    print(f"finished in {time.time() - t0:.0f} s; outputs in {OUT}")


if __name__ == "__main__":
    main()
