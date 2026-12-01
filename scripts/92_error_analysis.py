#!/usr/bin/env python
"""Error analysis of the finished baselines on dataset v6 (CPU only).

Slices the per-document results of every finished baseline by document properties,
measures what extraction can and cannot reach, where systems pick sentences, which
characters they miss, how the length budget behaves, how ruT5 SummN fails (all seeds),
how systems agree, what the indicative (spoiler-free) mode costs, which structural
properties of the data no baseline uses, and what the v5 -> v6 cleaning changed.

    python scripts/92_error_analysis.py [--workers 12] [--no-cache]
                                        [--compare-v5 results_v5/error_analysis | --no-compare-v5]
                                        [--runs-v5 runs_v5]

Systems are discovered in runs/: every ext_*/abs_* experiment with a complete
metrics.json (n == n_split, no limit, no missing ids) on BOTH validation and test for
at least one seed is included (all such seeds); incomplete ones are listed in
key_numbers.json -> issues and skipped. A later re-run picks up new systems
(e.g. abs_mlongt5) without code changes.

Reads   runs/<exp>/<split>/seed<k>/{metrics.json,predictions.jsonl},
        runs/abs_rut5_summn_stage1/<split>/seed<k>/predictions.jsonl,
        the v6 dataset (data.DATA_DIR) incl. review.csv and removed.jsonl,
        the project caches (data.doc_sentences / doc_sentence_lemmas),
        cache/seq2seq/ai-forever__ruT5-base/stage1_*_stats.json (CPU json only);
        with --compare-v5: <dir>/key_numbers.json, doc_features.csv,
        B0_reference_sentences.csv, <dir>/../summary_{validation,test}.csv and
        runs_v5/<exp>/<split>/seed<k>/metrics.json.
Writes  results/error_analysis/*.csv, fig_*.png, tables.md, key_numbers.json;
        per-document feature cache in cache/error_analysis/.
Never imports torch; CUDA is hidden before any import.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: the GPU queue must not be touched
import argparse
import csv
import functools
import hashlib
import json
import math
import pickle
import re
import sys
import textwrap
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
RUNS = ROOT / "runs"
FEAT_VERSION = "v6b"
HELDOUT = ("validation", "test")
IND_FRAC = 0.5                    # indicative runs: only sentences with index < 0.5 x n are eligible

# experiment base name -> short name; *_ind experiments get short + "_ind"
KNOWN = {"ext_hierext": "hierext", "ext_oracle": "oracle", "ext_oracle_reflen": "oracle_reflen",
         "ext_lead": "lead", "ext_random": "random", "ext_textrank": "textrank", "ext_lexrank": "lexrank",
         "abs_rut5_summn": "rut5", "abs_mlongt5": "mlongt5"}
ORDER_PREF = ["hierext", "oracle", "oracle_reflen", "lead", "random", "textrank", "lexrank", "rut5", "mlongt5"]
COLORS = {"hierext": "#1f77b4", "oracle": "#2ca02c", "oracle_reflen": "#98df8a", "lead": "#ff7f0e",
          "random": "#7f7f7f", "textrank": "#9467bd", "lexrank": "#8c564b", "rut5": "#d62728",
          "mlongt5": "#e377c2", "reference": "#000000", "source": "#bcbd22"}
SEED_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

# filled in main() by discover_systems()
SYSTEMS: list = []                # (experiment, seeds, short) for full-mode systems
IND_SYSTEMS: list = []            # same for *_ind systems
SYS_ORDER: list = []
SEEDS_OF: dict = {}
EXTRACTIVE: list = []
ABSTRACTIVE: list = []

UNREACH = 0.10            # best single-sentence lemma R-2 recall below this = unreachable by extraction
RAND_SENTS = 300          # random source sentences per document as the "all sentences" baseline
NONEVENT_VERBS = {"быть", "являться", "иметься", "казаться", "мочь", "хотеть", "стать", "оказаться"}
# meta / critical vocabulary in a reference sentence (lemmas): talks about the text, not the plot
META_LEMMAS = {"роман", "повесть", "произведение", "автор", "сюжет", "рассказчик", "повествование",
               "эпилог", "пролог", "персонаж", "читатель", "пьеса", "комедия", "трагедия", "новелла",
               "поэма", "писатель", "написать", "композиция", "жанр"}
ANY_REC_SCATTERED = 0.3   # unreachable sentence whose bigrams exist somewhere in the source (>= 30 %)
LEX_COV_PARAPHRASE = 0.8  # unreachable sentence whose lemmas are (>= 80 %) in the source vocabulary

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
    "Михаил Старицкий",    # Ukrainian original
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
# Residual-verse heuristic of the v5 analysis (kept only to flag borderline documents left in v6).
VERSE_MIN_LINES = 30
VERSE_MIN_SHORT_SHARE = 0.75
VERSE_INLINE_MIN = 36.0
VERSE_INLINE_STRONG = 60.0
# Residual pre-reform orthography (v5 rule): ѣ/і/ѳ/ѵ per 1000 letters, or word-final hard sign.
PREREFORM_LETTERS_PER_1K = 1.0
PREREFORM_FINAL_HARD_PER_WORD = 0.02
# review.csv reasons used as slices
REVIEW_SLICES = ("first_person_narration", "critical_essay_reference", "summary_source_ratio_high",
                 "low_similarity")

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


def best_match(src_lemmas, ref_lemmas, cut=None):
    """For every reference sentence: best lemma-bigram-type recall / F against a single
    source sentence and recall against a window of 3 consecutive source sentences, plus the
    index of the best single sentence by F, plus the recall against the WHOLE source
    (bigram types of the sentence found anywhere in the source), plus the best single-sentence
    recall among the first `cut` source sentences (the indicative pool). Bigram *types* (set
    overlap), internal bigrams. Bigrams containing a lemma absent from the source can never
    match but count in the reference denominator."""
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
           "any_rec": np.zeros(nR), "best_rec_h1": np.zeros(nR), "arg_f": np.full(nR, -1),
           "nref_bigrams": nref}
    if not len(sk) or not len(rk):
        return res
    ukeys, sinv = np.unique(sk, return_inverse=True)
    S = sparse.csr_matrix((np.ones(len(sk), np.float32), (sr, sinv)), shape=(nS, len(ukeys)))
    S.sum_duplicates(); S.data[:] = 1.0
    pos = np.clip(np.searchsorted(ukeys, rk), 0, len(ukeys) - 1)
    ok = ukeys[pos] == rk
    R = sparse.csr_matrix((np.ones(int(ok.sum()), np.float32), (rr[ok], pos[ok])), shape=(nR, len(ukeys)))
    R.sum_duplicates(); R.data[:] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        res["any_rec"] = np.where(nref > 0, np.diff(R.indptr) / np.maximum(nref, 1), 0.0)
    nsrc = np.asarray(S.sum(1)).ravel()
    ov = (R @ S.T).toarray()                                  # nR x nS overlap counts
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(nref[:, None] > 0, ov / nref[:, None], 0.0)
        prec = np.where(nsrc[None, :] > 0, ov / nsrc[None, :], 0.0)
        f = np.where(rec + prec > 0, 2 * rec * prec / (rec + prec), 0.0)
    res["best_rec"] = rec.max(1)
    if cut:
        res["best_rec_h1"] = rec[:, :cut].max(1)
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
    ex, split, sel, cands, use_cache, sig = task
    path = CACHE / f"doc_{FEAT_VERSION}_{ex.id}_{sig}.pkl"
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
    cut = int(math.ceil(IND_FRAC * nS - 1e-9)) if nS else 0     # = extractive.indicative_cut(nS, 0.5)
    d["ind_cut"] = cut

    # ---- form: residual verse / orthography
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
    # names first mentioned in the second half of the source (indicative mode cannot see them)
    first_pos = {}
    for i, ns in enumerate(names_per_sent):
        for n in ns:
            first_pos.setdefault(n, i)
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
    bm = best_match(sl, ref_lem, cut)
    srcidx = M.SourceIndex(sl, text)
    align = M.align_to_source(ref_lem, srcidx) if nS else np.full(len(ref_lem), -1)
    blk, nb = block_align(sl, ref_lem)
    mid_sent = lambda b: min(nS - 1, int((b + 0.5) * nS / nb))      # noqa: E731
    src_vocab = {l for x in sl for l in x}
    half_k = int(math.ceil(0.5 * len(ref_sents))) if ref_sents else 0   # = metrics.reference_first_half
    ref_rows = []
    for k, s in enumerate(ref_sents):
        r = sent_feats(s)
        lem = ref_lem[k]
        r.update({"k": k, "k_pct": k / max(1, len(ref_sents) - 1), "ref_first_half": int(k < half_k),
                  "best_rec": float(bm["best_rec"][k]), "best_f": float(bm["best_f"][k]),
                  "best_rec3": float(bm["best_rec3"][k]), "any_rec": float(bm["any_rec"][k]),
                  "best_rec_h1": float(bm["best_rec_h1"][k]),
                  "nref_bigrams": int(bm["nref_bigrams"][k]),
                  "lex_cov": float(np.mean([l in src_vocab for l in lem])) if lem else float("nan"),
                  "meta": int(bool(META_LEMMAS & set(lem))),
                  "arg_f": int(bm["arg_f"][k]), "align": int(align[k]) if len(align) else -1})
        r["pos_f"] = r["arg_f"] / max(1, nS - 1) if r["arg_f"] >= 0 else float("nan")
        r["second_half"] = int(r["arg_f"] >= cut) if r["arg_f"] >= 0 else -1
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
    # first-half matcher: is the name present in the eligible (first-half) part of the source?
    half_lem = [l for x in sl[:cut] for l in x]
    half_matcher = M.NameMatcher(half_lem, " ".join(sents[:cut])) if cut else None
    rn_rows = []
    for n in sorted(ref_names):
        freq = max(name_cnt.get(n, 0), lem_cnt.get(n, 0))
        rank = int((name_freqs_sorted > freq).sum()) + 1
        row = {"name": n, "src_freq": freq, "src_rank": rank, "n_src_names": len(name_cnt),
               "in_src": int(src_matcher.strict(n)),
               "in_src_first_half": int(half_matcher.strict(n)) if half_matcher else 0,
               "first_pos": (first_pos[n] / max(1, nS - 1)) if n in first_pos else float("nan")}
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


# =========================================================================== analysis helpers
pd = None
plt = None
KEY: dict = {}
TABLES: list[str] = []
ISSUES: list[str] = []
LABEL = {"hierext": "HierExt", "oracle": "Oracle", "oracle_reflen": "Oracle-reflen", "lead": "Lead",
         "random": "Random", "textrank": "TextRank", "lexrank": "LexRank", "rut5": "ruT5 SummN",
         "mlongt5": "mLongT5", "reference": "Эталон", "source": "Источник (случайные предл.)"}
METRICS_A = [("rouge2_lemma_f", "R2"), ("rouge1_lemma_f", "R1"), ("rougeL_lemma_f", "RL"),
             ("bertscore_f", "BS"), ("char_coverage", "CharCov"), ("resolution_leakage", "Leak"),
             ("novel4", "Novel4"), ("absent_strict_any", "AbsName"), ("words", "Words"),
             ("len_ratio", "LenRatio"), ("rouge2_lemma_p", "R2_P"), ("rouge2_lemma_r", "R2_R"),
             ("tail10_indices", "Tail10"), ("rouge2_lemma_firsthalf_f", "R2_half")]
LEN_EDGES = [0, 2000, 8000, 30000, 100000, np.inf]
LEN_LABELS = ["≤2k", "2–8k", "8–30k", "30–100k", ">100k"]
REF_EDGES = [0, 400, 900, 1500, np.inf]
REF_LABELS = ["<400", "400–900", "900–1500", ">1500"]


def lab(s):
    if s in LABEL:
        return LABEL[s]
    if s.endswith("_ind"):
        return lab(s[:-4]) + " (инд.)"
    return s


def col(s):
    return COLORS.get(s, COLORS.get(s[:-4], "#17becf") if s.endswith("_ind") else "#17becf")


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


def wilcox(a, b=None):
    """Paired Wilcoxon signed-rank (two-sided); p = nan for < 5 pairs or all-zero differences."""
    a = np.asarray(a, float)
    d = a - np.asarray(b, float) if b is not None else a
    d = d[np.isfinite(d)]
    d = np.where(np.abs(d) < 1e-9, 0.0, d)          # CSV round-trip noise is not a difference
    if len(d) < 5 or np.all(d == 0):
        return float("nan")
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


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


def nmark(n):
    return " *" if n < 10 else ""


# =========================================================================== discovery & loading
def _metrics_ok(m, expected_n=None):
    if m.get("limit") or m.get("n") != m.get("n_split") or m.get("missing_ids"):
        return False
    if len(m.get("per_doc") or []) != m.get("n_split"):
        return False
    if expected_n is not None and m.get("n_split") != expected_n:
        return False
    return True


def discover_systems(root: Path, expected: dict | None = None, issues: list | None = None):
    """Every ext_*/abs_* experiment under `root` with complete metrics on both held-out
    splits for at least one seed. Returns (full, ind, metrics cache)."""
    full, ind, cache = [], [], {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        exp = d.name
        if exp.startswith("_") or exp.endswith("_stage1") or not exp.startswith(("ext_", "abs_")):
            continue
        is_ind = exp.endswith("_ind")
        base = exp[:-4] if is_ind else exp
        short = KNOWN.get(base, base.split("_", 1)[1]) + ("_ind" if is_ind else "")
        cand = sorted({int(p.name[4:]) for sp in HELDOUT if (d / sp).is_dir()
                       for p in (d / sp).glob("seed*") if p.name[4:].isdigit()})
        good = []
        for sd in cand:
            ok = True
            for sp in HELDOUT:
                mp = d / sp / f"seed{sd}" / "metrics.json"
                if not mp.exists():
                    ok = False
                    if issues is not None:
                        issues.append(f"{exp}/{sp}/seed{sd}: нет metrics.json — сид не используется")
                    break
                m = json.loads(mp.read_text(encoding="utf-8"))
                if not _metrics_ok(m, (expected or {}).get(sp)):
                    ok = False
                    if issues is not None:
                        issues.append(f"{exp}/{sp}/seed{sd}: неполная оценка (n={m.get('n')}, "
                                      f"n_split={m.get('n_split')}, limit={m.get('limit')}) — сид не используется")
                    break
                cache[(short, sp, sd)] = m
            if ok:
                good.append(sd)
        if not good:
            if issues is not None and cand == []:
                issues.append(f"{exp}: нет ни одного сида с метриками — эксперимент не анализируется")
            elif issues is not None:
                issues.append(f"{exp}: нет сида с полными метриками на обеих частях — эксперимент не анализируется")
            continue
        (ind if is_ind else full).append((exp, tuple(good), short))
    key = lambda t: (ORDER_PREF.index(t[2].replace("_ind", "")) if t[2].replace("_ind", "") in ORDER_PREF
                     else len(ORDER_PREF), t[2])                     # noqa: E731
    return sorted(full, key=key), sorted(ind, key=key), cache


def per_doc_frame(systems, mcache):
    rows = []
    for exp, seeds, short in systems:
        for sp in HELDOUT:
            for sd in seeds:
                for r in mcache[(short, sp, sd)]["per_doc"]:
                    rr = dict(r); rr.update(sys=short, seed=sd, split=sp)
                    rows.append(rr)
    per = pd.DataFrame(rows)
    num = [c for c in per.columns if c not in ("id", "sys", "split", "seed") and
           pd.api.types.is_numeric_dtype(per[c])]
    MT = per.groupby(["sys", "split", "id"], as_index=False)[num].mean()
    return per, MT


def load_inputs():
    exs = {sp: data.load_split(sp) for sp in HELDOUT}
    expected = {sp: len(exs[sp]) for sp in HELDOUT}
    full, ind, mcache = discover_systems(RUNS, expected, ISSUES)
    global SYSTEMS, IND_SYSTEMS, SYS_ORDER, SEEDS_OF, EXTRACTIVE, ABSTRACTIVE
    SYSTEMS, IND_SYSTEMS = full, ind
    SYS_ORDER = [s for _, _, s in SYSTEMS]
    SEEDS_OF = {s: sd for _, sd, s in SYSTEMS + IND_SYSTEMS}
    EXTRACTIVE = [s for e, _, s in SYSTEMS if e.startswith("ext_")]
    ABSTRACTIVE = [s for e, _, s in SYSTEMS if e.startswith("abs_")]
    for need in ("hierext", "oracle"):
        if need not in SYS_ORDER:
            raise SystemExit(f"required system {need} has no complete metrics; cannot run the analysis")
    print("  systems:", ", ".join(f"{s}{list(sd)}" for _, sd, s in SYSTEMS + IND_SYSTEMS))
    per, MT = per_doc_frame(SYSTEMS + IND_SYSTEMS, mcache)
    preds = {}
    for exp, seeds, short in SYSTEMS + IND_SYSTEMS:
        for sp in HELDOUT:
            for sd in seeds:
                pp = RUNS / exp / sp / f"seed{sd}" / "predictions.jsonl"
                if pp.exists():
                    preds[(short, sp, sd)] = data.read_predictions(pp)
                else:
                    ISSUES.append(f"нет файла {pp.relative_to(ROOT)}")
    for short in SYS_ORDER + [s for _, _, s in IND_SYSTEMS]:
        for sp in HELDOUT:
            sub = per[(per.sys == short) & (per.split == sp)]
            if "bertscore_f" not in per.columns or (len(sub) and sub["bertscore_f"].isna().all()):
                ISSUES.append(f"{short}/{sp}: в metrics.json нет BERTScore")
    stage1 = {}
    for sd in SEEDS_OF.get("rut5", ()):
        for sp in HELDOUT:
            p = RUNS / "abs_rut5_summn_stage1" / sp / f"seed{sd}" / "predictions.jsonl"
            if p.exists():
                stage1[(sp, sd)] = data.read_predictions(p)
            else:
                ISSUES.append(f"нет файла {p.relative_to(ROOT)}")
    # consistency with results/summary_<split>.csv
    for sp in HELDOUT:
        p = ROOT / "results" / f"summary_{sp}.csv"
        if not p.exists():
            ISSUES.append(f"нет {p.relative_to(ROOT)}")
            continue
        sm = pd.read_csv(p).set_index("experiment")
        for exp, seeds, short in SYSTEMS + IND_SYSTEMS:
            mine = MT[(MT.sys == short) & (MT.split == sp)].rouge2_lemma_f.mean()
            if exp in sm.index and abs(sm.loc[exp, "R2_lemma_mean"] - mine) > 0.02:
                ISSUES.append(f"{exp}/{sp}: R2 {mine:.2f} не совпадает с summary ({sm.loc[exp, 'R2_lemma_mean']:.2f}); "
                              f"вероятно, разный набор сидов")
            if exp not in sm.index:
                ISSUES.append(f"{exp}/{sp}: нет строки в results/summary_{sp}.csv")
    return exs, per, MT, preds, stage1


def sent_seed(s):
    sd = SEEDS_OF.get(s, ())
    return 42 if 42 in sd else (sd[0] if sd else None)


def run_workers(exs, preds, workers, use_cache):
    import multiprocessing as mp
    sel_sys = [s for s in ("hierext", "oracle", "lead", "textrank", "lexrank") if s in SYS_ORDER]
    cand_sys = [s for s in SYS_ORDER if s not in ("random", "oracle_reflen")]
    sig = hashlib.sha1(json.dumps({"sel": {s: sent_seed(s) for s in sel_sys},
                                   "cand": {s: list(SEEDS_OF[s]) for s in cand_sys}},
                                  sort_keys=True).encode()).hexdigest()[:10]
    tasks = []
    for sp in HELDOUT:
        for ex in exs[sp]:
            sel = {}
            for s in sel_sys:
                r = preds.get((s, sp, sent_seed(s)), {}).get(ex.id)
                if r and r.get("sentence_indices") is not None:
                    sel[s] = r["sentence_indices"]
            cands = {}
            for s in cand_sys:
                lst = []
                for sd in SEEDS_OF[s]:
                    r = preds.get((s, sp, sd), {}).get(ex.id)
                    if r is not None:
                        lst.append((sd, r["summary"], r.get("sentence_indices")))
                if lst:
                    cands[s] = lst
            tasks.append((ex, sp, sel, cands, use_cache, sig))
    tasks.sort(key=lambda t: -t[0].source_characters)
    out = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, d in enumerate(pool.imap_unordered(doc_worker, tasks, chunksize=1)):
            out.append(d)
            if (i + 1) % 50 == 0:
                print(f"  features: {i + 1}/{len(tasks)} documents", flush=True)
    KEY["feature_cache_signature"] = sig
    return out


def origin_of(authors):
    if not authors:
        return "ru"
    if any(a in FOREIGN_AUTHORS for a in authors):
        return "translated"
    if all(a in RUSSIAN_AUTHORS for a in authors):
        return "ru"
    return "unmatched"


def read_review():
    p = data.DATA_DIR / "review.csv"
    out = defaultdict(set)
    if not p.exists():
        ISSUES.append(f"нет {p}")
        return out
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for reason in (r.get("reasons") or "").split(";"):
                if reason:
                    out[reason].add(r["id"])
    return out


def build_frames(docs, metas):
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
    if unmatched:
        ISSUES.append(f"авторы вне списков перевод/оригинал (срез «не определено»): {', '.join(unmatched)}")
    KEY["authors_empty_titles"] = sorted(D.loc[[i for i in D.index if not auth[i]], "title"].tolist())
    # v6 fields
    D["normalized"] = [bool(metas[i].get("source_normalized")) for i in D.index]
    D["norm_changed_words"] = [int(metas[i].get("normalization_changed_words") or 0) for i in D.index]
    D["dedup"] = [bool(metas[i].get("dedup_applied")) for i in D.index]
    review = read_review()
    for reason in set(review) | set(REVIEW_SLICES) | {"heavy_normalization", "verse_borderline"}:
        D["rv_" + reason] = [i in review.get(reason, set()) for i in D.index]
    KEY["review_counts_heldout"] = {r: int(D["rv_" + r].sum()) for r in sorted(set(review))}
    # residual form flags (v5 heuristics)
    D["verse_lines"] = ((D.n_lines >= VERSE_MIN_LINES) & (D.short_line_share >= VERSE_MIN_SHORT_SHARE) &
                        (D.inline_caps_per1k >= VERSE_INLINE_MIN))
    D["verse_inline"] = D.inline_caps_per1k >= VERSE_INLINE_STRONG
    D["verse_heur"] = D.verse_lines | D.verse_inline
    D["prereform_resid"] = ((D.prereform_per1k >= PREREFORM_LETTERS_PER_1K) |
                            (D.final_hard_per_word >= PREREFORM_FINAL_HARD_PER_WORD))
    D["section"] = D.scope != "whole_work"
    D["compr"] = D.ref_words / D.src_words.clip(lower=1)
    D["log_src"] = np.log10(D.src_words.clip(lower=1))
    RR = pd.DataFrame(RR); SR = pd.DataFrame(SR); NR = pd.DataFrame(NR)
    D["unreach_share"] = (RR.best_rec < UNREACH).groupby(RR.id).mean()
    reach = RR[(RR.best_rec >= UNREACH) & (RR.second_half >= 0)]
    D["ref_second_half"] = reach.second_half.groupby(reach.id).mean()
    D["ref_second_half_w"] = ((reach.second_half * reach.nref_bigrams).groupby(reach.id).sum() /
                              reach.nref_bigrams.groupby(reach.id).sum().replace(0, np.nan))
    D["len_bin"] = pd.cut(D.src_words, LEN_EDGES, labels=LEN_LABELS, right=True).astype(str)
    D["ref_bin"] = pd.cut(D.ref_words, REF_EDGES, labels=REF_LABELS, right=False).astype(str)
    extra = {d["id"]: d for d in docs}
    return D, RR, SR, NR, extra


def quant_labels(x, q, fmtf, prefix):
    edges = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
    labels = [f"{prefix}{i + 1}: {fmtf(edges[i])}–{fmtf(edges[i + 1])}" for i in range(len(edges) - 1)]
    cat = pd.cut(x, edges, include_lowest=True, labels=labels).astype(str)
    return cat, labels, edges


def flag_family(key, title, flag, yes, no="нет"):
    return (key, title, flag.map({True: yes, False: no}), [no, yes], None)


def make_families(D):
    fams = []
    lab_, lv, ed = quant_labels(D.src_words, 4, kfmt, "Q")
    fams.append(("A1a_length_quartiles", "Длина источника, квартили (слов)", lab_, lv, D.log_src))
    KEY["len_quartile_edges"] = ed.tolist()
    fams.append(("A1b_length_bins", "Длина источника, фиксированные интервалы (слов)",
                 D.len_bin, LEN_LABELS, D.log_src))
    lab_, lv, ed = quant_labels(D.compr, 4, lambda v: f"{v:.3f}", "Q")
    fams.append(("A2_compression_quartiles", "Сжатие эталона ref_words/src_words, квартили", lab_, lv, D.compr))
    KEY["compr_quartile_edges"] = ed.tolist()
    fams.append(("A3_scope", "Объём: целое произведение vs глава/раздел",
                 D.section.map({False: "целое произведение", True: "глава / раздел"}),
                 ["целое произведение", "глава / раздел"], None))
    levels = ["русский оригинал", "перевод"] + (["не определено"] if (D.origin == "unmatched").any() else [])
    fams.append(("A5_translated", "Перевод vs русский оригинал",
                 D.origin.map({"translated": "перевод", "ru": "русский оригинал", "unmatched": "не определено"}),
                 levels, None))
    fams.append(flag_family("A6_normalized", "Нормализация источника в v6 (source_normalized)",
                            D.normalized, "нормализован", "без нормализации"))
    kind = pd.Series("без нормализации", index=D.index)
    kind[D.normalized & ~D.rv_heavy_normalization] = "OCR-правки"
    kind[D.normalized & D.rv_heavy_normalization] = "дореформенная, нормализована"
    fams.append(("A6b_normalization_kind", "Вид нормализации в v6 (heavy_normalization: > 25 % слов изменено)",
                 kind, ["без нормализации", "OCR-правки", "дореформенная, нормализована"], None))
    lab_, lv, ed = quant_labels(D.n_names3, 3, lambda v: f"{v:.0f}", "T")
    fams.append(("A7a_names_tertiles", "Число имён собственных в источнике (≥3 упоминаний), терцили",
                 lab_, lv, D.n_names3))
    KEY["names_tertile_edges"] = ed.tolist()
    lab_, lv, ed = quant_labels(D.dialogue_share, 3, lambda v: f"{v:.2f}", "T")
    fams.append(("A7b_dialogue_tertiles", "Доля диалоговых предложений, терцили", lab_, lv, D.dialogue_share))
    KEY["dialogue_tertile_edges"] = ed.tolist()
    fams.append(flag_family("A8_first_person", "Повествование от 1-го лица (review.csv: first_person_narration)",
                            D.rv_first_person_narration, "1-е лицо"))
    fams.append(flag_family("A9_essay_reference", "Эталон начинается как критический очерк "
                            "(review.csv: critical_essay_reference)", D.rv_critical_essay_reference, "очерк"))
    fams.append(flag_family("A10_ratio_high", "Пересказ длиннее половины оригинала "
                            "(review.csv: summary_source_ratio_high)", D.rv_summary_source_ratio_high, "> 0,5"))
    fams.append(flag_family("A11_low_similarity", "Низкое сходство пары (review.csv: low_similarity)",
                            D.rv_low_similarity, "similarity < 0,2"))
    return fams


# =========================================================================== A: slices
def slice_rows(fam, D, WM, mask):
    key, title, lab_, levels, cont = fam
    rows = []
    r2 = WM["rouge2_lemma_f"]
    for lev in levels:
        ids = D.index[(lab_ == lev) & mask]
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
    key, title, lab_, levels, cont = fam
    r2 = WM["rouge2_lemma_f"]
    out = {}
    for s in SYS_ORDER:
        groups = [r2.reindex(D.index[(lab_ == lev) & mask])[s].values for lev in levels]
        out[(s, "kw")] = kw(groups)
        if cont is not None:
            ids = D.index[mask]
            out[(s, "rho")] = spear(cont.reindex(ids).values, r2.reindex(ids)[s].values)
    gap = r2["oracle"] - r2["hierext"]
    out[("gap", "kw")] = kw([gap.reindex(D.index[(lab_ == lev) & mask]).values for lev in levels])
    if cont is not None:
        ids = D.index[mask]
        out[("gap", "rho")] = spear(cont.reindex(ids).values, gap.reindex(ids).values)
    return out


def compact_table(rows, levels):
    out = []
    present = set(rows.sys)
    for lev in levels:
        r = rows[rows.level == lev].set_index("sys")
        h = r.loc["hierext"]
        row = {"Срез": lev + nmark(h.n), "n": int(h.n),
               "HierExt R2 [95% ДИ]": f"{h.R2:.2f} [{h.R2_lo:.2f}; {h.R2_hi:.2f}]",
               "Oracle R2": r.loc["oracle"].R2, "Разрыв Oracle−HierExt": h.gap_oracle}
        for s in ["lead", "textrank", "lexrank", "random"] + ABSTRACTIVE:
            if s in present:
                row[lab(s)] = r.loc[s].R2
        row.update({"HierExt R1": h.R1, "HierExt RL": h.RL,
                    "HierExt BS (n)": (f"{h.BS:.2f} ({int(h.n_BS)})" if np.isfinite(h.BS) else "—"),
                    "HierExt CharCov": h.CharCov, "HierExt Leak": h.Leak, "HierExt слов": h.Words,
                    "HierExt len_ratio": h.LenRatio})
        for s in ABSTRACTIVE:
            row[f"{lab(s)} Novel4"] = r.loc[s].Novel4
            row[f"{lab(s)} ≥1 чужое имя, %"] = r.loc[s].AbsName
        out.append(row)
    return pd.DataFrame(out)


def multiseed_note():
    ms = [lab(s) for s in SYS_ORDER if len(SEEDS_OF[s]) > 1]
    return (f"для {', '.join(ms)} сначала среднее по сидам" if ms else "все системы односидовые")


def analysis_A(D, WM, fams):
    allmask = pd.Series(True, index=D.index)
    testmask = D.split == "test"
    ntot, ntest = len(D), int(testmask.sum())
    long_test, comp_test = [], []
    effects = []
    for fam in fams:
        key, title, lab_, levels, cont = fam
        rows = slice_rows(fam, D, WM, allmask)
        tests = slice_tests(fam, D, WM, allmask)
        comp = compact_table(rows, levels)
        tl = []
        for s in ["hierext", "oracle", "lead"] + ABSTRACTIVE + ["gap"]:
            nm = "разрыв Oracle−HierExt" if s == "gap" else lab(s)
            e, p = tests[(s, "kw")]
            txt = f"{nm}: Краскел–Уоллис p = {fp(p)}, ε² = {_f(e, 3)}"
            if (s, "rho") in tests:
                rho, pr = tests[(s, "rho")]
                txt += f", Спирмен ρ = {_f(rho, 2)} (p = {fp(pr)})"
            tl.append(txt)
        note = (f"Метрики ×100, среднее по документам ({multiseed_note()}). "
                "Разрыв = среднее по документам (Oracle R2 − HierExt R2). * — ячейка с n < 10. "
                "Тесты: " + "; ".join(tl) + ".")
        save(key, title + f" (validation + test, {ntot} док.)", comp, note=note, csv_df=rows)
        e_h, p_h = tests[("hierext", "kw")]
        e_g, p_g = tests[("gap", "kw")]
        e_o, p_o = tests[("oracle", "kw")]
        hm = rows[rows.sys == "hierext"].set_index("level").reindex(levels)
        gm = hm.gap_oracle
        om = rows[rows.sys == "oracle"].set_index("level").reindex(levels).R2
        effects.append({"Срез": title, "Мин. n уровня": int(hm.n.min()),
                        "ε² HierExt R2": e_h, "p HierExt": fp(p_h),
                        "Размах HierExt R2 (max−min уровней)": hm.R2.max() - hm.R2.min(),
                        "Уровень min HierExt": hm.R2.idxmin(), "Уровень max HierExt": hm.R2.idxmax(),
                        "ε² Oracle R2": e_o, "p Oracle": fp(p_o),
                        "ε² разрыва": e_g, "p разрыва": fp(p_g),
                        "Размах разрыва": gm.max() - gm.min(),
                        "Размах Oracle R2": om.max() - om.min()})
        KEY[key] = {lev: dict({"n": int(hm.loc[lev].n), "hierext_r2": float(hm.loc[lev].R2),
                               "oracle_r2": float(om.loc[lev]), "gap": float(gm.loc[lev])},
                              **{f"{s}_r2": float(rows[(rows.sys == s) & (rows.level == lev)].R2.iloc[0])
                                 for s in SYS_ORDER})
                    for lev in levels}
        KEY[key + "_tests"] = {f"{a}_{b}": list(v) for (a, b), v in tests.items()}
        rt = slice_rows(fam, D, WM, testmask)
        long_test.append(rt)
        cols = ["Срез", "n", "HierExt R2 [95% ДИ]", "Oracle R2", "Разрыв Oracle−HierExt", "Lead", "TextRank"] + \
               [lab(s) for s in ABSTRACTIVE]
        ct = compact_table(rt, levels)
        ct = ct[[c for c in cols if c in ct.columns]]
        ct.insert(0, "Семейство", key)
        comp_test.append(ct)
    save("A_slices_test", f"Все срезы, только test ({ntest} док.), приложение",
         pd.concat(comp_test, ignore_index=True), csv_df=pd.concat(long_test, ignore_index=True),
         note=f"Те же границы срезов, что и для {ntot} документов. * — n < 10.")
    eff = pd.DataFrame(effects).sort_values("ε² HierExt R2", ascending=False)
    save("H1_effect_ranking", "Ранжирование срезов по величине эффекта на HierExt R2, потолок и разрыв",
         eff, nd=3, note="ε² = H/(n−1) из критерия Краскела–Уоллиса; размах — разница средних R2 "
                         "между лучшим и худшим уровнем среза (пункты ×100). «Мин. n уровня» < 10 — "
                         "оценка ненадёжна.")
    KEY["H1"] = eff.set_index("Срез").to_dict(orient="index")
    cnt = []
    for fam in fams:
        key, title, lab_, levels, cont = fam
        for lev in levels:
            m = lab_ == lev
            cnt.append({"Срез": key, "Уровень": lev, f"n ({ntot})": int(m.sum()),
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
        "перевод": (D.origin == "translated").astype(float),
        "дореформ., нормализована в v6": (D.normalized & D.rv_heavy_normalization).astype(float),
        "глава/раздел": D.section.astype(float),
        "доля диалога": D.dialogue_share, "log10(1+имён)": np.log10(1 + D.n_names3),
        "1-е лицо (review)": D.rv_first_person_narration.astype(float),
        "эталон-очерк (review)": D.rv_critical_essay_reference.astype(float)})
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
    save("H2_ols", f"Множественная регрессия (МНК, робастные SE HC1) по {len(D)} документам", tab, nd=2,
         note="R² моделей: " + "; ".join(f"{k} — {v[1]:.2f}" for k, v in res.items()) +
              f". n = {res['HierExt R2'][2]}. Флаги review.csv «низкое сходство» и «пересказ > 0,5 оригинала» "
              "в модель не входят: первый определён через сходство пары (почти зависимая переменная), "
              "второй коллинеарен сжатию.")
    corr = X.corr(method="spearman")
    KEY["predictor_spearman_len_names"] = float(corr.loc["log10 слов источника", "log10(1+имён)"])
    KEY["predictor_spearman_len_compr"] = float(corr.loc["log10 слов источника", "log10 сжатия (ref/src)"])


def fig_length(D, WM):
    r2 = WM["rouge2_lemma_f"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    for s in [x for x in ("oracle", "hierext", "textrank", "lead") if x in SYS_ORDER] + ABSTRACTIVE:
        y = r2.reindex(D.index)[s]
        ax.scatter(D.log_src, y, s=7, alpha=0.25, color=col(s))
        bins = pd.cut(D.src_words, LEN_EDGES, labels=LEN_LABELS)
        g = pd.DataFrame({"x": D.log_src, "y": y, "b": bins}).groupby("b", observed=True).mean()
        ax.plot(g.x, g.y, "-o", color=col(s), label=lab(s))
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
    sel = [f for f in fams if f[0] in ("A1b_length_bins", "A2_compression_quartiles", "A3_scope",
                                       "A5_translated", "A6b_normalization_kind", "A7a_names_tertiles",
                                       "A8_first_person", "A9_essay_reference")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    r2 = WM["rouge2_lemma_f"]
    show = ["hierext", "oracle", "lead"] + ABSTRACTIVE[:2]
    w = 0.8 / len(show)
    for ax, fam in zip(axes.ravel(), sel):
        key, title, lab_, levels, cont = fam
        x = np.arange(len(levels))
        for j, s in enumerate(show):
            m = [r2.reindex(D.index[lab_ == lev])[s].mean() for lev in levels]
            ax.bar(x + (j - (len(show) - 1) / 2) * w, m, w, color=col(s), label=lab(s))
        ax.set_xticks(x)
        ax.set_xticklabels([textwrap.fill(l.split(":")[0] if ":" in l else l, 14) + f"\n(n={int((lab_ == l).sum())})"
                            for l in levels], fontsize=7)
        ax.set_title(title if len(title) < 60 else title[:57] + "…", fontsize=8)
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


def unreach_category(df):
    return pd.Series(np.select(
        [df.meta == 1, df.any_rec >= ANY_REC_SCATTERED, df.lex_cov >= LEX_COV_PARAPHRASE],
        ["мета-высказывание о тексте", "биграммы есть, но рассеяны по источнику",
         "слова есть, сочетания другие (перефраз)"], "новая лексика (обобщение, интерпретация)"),
        index=df.index)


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
            "Медиана доли недостижимых в документе, %": 100 * D.unreach_share.median(),
            "Среднее доли недостижимых по документам, %": 100 * D.unreach_share.mean(),
            "Медиана recall по всему источнику (any)": RR.any_rec.median(),
            "Медиана лексического покрытия": RR.lex_cov.median()}
    save("B1_bestmatch_distribution", "Лучшее совпадение предложения эталона с одним предложением источника",
         pd.DataFrame([dist]),
         note="Лемматизированный ROUGE-2 по типам биграмм внутри предложения (без повторов); "
              "recall = доля биграмм предложения эталона, найденных в одном предложении источника. "
              "Recall по всему источнику — доля биграмм, найденных где угодно в источнике. "
              "Лексическое покрытие — доля лемм предложения эталона, встречающихся в источнике. "
              "Без ограничения числа предложений источника.")
    KEY["B1"] = {k: float(v) for k, v in dist.items()}
    rows = []
    for fam in fams:
        key, title, lab_, levels, cont = fam
        for lev in levels:
            ids = D.index[lab_ == lev]
            sub = RR[RR.id.isin(ids)]
            rows.append({"Срез": key, "Уровень": lev + nmark(len(ids)), "n док.": len(ids),
                         "Недостижимые, % (среднее по док.)": 100 * D.unreach_share.reindex(ids).mean(),
                         "Недостижимые, % (по всем предл.)": 100 * (sub.best_rec < UNREACH).mean(),
                         "Медиана лучшего recall": sub.best_rec.median(),
                         "Oracle R2": r2.reindex(ids)["oracle"].mean(),
                         "HierExt R2": r2.reindex(ids)["hierext"].mean()})
    b2 = pd.DataFrame(rows)
    save("B2_unreachable_by_slice", "Доля недостижимых для экстракции предложений эталона по срезам", b2)
    KEY["B2"] = {f"{r['Срез']}|{r['Уровень']}": r["Недостижимые, % (среднее по док.)"] for _, r in b2.iterrows()}
    tests = {}
    for fam in fams:
        key, title, lab_, levels, cont = fam
        tests[key] = kw([D.unreach_share[lab_ == lev].values for lev in levels])
    KEY["B2_tests"] = tests
    rho_o = spear(D.unreach_share, r2.reindex(D.index)["oracle"])
    rho_h = spear(D.unreach_share, r2.reindex(D.index)["hierext"])
    rho_l = spear(D.unreach_share, D.log_src)
    KEY["B_rho_unreach_oracle"] = rho_o; KEY["B_rho_unreach_hierext"] = rho_h; KEY["B_rho_unreach_len"] = rho_l
    prof = []
    prof.append(dict(Группа="Эталон: достижимые (recall ≥ 0.1)",
                     **sent_profile(RR[RR.best_rec >= UNREACH], "pos_block")))
    prof.append(dict(Группа="Эталон: недостижимые (recall < 0.1)",
                     **sent_profile(RR[RR.best_rec < UNREACH], "pos_block")))
    prof.append(dict(Группа="Эталон: все", **sent_profile(RR, "pos_block")))
    for s in ("hierext", "oracle", "lead", "textrank", "lexrank", "source"):
        sub = SR[SR.sys == s]
        if len(sub):
            prof.append(dict(Группа=f"Выбор {lab(s)}" if s != "source" else lab(s), **sent_profile(sub, "pos")))
    prof = pd.DataFrame(prof)
    save("B3_sentence_profiles", "Профиль предложений: эталон (достижимые/недостижимые) vs выбранные системами",
         prof, note="Глаголы — личные формы (pymorphy3 POS=VERB, первый разбор); «наст.+буд.» включает формы "
                    "совершенного вида на -ет/-ит (исторический презенс пересказа). 1/2 лицо — личный глагол "
                    "или местоимение 1/2 лица. Событийное предложение — есть личный глагол кроме "
                    "быть/являться/иметься/казаться/мочь/хотеть/стать/оказаться. Диалог — предложение "
                    "начинается с тире/кавычки или содержит «: —», «: «», «» —». Позиция эталона — по "
                    "блочному выравниванию (100 блоков). Выбор систем: многосидовые — сид 42, остальные seed0; "
                    "источник — до 300 случайных предложений на документ.")
    KEY["B3"] = prof.set_index("Группа").to_dict(orient="index")
    gain = RR.best_rec3 - RR.best_rec
    multi = (RR.best_rec < 0.2) & (RR.best_rec3 >= 0.3)
    KEY["B_multi"] = {"median_gain_3win": float(gain.median()), "mean_gain_3win": float(gain.mean()),
                      "share_multi_pct": float(100 * multi.mean()),
                      "share_unreach_single_reach3_pct": float(100 * ((RR.best_rec < UNREACH) &
                                                                     (RR.best_rec3 >= UNREACH)).sum() /
                                                               max(1, (RR.best_rec < UNREACH).sum()))}
    # B6: what the unreachable sentences are made of
    U = RR[RR.best_rec < UNREACH].copy()
    A = RR[RR.best_rec >= UNREACH].copy()
    U["cat"] = unreach_category(U); A["cat"] = unreach_category(A)
    rows = []
    for c in ["мета-высказывание о тексте", "биграммы есть, но рассеяны по источнику",
              "слова есть, сочетания другие (перефраз)", "новая лексика (обобщение, интерпретация)"]:
        u = U[U.cat == c]
        rows.append({"Категория": c, "n недостижимых": len(u),
                     "% недостижимых": 100 * len(u) / max(1, len(U)),
                     "% всех предл. эталона": 100 * len(u) / max(1, len(RR)),
                     "Та же категория среди достижимых, %": 100 * (A.cat == c).mean(),
                     "Слов": u.words.mean(), "Имён на предл.": u.names.mean(),
                     "Recall по всему источнику (медиана)": u.any_rec.median(),
                     "Лексич. покрытие (медиана)": u.lex_cov.median()})
    b6 = pd.DataFrame(rows)
    save("B6_unreachable_composition", "Из чего состоят недостижимые предложения эталона", b6,
         note=f"Категории проверяются по порядку. Мета-высказывание — в предложении есть лемма из списка "
              f"{', '.join(sorted(META_LEMMAS))}. «Рассеяны» — ≥ {ANY_REC_SCATTERED:.0%} биграмм предложения "
              f"есть где-то в источнике, но не в одном предложении. «Перефраз» — биграмм меньше, но "
              f"≥ {LEX_COV_PARAPHRASE:.0%} лемм предложения есть в словаре источника. Остальное — «новая лексика».")
    KEY["B6"] = b6.set_index("Категория").to_dict(orient="index")
    # B6b: which documents the unreachable sentences come from
    rows = []
    flags = [("перевод", D.origin == "translated"), ("нормализован в v6", D.normalized),
             ("1-е лицо (review)", D.rv_first_person_narration),
             ("эталон-очерк (review)", D.rv_critical_essay_reference),
             ("низкое сходство (review)", D.rv_low_similarity),
             ("пересказ > 0,5 оригинала (review)", D.rv_summary_source_ratio_high),
             ("> 30k слов", D.src_words > 30000), ("глава / раздел", D.section)]
    for nm, fl in flags:
        ids = set(D.index[fl])
        su = U.id.isin(ids).mean(); sa = RR.id.isin(ids).mean()
        rows.append({"Документы": nm, "n док.": len(ids), "Доля всех предл. эталона, %": 100 * sa,
                     "Доля недостижимых предл., %": 100 * su,
                     "Перепредставленность (×)": su / sa if sa else float("nan"),
                     "Недостижимые внутри группы, %": 100 * (RR[RR.id.isin(ids)].best_rec < UNREACH).mean()})
    save("B6b_unreachable_by_doc_group", "Откуда берутся недостижимые предложения: группы документов",
         pd.DataFrame(rows), note="Группы пересекаются. Перепредставленность = доля недостижимых / доля "
                                  "всех предложений эталона; > 1 — группа даёт больше недостижимых, чем "
                                  "предложений.")
    KEY["B6b"] = pd.DataFrame(rows).set_index("Документы").to_dict(orient="index")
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
    c = np.where(D.normalized, "#d62728", np.where(D.rv_first_person_narration, "#ff7f0e", "#1f77b4"))
    ax.scatter(D.log_src, 100 * D.unreach_share, s=9, alpha=0.6, c=c)
    g = pd.DataFrame({"x": D.log_src, "y": 100 * D.unreach_share, "b": D.len_bin}).groupby("b").mean().reindex(LEN_LABELS)
    ax.plot(g.x, g.y, "-ko", label="среднее по интервалу")
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("недостижимые предложения эталона, %")
    ax.set_title("Красные — нормализованы в v6, оранжевые — 1-е лицо, синие — прочие", fontsize=9)
    ax.legend(fontsize=8)
    savefig(fig, "fig_unreachable.png")


def analysis_B5(D, SR, WM):
    """Narrator person: the corpus proxy of v5 and the review.csv flag of v6."""
    r2 = WM["rouge2_lemma_f"].reindex(D.index)
    src = SR[SR.sys == "source"]
    D["src_p12_share"] = (src.p12 > 0).groupby(src.id).mean().reindex(D.index)
    r_u = spear(D.src_p12_share, D.unreach_share)
    r_h = spear(D.src_p12_share, r2["hierext"])
    r_o = spear(D.src_p12_share, r2["oracle"])
    rows = []
    fl = D.rv_first_person_narration
    for nm, m in (("нет флага", ~fl), ("first_person_narration", fl)):
        rows.append({"Группа": nm + nmark(int(m.sum())), "n док.": int(m.sum()),
                     "Недостижимые, %": 100 * D.unreach_share[m].mean(),
                     "Oracle R2": r2["oracle"][m].mean(), "HierExt R2": r2["hierext"][m].mean(),
                     "Разрыв": (r2["oracle"] - r2["hierext"])[m].mean(),
                     "Доля предл. источника с 1/2 лицом": D.src_p12_share[m].mean(),
                     "Медиана слов источника": D.src_words[m].median(),
                     "Перевод, %": 100 * (D.origin[m] == "translated").mean()})
    lab_, lv, ed = quant_labels(D.src_p12_share, 3, lambda v: f"{v:.2f}", "T")
    for l in lv:
        m = lab_ == l
        rows.append({"Группа": "доля 1/2 лица " + l, "n док.": int(m.sum()),
                     "Недостижимые, %": 100 * D.unreach_share[m].mean(),
                     "Oracle R2": r2["oracle"][m].mean(), "HierExt R2": r2["hierext"][m].mean(),
                     "Разрыв": (r2["oracle"] - r2["hierext"])[m].mean(),
                     "Доля предл. источника с 1/2 лицом": D.src_p12_share[m].mean(),
                     "Медиана слов источника": D.src_words[m].median(),
                     "Перевод, %": 100 * (D.origin[m] == "translated").mean()})
    p_u = kw([D.unreach_share[fl].values, D.unreach_share[~fl].values])[1]
    p_o = kw([r2["oracle"][fl].values, r2["oracle"][~fl].values])[1]
    # within-length-bin comparison (first-person docs are longer)
    strat = []
    for lb in LEN_LABELS:
        m = D.len_bin == lb
        a, b = D.unreach_share[m & fl], D.unreach_share[m & ~fl]
        if len(a) >= 3 and len(b) >= 3:
            strat.append(100 * (a.mean() - b.mean()))
    save("B5_narrator_person", "Лицо повествования источника и достижимость эталона", pd.DataFrame(rows),
         note=f"Флаг first_person_narration из review.csv v6 (> 30 % повествовательных предложений с 1-м лицом, "
              f"реплики не считаются). Флаг vs без флага: недостижимые p = {fp(p_u)}, Oracle R2 p = {fp(p_o)} "
              f"(Краскел–Уоллис). Разница недостижимых внутри интервалов длины (≥ 3 док. в каждой группе): "
              f"{', '.join(f'{x:+.1f}' for x in strat)} п. п. Прокси v5 (доля случайных предложений источника "
              f"с 1/2 лицом, включает реплики): vs недостижимые ρ = {r_u[0]:.2f} (p = {fp(r_u[1])}); "
              f"vs Oracle R2 ρ = {r_o[0]:.2f} (p = {fp(r_o[1])}); vs HierExt R2 ρ = {r_h[0]:.2f} (p = {fp(r_h[1])}).")
    KEY["B5"] = {"rho_unreach": r_u, "rho_oracle": r_o, "rho_hierext": r_h, "p_unreach_flag": p_u,
                 "p_oracle_flag": p_o, "within_len_diff_pp": strat,
                 "flag": {r["Группа"]: {k: r[k] for k in ("n док.", "Недостижимые, %", "Oracle R2", "HierExt R2")}
                          for r in rows[:2]}}


# =========================================================================== C: positions
def positions_of(s, preds, D, ids=None):
    P, Wt = [], []
    seeds = SEEDS_OF.get(s, ())
    ns = max(1, len(seeds))
    for (ss, sp, sd), pr in preds.items():
        if ss != s:
            continue
        for i, r in pr.items():
            if ids is not None and i not in ids:
                continue
            idx = r.get("sentence_indices") or []
            n = D.n_sents.get(i, 0)
            if not idx or n < 2:
                continue
            P.extend(np.asarray(idx) / (n - 1)); Wt.extend([1.0 / (len(idx) * ns)] * len(idx))
    return np.asarray(P), np.asarray(Wt)


def analysis_C(D, RR, preds, WM, extra):
    systems = [s for s in ("oracle", "hierext", "textrank", "lexrank", "lead", "random") if s in SYS_ORDER]
    pos, wts = {}, {}
    for s in systems:
        pos[s], wts[s] = positions_of(s, preds, D)
    ref = RR[RR.pos_block.notna()]
    pos["reference"] = ref.pos_block.values
    wts["reference"] = (1.0 / ref.groupby("id").id.transform("size")).values
    rows = []
    for s in systems + ["reference"]:
        p, w = pos[s], wts[s]
        row = {"Система": lab(s), "Средняя позиция": np.average(p, weights=w),
               "В первых 10 %, %": 100 * np.average(p < 0.1, weights=w),
               "В последних 10 %, %": 100 * np.average(p >= 0.9, weights=w),
               "Во второй половине, %": 100 * np.average(p >= 0.5, weights=w),
               "W1 до Oracle": stats.wasserstein_distance(p, pos["oracle"], w, wts["oracle"])}
        if s in WM["rouge2_lemma_f"].columns:
            row["tail10_indices (metrics)"] = WM["tail10_indices"][s].mean() if s in WM["tail10_indices"] else float("nan")
            row["Resolution leakage"] = WM["resolution_leakage"][s].mean()
            row["R2"] = WM["rouge2_lemma_f"][s].mean()
        rows.append(row)
    tab = pd.DataFrame(rows)
    save("C1_positions", f"Позиции выбранных предложений (доля длины источника), {len(D)} док.", tab,
         note="Каждый документ имеет общий вес 1 (для многосидовых систем — поровну между сидами). "
              "Эталон — позиция блока, с которым выровнено предложение эталона (100 блоков). "
              "W1 — расстояние Вассерштейна до распределения Oracle.")
    KEY["C1"] = tab.set_index("Система").to_dict(orient="index")
    rows = []
    for lb in LEN_LABELS:
        ids = set(D.index[D.len_bin == lb])
        for s in [x for x in ("oracle", "hierext", "lead") if x in systems] + ["reference"]:
            if s == "reference":
                sub = ref[ref.id.isin(ids)]
                p = sub.pos_block.values
                w = (1.0 / sub.groupby("id").id.transform("size")).values
            else:
                p, w = positions_of(s, preds, D, ids)
            rows.append({"Длина": lb, "Система": lab(s), "Средняя позиция": np.average(p, weights=w),
                         "Первые 10 %, %": 100 * np.average(p < 0.1, weights=w),
                         "Последние 10 %, %": 100 * np.average(p >= 0.9, weights=w)})
    save("C2_positions_by_length", "Позиции выбора по интервалам длины источника", pd.DataFrame(rows))
    KEY["C2"] = {f"{r['Длина']}|{r['Система']}": r["Последние 10 %, %"] for r in rows}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(0, 1, 21)
    for s in [x for x in ("oracle", "hierext", "textrank", "lexrank", "lead") if x in systems] + ["reference"]:
        h, _ = np.histogram(np.clip(pos[s], 0, 1), bins=bins, weights=wts[s])
        h = h / h.sum()
        ax.stairs(h, bins, color=col(s), lw=2.2 if s in ("oracle", "reference") else 1.4,
                  ls="--" if s == "reference" else "-", label=lab(s))
    ax.set_yscale("log"); ax.set_xlabel("позиция в источнике (доля длины)")
    ax.set_ylabel("доля выбранных предложений (log)")
    ax.set_title("Откуда берётся содержание: системы vs Oracle и эталон"); ax.legend(fontsize=8)
    savefig(fig, "fig_positions.png")
    rows = []
    for i in D.index[D.n_chapters >= 3]:
        hi = np.asarray(extra[i]["heading_idx"])
        nch = D.n_chapters[i]
        row = {"id": i, "ref": D.ref_chapters_touched[i]}
        for s in [x for x in ("oracle", "hierext", "lead", "textrank") if x in systems]:
            vals = []
            for (ss, sp, sd), pr in preds.items():
                if ss == s and i in pr and pr[i].get("sentence_indices"):
                    ch = np.searchsorted(hi, np.asarray(pr[i]["sentence_indices"]), side="right")
                    vals.append(len(set(ch.tolist())) / nch)
            row[s] = np.mean(vals) if vals else float("nan")
        rows.append(row)
    ch = pd.DataFrame(rows)
    KEY["chapters_touched"] = {k: float(ch[k].median()) for k in ch.columns if k != "id"}
    KEY["chapters_touched_n"] = len(ch)
    return ch


# =========================================================================== D: characters
def analysis_D(D, NR):
    systems = [s for s in ("oracle", "hierext", "lead", "textrank", "lexrank") + tuple(ABSTRACTIVE)
               if "hit_" + s in NR]
    ins = NR[NR.in_src == 1].copy()
    KEY["D_ref_names_total"] = len(NR)
    KEY["D_ref_names_in_src_pct"] = float(100 * NR.in_src.mean())
    KEY["D_ref_names_in_src_first_half_pct"] = float(100 * ins.in_src_first_half.mean())
    rows = [{"Система": lab(s), "Пропуск имён эталона (по именам), %": 100 * (1 - ins["hit_" + s]).mean(),
             "Пропуск (среднее по док.), %": 100 * (1 - ins.groupby("id")["hit_" + s].mean()).mean()}
            for s in systems]
    save("D1_name_miss", "Пропуск имён эталона, присутствующих в источнике", pd.DataFrame(rows),
         note=f"Имена эталона — metrics.proper_names; присутствие — строгое правило NameMatcher. "
              f"Имён эталона всего {len(NR)}, из них в источнике {int(NR.in_src.sum())} "
              f"({100 * NR.in_src.mean():.1f} %); отсутствующие в источнике не учитываются. "
              f"Многосидовые системы: доля сидов, нашедших имя. Из имён, найденных в источнике, "
              f"{100 * ins.in_src_first_half.mean():.1f} % встречаются уже в первой половине источника.")
    KEY["D1"] = {r["Система"]: r["Пропуск имён эталона (по именам), %"] for r in rows}
    fb = pd.cut(ins.src_freq, [0, 1, 5, 20, 100, np.inf], labels=["1", "2–5", "6–20", "21–100", ">100"])
    rows = []
    for b in ["1", "2–5", "6–20", "21–100", ">100"]:
        sub = ins[fb == b]
        row = {"Частота имени в источнике": b, "n имён": len(sub)}
        for s in systems:
            row[lab(s)] = 100 * (1 - sub["hit_" + s]).mean()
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
            row[lab(s)] = 100 * (1 - sub["hit_" + s]).mean()
        rows.append(row)
    save("D3_name_miss_by_rank", "Пропуск имён эталона по рангу частоты в источнике, %", pd.DataFrame(rows))
    KEY["D3"] = pd.DataFrame(rows).set_index("Ранг имени по частоте в источнике").to_dict(orient="index")
    doc = ins.groupby("id").agg(n=("name", "size"), **{s: ("hit_" + s, "mean") for s in systems})
    for s in systems:
        doc[s] = 100 * (1 - doc[s])
    doc = doc.join(D[["log_src", "len_bin", "n_names3"]])
    lab_, lv, ed = quant_labels(doc.n, 3, lambda v: f"{v:.0f}", "T")
    rows = []
    for nm, labs, levels in (("Имён в эталоне (терцили)", lab_, lv), ("Длина источника", doc.len_bin, LEN_LABELS)):
        for l in levels:
            sub = doc[labs == l]
            row = {"Разрез": nm, "Уровень": l + nmark(len(sub)), "n док.": len(sub)}
            for s in systems:
                row[lab(s)] = sub[s].mean()
            rows.append(row)
    tests = []
    for s in systems:
        r1 = spear(doc.n, doc[s]); r2_ = spear(doc.log_src, doc[s])
        tests.append(f"{lab(s)}: ρ(число имён) = {r1[0]:.2f} (p = {fp(r1[1])}), ρ(log длины) = {r2_[0]:.2f} (p = {fp(r2_[1])})")
        KEY[f"D_rho_{s}"] = {"names": r1, "len": r2_}
    save("D4_name_miss_by_doc", "Пропуск имён эталона (% на документ) по числу имён и длине", pd.DataFrame(rows),
         note="Спирмен по документам: " + "; ".join(tests) + ".")
    KEY["D4"] = {r["Разрез"] + "|" + r["Уровень"]: {s: r.get(lab(s)) for s in systems} for r in rows}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(tabf))
    for s in systems:
        ax.plot(x, tabf[lab(s)], "-o", color=col(s), label=lab(s))
    ax.set_xticks(x); ax.set_xticklabels(tabf["Частота имени в источнике"])
    ax.set_xlabel("сколько раз имя встречается в источнике"); ax.set_ylabel("пропущено системой, %")
    ax.set_title("Чем реже имя в источнике, тем чаще его теряют"); ax.legend(fontsize=8)
    savefig(fig, "fig_name_miss.png")


# =========================================================================== E: length budget
def analysis_E(D, WM):
    rows = []
    for s in SYS_ORDER:
        v = WM["len_ratio"][s].dropna()
        rows.append({"Система": lab(s), "Медиана len_ratio": v.median(), "Q1": v.quantile(.25),
                     "Q3": v.quantile(.75), "Доля > 1.5, %": 100 * (v > 1.5).mean(),
                     "Доля < 0.67, %": 100 * (v < 2 / 3).mean(), "Слов (среднее)": WM["words"][s].mean()})
    save("E1_len_ratio", "Длина выхода / длина эталона по системам", pd.DataFrame(rows))
    KEY["E1"] = pd.DataFrame(rows).set_index("Система").to_dict(orient="index")
    rows = []
    esys = [s for s in ("hierext", "lead", "oracle", "oracle_reflen") if s in SYS_ORDER] + ABSTRACTIVE
    for lb in REF_LABELS:
        ids = D.index[D.ref_bin == lb]
        for s in esys:
            rows.append({"Слов в эталоне": lb, "n": len(ids), "Система": lab(s),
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
    for ax, c in zip(axes, ("R2 P", "R2 R", "len_ratio (медиана)")):
        for s in [y for y in ("hierext", "lead", "oracle_reflen") if y in SYS_ORDER] + ABSTRACTIVE:
            ax.plot(x, tab[tab["Система"] == lab(s)][c].values, "-o", color=col(s), label=lab(s))
        ax.set_xticks(x); ax.set_xticklabels(REF_LABELS); ax.set_xlabel("слов в эталоне"); ax.set_title(c)
    axes[2].axhline(1, color="k", lw=0.8, ls="--")
    axes[0].legend(fontsize=8)
    savefig(fig, "fig_length_budget.png")


# =========================================================================== F: abstractive (ruT5 SummN)
SKIP_TOKEN = "[пропуск]"


def analysis_F_generic(D, WM, preds, exs):
    """Failure overview for every abstractive system (all seeds pooled per document)."""
    refs = {ex.id: ex.summary for sp in HELDOUT for ex in exs[sp]}
    rows = []
    for s in ABSTRACTIVE:
        R = []
        for (ss, sp, sd), pr in preds.items():
            if ss != s:
                continue
            for i, r in pr.items():
                ws = data.words(r["summary"])
                R.append({"id": i, "seed": sd, "words": len(ws), "rep2": rep_n(ws, 2), "lrep": local_rep(ws),
                          "open4": " ".join(ws[:4])})
        R = pd.DataFrame(R)
        if not len(R):
            continue
        top = R.open4.value_counts()
        rows.append({"Система": lab(s), "Сидов": len(SEEDS_OF[s]), "Выходов": len(R),
                     "R2": WM["rouge2_lemma_f"][s].mean(),
                     "BERTScore F1": WM["bertscore_f"][s].mean() if "bertscore_f" in WM else float("nan"),
                     "Выход < 50 слов, %": 100 * (R.words < 50).mean(), "Пустой выход, %": 100 * (R.words == 0).mean(),
                     "Повтор биграмм, %": 100 * R.rep2.mean(), "Локальный повтор, %": 100 * R.lrep.mean(),
                     "Самое частое начало": top.index[0], "Его доля, %": 100 * top.iloc[0] / len(R),
                     "Чужие имена (strict), %": WM["absent_strict_share"][s].mean(),
                     "≥1 чужое имя, % док.": WM["absent_strict_any"][s].mean(),
                     "Покрытие персонажей (char_coverage)": WM["char_coverage"][s].mean()})
    if rows:
        save("F6_abstractive_overview", "Абстрактивные системы: обзор сбоев (все сиды)", pd.DataFrame(rows),
             note="Метрики документа усреднены по сидам; повторы и начала — по всем выходам всех сидов.")
        KEY["F6"] = pd.DataFrame(rows).set_index("Система").to_dict(orient="index")


def analysis_F(D, WM, per, preds, stage1, exs):
    if "rut5" not in SYS_ORDER:
        ISSUES.append("abs_rut5_summn не анализируется (нет полных метрик): анализ F пропущен")
        return None
    seeds = list(SEEDS_OF["rut5"])
    s1stats = {}
    for sp in ("train", "validation"):
        p = ROOT / "cache" / "seq2seq" / "ai-forever__ruT5-base" / f"stage1_{sp}_c1000_thr0.4_skip0.1_stats.json"
        if p.exists():
            s1stats[sp] = json.loads(p.read_text(encoding="utf-8"))
        else:
            ISSUES.append(f"нет {p.relative_to(ROOT)}")
    refs = {ex.id: ex.summary for sp in HELDOUT for ex in exs[sp]}
    hs = sent_seed("hierext")
    refstat = {}
    for sp in HELDOUT:
        ph = preds.get(("hierext", sp, hs), {})
        for i, txt in ((ex.id, ex.summary) for ex in exs[sp]):
            wr = data.words(refs[i])
            wh = data.words(ph[i]["summary"]) if i in ph else []
            refstat[i] = {"rep4_ref": rep4(wr), "rep2_ref": rep_n(wr, 2), "lrep_ref": local_rep(wr),
                          "open4_ref": " ".join(wr[:4]),
                          "rep4_hierext": rep4(wh) if wh else float("nan"),
                          "rep2_hierext": rep_n(wh, 2) if wh else float("nan"),
                          "lrep_hierext": local_rep(wh) if wh else float("nan")}
    PS = per[per.sys == "rut5"].set_index(["id", "seed"])
    rows, cws = [], {}
    for sd in seeds:
        for sp in HELDOUT:
            p2 = preds.get(("rut5", sp, sd), {})
            s1d = stage1.get((sp, sd), {})
            for i, r in p2.items():
                ws = data.words(r["summary"])
                meta = r.get("meta", {}) or {}
                row = {"id": i, "split": sp, "seed": sd, "words": len(ws), "rep4": rep4(ws),
                       "rep2": rep_n(ws, 2), "lrep": local_rep(ws), "open4": " ".join(ws[:4]),
                       "s2_in_tokens": meta.get("n_src_tokens"), "s2_truncated": bool(meta.get("truncated"))}
                s1 = s1d.get(i)
                if s1:
                    m = s1["meta"]
                    co = m.get("chunk_outputs") or []
                    skip = [c.strip() == SKIP_TOKEN for c in co]
                    empty = [c.strip() == "" for c in co]
                    cw = [0 if (sk or em) else len(c.split()) for c, sk, em in zip(co, skip, empty)]
                    nch = m.get("n_chunks") or len(co)
                    row.update({"n_chunks": nch, "n_skip": int(sum(skip)), "n_empty": int(sum(empty)),
                                "skip_rate": sum(skip) / max(1, nch), "empty_rate": sum(empty) / max(1, nch),
                                "all_skip": int(sum(skip) + sum(empty) == nch and nch > 0),
                                "s1_src_tokens": m.get("n_src_tokens"), "s1_words": sum(cw)})
                    cws[(i, sd)] = cw
                for k, c in (("R2", "rouge2_lemma_f"), ("BS", "bertscore_f"), ("absent_share", "absent_strict_share"),
                             ("absent_any", "absent_strict_any"), ("names_n", "names_n"), ("novel4", "novel4"),
                             ("char_cov", "char_coverage")):
                    row[k] = PS[c].get((i, sd), np.nan) if c in PS.columns else np.nan
                row.update(refstat.get(i, {}))
                rows.append(row)
    F = pd.DataFrame(rows)
    # tokens per stage-1 word, per seed, calibrated on untruncated documents
    tpw = {}
    for sd in seeds:
        sub = F[(F.seed == sd) & (~F.s2_truncated) & (F.s1_words > 0)]
        tpw[sd] = float((sub.s2_in_tokens / sub.s1_words).median()) if len(sub) else 1.6
    KEY["F_tokens_per_word_stage1"] = tpw
    reach = []
    for _, r in F.iterrows():
        cw = cws.get((r.id, r.seed), [])
        if r.get("all_skip") == 1:
            reach.append(np.nan)            # empty stage-2 input: nothing of the source is visible
            continue
        if not r.s2_truncated or not cw:
            reach.append(1.0)
            continue
        c = np.cumsum(cw)
        k = int(np.searchsorted(c, 1024 / tpw[r.seed]))
        reach.append(min(1.0, (k + 1) / len(cw)))
    F["reach"] = reach
    F = F.merge(D[["src_words", "log_src", "len_bin", "title"]], left_on="id", right_index=True, how="left")
    F.to_csv(OUT / "F0_rut5_per_doc.csv", index=False, encoding="utf-8")

    # F1: overview by seed
    def over(sub):
        top = sub.open4.value_counts()
        return {"Документов": len(sub), "R2": sub.R2.mean(), "BERTScore F1": sub.BS.mean(),
                "Выход < 50 слов, %": 100 * (sub.words < 50).mean(), "Пустой выход, %": 100 * (sub.words == 0).mean(),
                "Слов (среднее)": sub.words.mean(),
                "Повтор 4-грамм, %": 100 * sub.rep4.mean(), "Повтор биграмм, %": 100 * sub.rep2.mean(),
                "Локальный повтор слова (окно 10), %": 100 * sub.lrep.mean(),
                "Самое частое начало (4 слова)": top.index[0], "Его доля, % выходов": 100 * top.iloc[0] / len(sub),
                "Чужие имена (strict), % (среднее по док. с именами)": sub.absent_share.mean(),
                "≥1 чужое имя, % док.": sub.absent_any.mean(),
                "Покрытие персонажей эталона, %": sub.char_cov.mean(),
                "Этап 1: чанков [пропуск], % (среднее по док.)": 100 * sub.skip_rate.mean(),
                "Этап 1: пустых чанков, % (среднее по док.)": 100 * sub.empty_rate.mean(),
                "Этап 1: все чанки пропущены (вход этапа 2 пуст), % док.": 100 * sub.all_skip.mean(),
                "Вход этапа 2 обрезан, % док.": 100 * sub.s2_truncated.mean(),
                "Этап 2 видит источник до (медиана доли)": sub.reach.median(),
                "Этап 2 видит до, среди обрезанных (медиана)": sub.reach[sub.s2_truncated].median()}
    ov = {f"сид {sd}": over(F[F.seed == sd]) for sd in seeds}
    ov["все сиды"] = over(F)
    ov["все сиды"]["Его доля, % выходов"] = float(np.mean([ov[f"сид {sd}"]["Его доля, % выходов"] for sd in seeds]))
    ov["все сиды"]["Самое частое начало (4 слова)"] = "(у каждого сида своё)"
    ref1 = {"Документов": len(refstat), "Повтор 4-грамм, %": 100 * np.nanmean([v["rep4_ref"] for v in refstat.values()]),
            "Повтор биграмм, %": 100 * np.nanmean([v["rep2_ref"] for v in refstat.values()]),
            "Локальный повтор слова (окно 10), %": 100 * np.nanmean([v["lrep_ref"] for v in refstat.values()])}
    topref = pd.Series([v["open4_ref"] for v in refstat.values()]).value_counts()
    ref1["Самое частое начало (4 слова)"] = topref.index[0]
    ref1["Его доля, % выходов"] = 100 * topref.iloc[0] / len(refstat)
    hier1 = {"Повтор 4-грамм, %": 100 * np.nanmean([v["rep4_hierext"] for v in refstat.values()]),
             "Повтор биграмм, %": 100 * np.nanmean([v["rep2_hierext"] for v in refstat.values()]),
             "Локальный повтор слова (окно 10), %": 100 * np.nanmean([v["lrep_hierext"] for v in refstat.values()])}
    keys = list(ov["все сиды"].keys())
    tab = pd.DataFrame({"Показатель": keys, **{k: [v.get(x) for x in keys] for k, v in ov.items()},
                        "Эталон": [ref1.get(x) for x in keys], f"HierExt (сид {hs})": [hier1.get(x) for x in keys]})
    save("F1_rut5_overview", f"ruT5 SummN: типы сбоев по сидам, {len(D)} док.", tab,
         note="Повтор n-грамм = 1 − (уникальные n-граммы слов / все n-граммы) внутри текста; 4-граммы ruT5 почти "
              "не повторяются, потому что декодирование шло с no_repeat_ngram_size = 3 (по токенам). "
              "Локальный повтор — доля слов длиной ≥ 4 букв, совпадающих с одним из 10 предыдущих слов. "
              "«Этап 2 видит источник до» — доля чанков источника, чьи выходы этапа 1 попали в первые "
              "1024 токена входа этапа 2, без документов с пустым входом этапа 2 (оценка через токены ruT5 на слово этапа 1, откалибровано по "
              "необрезанным документам по meta.n_src_tokens этапа 2: " +
              ", ".join(f"сид {k} — {v:.2f}" for k, v in tpw.items()) + "). В столбце «все сиды» доля самого "
              "частого начала — среднее долей по сидам (шаблон у каждого сида свой).")
    KEY["F1"] = {k: {x: (float(y) if isinstance(y, (int, float, np.floating, np.integer)) else y)
                     for x, y in v.items()} for k, v in ov.items()}
    KEY["F1_ref"] = ref1; KEY["F1_hierext"] = hier1
    # F7: does stage 2 depend on its input at all? empty vs non-empty stage-2 input
    rows = []
    for sd in seeds + ["все"]:
        sub = F if sd == "все" else F[F.seed == sd]
        e, ne = sub[sub.all_skip == 1], sub[sub.all_skip == 0]
        top_e = e.open4.value_counts()
        rows.append({"Сид": sd, "Док. с пустым входом этапа 2": len(e), "% док.": 100 * len(e) / max(1, len(sub)),
                     "R2: пустой вход": e.R2.mean(), "R2: непустой вход": ne.R2.mean(),
                     "p (Краскел–Уоллис)": fp(kw([e.R2.values, ne.R2.values])[1]),
                     "BERTScore: пустой": e.BS.mean(), "BERTScore: непустой": ne.BS.mean(),
                     "Чужие имена, %: пустой": e.absent_share.mean(), "непустой": ne.absent_share.mean(),
                     "Слов источника (медиана): пустой": e.src_words.median(),
                     "непустой ": ne.src_words.median(),
                     "Доля самого частого начала среди пустых, %": 100 * top_e.iloc[0] / len(e) if len(e) else np.nan})
    # within length bins: is the empty-input penalty a length effect?
    strat = []
    for lb in LEN_LABELS:
        sub = F[F.len_bin == lb]
        e, ne = sub[sub.all_skip == 1].R2, sub[sub.all_skip == 0].R2
        if len(e) >= 5 and len(ne) >= 5:
            strat.append(f"{lb}: {e.mean():.2f} vs {ne.mean():.2f} (n = {len(e)}/{len(ne)})")
    save("F7_rut5_empty_input", "ruT5 SummN: этап 2 с пустым входом (все чанки этапа 1 — [пропуск])",
         pd.DataFrame(rows), note="Пустой вход: этап 1 выдал [пропуск] для каждого чанка, и этап 2 генерирует "
                                  "без содержания источника. Пустой vs непустой по интервалам длины (все сиды, "
                                  "≥ 5 док. в группе): " + "; ".join(strat) + ".")
    KEY["F7"] = {str(r["Сид"]): r for r in rows}
    # F2: by length (document means over seeds)
    Fm = F.groupby("id").agg(R2=("R2", "mean"), words=("words", "mean"), lrep=("lrep", "mean"),
                             absent_share=("absent_share", "mean"), skip_rate=("skip_rate", "mean"),
                             n_chunks=("n_chunks", "median"), trunc=("s2_truncated", "mean"),
                             reach=("reach", "mean"), R2sd=("R2", "std")).join(D[["len_bin", "log_src"]])
    rows = []
    for lb in LEN_LABELS:
        sub = Fm[Fm.len_bin == lb]
        row = {"Длина": lb, "n": len(sub), "ruT5 R2": sub.R2.mean(), "SD R2 по сидам (среднее)": sub.R2sd.mean(),
               "Слов": sub.words.mean(), "Локальный повтор, %": 100 * sub.lrep.mean(),
               "Чужие имена, %": sub.absent_share.mean(), "Пропуск чанков, %": 100 * sub.skip_rate.mean(),
               "Чанков (медиана)": sub.n_chunks.median(), "Вход этапа 2 обрезан, %": 100 * sub.trunc.mean(),
               "Этап 2 видит до (медиана)": sub.reach.median()}
        for sd in seeds:
            row[f"Обрезан, % (сид {sd})"] = 100 * F[(F.seed == sd) & (F.len_bin == lb)].s2_truncated.mean()
        rows.append(row)
    t_abs = spear(Fm.log_src, Fm.absent_share); t_skip = spear(Fm.log_src, Fm.skip_rate)
    t_rep = spear(Fm.log_src, Fm.lrep); t_reach = spear(Fm.log_src, Fm.reach)
    t_r2 = spear(Fm.log_src, Fm.R2)
    KEY["F_rho"] = {"absent_len": t_abs, "skip_len": t_skip, "rep_len": t_rep, "reach_len": t_reach, "r2_len": t_r2}
    save("F2_rut5_by_length", "ruT5 SummN по интервалам длины источника (среднее по сидам)", pd.DataFrame(rows),
         note=f"Спирмен с log длины: R2 ρ = {t_r2[0]:.2f} (p = {fp(t_r2[1])}); чужие имена ρ = {t_abs[0]:.2f} "
              f"(p = {fp(t_abs[1])}); пропуск чанков ρ = {t_skip[0]:.2f} (p = {fp(t_skip[1])}); локальный повтор "
              f"ρ = {t_rep[0]:.2f} (p = {fp(t_rep[1])}); доля источника, видимая этапу 2, ρ = {t_reach[0]:.2f} "
              f"(p = {fp(t_reach[1])}).")
    KEY["F2"] = {r["Длина"]: r for r in rows}
    # F3: [пропуск] imbalance
    imb = {}
    if "train" in s1stats:
        sm = s1stats["train"]["summary"]
        imb = {"train: чанков": sm["n_chunks"], "train: чанков с выровненным предложением": sm["n_aligned_chunks"],
               "train: доля чанков без выровненного предложения, %": 100 * (1 - sm["n_aligned_chunks"] / sm["n_chunks"]),
               "train: строк обучения": sm["n_rows"], "train: строк [пропуск]": sm["n_skip_rows"],
               "train: доля [пропуск] в обучении, %": 100 * sm["n_skip_rows"] / sm["n_rows"]}
    if "validation" in s1stats:
        g = {d_["doc_id"]: d_ for d_ in s1stats["validation"]["docs"]}
        V0 = F[(F.split == "validation") & (F.seed == seeds[0])]
        gtot = sum(g[i]["n_chunks"] for i in V0.id if i in g)
        galn = sum(g[i]["n_aligned_chunks"] for i in V0.id if i in g)
        imb["validation: доля чанков без выровненного предложения, % (по всем чанкам)"] = 100 * (1 - galn / gtot)
        for sd in seeds:
            V = F[(F.split == "validation") & (F.seed == sd)].set_index("id")
            gold = pd.Series({i: 1 - g[i]["n_aligned_chunks"] / g[i]["n_chunks"] for i in V.index
                              if i in g and g[i]["n_chunks"]})
            rho = spear(gold.reindex(V.index), V.skip_rate)
            imb[f"сид {sd}: доля [пропуск] в выходе этапа 1, % (по всем чанкам)"] = 100 * V.n_skip.sum() / V.n_chunks.sum()
            imb[f"сид {sd}: Спирмен (эталонная vs предсказанная доля по док.)"] = rho[0]
            imb[f"сид {sd}: p"] = rho[1]
            imb[f"сид {sd}: совпадает число чанков, % док."] = 100 * np.mean([i in g and g[i]["n_chunks"] == V.n_chunks[i]
                                                                               for i in V.index])
    allt = np.asarray([r["meta"].get("n_src_tokens", 0) for (sp, sd), dd in stage1.items() if sd == seeds[0]
                       for r in dd.values()], float)
    imb["held-out: доля док. > 200k токенов ruT5, %"] = 100 * float((allt > 200_000).mean()) if len(allt) else float("nan")
    imb["held-out: медиана токенов ruT5"] = float(np.median(allt)) if len(allt) else float("nan")
    save("F3_skip_imbalance", "Дисбаланс [пропуск] на этапе 1 SummN",
         pd.DataFrame([{"Показатель": k, "Значение": v} for k, v in imb.items()]))
    KEY["F3"] = {k: float(v) for k, v in imb.items()}
    # F4: qualitative examples (seed 42 if present)
    se = 42 if 42 in seeds else seeds[0]
    Fs = F[F.seed == se].set_index("id")
    ex_rows = []
    cand = Fs[Fs.words >= 50].sort_values("lrep", ascending=False)
    if len(cand):
        ex_rows.append(("повторы", cand.index[0]))
    cand = Fs[(Fs.names_n >= 5)].sort_values("absent_share", ascending=False)
    if len(cand):
        ex_rows.append(("выдуманные/искажённые имена", cand.index[0]))
    cand = Fs.sort_values(["skip_rate", "src_words"], ascending=False)
    ex_rows.append(("коллапс этапа 1 в [пропуск]", cand.index[0]))
    out = []
    for kind, i in ex_rows:
        sp = Fs.split[i]
        txt = preds[("rut5", sp, se)][i]["summary"]
        out.append({"Тип сбоя": kind, "Сид": se, "id": i, "Название": Fs.title[i], "Слов в источнике": int(Fs.src_words[i]),
                    "Локальный повтор, %": 100 * Fs.lrep[i], "Чужие имена, %": Fs.absent_share[i],
                    "Слов на выходе этапа 1": Fs.s1_words[i], "Пропуск чанков, %": 100 * Fs.skip_rate[i],
                    "ruT5 R2": Fs.R2[i], "Фрагмент (≤300 знаков)": " ".join(txt.split())[:300].replace("|", "/")})
    # seed disagreement example
    rng_ = F.groupby("id").R2.agg(lambda v: v.max() - v.min())
    i = rng_.idxmax()
    for sd in seeds:
        r = F[(F.id == i) & (F.seed == sd)].iloc[0]
        txt = preds[("rut5", r.split, sd)][i]["summary"]
        out.append({"Тип сбоя": "расхождение сидов", "Сид": sd, "id": i, "Название": r.title,
                    "Слов в источнике": int(r.src_words), "Локальный повтор, %": 100 * r.lrep,
                    "Чужие имена, %": r.absent_share, "Слов на выходе этапа 1": r.s1_words,
                    "Пропуск чанков, %": 100 * r.skip_rate, "ruT5 R2": r.R2,
                    "Фрагмент (≤300 знаков)": " ".join(txt.split())[:200].replace("|", "/")})
    save("F4_rut5_examples", "Типичные сбои ruT5 SummN: фрагменты", pd.DataFrame(out))
    # figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    ax.hist(100 * F.lrep.dropna(), bins=np.linspace(0, 40, 41), histtype="step", lw=1.6, color=COLORS["rut5"],
            label="ruT5 (все сиды)", density=True)
    ax.hist(100 * pd.Series([v["lrep_ref"] for v in refstat.values()]).dropna(), bins=np.linspace(0, 40, 41),
            histtype="step", lw=1.6, color="k", label="Эталон", density=True)
    ax.hist(100 * pd.Series([v["lrep_hierext"] for v in refstat.values()]).dropna(), bins=np.linspace(0, 40, 41),
            histtype="step", lw=1.6, color=COLORS["hierext"], label="HierExt", density=True)
    ax.set_xlabel("слова, повторяющие одно из 10 предыдущих, %"); ax.set_title("Локальные повторы")
    ax.legend(fontsize=8)
    ax = axes[1]
    for j, sd in enumerate(seeds):
        sub = F[F.seed == sd]
        ax.scatter(sub.log_src, 100 * sub.skip_rate, s=8, alpha=0.45, color=SEED_COLORS[j % 5], label=f"сид {sd}")
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("чанков с выходом [пропуск], %")
    ax.set_title("Этап 1: доля пропущенных чанков"); ax.legend(fontsize=8)
    ax = axes[2]
    for j, sd in enumerate(seeds):
        sub = F[F.seed == sd]
        ax.scatter(sub.log_src, 100 * sub.reach, s=8, alpha=0.45, color=SEED_COLORS[j % 5], label=f"сид {sd}")
    ax.set_xlabel("log10(слов в источнике)"); ax.set_ylabel("доля источника, видимая этапу 2, %")
    ax.set_title("Этап 2: обрезка входа 1024 токена"); ax.legend(fontsize=8)
    savefig(fig, "fig_rut5_failures.png")
    return F


def analysis_F5_seeds(D, per, F):
    """Seed-to-seed instability of every multi-seed system."""
    rows, pair_rows = [], []
    multi = [s for s in SYS_ORDER + [x for _, _, x in IND_SYSTEMS] if len(SEEDS_OF.get(s, ())) > 1]
    sds = {}
    for s in multi:
        P = per[per.sys == s].pivot_table(index="id", columns="seed", values="rouge2_lemma_f")
        sd_doc = P.std(axis=1, ddof=1)
        sds[s] = sd_doc
        pairs = []
        cols = list(P.columns)
        for a in range(len(cols)):
            for b in range(a + 1, len(cols)):
                rho = spear(P[cols[a]], P[cols[b]])[0]
                pairs.append(rho)
                pair_rows.append({"Система": lab(s), "Сиды": f"{cols[a]} vs {cols[b]}", "Спирмен ρ": rho,
                                  "Средняя |разница| R2": float((P[cols[a]] - P[cols[b]]).abs().mean())})
        row = {"Система": lab(s), "Сиды": " / ".join(map(str, cols)), "R2 (среднее)": float(P.values.mean()),
               "SD средних по сидам (корпус)": float(P.mean(axis=0).std(ddof=1)),
               "SD R2 по сидам на документ: среднее": float(sd_doc.mean()),
               "медиана": float(sd_doc.median()),
               "Отн. SD на документ (SD/среднее R2), %": 100 * float(sd_doc.mean() / P.values.mean()),
               "Размах по сидам > 2 п., % док.": 100 * float(((P.max(axis=1) - P.min(axis=1)) > 2).mean()),
               "Спирмен между сидами: среднее": float(np.mean(pairs)), "мин.": float(np.min(pairs))}
        if "bertscore_f" in per.columns:
            B = per[per.sys == s].pivot_table(index="id", columns="seed", values="bertscore_f")
            row["SD BERTScore на документ: среднее"] = float(B.std(axis=1, ddof=1).mean())
        rows.append(row)
    if not rows:
        return
    tab = pd.DataFrame(rows)
    note = "SD — по сидам, ddof = 1. «Отн. SD» нормирует разброс на средний уровень системы."
    if F is not None and "rut5" in sds:
        Fd = F.groupby("id").agg(trunc_any=("s2_truncated", "max"), trunc_all=("s2_truncated", "min"),
                                 allskip_any=("all_skip", "max"))
        sd_r = sds["rut5"].reindex(Fd.index)
        g1 = sd_r[Fd.trunc_any != Fd.trunc_all]; g0 = sd_r[Fd.trunc_any == Fd.trunc_all]
        note += (f" ruT5: у документов, где обрезка входа этапа 2 различается между сидами (n = {len(g1)}), "
                 f"средний SD R2 = {g1.mean():.2f}, у остальных (n = {len(g0)}) — {g0.mean():.2f} "
                 f"(Краскел–Уоллис p = {fp(kw([g1.values, g0.values])[1])}).")
        KEY["F5_trunc_split"] = {"n_diff": len(g1), "sd_diff": float(g1.mean()) if len(g1) else None,
                                 "n_same": len(g0), "sd_same": float(g0.mean())}
        rr = spear(D.log_src.reindex(sd_r.index), sd_r)
        note += f" ρ(log длины, SD R2 ruT5) = {rr[0]:.2f} (p = {fp(rr[1])})."
        KEY["F5_rho_len_sd"] = rr
    save("F5_seed_instability", "Нестабильность между сидами (R2 lemma F по документам)", tab, note=note)
    save("F5b_seed_pairs", "Согласие сидов попарно", pd.DataFrame(pair_rows))
    KEY["F5"] = tab.set_index("Система").to_dict(orient="index")
    if "rut5" in sds:
        P = per[per.sys == "rut5"].pivot_table(index="id", columns="seed", values="rouge2_lemma_f")
        cols = list(P.columns)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        ax = axes[0]
        for j in range(1, len(cols)):
            ax.scatter(P[cols[0]], P[cols[j]], s=9, alpha=0.5, color=SEED_COLORS[j % 5],
                       label=f"сид {cols[0]} vs {cols[j]}")
        m = np.nanmax(P.values)
        ax.plot([0, m], [0, m], "k--", lw=0.8)
        ax.set_xlabel(f"R2 ×100, сид {cols[0]}"); ax.set_ylabel("R2 ×100, другой сид")
        ax.set_title("ruT5 SummN: R2 документа у разных сидов"); ax.legend(fontsize=8)
        ax = axes[1]
        names = list(sds)
        ax.boxplot([sds[s].dropna().values for s in names], showfliers=False)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels([lab(s) for s in names], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("SD R2 по сидам на документ"); ax.set_title("Разброс между сидами")
        savefig(fig, "fig_rut5_seeds.png")


# =========================================================================== G: agreement
def analysis_G(D, WM, RR):
    r2 = WM["rouge2_lemma_f"].reindex(D.index)[SYS_ORDER]
    rho = r2.corr(method="spearman")
    tab = rho.copy(); tab.insert(0, "Система", [lab(s) for s in rho.index])
    tab.columns = ["Система"] + [lab(s) for s in rho.columns]
    save("G1_spearman_r2", f"Спирмен по документам между системами (R2 lemma F, {len(D)} док.)", tab)
    off = rho.where(~np.eye(len(rho), dtype=bool)).stack()
    KEY["G_rho_min"] = float(off.min()); KEY["G_rho_median"] = float(off.median())
    KEY["G_rho"] = {f"{a}|{b}": float(rho.loc[a, b]) for a in rho.index for b in rho.columns if a < b}
    KEY["G_rho_hierext_oracle"] = float(rho.loc["hierext", "oracle"])
    for s in ("lead", "random", "textrank") + tuple(ABSTRACTIVE):
        if s in rho.index:
            KEY[f"G_rho_hierext_{s}"] = float(rho.loc["hierext", s])
    pct = r2.rank(pct=True)
    bottom = (r2 <= r2.quantile(0.10))
    D2 = D.copy()
    D2["mean_pct"] = pct.mean(axis=1)
    D2["n_bottom_decile"] = bottom.sum(axis=1)
    nsys = len(SYS_ORDER)
    KEY["G_n_all_bottom"] = int((D2.n_bottom_decile == nsys).sum())
    KEY["G_n_bottom_ge"] = {"k": nsys - 2, "n": int((D2.n_bottom_decile >= nsys - 2).sum())}
    worst = D2.sort_values("mean_pct").head(10)
    exs = {}
    for sp in HELDOUT:
        for ex in data.iter_split(sp):
            if ex.id in worst.index:
                exs[ex.id] = ex.summary
    rows = []
    for i, r in worst.iterrows():
        rows.append({"id": i, "Название": r.title, "Автор": r.authors, "Слов источника": int(r.src_words),
                     "Слов эталона": int(r.ref_words), "scope": r.scope, "Перевод": r.origin == "translated",
                     "Нормализ.": bool(r.normalized), "1-е лицо": bool(r.rv_first_person_narration),
                     "Очерк": bool(r.rv_critical_essay_reference), "Низк. сходство": bool(r.rv_low_similarity),
                     "Недостижимые, %": 100 * r.unreach_share, "Хронология ρ": r.chrono_rho_block,
                     "HierExt R2": r2.loc[i, "hierext"], "Oracle R2": r2.loc[i, "oracle"],
                     "Систем в нижнем дециле": int(r.n_bottom_decile),
                     "Начало эталона": " ".join(exs.get(i, "").split())[:220].replace("|", "/")})
    save("G2_hardest_docs", "10 документов с наименьшим средним перцентилем R2 по всем системам",
         pd.DataFrame(rows),
         note=f"Документов в нижнем дециле у всех {nsys} систем: {KEY['G_n_all_bottom']}; "
              f"у ≥ {nsys - 2} систем: {KEY['G_n_bottom_ge']['n']}.")
    KEY["G2"] = [{k: r[k] for k in ("Название", "Недостижимые, %", "HierExt R2", "Oracle R2", "Перевод", "Нормализ.",
                                    "1-е лицо", "Очерк", "Низк. сходство")} for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(rho.values, vmin=-0.5, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(rho))); ax.set_xticklabels([lab(s) for s in rho.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(rho))); ax.set_yticklabels([lab(s) for s in rho.index])
    for a in range(len(rho)):
        for b in range(len(rho)):
            ax.text(b, a, f"{rho.values[a, b]:.2f}", ha="center", va="center", fontsize=8,
                    color="w" if rho.values[a, b] < 0.5 else "k")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Согласие систем: ρ Спирмена по документам (R-2)")
    savefig(fig, "fig_agreement.png")


# =========================================================================== I: indicative mode
def second_half_share(s, preds, D):
    """Share (%) of selected sentences with index >= ceil(0.5 n), i.e. outside the indicative
    pool; every document weighs 1 (split equally between seeds)."""
    vals, wts = [], []
    ns = max(1, len(SEEDS_OF.get(s, ())))
    for (ss, sp, sd), pr in preds.items():
        if ss != s:
            continue
        for i, r in pr.items():
            idx = r.get("sentence_indices") or []
            if not idx or i not in D.index:
                continue
            vals.append(float(np.mean(np.asarray(idx) >= D.ind_cut[i])))
            wts.append(1.0 / ns)
    return 100 * float(np.average(vals, weights=wts)) if vals else float("nan")


def analysis_I(D, RR, NR, WM, preds):
    pairs = [s for s in ("lead", "random", "textrank", "lexrank", "hierext", "oracle")
             if s in SYS_ORDER and s + "_ind" in SEEDS_OF]
    if not pairs:
        ISSUES.append("нет индикативных систем с полными метриками: анализ I пропущен")
        return
    W = {k: v.reindex(D.index) for k, v in WM.items()}
    rows = []
    for s in pairs:
        si = s + "_ind"
        pf, wf = positions_of(s, preds, D)
        pi, wi = positions_of(si, preds, D)
        r_f, r_i = W["rouge2_lemma_f"][s], W["rouge2_lemma_f"][si]
        h_f, h_i = W["rouge2_lemma_firsthalf_f"][s], W["rouge2_lemma_firsthalf_f"][si]
        rows.append({"Метод": lab(s), "Сидов": len(SEEDS_OF[si]),
                     "R2 full": r_f.mean(), "R2 инд.": r_i.mean(), "ΔR2": (r_i - r_f).mean(),
                     "ΔR2, %": 100 * (r_i.mean() / r_f.mean() - 1), "p (Уилкоксон)": fp(wilcox(r_i, r_f)),
                     "R2 1-я пол. эталона: full": h_f.mean(), "инд.": h_i.mean(), "Δ (1-я пол.)": (h_i - h_f).mean(),
                     "p (1-я пол.)": fp(wilcox(h_i, h_f)),
                     "BERTScore full": W["bertscore_f"][s].mean(), "BERTScore инд.": W["bertscore_f"][si].mean(),
                     "Leak full": W["resolution_leakage"][s].mean(), "Leak инд.": W["resolution_leakage"][si].mean(),
                     "CharCov full": W["char_coverage"][s].mean(), "CharCov инд.": W["char_coverage"][si].mean(),
                     "Хвост 10 % full, %": W["tail10_indices"][s].mean(),
                     "Хвост 10 % инд., %": W["tail10_indices"][si].mean(),
                     "2-я пол. источника full, %": second_half_share(s, preds, D),
                     "2-я пол. источника инд., %": second_half_share(si, preds, D)})
    I1 = pd.DataFrame(rows)
    save("I1_indicative_pairs", f"Индикативный режим: пары (полный, _ind), {len(D)} док.", I1,
         note="Индикативный вариант выбирает только из первой половины предложений источника (индекс < 0,5·n). "
              "R2 full — против всего эталона; «1-я пол. эталона» — rouge2_lemma_firsthalf_f, R2 против первых "
              "⌈k/2⌉ предложений эталона. Leak — resolution_leakage (R-1 recall последних 15 % эталона), "
              "CharCov — доля имён эталона в выходе. Хвост 10 % — tail10_indices. «2-я пол. источника» — доля "
              "выбранных предложений с индексом ≥ ⌈0,5·n⌉ (у индикативных должна быть 0). Уилкоксон — парный по "
              "документам. Многосидовые — среднее по сидам на документ.")
    KEY["I1"] = I1.set_index("Метод").to_dict(orient="index")
    # I2: cost by length and compression
    lab_c, lv_c, _ = quant_labels(D.compr, 4, lambda v: f"{v:.3f}", "Q")
    rows = []
    o, oi = W["rouge2_lemma_f"]["oracle"], W["rouge2_lemma_f"].get("oracle_ind")
    h, hi = W["rouge2_lemma_f"]["hierext"], W["rouge2_lemma_f"].get("hierext_ind")
    for fam, labs, levels in (("Длина", D.len_bin, LEN_LABELS), ("Сжатие", lab_c, lv_c),
                              ("Объём", D.section.map({False: "целое", True: "глава/раздел"}), ["целое", "глава/раздел"])):
        for l in levels:
            m = labs == l
            row = {"Срез": fam, "Уровень": l + nmark(int(m.sum())), "n": int(m.sum()),
                   "Oracle": o[m].mean()}
            if oi is not None:
                row.update({"Oracle инд.": oi[m].mean(), "Цена Oracle (Δ)": (o - oi)[m].mean(),
                            "Цена Oracle, %": 100 * (1 - oi[m].mean() / o[m].mean())})
            row["HierExt"] = h[m].mean()
            if hi is not None:
                row.update({"HierExt инд.": hi[m].mean(), "Цена HierExt (Δ)": (h - hi)[m].mean(),
                            "Цена HierExt, %": 100 * (1 - hi[m].mean() / h[m].mean())})
            row["Содержание эталона во 2-й пол. книги, %"] = 100 * D.ref_second_half[m].mean()
            rows.append(row)
    I2 = pd.DataFrame(rows)
    tests = {}
    if oi is not None:
        tests["oracle_cost_len"] = spear(D.log_src, o - oi)
        tests["oracle_cost_compr"] = spear(D.compr, o - oi)
        tests["oracle_cost_second_half"] = spear(D.ref_second_half, o - oi)
        tests["oracle_relcost_second_half"] = spear(D.ref_second_half, (o - oi) / o.replace(0, np.nan))
    if hi is not None:
        tests["hierext_cost_len"] = spear(D.log_src, h - hi)
        tests["hierext_cost_second_half"] = spear(D.ref_second_half, h - hi)
    tests["second_half_len"] = spear(D.log_src, D.ref_second_half)
    save("I2_indicative_cost", "Цена отказа от спойлеров по длине, сжатию и объёму", I2,
         note="Цена = R2(полный) − R2(инд.) против всего эталона, среднее по документам; «%» — относительно "
              "среднего R2 полного варианта. Спирмен по документам: " +
              "; ".join(f"{k}: ρ = {v[0]:.2f} (p = {fp(v[1])})" for k, v in tests.items()) + ".")
    KEY["I2"] = {f"{r['Срез']}|{r['Уровень']}": {k: r[k] for k in r if k not in ("Срез", "Уровень")}
                 for r in rows}
    KEY["I2_tests"] = tests
    # I3: where the reference content sits
    reach = RR[(RR.best_rec >= UNREACH) & (RR.second_half >= 0)]
    rows = []
    for nm, m in [("все", pd.Series(True, index=D.index))] + [(lb, D.len_bin == lb) for lb in LEN_LABELS] + \
                 [("целое произведение", ~D.section), ("глава / раздел", D.section)]:
        ids = set(D.index[m])
        sub = reach[reach.id.isin(ids)]
        allr = RR[RR.id.isin(ids)]
        fh, sh = sub[sub.ref_first_half == 1], sub[sub.ref_first_half == 0]
        s2 = sub[sub.second_half == 1]
        rows.append({"Документы": nm + nmark(len(ids)), "n док.": len(ids), "Достижимых предл.": len(sub),
                     "Из лежащих во 2-й пол.: достижимы и в 1-й пол., %": 100 * (s2.best_rec_h1 >= UNREACH).mean(),
                     "Медиана recall в 1-й пол. / лучший recall": (s2.best_rec_h1 / s2.best_rec).median(),
                     "Во 2-й пол. книги, % (среднее по док.)": 100 * D.ref_second_half.reindex(list(ids)).mean(),
                     "то же, по весу биграмм": 100 * D.ref_second_half_w.reindex(list(ids)).mean(),
                     "по блочному выравниванию (все предл.)": 100 * (allr.pos_block >= 0.5).mean(),
                     "1-я пол. эталона → 2-я пол. книги, %": 100 * fh.second_half.mean(),
                     "2-я пол. эталона → 2-я пол. книги, %": 100 * sh.second_half.mean(),
                     "Последние 15 % эталона → 2-я пол. книги, %": 100 * sub[sub.k_pct >= 0.85].second_half.mean()})
    I3 = pd.DataFrame(rows)
    ins = NR[NR.in_src == 1]
    save("I3_reference_second_half", "Где в книге лежит содержание эталона (по лучшему совпадению, анализ B)", I3,
         note="Для каждого достижимого предложения эталона (лучший recall ≥ 0,1) берётся позиция лучшего по F "
              "предложения источника; «2-я пол. книги» — индекс ≥ ⌈0,5·n⌉, то есть недоступен индикативному "
              "режиму. «Достижимы и в 1-й пол.» — для предложений, чьё лучшее совпадение во 2-й половине, "
              "лучший recall среди первых ⌈0,5·n⌉ предложений ≥ 0,1 (заменимость: содержание можно взять из "
              "доступной части). «1-я пол. эталона» — первые ⌈k/2⌉ предложений, как в rouge2_lemma_firsthalf_f. "
              f"Имена эталона, найденные в источнике: {100 * ins.in_src_first_half.mean():.1f} % встречаются уже в "
              f"первой половине источника.")
    KEY["I3"] = I3.set_index("Документы").to_dict(orient="index")
    KEY["I3_names_first_half_pct"] = float(100 * ins.in_src_first_half.mean())
    # figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    x = np.arange(len(pairs))
    for j, (c, nm, hatch) in enumerate((("R2 full", "полный → весь эталон", ""), ("R2 инд.", "инд. → весь эталон", ""),
                                        ("R2 1-я пол. эталона: full", "полный → 1-я пол.", "//"),
                                        ("инд.", "инд. → 1-я пол.", "//"))):
        ax.bar(x + (j - 1.5) * 0.2, I1[c], 0.2, label=nm, hatch=hatch,
               color=["#1f77b4", "#ff7f0e", "#aec7e8", "#ffbb78"][j], edgecolor="k", lw=0.3)
    ax.set_xticks(x); ax.set_xticklabels(I1["Метод"], fontsize=8)
    ax.set_ylabel("R-2 ×100"); ax.set_title("Полный vs индикативный режим"); ax.legend(fontsize=7)
    ax = axes[1]
    if oi is not None:
        t = tests["oracle_cost_second_half"]
        ax.scatter(100 * D.ref_second_half, o - oi, s=10, alpha=0.5, color=COLORS["oracle"])
        ax.set_title(f"Цена Oracle vs содержание во 2-й половине (ρ = {t[0]:.2f})", fontsize=9)
    ax.set_xlabel("достижимое содержание эталона во 2-й пол. книги, %"); ax.set_ylabel("Oracle R2 − Oracle_ind R2")
    ax = axes[2]
    b = np.linspace(0, 1, 21)
    ax.hist(reach[reach.ref_first_half == 1].pos_f, bins=b, histtype="step", lw=1.6, density=True,
            label="1-я половина эталона")
    ax.hist(reach[reach.ref_first_half == 0].pos_f, bins=b, histtype="step", lw=1.6, density=True,
            label="2-я половина эталона")
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("позиция лучшего совпадения в источнике"); ax.set_ylabel("плотность")
    ax.set_title("Где лежит источник предложений эталона"); ax.legend(fontsize=8)
    savefig(fig, "fig_indicative.png")


# =========================================================================== H3: base for improvement
def analysis_H3(D, WM):
    """Candidates for the base of the improved architecture: every non-oracle system."""
    p = ROOT / "results" / "summary_test.csv"
    sm = pd.read_csv(p).set_index("experiment") if p.exists() else None
    rows = []
    for exp, seeds, s in SYSTEMS + IND_SYSTEMS:
        if s.startswith("oracle"):
            continue
        r = sm.loc[exp] if sm is not None and exp in sm.index else None
        f5 = KEY.get("F5", {}).get(lab(s), {})
        row = {"Система": lab(s), "Сидов": len(seeds),
               "Test R2": r["R2_lemma_mean"] if r is not None else np.nan,
               "Test R2 SD сидов": r["R2_lemma_sd"] if r is not None else np.nan,
               "Test R2 95% ДИ": (f"[{r['R2_lemma_ci_lo']:.2f}; {r['R2_lemma_ci_hi']:.2f}]" if r is not None else "—"),
               "Test BERTScore": r["BERTScore_F1_mean"] if r is not None else np.nan,
               f"R2 ({len(D)} док.)": WM["rouge2_lemma_f"][s].mean(),
               "R2 1-я пол. эталона": WM["rouge2_lemma_firsthalf_f"][s].mean(),
               "CharCov": WM["char_coverage"][s].mean(), "Leak": WM["resolution_leakage"][s].mean(),
               "Чужие имена, %": WM["absent_strict_share"][s].mean(),
               "SD R2 по сидам на док.": f5.get("SD R2 по сидам на документ: среднее", np.nan),
               "ρ с Oracle по док.": spear(WM["rouge2_lemma_f"][s].reindex(D.index),
                                           WM["rouge2_lemma_f"]["oracle"].reindex(D.index))[0],
               "Доля запаса Random→Oracle, %": 100 * float(
                   ((WM["rouge2_lemma_f"][s] - WM["rouge2_lemma_f"]["random"]).mean()) /
                   ((WM["rouge2_lemma_f"]["oracle"] - WM["rouge2_lemma_f"]["random"]).mean())),
               "Wall, с (test, предсказание)": r["wall_time_s_mean"] if r is not None else np.nan}
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("Test R2", ascending=False)
    save("H3_base_candidates", "Кандидаты в основу улучшенной архитектуры (все системы, кроме оракулов)", tab,
         note="Test-столбцы — из results/summary_test.csv (среднее ± SD по сидам, бутстреп-ДИ по документам). "
              f"Остальные — {len(D)} док. (validation + test), среднее по сидам на документ. «Доля запаса» = "
              "(R2 системы − R2 Random) / (R2 Oracle − R2 Random). Wall — время предсказания на test без обучения. "
              "Новый эксперимент с полными метриками попадает в таблицу автоматически.")
    KEY["H3"] = tab.set_index("Система").to_dict(orient="index")


# =========================================================================== S: data structure
def analysis_S(D, RR, SR, extra, fams, ch_cov):
    S = {}
    hasch = D.n_chapters >= 3
    S["Документов с ≥ 2 заголовками глав/частей/сцен, %"] = 100 * hasch.mean()
    S["Медиана заголовков (среди таких)"] = D.n_headings[hasch].median()
    S["Целые произведения с заголовками, %"] = 100 * hasch[~D.section].mean()
    S["Книги > 30k слов с заголовками, %"] = 100 * hasch[D.src_words > 30000].mean()
    S["Хронология эталона: медиана ρ(порядок предл., блок источника)"] = D.chrono_rho_block.median()
    S["Хронология: доля док. с ρ > 0.5, %"] = 100 * (D.chrono_rho_block > 0.5).mean()
    S["Хронология: доля док. с ρ > 0.8, %"] = 100 * (D.chrono_rho_block > 0.8).mean()
    S["Хронология (R-2 совпадения, достижимые): медиана ρ"] = D.chrono_rho_r2.median()
    S["Доля шагов эталона вперёд по источнику, % (медиана)"] = 100 * D.ref_forward_share.median()
    S["Соседние предл. эталона в той же главе, % (медиана, док. с главами)"] = 100 * D.ref_same_chapter_share[hasch].median()
    S["ρ(порядок эталона, номер главы), медиана"] = D.ref_chapter_rho[hasch].median()
    S["Доля глав, затронутых эталоном (медиана)"] = ch_cov["ref"].median() if len(ch_cov) else float("nan")
    for s in ("oracle", "hierext", "lead", "textrank"):
        if s in ch_cov:
            S[f"Доля глав, затронутых {lab(s)} (медиана)"] = ch_cov[s].median()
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
    KEY["S2"] = {r["Длина"]: r for r in chr_rows}
    S["Узлов графа персонажей (имён ≥3 упоминаний), медиана"] = D.graph_nodes.median()
    S["Узлов графа, медиана для > 30k слов"] = D.graph_nodes[D.src_words > 30000].median()
    S["Средняя степень, медиана"] = D.graph_mean_degree.median()
    S["Максимальная степень, медиана"] = D.graph_max_degree.median()
    S["Изолированных узлов, % (медиана)"] = 100 * D.graph_isolated_share.median()
    cent_rows = []
    hits = defaultdict(list)
    csys = [s for s in ("oracle", "hierext", "lead", "textrank", "lexrank") + tuple(ABSTRACTIVE)]
    for i in D.index:
        ch = extra[i]["central_hits"]
        if not ch["in_ref"]:
            continue
        hits["reference"].extend(ch["in_ref"])
        for s in csys:
            if s in ch:
                hits[s].extend(ch[s])
    for s, v in hits.items():
        cent_rows.append({"Текст": lab(s), "Топ-5 центральных имён источника найдено, %": 100 * np.mean(v),
                          "n пар (док.×имя)": len(v)})
    save("S3_central_characters", "Топ-5 центральных (по взвешенной степени) имён источника: эталон vs системы",
         pd.DataFrame(cent_rows))
    S["Топ-5 центральных имён в эталоне, %"] = 100 * np.mean(hits["reference"]) if hits["reference"] else np.nan
    for s in ("oracle", "hierext", "lead") + tuple(ABSTRACTIVE):
        S[f"Топ-5 центральных имён в {lab(s)}, %"] = 100 * np.mean(hits[s]) if hits[s] else np.nan
    jumps = np.asarray([j for i in D.index for j in extra[i]["ref_jumps"]])
    S["Скачок между соседними предл. эталона, медиана (доля длины)"] = float(np.median(jumps))
    S["Скачков > 0.1 длины, %"] = 100 * float((jumps > 0.1).mean())
    S["Скачков > 0.25 длины, %"] = 100 * float((jumps > 0.25).mean())
    S["Предл. эталона: прирост recall от окна 3 предл., медиана"] = KEY["B_multi"]["median_gain_3win"]
    S["Предл. эталона, требующие нескольких предл. (recall<0.2 → окно≥0.3), %"] = KEY["B_multi"]["share_multi_pct"]
    dec = [x for i in D.index if D.src_words[i] > 8000 for x in extra[i]["top10_deciles_present"]]
    S["Топ-10 имён (док. > 8k слов) присутствуют в ≥ 7 из 10 децилей, %"] = 100 * float(np.mean(np.asarray(dec) >= 7)) if dec else np.nan
    S["Главный персонаж присутствует в доле глав (медиана)"] = D.top1_chapter_share.median()
    S["Повторяющиеся предложения (≥4 лемм), % (медиана)"] = 100 * D.dup_sentence_share.median()
    S["Повторяющиеся предложения, % (среднее)"] = 100 * D.dup_sentence_share.mean()
    S["Повторяющиеся предложения, % (максимум)"] = 100 * D.dup_sentence_share.max()
    sw = D.src_words
    S["Слов в источнике: p10"] = sw.quantile(.1); S["p50"] = sw.median(); S["p90"] = sw.quantile(.9)
    S["max"] = sw.max(); S["max/min"] = sw.max() / sw.min()
    S["Асимметрия log10 длины"] = float(stats.skew(D.log_src))
    S["Асимметрия длины (слова)"] = float(stats.skew(sw))
    cr = D.src_words / D.ref_words
    S["CR = src/ref: p10"] = cr.quantile(.1); S["CR p50"] = cr.median(); S["CR p90"] = cr.quantile(.9)
    fin = RR.fin.sum()
    S["Эталон: наст.+буд. время, % личных глаголов"] = 100 * (RR.pres.sum() + RR.futr.sum()) / fin
    gg = RR.groupby("id")[["pres", "futr", "fin"]].sum()
    per_doc = (gg.pres + gg.futr) / gg.fin.clip(lower=1)
    S["Эталон: док. с наст.+буд. > 50 %, %"] = 100 * float((per_doc > 0.5).mean())
    src = SR[SR.sys == "source"]
    S["Источник: наст.+буд. время, % личных глаголов"] = 100 * (src.pres.sum() + src.futr.sum()) / max(1, src.fin.sum())
    hsel = SR[SR.sys == "hierext"]
    if len(hsel):
        S["Выбор HierExt: наст.+буд. время, % личных глаголов"] = 100 * (hsel.pres.sum() + hsel.futr.sum()) / max(1, hsel.fin.sum())
        S["Выбор HierExt: предложения без 1/2 лица, %"] = 100 * (hsel.p12 == 0).mean()
        S["Выбор HierExt: диалоговые предложения, %"] = 100 * hsel.dialogue.mean()
    S["Эталон: предложения без 1/2 лица, %"] = 100 * (RR.p12 == 0).mean()
    S["Источник: предложения без 1/2 лица, %"] = 100 * (src.p12 == 0).mean()
    S["Эталон: диалоговые предложения, %"] = 100 * RR.dialogue.mean()
    S["Источник: диалоговые предложения, %"] = 100 * src.dialogue.mean()
    S["Эталон: мета-предложения о тексте, %"] = 100 * RR.meta.mean()
    S["Эталон: имён на предложение"] = RR.names.mean()
    S["Источник: имён на предложение"] = src.names.mean()
    rr_ = spear(D.src_words, D.ref_words)
    S["Спирмен ρ(слов источника, слов эталона)"] = rr_[0]
    S["Слов эталона, медиана для ≤ 2k"] = D.ref_words[D.len_bin == "≤2k"].median()
    S["Слов эталона, медиана для > 100k"] = D.ref_words[D.len_bin == ">100k"].median()
    S["Эталон: медиана слов"] = D.ref_words.median()
    tab = pd.DataFrame([{"Показатель": k, "Значение": v} for k, v in S.items()])
    save("S1_data_structure", f"Структурные свойства данных ({len(D)} док.)", tab)
    KEY["S1"] = {k: float(v) for k, v in S.items()}
    rows = []
    for lb in LEN_LABELS:
        sub = D[D.len_bin == lb]
        rows.append({"Длина источника": lb, "n": len(sub), "Слов эталона: медиана": sub.ref_words.median(),
                     "Q1": sub.ref_words.quantile(.25), "Q3": sub.ref_words.quantile(.75),
                     "CR медиана": (sub.src_words / sub.ref_words).median()})
    save("S4_ref_length_plateau", "Длина эталона в зависимости от длины источника", pd.DataFrame(rows), nd=1)
    KEY["S4"] = {r["Длина источника"]: r for r in rows}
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
    ax.set_ylabel("доля узлов"); ax.set_title(f"Граф имён: распределение степеней ({len(degs)} узлов, {len(D)} док.)")
    S["Узлов графа всего"] = len(degs)
    KEY["S1"]["Узлов графа всего"] = float(len(degs))
    ax = axes[1]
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
    rep = D[D.top_repeated_count >= 2].sort_values("dup_sentence_share", ascending=False).head(5)
    save("S5_repeated_lines", "Повторяющиеся предложения в источниках (топ-5 по доле повторов)",
         pd.DataFrame({"Название": rep.title, "Доля повторяющихся предл., %": 100 * rep.dup_sentence_share,
                       "Самая частая (леммы)": rep.top_repeated_line, "Повторов": rep.top_repeated_count}))


# =========================================================================== slice sanity checks
def slice_checks(D, WM):
    rows = []
    for i, r in D[D.normalized | D.dedup].sort_values("norm_changed_words", ascending=False).iterrows():
        rows.append({"Проверка": "нормализован / вырезан дубль", "Название": r.title, "Автор": r.authors,
                     "split": r.split, "Изменено слов": int(r.norm_changed_words),
                     "Доля изменённых, %": 100 * r.norm_changed_words / max(1, r.src_words),
                     "heavy_normalization": bool(r.rv_heavy_normalization), "dedup": bool(r.dedup),
                     "ѣ/і/ѳ на 1000 букв (остаток)": r.prereform_per1k,
                     "ъ на конце, % слов (остаток)": 100 * r.final_hard_per_word})
    for i, r in D[D.prereform_resid & ~D.normalized].iterrows():
        rows.append({"Проверка": "остаток дореформенной орфографии без нормализации", "Название": r.title,
                     "Автор": r.authors, "split": r.split, "Изменено слов": 0, "Доля изменённых, %": 0.0,
                     "heavy_normalization": False, "dedup": bool(r.dedup),
                     "ѣ/і/ѳ на 1000 букв (остаток)": r.prereform_per1k,
                     "ъ на конце, % слов (остаток)": 100 * r.final_hard_per_word})
    save("A_slice_sanity", "Проверка флагов v6: нормализованные и дедуплицированные документы, остаток "
         "дореформенной орфографии", pd.DataFrame(rows), nd=2)
    # residual verse
    r2 = WM["rouge2_lemma_f"].reindex(D.index)
    vv = D[D.verse_heur | D.rv_verse_borderline]
    rows = []
    for i, r in vv.iterrows():
        rows.append({"Название": r.title, "Автор": r.authors, "split": r.split, "Слов": int(r.src_words),
                     "Эвристика v5": bool(r.verse_heur), "verse_borderline (review)": bool(r.rv_verse_borderline),
                     "Короткие строки, %": 100 * r.short_line_share,
                     "Заглавные внутри строки /1k слов": r.inline_caps_per1k,
                     "Недостижимые, %": 100 * r.unreach_share, "Oracle R2": r2.loc[i, "oracle"],
                     "HierExt R2": r2.loc[i, "hierext"], "Lead R2": r2.loc[i, "lead"] if "lead" in r2 else np.nan})
    save("A4_verse_residual", "Остаточные пограничные стихотворные документы (n < 10, только описательно)",
         pd.DataFrame(rows) if rows else pd.DataFrame([{"Название": "нет таких документов"}]),
         note="Эвристика v5: (≥ 30 строк, ≥ 75 % строк короче 60 знаков, ≥ 36 «заглавных внутри строки» на 1000 "
              "слов) или ≥ 60 на 1000 слов. verse_borderline — флаг review.csv v6 (доля стиха 20–60 %).")
    KEY["verse_residual_titles"] = vv.title.tolist()
    KEY["prereform_residual_titles"] = D[D.prereform_resid].title.tolist()
    KEY["normalized_titles"] = D[D.normalized].title.tolist()
    KEY["dedup_titles"] = D[D.dedup].title.tolist()
    KEY["counts"] = {"docs": len(D), "validation": int((D.split == "validation").sum()),
                     "test": int((D.split == "test").sum()), "verse_heuristic": int(D.verse_heur.sum()),
                     "verse_borderline": int(D.rv_verse_borderline.sum()),
                     "prereform_residual": int(D.prereform_resid.sum()),
                     "normalized": int(D.normalized.sum()), "heavy_normalization": int(D.rv_heavy_normalization.sum()),
                     "dedup": int(D.dedup.sum()),
                     "translated": int((D.origin == "translated").sum()),
                     "ru": int((D.origin == "ru").sum()), "unmatched": int((D.origin == "unmatched").sum()),
                     "section": int(D.section.sum()),
                     **{r: int(D["rv_" + r].sum()) for r in REVIEW_SLICES}}


# =========================================================================== V: v5 -> v6
def analysis_V(D, WM, per, cmp_dir: Path, runs_v5: Path):
    """What the cleaning changed: corpus means, composition vs treatment, unreachable share."""
    if not cmp_dir or not cmp_dir.exists():
        ISSUES.append("сравнение с v5 не выполнено: нет папки с результатами v5")
        return None
    V5D = pd.read_csv(cmp_dir / "doc_features.csv").set_index("id")
    v5key = json.loads((cmp_dir / "key_numbers.json").read_text(encoding="utf-8"))
    B0p = cmp_dir / "B0_reference_sentences.csv"
    V5RR = pd.read_csv(B0p, usecols=["id", "best_rec"]) if B0p.exists() else None
    removed = {}
    rp = data.DATA_DIR / "removed.jsonl"
    if rp.exists():
        for l in rp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                removed[r["id"]] = r.get("reason", "")
    # V1: corpus means from the aggregated summaries
    rows = []
    for sp in HELDOUT:
        a, b = cmp_dir.parent / f"summary_{sp}.csv", ROOT / "results" / f"summary_{sp}.csv"
        if not (a.exists() and b.exists()):
            ISSUES.append(f"нет {a} или {b} для сравнения v5/v6")
            continue
        A5 = pd.read_csv(a).set_index("experiment"); A6 = pd.read_csv(b).set_index("experiment")
        for exp in A6.index:
            if exp not in A5.index:
                continue
            rows.append({"split": sp, "Эксперимент": exp,
                         "v5: сидов": int(A5.loc[exp, "n_seeds"]), "v5: док.": int(A5.loc[exp, "n_docs"]),
                         "v5 R2": A5.loc[exp, "R2_lemma_mean"],
                         "v6: сидов": int(A6.loc[exp, "n_seeds"]), "v6: док.": int(A6.loc[exp, "n_docs"]),
                         "v6 R2": A6.loc[exp, "R2_lemma_mean"],
                         "Δ R2": A6.loc[exp, "R2_lemma_mean"] - A5.loc[exp, "R2_lemma_mean"],
                         "v5 BERTScore": A5.loc[exp].get("BERTScore_F1_mean", np.nan),
                         "v6 BERTScore": A6.loc[exp].get("BERTScore_F1_mean", np.nan)})
    V1 = pd.DataFrame(rows)
    if len(V1):
        save("V1_corpus_means", "Средние по корпусу: v5 vs v6 (results*/summary_<split>.csv)", V1,
             note="Разные наборы документов (v5: 176 + 154, v6: 154 + 135) и для ruT5 разные модели "
                  "(v5 — 1 сид, lr 3e-4 / 1 эпоха этапа 1; v6 — 3 сида, lr 5e-4 / 2 эпохи). Сравнение на "
                  "одних и тех же документах — таблица V2.")
        KEY["V1"] = {f"{r['split']}|{r['Эксперимент']}": {"v5": r["v5 R2"], "v6": r["v6 R2"], "d": r["Δ R2"]}
                     for _, r in V1.iterrows()}
    # v5 per-document metrics
    v5full, _, v5cache = discover_systems(runs_v5, None, None) if runs_v5.exists() else ([], [], {})
    if not v5full:
        ISSUES.append(f"нет полных метрик v5 в {runs_v5}: таблицы V2–V3 не построены")
        return None
    per5, MT5 = per_doc_frame(v5full, v5cache)
    R5 = MT5.pivot_table(index="id", columns="sys", values="rouge2_lemma_f")
    R6 = WM["rouge2_lemma_f"]
    v5ids = list(R5.index)
    kept = [i for i in v5ids if i in D.index]
    gone = [i for i in v5ids if i not in D.index]
    unexplained = [i for i in gone if i not in removed]
    if unexplained:
        ISSUES.append(f"{len(unexplained)} документов v5 нет в v6 и нет в removed.jsonl")
    extra_v6 = [i for i in D.index if i not in R5.index]
    if extra_v6:
        ISSUES.append(f"{len(extra_v6)} документов v6 нет среди метрик v5")
    # treatment groups (exclusive, by priority)
    grp = pd.Series("без изменений", index=D.index)
    grp[D.normalized & ~D.rv_heavy_normalization] = "OCR-правки (ъ→ь, латиница-двойники)"
    grp[D.normalized & D.rv_heavy_normalization] = "дореформенная орфография нормализована"
    grp[D.dedup] = "вырезано повторное издание"
    D["v6_group"] = grp
    GROUPS = ["дореформенная орфография нормализована", "вырезано повторное издание",
              "OCR-правки (ъ→ь, латиница-двойники)", "без изменений"]
    rsn = pd.Series({i: removed.get(i, "?") for i in gone})
    rows = []
    shared = [s for s in SYS_ORDER if s in R5.columns]
    for s in shared + (["rut5@42"] if "rut5" in shared and 42 in SEEDS_OF["rut5"] else []):
        if s == "rut5@42":
            v6 = per[(per.sys == "rut5") & (per.seed == 42)].set_index("id").rouge2_lemma_f
            v5 = per5[(per5.sys == "rut5") & (per5.seed == 42)].set_index("id").rouge2_lemma_f
            name = "ruT5 SummN (только сид 42)"
        else:
            v6, v5 = R6[s], R5[s]
            name = lab(s)
        a_all = v5.reindex(v5ids).mean(); a_kept = v5.reindex(kept).mean(); a_gone = v5.reindex(gone).mean()
        b_kept = v6.reindex(kept).mean()
        dlt = v6.reindex(kept) - v5.reindex(kept)
        row = {"Система": name, "v5: все": a_all, "v5: удалённые": a_gone,
               "v5: удалённые стихи": v5.reindex(list(rsn.index[rsn.str.startswith("verse")])).mean(),
               "v5: оставшиеся": a_kept, "v6": b_kept,
               "Состав (v5 оставш. − v5 все)": a_kept - a_all, "Обработка (v6 − v5 оставш.)": b_kept - a_kept,
               "p (Уилкоксон, оставш.)": fp(wilcox(v6.reindex(kept), v5.reindex(kept)))}
        for g in GROUPS:
            ids = D.index[grp == g]
            row[f"вклад: {g}"] = dlt.reindex(ids).sum() / len(kept)
        rows.append(row)
    V2 = pd.DataFrame(rows)
    save("V2_decomposition", f"v5 → v6 на документах обеих версий: состав и обработка "
         f"({len(v5ids)} → {len(kept)} док.)", V2,
         note=f"Удалено {len(gone)} док. ({', '.join(f'{k}: {v}' for k, v in rsn.value_counts().items())}). "
              "«Состав» — как изменилось бы среднее v5, если бы удалённые документы просто выкинуть; «обработка» — "
              "изменение на оставшихся документах (новые тексты, переобучение HierExt и ruT5). Вклад группы = "
              "сумма Δ по её документам / число оставшихся документов; сумма вкладов = «обработка». "
              "Детерминированные системы (Oracle, Lead, TextRank, LexRank) на документах без изменений должны "
              "давать Δ ≈ 0. Многосидовые — среднее по сидам на документ (ruT5 v5 — только сид 42).")
    KEY["V2"] = V2.set_index("Система").to_dict(orient="index")
    # V3: per group, paired
    v5u = V5D.unreach_share.reindex(D.index)
    rows = []
    for g in GROUPS:
        ids = D.index[grp == g]
        row = {"Группа": g + nmark(len(ids)), "n": len(ids)}
        for s in [x for x in ("oracle", "hierext", "lead", "textrank") if x in shared]:
            dd = (R6[s] - R5[s]).reindex(ids)
            row[f"Δ {lab(s)}"] = dd.mean()
            row[f"p {lab(s)}"] = fp(wilcox(dd.values))
        du = 100 * (D.unreach_share - v5u).reindex(ids)
        row["Недостижимые v5, %"] = 100 * v5u.reindex(ids).mean()
        row["Недостижимые v6, %"] = 100 * D.unreach_share.reindex(ids).mean()
        row["Δ недостижимых, п. п."] = du.mean()
        row["p (недостижимые)"] = fp(wilcox(du.values))
        rows.append(row)
    V3 = pd.DataFrame(rows)
    save("V3_treatment_by_group", "Эффект обработки на оставшихся документах по группам (парные сравнения)", V3,
         note="Δ = v6 − v5 на том же документе (R2 ×100); Уилкоксон — парный, двусторонний; при n < 5 или "
              "всех нулевых разностях p не считается. Группы взаимоисключающие (приоритет: повторное издание, "
              "дореформенная, OCR-правки). * — n < 10.")
    KEY["V3"] = V3.set_index("Группа").to_dict(orient="index")
    # V3b: per document detail for changed documents
    rows = []
    for i in D.index[grp != "без изменений"]:
        rows.append({"Название": D.title[i], "split": D.split[i], "Группа": grp[i],
                     "Изменено слов": int(D.norm_changed_words[i]),
                     "Слов v5": int(V5D.src_words.get(i, np.nan)) if i in V5D.index else np.nan,
                     "Слов v6": int(D.src_words[i]),
                     "Недост. v5, %": 100 * v5u[i], "Недост. v6, %": 100 * D.unreach_share[i],
                     "Oracle v5": R5.loc[i, "oracle"] if i in R5.index else np.nan, "Oracle v6": R6.loc[i, "oracle"],
                     "HierExt v5": R5.loc[i, "hierext"] if i in R5.index else np.nan,
                     "HierExt v6": R6.loc[i, "hierext"]})
    V3b = pd.DataFrame(rows).sort_values(["Группа", "Недост. v5, %"], ascending=[True, False])
    save("V3b_changed_documents", "Изменённые документы: до и после", V3b)
    # V4: unreachable share before/after
    rows = []
    v5n = V5D.n_ref_sents if "n_ref_sents" in V5D else None

    def urow(nm, ids, ver):
        ids = list(ids)
        if ver == "v5":
            u = V5D.unreach_share.reindex(ids)
            if V5RR is not None:
                sub = V5RR[V5RR.id.isin(ids)]
                by_s, n_s, med = 100 * (sub.best_rec < UNREACH).mean(), len(sub), sub.best_rec.median()
            else:
                by_s, n_s, med = np.nan, np.nan, np.nan
        else:
            u = D.unreach_share.reindex(ids)
            sub = RR_GLOBAL[RR_GLOBAL.id.isin(ids)]
            by_s, n_s, med = 100 * (sub.best_rec < UNREACH).mean(), len(sub), sub.best_rec.median()
        return {"Документы": nm + nmark(len(ids)), "Версия": ver, "n док.": len(ids), "Предл. эталона": n_s,
                "Недостижимые, % (по предл.)": by_s, "Недостижимые, % (среднее по док.)": 100 * u.mean(),
                "Медиана лучшего recall": med}
    rows.append(urow("все документы v5", V5D.index, "v5"))
    rows.append(urow("удалённые", [i for i in gone if i in V5D.index], "v5"))
    verse_gone = [i for i in gone if str(removed.get(i, "")).startswith("verse") and i in V5D.index]
    rows.append(urow("удалённые как стихи", verse_gone, "v5"))
    rows.append(urow("оставшиеся", kept, "v5"))
    rows.append(urow("оставшиеся", kept, "v6"))
    for g in GROUPS:
        ids = list(D.index[grp == g])
        rows.append(urow(g, ids, "v5"))
        rows.append(urow(g, ids, "v6"))
    V4 = pd.DataFrame(rows)
    v5_unreach_total = None
    if V5RR is not None:
        allu = (V5RR.best_rec < UNREACH)
        v5_unreach_total = int(allu.sum())
        share_gone = float(V5RR[allu].id.isin(gone).mean())
        share_pre = float(V5RR[allu].id.isin(D.index[grp == GROUPS[0]]).mean())
    else:
        share_gone = share_pre = np.nan
    save("V4_unreachable_v5_v6", "Доля недостижимых предложений эталона: v5 → v6", V4,
         note=f"Из всех недостижимых предложений v5 ({v5_unreach_total}) удалённые документы дали "
              f"{100 * share_gone:.1f} %, документы с нормализованной в v6 дореформенной орфографией — "
              f"{100 * share_pre:.1f} %. Недостижимое = лучший recall против одного предложения источника < 0,1 "
              "(одно и то же определение в обеих версиях).")
    KEY["V4"] = {f"{r['Документы']}|{r['Версия']}": {"n": r["n док."], "by_sent": r["Недостижимые, % (по предл.)"],
                                                    "by_doc": r["Недостижимые, % (среднее по док.)"]}
                 for _, r in V4.iterrows()}
    KEY["V4_share_unreach_from_removed"] = 100 * share_gone
    KEY["V4_share_unreach_from_prereform"] = 100 * share_pre
    KEY["V_counts"] = {"v5_docs": len(v5ids), "kept": len(kept), "removed": len(gone),
                       "removed_reasons": rsn.value_counts().to_dict(),
                       "groups": grp.value_counts().to_dict()}
    # the v5 B4 claim: normalised docs vs modern
    KEY["V_v5_B4"] = v5key.get("B4")
    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    gcol = {GROUPS[0]: "#d62728", GROUPS[1]: "#2ca02c", GROUPS[2]: "#ff7f0e", GROUPS[3]: "#7f7f7f"}
    for ax, (xv, yv, ttl, xl) in zip(axes, (
            (R5["oracle"].reindex(kept), R6["oracle"].reindex(kept), "Oracle R2 на одних и тех же документах",
             "R2 ×100"),
            (100 * v5u.reindex(kept), 100 * D.unreach_share.reindex(kept), "Недостижимые предложения эталона, %",
             "%"))):
        for g in GROUPS:
            ids = [i for i in kept if grp[i] == g]
            ax.scatter(xv.reindex(ids), yv.reindex(ids), s=14 if g != GROUPS[3] else 7,
                       alpha=0.8 if g != GROUPS[3] else 0.35, color=gcol[g], label=f"{g} (n={len(ids)})")
        m = np.nanmax([np.nanmax(xv.values), np.nanmax(yv.values)])
        ax.plot([0, m], [0, m], "k--", lw=0.8)
        ax.set_xlabel(f"v5, {xl}"); ax.set_ylabel(f"v6, {xl}"); ax.set_title(ttl, fontsize=10)
    axes[0].legend(fontsize=7)
    savefig(fig, "fig_v5_v6.png")
    return v5key


RR_GLOBAL = None


def regularities_table(v5key, cmp_dir=None):
    """Key v5 numbers next to their v6 counterparts (backs section 5 of the report)."""
    if not v5key:
        return

    def g(d, *path):
        for p in path:
            if d is None:
                return None
            if isinstance(p, int):
                vals = list(d.values()) if isinstance(d, dict) else d
                d = vals[p] if vals else None
            else:
                d = d.get(p) if isinstance(d, dict) else None
        return d
    rows = []

    def add(nm, a, b, nd=2):
        rows.append({"Показатель": nm, "v5": a, "v6": b, "Δ": (b - a) if isinstance(a, (int, float)) and
                     isinstance(b, (int, float)) and a is not None and b is not None else None})
    add("Недостижимые предложения эталона, %", g(v5key, "B1", "Доля недостижимых (recall < 0.1), %"),
        g(KEY, "B1", "Доля недостижимых (recall < 0.1), %"))
    add("Медиана лучшего recall", g(v5key, "B1", "Медиана лучшего R-2 recall"), g(KEY, "B1", "Медиана лучшего R-2 recall"))
    for s in ("oracle", "hierext", "lead", "random", "textrank", "rut5"):
        add(f"{lab(s)} R2 (val+test)", g(v5key, "corpus_means", s), g(KEY, "corpus_means", s))
    for k, nm in (("A2_compression_quartiles", "сжатие"), ("A1b_length_bins", "длина")):
        add(f"HierExt R2, первый уровень ({nm})", g(v5key, k, 0, "hierext_r2"), g(KEY, k, 0, "hierext_r2"))
        add(f"HierExt R2, последний уровень ({nm})", g(v5key, k, -1, "hierext_r2"), g(KEY, k, -1, "hierext_r2"))
        add(f"Oracle R2, первый уровень ({nm})", g(v5key, k, 0, "oracle_r2"), g(KEY, k, 0, "oracle_r2"))
        add(f"Oracle R2, последний уровень ({nm})", g(v5key, k, -1, "oracle_r2"), g(KEY, k, -1, "oracle_r2"))
        add(f"Разрыв, последний уровень ({nm})", g(v5key, k, -1, "gap"), g(KEY, k, -1, "gap"))
        e5 = g(v5key, k + "_tests", "hierext_kw"); e6 = g(KEY, k + "_tests", "hierext_kw")
        add(f"ε² HierExt ({nm})", e5[0] if e5 else None, e6[0] if e6 else None)
    add("OLS HierExt: коэф. log10 сжатия", g(v5key, "ols_HierExt R2", "coef", "log10 сжатия (ref/src)"),
        g(KEY, "ols_HierExt R2", "coef", "log10 сжатия (ref/src)"))
    add("OLS Oracle: коэф. «перевод»", g(v5key, "ols_Oracle R2", "coef", "перевод"),
        g(KEY, "ols_Oracle R2", "coef", "перевод"))
    v5_rand = None
    gp = (cmp_dir / "G1_spearman_r2.csv") if cmp_dir else None
    if gp is not None and gp.exists():
        G5 = pd.read_csv(gp).set_index("Система")
        if "HierExt" in G5.index and "Random" in G5.columns:
            v5_rand = float(G5.loc["HierExt", "Random"])
    add("ρ HierExt–Random (по документам)", v5_rand, g(KEY, "G_rho_hierext_random"))
    add("ρ HierExt–Oracle", g(v5key, "G_rho_hierext_oracle"), g(KEY, "G_rho_hierext_oracle"))
    add("ρ HierExt–Lead", g(v5key, "G_rho_hierext_lead"), g(KEY, "G_rho_hierext_lead"))
    add("ρ ruT5–HierExt", g(v5key, "G_rho_rut5_hierext"), g(KEY, "G_rho_hierext_rut5"))
    add("W1 HierExt → Oracle (позиции)", g(v5key, "C1", "HierExt", "W1 до Oracle"), g(KEY, "C1", "HierExt", "W1 до Oracle"))
    add("Пропуск имён HierExt, %", g(v5key, "D1", "HierExt"), g(KEY, "D1", "HierExt"))
    add("Пропуск имён HierExt, частота 1, %", g(v5key, "D2", "1", "HierExt"), g(KEY, "D2", "1", "HierExt"))
    add("Пропуск имён HierExt, частота > 100, %", g(v5key, "D2", ">100", "HierExt"), g(KEY, "D2", ">100", "HierExt"))
    add("ρ(log длины, пропуск имён HierExt)", g(v5key, "D_rho_hierext", "len", 0), g(KEY, "D_rho_hierext", "len", 0))
    add("Окно 3 предл.: случаи «<0,2 → ≥0,3», %", g(v5key, "B_multi", "share_multi_pct"),
        g(KEY, "B_multi", "share_multi_pct"))
    add("Выбор HierExt: прош. время, % глаголов", g(v5key, "B3", "Выбор HierExt", "Прош. вр., % глаголов"),
        g(KEY, "B3", "Выбор HierExt", "Прош. вр., % глаголов"))
    add("Эталон: прош. время, % глаголов", g(v5key, "B3", "Эталон: все", "Прош. вр., % глаголов"),
        g(KEY, "B3", "Эталон: все", "Прош. вр., % глаголов"))
    add("Хронология эталона, медиана ρ", g(v5key, "S1", "Хронология эталона: медиана ρ(порядок предл., блок источника)"),
        g(KEY, "S1", "Хронология эталона: медиана ρ(порядок предл., блок источника)"))
    add("ρ(слов источника, слов эталона)", g(v5key, "S1", "Спирмен ρ(слов источника, слов эталона)"),
        g(KEY, "S1", "Спирмен ρ(слов источника, слов эталона)"))
    add("Топ-5 центральных имён: HierExt, %", g(v5key, "S1", "Топ-5 центральных имён в HierExt, %"),
        g(KEY, "S1", "Топ-5 центральных имён в HierExt, %"))
    add("ruT5: чужие имена (strict), %", g(v5key, "F1", "Доля чужих имён (strict), %"),
        g(KEY, "F1", "все сиды", "Чужие имена (strict), % (среднее по док. с именами)"))
    add("Недостижимые: дореформенные (v5) / нормализованные дореформенные (v6), %",
        g(v5key, "B4", "before"), g(KEY, "B2", "A6b_normalization_kind|дореформенная, нормализована"))
    add("Oracle R2: дореформенные (v5) / нормализованные дореформенные (v6)",
        g(v5key, "A6_prereform", "дореформенная", "oracle_r2"),
        g(KEY, "A6b_normalization_kind", "дореформенная, нормализована", "oracle_r2"))
    add("HierExt R2: дореформенные (v5) / нормализованные дореформенные (v6)",
        g(v5key, "A6_prereform", "дореформенная", "hierext_r2"),
        g(KEY, "A6b_normalization_kind", "дореформенная, нормализована", "hierext_r2"))
    add("ε² Oracle по флагу дореформ. (v5) / нормализ. (v6)", (g(v5key, "A6_prereform_tests", "oracle_kw") or [None])[0],
        (g(KEY, "A6_normalized_tests", "oracle_kw") or [None])[0])
    g5p = (cmp_dir / "G2_hardest_docs.csv") if cmp_dir else None
    n5 = None
    if g5p is not None and g5p.exists():
        G25 = pd.read_csv(g5p)
        if "Дореформ." in G25.columns:
            n5 = float(G25["Дореформ."].astype(str).str.lower().isin(["true", "да", "1"]).sum())
    add("Дореформенных (v5) / нормализованных (v6) среди 10 самых трудных", n5,
        float(sum(1 for r in KEY.get("G2", []) if r.get("Нормализ."))))
    add("ruT5: самое частое начало, % выходов (среднее по сидам)",
        g(v5key, "F1", "Самое частое начало ruT5 (4 слова), % выходов"),
        g(KEY, "F1", "все сиды", "Его доля, % выходов"))
    add("ruT5: локальный повтор, %", g(v5key, "F1", "Локальный повтор слова (окно 10) ruT5, %"),
        g(KEY, "F1", "все сиды", "Локальный повтор слова (окно 10), %"))
    add("ruT5: пропуск чанков этапа 1, %", g(v5key, "F1", "Пропуск чанков на этапе 1, % (среднее по док.)"),
        g(KEY, "F1", "все сиды", "Этап 1: чанков [пропуск], % (среднее по док.)"))
    add("ruT5: вход этапа 2 обрезан, % док.", g(v5key, "F1", "Вход этапа 2 обрезан, % док."),
        g(KEY, "F1", "все сиды", "Вход этапа 2 обрезан, % док."))
    add("ruT5: ρ(log длины, R2)", g(v5key, "A1a_length_quartiles_tests", "rut5_rho", 0),
        g(KEY, "A1a_length_quartiles_tests", "rut5_rho", 0))
    tab = pd.DataFrame(rows)
    save("V5_regularities", "Ключевые числа анализа v5 и их значения на v6", tab,
         note="v5: results_v5/error_analysis/key_numbers.json (330 док.); v6: этот прогон. Наборы документов "
              "разные; уровни квартилей пересчитаны на каждом наборе.")
    KEY["V5_regularities"] = {r["Показатель"]: {"v5": r["v5"], "v6": r["v6"]} for r in rows}


# =========================================================================== main
def main():
    global pd, plt, RR_GLOBAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-cache", action="store_true", help="recompute per-document features")
    ap.add_argument("--compare-v5", default=None,
                    help="folder with the v5 error-analysis outputs (default results_v5/error_analysis if it exists)")
    ap.add_argument("--no-compare-v5", action="store_true")
    ap.add_argument("--runs-v5", default="runs_v5", help="v5 runs folder for per-document v5 metrics")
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
    cmp_dir = None
    if not args.no_compare_v5:
        cmp_dir = Path(args.compare_v5) if args.compare_v5 else ROOT / "results_v5" / "error_analysis"
        if not cmp_dir.is_absolute():
            cmp_dir = ROOT / cmp_dir
        if not cmp_dir.exists():
            print(f"  no v5 comparison folder {cmp_dir}; skipping v5 -> v6")
            cmp_dir = None
    runs_v5 = Path(args.runs_v5)
    if not runs_v5.is_absolute():
        runs_v5 = ROOT / runs_v5
    t0 = time.time()
    print(f"dataset: {data.DATA_DIR}")
    print("loading inputs ...", flush=True)
    exs, per, MT, preds, stage1 = load_inputs()
    print(f"  {len(per)} per-document metric rows, {len(preds)} prediction files ({time.time() - t0:.0f} s)")
    print("per-document features (multiprocessing) ...", flush=True)
    docs = run_workers(exs, preds, args.workers, not args.no_cache)
    print(f"  done ({time.time() - t0:.0f} s)")
    metas = {ex.id: ex.meta for sp in HELDOUT for ex in exs[sp]}
    D, RR, SR, NR, extra = build_frames(docs, metas)
    RR_GLOBAL = RR
    WM = {}
    allsys = SYS_ORDER + [s for _, _, s in IND_SYSTEMS]
    for c in set(m for m, _ in METRICS_A) | {"absent_strict_share", "names_n"}:
        if c in MT.columns:
            WM[c] = MT.pivot_table(index="id", columns="sys", values=c, dropna=False).reindex(columns=allsys)
    D["split"] = D["split"].astype(str)
    fams = make_families(D)
    slice_checks(D, WM)
    print("A slices ...", flush=True)
    analysis_A(D, WM, fams)
    analysis_ols(D, WM)
    fig_length(D, WM)
    fig_slices(fams, D, WM)
    print("B extractive ceiling ...", flush=True)
    analysis_B(D, RR, SR, WM, fams)
    analysis_B5(D, SR, WM)
    print("C positions ...", flush=True)
    ch_cov = analysis_C(D, RR, preds, WM, extra)
    print("D characters ...", flush=True)
    analysis_D(D, NR)
    print("E length budget ...", flush=True)
    analysis_E(D, WM)
    print("F abstractive ...", flush=True)
    analysis_F_generic(D, WM, preds, exs)
    F = analysis_F(D, WM, per, preds, stage1, exs)
    analysis_F5_seeds(D, per, F)
    print("G agreement ...", flush=True)
    analysis_G(D, WM, RR)
    print("I indicative ...", flush=True)
    analysis_I(D, RR, NR, WM, preds)
    analysis_H3(D, WM)
    print("S data structure ...", flush=True)
    analysis_S(D, RR, SR, extra, fams, ch_cov)
    KEY["corpus_means"] = {s: float(WM["rouge2_lemma_f"][s].mean()) for s in allsys}
    KEY["corpus_means_test"] = {s: float(WM["rouge2_lemma_f"][s].reindex(D.index[D.split == "test"]).mean())
                                for s in allsys}
    KEY["systems"] = {s: list(SEEDS_OF[s]) for s in allsys}
    print("V v5 -> v6 ...", flush=True)
    v5key = analysis_V(D, WM, per, cmp_dir, runs_v5) if cmp_dir else None
    regularities_table(v5key, cmp_dir)
    D.to_csv(OUT / "doc_features.csv", encoding="utf-8")
    RR.to_csv(OUT / "B0_reference_sentences.csv", index=False, encoding="utf-8")
    KEY["issues"] = ISSUES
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
    (OUT / "tables.md").write_text("# Error analysis (dataset v6): generated tables\n\nGenerated by "
                                   "scripts/92_error_analysis.py.\n\n" + "\n".join(TABLES), encoding="utf-8")
    print("issues:", ISSUES or "none")
    print(f"finished in {time.time() - t0:.0f} s; outputs in {OUT}")


if __name__ == "__main__":
    main()
