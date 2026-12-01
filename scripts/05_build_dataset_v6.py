#!/usr/bin/env python
"""Build the Briefly literary-summarization dataset v6 from v5.

One command, deterministic (seed 0), CPU only (no torch):

    $env:PYTHONIOENCODING="utf-8"; $env:PYTHONPATH="src"
    python scripts/05_build_dataset_v6.py

What it does (rules are documented in docs/DATASET_V6.md and in the README of the output folder):
  1. Verse removal. A window-level verse detector (logistic regression on line-shape, metre, rhyme and
     capitalisation signals, trained on the error-analysis seed labels plus hand labels listed below)
     scores sliding windows; a pair is removed when >= 60 % of its source text is verse. The decision is
     made per group_id (character-weighted verse share of the group) so that all parts of a work go together.
  2. Internal duplicate editions (the same text twice in one source) are detected with word 6-gram shingles
     on orthography-normalised text and cut at the start of the aligned second copy.
  3. Pre-reform orthography in sources is normalised (document-level gate, pymorphy3-guided rules).
  4. Cross-pair near-duplicate sources (8-gram Jaccard >= 0.8) are reported; identical sources are dropped.
  5. A review list of suspicious retained pairs is written. The v5 split of every retained pair is kept.

Outputs go to ../датасет_саммаризатора_2026-11-09_v6/ and docs/DATASET_V6.md.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent
V5_DIR = DATA_ROOT / 'датасет_саммаризатора_2026-11-04_v5'
V6_DIR = DATA_ROOT / 'датасет_саммаризатора_2026-11-09_v6'
# seed labels of the v5 error analysis (the v5 results folder was later archived as results_v5/)
SEED_FEATURES_CANDIDATES = [ROOT / 'results_v5' / 'error_analysis' / 'doc_features.csv',
                            ROOT / 'results' / 'error_analysis' / 'doc_features.csv']
DOC_PATH = ROOT / 'docs' / 'DATASET_V6.md'
SPLITS = ('train', 'validation', 'test')
VERSION_DATE = '2026-11-09'
SEED = 0

# ----------------------------------------------------------------------------------------------
# thresholds (all documented in docs/DATASET_V6.md)
VERSE_WINDOW_P = 0.5          # a block is verse when the mean probability of its windows >= 0.5
VERSE_REMOVE_SHARE = 0.6      # remove when >= 60 % of the characters are in verse blocks (group level)
VERSE_REVIEW_SHARE = 0.2      # 20-60 % -> review list
ORTHO_GATE = 0.005            # share of words with pre-reform letters / final hard sign
DUP_REPEAT_SHARE = 0.2        # share of 6-gram shingles that repeat inside the source
DUP_MIN_OVERLAP = 0.6         # both halves must cover each other this much to be cut
NEARDUP_JACCARD = 0.8         # cross-pair 8-gram Jaccard
REVIEW_RATIO_HIGH = 0.5
REVIEW_RATIO_LOW = 0.005
REVIEW_SIMILARITY = 0.2
REVIEW_FIRST_PERSON = 0.30
REVIEW_NORM_CHANGED = 0.25
REVIEW_UNKNOWN = 0.15         # share of pymorphy3-unknown words in the final source
REVIEW_MIXED_SCRIPT = 0.002   # share of Cyrillic words with Latin letters inside

# ----------------------------------------------------------------------------------------------
# hand labels for the verse detector (read by the builder from excerpts at 25/50/80 % of each text;
# label = the source is predominantly verse). Seed labels come from results/error_analysis/doc_features.csv
# (column `verse`, 330 validation/test documents); a hand label overrides a seed label.
HAND_LABELS = {
    '837e95239ce7986c4c3d': (1, 'Слуга двух господ — стихотворный перевод (пятистопный ямб); метка error analysis «проза» исправлена'),
    '12dc12e325ea34760bc9': (0, 'Путешествие пилигрима — проза, диалоги с сокращёнными именами'),
    'f84da70232731cd35d71': (0, 'Потерянный рай — прозаический перевод'),
    '393f5a3fb835833892f2': (0, 'Вавилонская библиотека — проза с жёстким переносом строк'),
    '0760008e54832eb98d7a': (0, 'Задонщина — древнерусская проза'),
    'd5797b833f1882cbabf7': (0, 'Поучение Владимира Мономаха — древнерусская проза'),
    'e0af9e56d750d97737d6': (1, 'Думы Рылеева — стихи плюс большой прозаический комментарий'),
    'f304ae5f70a29644d0fb': (0, 'Двенадцать месяцев — прозаическая пьеса'),
    'cd4378c61b19715179f4': (1, 'Антоний и Клеопатра — стихотворный перевод, дореформенный'),
    '680aba6f94d97f0b8aa6': (0, 'Кровавая свадьба — проза со стихотворными сценами'),
    'eab0683edc8a11f05f5d': (0, 'Баня (Маяковский) — прозаическая пьеса'),
    '2cca0bec81aaf83868b4': (1, 'Владимир Маяковский (трагедия) — стихи, строки со строчной буквы'),
    '8847820ba9e74b72b16b': (1, 'Сон в летнюю ночь — стихотворный перевод, дореформенный'),
    'ca289496a2a94bb4b3a9': (1, 'Хорошо! — стихи лесенкой'),
    '62e2a1818deaf1b80920': (1, 'Повесть о Горе и Злочастии — народный стих, строки со строчной'),
    '042bdff489db55717e4e': (0, 'Песня о Соколе — ритмическая проза'),
    '554f948600c49beea85d': (1, 'Мария Стюарт — стихотворный перевод, дореформенный'),
    '73d87f9a184257d506ee': (1, 'Тартюф — стихотворный перевод'),
    'ab35af109589f5106f06': (1, 'Евгений Онегин — роман в стихах (с прозаическими примечаниями)'),
    'c7ea094fc4401a35b69a': (0, 'Много шума из ничего — преимущественно проза'),
    '1638f01102a6215b4225': (1, 'Горе от ума — комедия в стихах'),
    '9664af5016615df99063': (1, 'Борис Годунов — стихотворная драма, строки слиты'),
    'fc7c9e68d86c2845d441': (1, 'Конёк-Горбунок — стихотворная сказка'),
    '32fee6923562f770cd5f': (1, 'Кому на Руси жить хорошо — поэма, строки слиты'),
    '2213c84433bc2843cd7f': (1, 'Илья Муромец (А. К. Толстой) — баллада'),
    '69a4b562af827ca6f859': (1, 'Сказка о мёртвой царевне — стихотворная сказка, строки слиты'),
    '6b71b10a394726769cd8': (1, 'Двенадцать (Блок) — поэма'),
    'b1a39feddc82462042f3': (1, 'Подщипа (Крылов) — шутотрагедия в стихах'),
    '74e22ca946834ee61603': (1, 'Мцыри — поэма, строки слиты'),
    '83923bb4ecbcafb876b5': (1, 'Руслан и Людмила — поэма'),
    'a3acdf8133c948f7df65': (1, 'Мальтийский еврей — преимущественно белый стих'),
    '9396020d8b39aa888981': (0, 'Ревизор — прозаическая пьеса'),
    '94cb2ebf8d720dcdf926': (0, 'Мёртвые души — проза'),
    '0a21cc24ee2795e6615c': (0, 'Вишнёвый сад — прозаическая пьеса'),
    'a30b16f0409b429cf435': (0, 'Дни Турбиных — прозаическая пьеса'),
    'c8fda5d8cda28db2d1b3': (0, 'Лето Господне — проза'),
    '299130cc50656930945d': (0, 'Жизнь Человека — прозаическая пьеса'),
    '0e51ce8b7e7ab309ed88': (0, 'Сквозь зеркало — проза со вставными стихами'),
    'aaa00ff8fe3abd751a91': (0, 'Рикки-Тикки-Тави — проза с песней'),
    'b24b0484ec876213d120': (0, 'Виндзорские насмешницы — преимущественно проза'),
    '1e1de48cdaad85be5772': (0, 'Незабвенная — проза'),
    '5780fd7d60c21c965861': (0, 'Выбор богов — проза'),
    '18377b2abc6239c7424a': (0, 'Золотой ключик — проза'),
    '381a319f1e7b6e5ab862': (0, 'Смерть коммивояжёра — прозаическая пьеса'),
    'b4cd9bb8ec6a50901fdd': (0, 'Слепые (Метерлинк) — прозаическая пьеса'),
    '309c8b4bdc7d298ffd6c': (0, 'Орфей (Кокто) — прозаическая пьеса'),
    'd9957007402b2811f0e0': (0, 'Медной горы Хозяйка — проза'),
    '6f7265aa80977c038276': (0, 'Пирог (Крылов) — прозаическая комедия'),
    '79efd017f4071c745766': (0, 'Урок дочкам (Крылов) — прозаическая комедия'),
    '03bb89b366905d0c13fa': (0, 'Война и мир — проза'),
    '05b5f57dbc604a121015': (0, 'Колобок — прозаическая сказка с повторяющейся песенкой'),
    'eb7b7d466a743201302b': (0, 'Оно (Эко) — проза с жёстким переносом строк'),
}

# explicit verse decisions (dataset owner, 2026-11-09); applied to the whole group_id of each listed pair
VERSE_MANUAL_KEEP = {
    '05b5f57dbc604a121015': 'Колобок — прозаическая сказка с повторяющейся песенкой (детектор: 0,67)',
}
VERSE_MANUAL_REMOVE = {
    '8847820ba9e74b72b16b': 'Сон в летнюю ночь — стихотворный перевод; доля стиха занижена прозаическим предисловием и примечаниями',
    'e0af9e56d750d97737d6': 'Думы Рылеева — стихи; доля стиха занижена прозаическим комментарием',
}

# sanity titles from the brief: (regex over "title | authors", expected decision)
SANITY_TITLES = [
    (r'^Евгений Онегин', 'remove', 'Евгений Онегин (целое и главы)'), (r'^Горе от ума', 'remove', 'Горе от ума (целое и действия)'),
    (r'^Борис Годунов', 'remove', 'Борис Годунов'), (r'^Руслан и Людмила', 'remove', 'Руслан и Людмила'),
    (r'^Мцыри', 'remove', 'Мцыри'), (r'^Кому на Руси жить хорошо', 'remove', 'Кому на Руси жить хорошо (целое и части)'),
    (r'^Илья Муромец', 'remove', 'былина «Илья Муромец»'), (r'^Дюк Степанович', 'remove', 'былина «Дюк Степанович»'),
    (r'^Чурила Пл[её]нкович', 'remove', 'былина «Чурила Плёнкович»'), (r'^Садко', 'remove', 'былина «Садко»'),
    (r'^Сказка о царе Салтане', 'remove', 'Сказка о царе Салтане'), (r'^Конёк-Горбунок', 'remove', 'Конёк-Горбунок'),
    (r'^Подщипа', 'remove', 'Крылов: «Подщипа» (в стихах; басен Крылова в v5 нет)'),
    (r'^Мёртвые души', 'keep', 'Мёртвые души (целое и главы)'), (r'^Война и мир', 'keep', 'Война и мир (целое и главы)'),
    (r'^Ревизор', 'keep', 'Ревизор (целое и действия)'), (r'^Вишнёвый сад', 'keep', 'Вишнёвый сад (целое и действия)'),
    (r'^Дни Турбиных', 'keep', 'Дни Турбиных'), (r'\| Антон Чехов$', 'keep', 'все пары Чехова (рассказы и пьесы)'),
    (r'^(Пирог|Урок дочкам|Модная лавка) \| Иван Крылов', 'keep', 'Крылов: прозаические комедии «Пирог», «Урок дочкам», «Модная лавка»'),
]

# ==============================================================================================
# 1. Orthography normalisation
# ==============================================================================================
_MORPH = None


def morph():
    global _MORPH
    if _MORPH is None:
        import pymorphy3
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


_KNOWN = {}


def known(w):
    w = w.lower()
    r = _KNOWN.get(w)
    if r is None:
        r = _KNOWN[w] = morph().word_is_known(w)
    return r


CYR = 'А-Яа-яЁёѢѣІіѲѳѴѵꙊꙋ'
TOKEN_RE = re.compile(r'[A-Za-z' + CYR + r']+')
HAS_CYR = re.compile('[' + CYR + ']')
HAS_LAT = re.compile('[A-Za-z]')
OLD_CHARS = re.compile('[ѢѣІіѲѳѴѵ]')
CONS = set('бвгджзклмнпрстфхцчшщБВГДЖЗКЛМНПРСТФХЦЧШЩ')
FINAL_HARD = re.compile(r'[бвгджзклмнпрстфхцчшщБВГДЖЗКЛМНПРСТФХЦЧШЩ][ъЪ]$')
CHARMAP = str.maketrans({'ѣ': 'е', 'Ѣ': 'Е', 'ѳ': 'ф', 'Ѳ': 'Ф', 'ѵ': 'и', 'Ѵ': 'И', 'ꙋ': 'у', 'Ꙋ': 'У'})
IMAP = str.maketrans({'і': 'и', 'І': 'И'})
LATIN_I = str.maketrans({'i': 'і', 'I': 'І'})
FUNC_WORDS = {'онѣ': 'они', 'однѣ': 'одни', 'однѣхъ': 'одних', 'однѣмъ': 'одним', 'однѣми': 'одними',
              'ея': 'её', 'нея': 'неё'}
ENDINGS = [('аго', ('ого', 'его')), ('яго', ('его',)), ('ыя', ('ые',)), ('ія', ('ие',))]  # -аго -> -его after sibilants
PREFIX_RE = re.compile(r'^(без|из|раз|воз|низ|чрез|через)(?=[кпстфхцчшщ])')
UKR_RE = re.compile('[ЄєЇїҐґ]')


def match_case(src, new):
    if len(src) > 1 and src.isupper():
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def prereform_share(text):
    """Share of Cyrillic words with ѣ/і/ѳ/ѵ or a word-final ъ after a consonant."""
    k = n = 0
    for w in TOKEN_RE.findall(text):
        if HAS_CYR.search(w):
            n += 1
            if OLD_CHARS.search(w) or FINAL_HARD.search(w):
                k += 1
    return (k / n if n else 0.0), n


def is_ukrainian(text):
    """Ukrainian-language source: Ukrainian-only letters (є, ї, ґ) are frequent (> 0.2 % of words)."""
    return len(UKR_RE.findall(text)) / max(1, len(TOKEN_RE.findall(text))) > 0.002


class Normalizer:
    """Token-level pre-reform -> modern spelling. Rules (in order):
    R0 Latin i/I inside a Cyrillic word -> і/І;  R4 function-word dictionary (онѣ, однѣ, ея, нея ...);
    R1 ѣ->е, ѳ->ф, ѵ->и, ꙋ->у;  R2 word-final ъ after a consonant removed (also before hyphen/apostrophe);
    R3 endings -аго->-ого (or -его: хорошаго->хорошего), -яго->-его, -ыя->-ые, -ія->-ие, only if the candidate is known to pymorphy3 and the
    plain form is not;  R3b prefix без-/из-/раз-/воз-/низ-/чрез-/через- + voiceless consonant: з->с under the same
    pymorphy3 condition;  R1b і->и.  Historical lexis, archaic verb forms and capitalisation are kept."""

    def __init__(self):
        self.subs = collections.Counter()
        self.ambiguous = collections.Counter()
        self.rules = collections.Counter()
        self.changed = 0
        self.tokens = 0

    def word(self, w):
        lw = w.lower()
        if lw in FUNC_WORDS:
            self.rules['R4_function_word'] += 1
            return match_case(w, FUNC_WORDS[lw])
        x = w.translate(CHARMAP)
        if x != w:
            self.rules['R1_char_map'] += 1
        if len(x) >= 2 and x[-1] in 'ъЪ' and x[-2] in CONS:
            x = x[:-1]
            self.rules['R2_final_hard_sign'] += 1
        plain = x.translate(IMAP)
        lx = x.lower()
        for old, news in ENDINGS:
            if lx.endswith(old) and len(lx) > len(old):
                kp = known(plain)
                for new in news:
                    cand = (x[:-len(old)] + match_case(x[-len(old):], new)).translate(IMAP)
                    if known(cand):
                        if not kp:
                            self.rules['R3_ending_' + old + '_' + new] += 1
                            plain = cand
                        else:
                            self.ambiguous[(plain.lower(), cand.lower())] += 1
                        break
                break
        lp = plain.lower()
        m = PREFIX_RE.match(lp)
        if m and not known(lp):
            p = m.group(1)
            cand = p[:-1] + 'с' + lp[len(p):]
            if known(cand):
                plain = match_case(plain, cand)
                self.rules['R3b_prefix_z_s'] += 1
        if 'і' in x or 'І' in x:
            self.rules['R1b_i'] += 1
        return plain

    def _sub(self, m):
        src = m.group(0)
        if not HAS_CYR.search(src):
            return src
        self.tokens += 1
        w = src.translate(LATIN_I) if ('i' in src or 'I' in src) else src
        out = self.word(w)
        if out != src:
            self.changed += 1
            self.subs[(src.lower(), out.lower())] += 1
        return out

    def normalize(self, text):
        return TOKEN_RE.sub(self._sub, text)


def normalize_text(text):
    n = Normalizer()
    return n.normalize(text), n


def ocr_hard_sign_fix(text):
    """Modern (non-gated) texts: a word-final ъ after a consonant is an OCR error for ь when the ь-form is known
    to pymorphy3 and the ъ-form is not (сказатъ -> сказать). Other residual tokens are left untouched."""
    subs = collections.Counter()

    def sub(m):
        w = m.group(0)
        if not HAS_CYR.search(w) or OLD_CHARS.search(w) or not FINAL_HARD.search(w):
            return w
        cand = w[:-1] + ('Ь' if w[-1] == 'Ъ' else 'ь')
        if known(cand) and not known(w):
            subs[(w.lower(), cand.lower())] += 1
            return cand
        return w
    return TOKEN_RE.sub(sub, text), subs


HOMOGLYPH_MAP = {'a': 'а', 'c': 'с', 'e': 'е', 'o': 'о', 'p': 'р', 'x': 'х', 'y': 'у',
                  'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н', 'K': 'К', 'M': 'М', 'O': 'О', 'P': 'Р',
                  'T': 'Т', 'X': 'Х'}
HOMOGLYPH_TABLE = str.maketrans(HOMOGLYPH_MAP)
CYR_ONLY = re.compile('^[' + CYR + ']+$')


def mixed_script_stats(text):
    cyr_words = [w for w in TOKEN_RE.findall(text) if HAS_CYR.search(w)]
    mixed = sum(1 for w in cyr_words if HAS_LAT.search(w))
    return dict(count=mixed, share=round(mixed / max(1, len(cyr_words)), 5))


def homoglyph_fixable(w):
    """Token with Cyrillic letters whose Latin letters are all Cyrillic look-alikes."""
    if not HAS_CYR.search(w) or not HAS_LAT.search(w):
        return False
    return bool(CYR_ONLY.match(w.translate(HOMOGLYPH_TABLE)))


def fix_homoglyphs(text):
    """OCR homoglyphs: Latin a c e o p x y A B C E H K M O P T X inside an otherwise Cyrillic token -> Cyrillic."""
    subs = collections.Counter()

    def sub(m):
        w = m.group(0)
        if homoglyph_fixable(w):
            new = w.translate(HOMOGLYPH_TABLE)
            subs[(w, new)] += 1
            return new
        return w
    return TOKEN_RE.sub(sub, text), subs


def residual_tokens(text):
    out = collections.Counter()
    for w in TOKEN_RE.findall(text):
        if HAS_CYR.search(w) and (OLD_CHARS.search(w) or FINAL_HARD.search(w)):
            out[w] += 1
    return out


def word_tokens(text):
    return [w.lower() for w in TOKEN_RE.findall(text) if HAS_CYR.search(w) and len(w) >= 2]


def unknown_share(text, max_tokens=None):
    ws = word_tokens(text)
    if max_tokens and len(ws) > max_tokens:
        step = len(ws) / max_tokens
        ws = [ws[int(i * step)] for i in range(max_tokens)]
    if not ws:
        return 0.0
    return sum(1 for w in ws if not known(w)) / len(ws)


UNIT_CASES = [
    ('въ домѣ стараго князя', 'в доме старого князя'),
    ('онѣ были однѣ', 'они были одни'),
    ('благо', 'благо'),
    ('Россія', 'Россия'),
    ('объявилъ', 'объявил'),
    ('изъ-за', 'из-за'),
    ('какъ-то разъ', 'как-то раз'),
    ('Яго и Сантьяго', 'Яго и Сантьяго'),
    ('Чикаго', 'Чикаго'),
    ('синія волны', 'синие волны'),
    ('новыя книги', 'новые книги'),
    ('съѣздъ', 'съезд'),
    ('ея лицо', 'её лицо'),
    ('Ея лицо', 'Её лицо'),
    ('разсказъ', 'рассказ'),
    ('ВЕЛИКАГО КНЯЗЯ', 'ВЕЛИКОГО КНЯЗЯ'),
    ('Ѳедоръ', 'Федор'),
    ('мѵро', 'миро'),
    ('Евгенiя', 'Евгения'),
    ('подъ столомъ', 'под столом'),
    ('Hello, world', 'Hello, world'),
    ('всякаго свѣтлаго', 'всякого светлого'),
    ('исторія', 'история'),
    ('внимания', 'внимания'),
    ('малейшаго хорошаго', 'малейшего хорошего'),
    ('д\'Артаньянъ', 'д\'Артаньян'),
]


def run_unit_tests():
    fails = []
    for src, exp in UNIT_CASES:
        got, _ = normalize_text(src)
        if got != exp:
            fails.append({'input': src, 'expected': exp, 'got': got})
    fixed, _ = ocr_hard_sign_fix('сказатъ правду, Кнохъ')
    if fixed != 'сказать правду, Кнохъ':
        fails.append({'input': 'сказатъ правду, Кнохъ', 'expected': 'сказать правду, Кнохъ', 'got': fixed})
    return fails


# ==============================================================================================
# 2. Verse detector
# ==============================================================================================
VOWELS = set('аеёиоуыэюяaeiouyѣіѵ')
HEADER_RE = re.compile(r'^\s*((глава|часть|действие|действіе|явление|явленіе|сцена|акт|книга|том|песнь|картина|пролог|'
                       r'эпилог|chapter|part|book)\b[^.!?]{0,60}|[IVXLCDMІ]+\.?|\d+\.?|[*\s\-–—_=~.•·]+)\s*$', re.I)
LEADNUM = re.compile(r'^\d{1,4}\s+(?=\S)')
END_PUNCT = re.compile(r'[.!?…]["»”’)\]\s—–\-]*$')
OPEN_END = re.compile(r'[.!?…:]["»”’)\]\s—–\-]*$')
WORD_RE = re.compile(r'[A-Za-zА-Яа-яЁёѢѣІіѲѳѴѵ]+')
INLINE_CAP = re.compile(r'(?<=[a-zа-яёѣіѳѵ,;:])[ \t]+([A-ZА-ЯЁѢІѲѴ][a-zа-яёѣіѳѵ]+)')
CAPWORD = re.compile(r'(?<=\S)(\s+)(?=([A-ZА-ЯЁѢІѲѴ][a-zа-яёѣіѳѵ]*))')
SENT_END = re.compile(r'[.!?…]+(?=[\s"»”)]|$)')
TITLE_RE = re.compile(r'стих|поэм|баллад|былин|песн|сонет|\bод[аыу]\b|элеги|басн|в стихах', re.I)
PROPER_TAGS = ('Name', 'Surn', 'Patr', 'Geox', 'Orgn', 'Trad')
FUNC_POS = {'CONJ', 'PREP', 'NPRO', 'PRCL', 'ADVB', 'INTJ', 'PRED'}  # typical starts of verse lines
BLOCK_CHARS = 1500
MIN_BLOCK_CHARS = 300
LONG_LINE = 150
VERSE_FEATURES = ['share_len_15_70', 'share_cap_start', 'share_no_end_punct', 'cv_vowels', 'rhyme',
                  'log_lines_per_sentence', 'cap_after_open_line', 'inline_caps_excess', 'segment_regularity',
                  'segment_rhyme', 'share_short_open', 'title_marker']


def title_marker(title, authors):
    t = title.lower()
    a = ' '.join(authors).lower()
    if TITLE_RE.search(t):
        return 1
    if 'сказка' in t and any(x in a for x in ('пушкин', 'ершов', 'жуковск')):
        return 1
    return 0


def first_alpha(s):
    for c in s:
        if c.isalpha():
            return c
    return ''


def _letters(s):
    return re.sub(r'[^a-zа-яёѣіѳѵ]+', '', s.lower())


def is_speaker_or_direction(s):
    if s.startswith('(') or s.startswith('['):
        return True
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters) and len(s) < 80:
        return True
    if len(s.split()) <= 3 and first_alpha(s).isupper() and not re.search(r'[,;!?…]', s) and len(s) <= 40:
        return True
    return False


def doc_lines(text, title='', authors=()):
    """Content lines (stripped) with their char offsets; headers, title/author lines, speaker cues and
    stage directions are dropped."""
    tnorm = _letters(title)[:25]
    anorm = {_letters(a) for a in authors if a}
    out = []
    pos = 0
    for raw in text.split('\n'):
        start = pos
        pos += len(raw) + 1
        s = raw.strip()
        if not s:
            continue
        s = LEADNUM.sub('', s)
        if not any(c.isalpha() for c in s) or HEADER_RE.match(s) or is_speaker_or_direction(s):
            continue
        if len(s) < 120:
            ln = _letters(s)
            if ln and ((tnorm and (ln.startswith(tnorm) or tnorm.startswith(ln))) or ln in anorm):
                continue
        out.append((s, start))
    return out


def tail2(s):
    t = [c for c in s.lower() if c.isalpha()]
    return ''.join(t[-2:]) if len(t) >= 2 else None


def vowels(s):
    return sum(1 for c in s.lower() if c in VOWELS)


def accepted_caps(text):
    """Capitalised words right after a lowercase letter or , ; : that count as starts of merged verse lines:
    not a proper name (pymorphy3) and either rare (<= 2 such uses) or at least as frequent in lowercase."""
    low = collections.Counter(w for w in WORD_RE.findall(text) if w[0].islower())
    mid = collections.Counter(INLINE_CAP.findall(text))
    acc, func = set(), set()
    for w, c in mid.items():
        if c <= 2 or low.get(w.lower(), 0) >= c:
            p = morph().parse(w)[0]
            if not any(g in p.tag for g in PROPER_TAGS):
                acc.add(w.lower())
                if p.tag.POS in FUNC_POS:
                    func.add(w.lower())
    return acc, func


def segments(s, acc):
    acc = acc[0]
    out = []
    last = 0
    for m in CAPWORD.finditer(s):
        prev = s[m.start() - 1]
        if prev in '.!?…' or m.group(2).lower() in acc:
            out.append(s[last:m.start()])
            last = m.end()
    out.append(s[last:])
    return [x for x in out if x.strip()]


NCOL = 22


def verse_like_line(s, L, ic, nw):
    """Line that can be a verse line: at most 100 characters, or a long line with merged-verse capitals
    (>= 1 accepted inline capital per 20 words). Only such lines of verse blocks count as verse characters."""
    if L <= 100:
        return True
    return ic * 20 >= nw


def line_stats(lines, acc_func):
    acc, func = acc_func
    n = len(lines)
    S = np.zeros((n, NCOL))
    tl = [tail2(s) for s in lines]
    caps = [first_alpha(s).isupper() for s in lines]
    for i, s in enumerate(lines):
        L = len(s)
        v = vowels(s)
        ws = WORD_RE.findall(s)
        icw = [w.lower() for w in INLINE_CAP.findall(s) if w.lower() in acc]
        ic = len(icw)
        icf = sum(1 for w in icw if w in func)
        opened = len(ws) >= 3 and not OPEN_END.search(s) and i < n - 1
        rt = rh = 0
        if tl[i] is not None and i < n - 1:
            rt = 1
            if tl[i] == tl[i + 1] or (i + 2 < n and tl[i] == tl[i + 2]):
                rh = 1
        sn = svs = svq = srt = srh = 0
        if L > LONG_LINE:
            segs = segments(s, acc_func)
            sv = [vowels(x) for x in segs]
            st = [tail2(x) for x in segs]
            for j, x in enumerate(sv):
                if x > 0:
                    sn += 1
                    svs += x
                    svq += x * x
                if st[j] is not None and j < len(segs) - 1:
                    srt += 1
                    if st[j] == st[j + 1] or (j + 2 < len(segs) and st[j] == st[j + 2]):
                        srh += 1
        S[i] = (1, 15 <= L <= 70, caps[i], not END_PUNCT.search(s), v > 0, v, v * v, rt, rh,
                len(SENT_END.findall(s)), opened, opened and caps[i + 1], len(ws), ic,
                sn, svs, svq, srt, srh, L <= 50 and not END_PUNCT.search(s), icf,
                L if verse_like_line(s, L, ic, len(ws)) else 0)
    return S


def _cv(n, s, q):
    if n <= 1:
        return 1.0
    mean = s / n
    var = max(0.0, q / n - mean * mean)
    return math.sqrt(var) / mean if mean > 0 else 1.0


def feats_from_sum(t, tmark):
    n = t[0]
    if n == 0:
        return None
    cv = _cv(t[4], t[5], t[6])
    rhyme = t[8] / t[7] if t[7] else 0.0
    lps = n / max(1.0, t[9])
    cao = (t[11] + 1.0) / (t[10] + 2.0)
    inline = 1000.0 * t[13] / max(1.0, t[12])
    # merged verse starts lines with conjunctions/pronouns/prepositions; 18th-century prose capitalises nouns
    func_share = t[20] / t[13] if t[13] else 0.0
    inline_excess = min(max(inline - 15.0, 0.0) / 15.0, 3.0) * min(1.0, func_share / 0.25)
    if t[14] >= 8:
        seg_regular = max(0.0, 1.0 - _cv(t[14], t[15], t[16]))
        seg_rhyme = t[18] / t[17] if t[17] else 0.0
    else:
        seg_regular = seg_rhyme = 0.0
    return [t[1] / n, t[2] / n, t[3] / n, min(cv, 3.0), rhyme, math.log(min(max(lps, 0.01), 20.0)), cao,
            inline_excess, seg_regular, seg_rhyme, t[19] / n, float(tmark)]


def verse_windows(text, title, authors):
    lines = doc_lines(text, title, authors)
    if not lines:
        return dict(bchars=[], spans=[], wins=[], docf=None)
    acc = accepted_caps(text)
    tm = title_marker(title, authors)
    S = line_stats([s for s, _ in lines], acc)
    total = sum(len(s) for s, _ in lines)
    block_chars = min(BLOCK_CHARS, max(MIN_BLOCK_CHARS, total // 10))  # short texts get smaller blocks
    bidx, cur, size = [], [], 0
    for i, (s, _) in enumerate(lines):
        cur.append(i)
        size += len(s)
        if size >= block_chars:
            bidx.append(cur)
            cur, size = [], 0
    if cur:
        if bidx and size < block_chars / 2:
            bidx[-1].extend(cur)
        else:
            bidx.append(cur)
    B = np.array([S[b].sum(0) for b in bidx])
    bchars = [int(sum(len(lines[i][0]) for i in b)) for b in bidx]
    vchars = [int(B[k][21]) for k in range(len(bidx))]
    spans = [(0, len(bidx))] if len(bidx) <= 3 else [(i, i + 3) for i in range(len(bidx) - 2)]
    wins = [feats_from_sum(B[a:b].sum(0), tm) for a, b in spans]
    return dict(bchars=bchars, vchars=vchars, spans=spans, wins=wins, docf=feats_from_sum(S.sum(0), tm))


def verse_share(vw, model):
    """Verse share: characters of verse-like lines inside blocks whose mean window probability >= VERSE_WINDOW_P,
    divided by all content characters; also the character-weighted mean block probability."""
    if not vw['wins']:
        return 0.0, 0.0
    p = model.predict_proba(np.array(vw['wins']))[:, 1]
    nb = len(vw['bchars'])
    acc = np.zeros(nb)
    cnt = np.zeros(nb)
    for (a, b), q in zip(vw['spans'], p):
        acc[a:b] += q
        cnt[a:b] += 1
    cnt[cnt == 0] = 1
    bp = acc / cnt
    bc = np.array(vw['bchars'], float)
    vc = np.array(vw['vchars'], float)
    tot = bc.sum()
    if tot == 0:
        return 0.0, 0.0
    return float(vc[bp >= VERSE_WINDOW_P].sum() / tot), float((bp * bc).sum() / tot)


def fit_verse_model(vws, labels):
    from sklearn.linear_model import LogisticRegression
    X, y, w = [], [], []
    for i, lab in labels.items():
        wins = [f for f in vws[i]['wins'] if f]
        for f in wins:
            X.append(f)
            y.append(lab)
            w.append(1.0 / len(wins))
    X, y, w = np.array(X), np.array(y), np.array(w)
    npos = sum(1 for v in labels.values() if v == 1)
    nneg = len(labels) - npos
    w[y == 1] *= len(labels) / (2.0 * npos)
    w[y == 0] *= len(labels) / (2.0 * nneg)
    m = LogisticRegression(C=1.0, max_iter=5000, random_state=SEED)
    m.fit(X, y, sample_weight=w)
    return m


# ==============================================================================================
# 3. Shingles: internal duplicate editions and cross-pair near-duplicates
# ==============================================================================================
SH_WORD = re.compile(r'\w+')


def splitmix(x):
    with np.errstate(over='ignore'):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _word_hash(w):
    return int.from_bytes(hashlib.blake2b(w.encode('utf-8'), digest_size=8).digest(), 'little')


def shingle_hashes(text, k):
    """Hashes of word k-grams (lowercase, ё folded to е); word hashes are deterministic (blake2b)."""
    toks = SH_WORD.findall(text.lower().replace('ё', 'е'))
    cache = {}
    ids = np.fromiter((cache[t] if t in cache else cache.setdefault(t, _word_hash(t)) for t in toks),
                      np.uint64, len(toks))
    n = len(ids) - k + 1
    if n <= 0:
        return np.zeros(0, np.uint64), toks
    h = np.zeros(n, np.uint64)
    with np.errstate(over='ignore'):
        for j in range(k):
            h = splitmix(h ^ (ids[j:j + n] + np.uint64((j + 1) * 0x632BE59BD9B4E019 & 0xFFFFFFFFFFFFFFFF)))
    return h, toks


def internal_dup(text, k=6, run=30):
    sh, toks = shingle_hashes(text, k)
    n = len(sh)
    res = dict(repeat_share=0.0, n_shingles=int(n))
    if n < 200:
        return res
    uniq, inv, cnt = np.unique(sh, return_inverse=True, return_counts=True)
    res['repeat_share'] = round(float((cnt[inv] > 1).mean()), 4)
    if res['repeat_share'] < DUP_REPEAT_SHARE:
        return res
    order = np.argsort(inv, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    first_of_u = np.empty(len(uniq), np.int64)
    first_of_u[inv[order[starts]]] = order[starts]
    prev = first_of_u[inv]
    prev[prev == np.arange(n)] = -1
    head = max(50, int(0.05 * n))
    B = None
    for j in np.flatnonzero((prev >= 0) & (prev <= head)):
        if j < 0.2 * n:
            continue
        win = prev[j:j + run]
        if len(win) == run and (win >= 0).mean() >= 0.8:
            B = int(j)
            break
    res['aligned_start_word'] = B
    if B is None:
        return res
    A = set(sh[:B].tolist())
    C = set(sh[B:].tolist())
    inter = len(A & C)
    res['second_in_first'] = round(inter / max(1, len(C)), 4)
    res['first_in_second'] = round(inter / max(1, len(A)), 4)
    res['aligned_to_word'] = int(prev[B])
    return res


def word_char_offset(text, word_index):
    for i, m in enumerate(SH_WORD.finditer(text.lower().replace('ё', 'е'))):
        if i == word_index:
            return m.start()
    return len(text)


# ==============================================================================================
# 4. Review features
# ==============================================================================================
FP_PRON = {'я', 'мы', 'мне', 'меня', 'мной', 'мною', 'нас', 'нам', 'нами'}
SPEAKER_LINE = re.compile(r'^([А-ЯЁ][а-яё]+(?:[ -][А-ЯЁ]?[а-яё]+)?|[А-ЯЁ]{2,}(?:[ -][А-ЯЁ]{2,})?)\s*(\([^)]*\))?\s*'
                          r'(?:[.:]+\s*\S.*|[.:]?\s*)$')
DIALOGUE_START = re.compile(r'^\s*[—–\-«"„]')
QUOTED = re.compile(r'«[^»]*»|"[^"]*"|„[^“”]*[“”]')
SENT_SPLIT = re.compile(r'(?<=[.!?…])\s+')
_FP_CACHE = {}


def _is_first_person_verb(w):
    r = _FP_CACHE.get(w)
    if r is None:
        p = morph().parse(w)[0]
        r = _FP_CACHE[w] = ('VERB' in p.tag and '1per' in p.tag)
    return r


def first_person_profile(text, max_sents=1500):
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return dict(drama=False, first_person_share=None, n_sentences=0)
    speaker = sum(1 for l in lines if len(l) < 400 and SPEAKER_LINE.match(l)) / len(lines)
    drama = speaker >= 0.25
    sents = []
    for l in lines:
        if DIALOGUE_START.match(l):
            continue
        l = QUOTED.sub(' ', l)
        sents.extend(s for s in SENT_SPLIT.split(l) if len(s) > 15)
    if len(sents) > max_sents:
        step = len(sents) / max_sents
        sents = [sents[int(i * step)] for i in range(max_sents)]
    if len(sents) < 20:
        return dict(drama=drama, speaker_line_share=round(speaker, 3), first_person_share=None, n_sentences=len(sents))
    k = 0
    for s in sents:
        ws = [w.lower() for w in TOKEN_RE.findall(s)]
        if any(w in FP_PRON for w in ws) or any(_is_first_person_verb(w) for w in ws if len(w) > 2):
            k += 1
    return dict(drama=drama, speaker_line_share=round(speaker, 3), first_person_share=round(k / len(sents), 4),
                n_sentences=len(sents))


ESSAY_MARK = re.compile(r'(?<![А-Яа-яЁё])(роман|повест(?!вов)|произведени|автор|написан|сюжет|образ)[а-яё]*', re.I)
ESSAY_EXCLUDE = re.compile(r'таким образом|главным образом|образом жизни|образ жизни|(?<![А-Яа-яЁё])образом(?![а-яё])', re.I)


def essay_markers(summary):
    """Distinct marker stems in the first two sentences of the reference (critical-essay heuristic)."""
    from razdel import sentenize
    ss = [s.text for s in sentenize(summary[:3000])][:2]
    found = set()
    for s in ss:
        s2 = ESSAY_EXCLUDE.sub(' ', s)
        for m in ESSAY_MARK.finditer(s2):
            word = m.group(0)
            stem = m.group(1).lower()
            if stem == 'роман' and word[0].isupper() and m.start() > 0:
                continue  # «Роман» as a personal name inside the sentence
            found.add(stem)
    return sorted(found), ' '.join(ss)[:300]


# ==============================================================================================
# workers
# ==============================================================================================

def stage1_worker(args):
    """Verse windows + v5 statistics for one pair."""
    pid, text, title, authors = args
    vw = verse_windows(text, title, authors)
    share, nwords = prereform_share(text)
    return pid, vw, dict(prereform_share=share, ukrainian=is_ukrainian(text), words=len(TOKEN_RE.findall(text)))


def sentence_pairs(orig, rng, k=6):
    """Up to k (before, after) sentence pairs with at least one changed word."""
    cands = []
    for line in orig.split('\n'):
        for s in SENT_SPLIT.split(line.strip()):
            if 40 <= len(s) <= 260 and (OLD_CHARS.search(s) or re.search(r'[бвгджзклмнпрстфхцчшщ][ъЪ](?![а-яё])', s)):
                cands.append(s)
    if not cands:
        return []
    picks = rng.sample(cands, min(k, len(cands)))
    out = []
    for s in picks:
        t, _ = normalize_text(s)
        if t != s:
            out.append((s, t))
    return out


def stage2_worker(args):
    """Duplicate-edition cut, orthography normalisation and review features for one retained pair."""
    pid, text, summary = args
    t0 = time.time()
    rec = dict(id=pid)
    v5_share, _ = prereform_share(text)
    ukr = is_ukrainian(text)
    det_text = text
    if v5_share > ORTHO_GATE and not ukr:
        det_text, _ = normalize_text(text)
    dup = internal_dup(det_text)
    rec['dup'] = dup
    final_pre = text
    cut = None
    if dup.get('aligned_start_word') is not None and dup['second_in_first'] >= DUP_MIN_OVERLAP \
            and dup['first_in_second'] >= DUP_MIN_OVERLAP:
        cpos = word_char_offset(det_text, dup['aligned_start_word'])
        line_idx = det_text.count('\n', 0, cpos)
        olines = text.split('\n')
        dlines = det_text.split('\n')
        boundary_char = sum(len(x) + 1 for x in olines[:line_idx])
        first_o = '\n'.join(olines[:line_idx]).strip()
        second_o = '\n'.join(olines[line_idx:]).strip()
        u1 = unknown_share('\n'.join(dlines[:line_idx]))
        u2 = unknown_share('\n'.join(dlines[line_idx:]))
        keep = 'second' if u2 < u1 else 'first'
        final_pre = second_o if keep == 'second' else first_o
        cut = dict(boundary_char=boundary_char, boundary_line=line_idx,
                   context_before=text[max(0, boundary_char - 100):boundary_char],
                   context_after=text[boundary_char:boundary_char + 100],
                   kept=keep,
                   reason=('second copy has fewer pymorphy3-unknown words' if keep == 'second'
                           else 'first copy has fewer or equal pymorphy3-unknown words'),
                   unknown_share_first=round(u1, 4), unknown_share_second=round(u2, 4),
                   chars_first=len(first_o), chars_second=len(second_o), chars_before=len(text),
                   chars_after=len(final_pre), repeat_share=dup['repeat_share'],
                   second_in_first=dup['second_in_first'], first_in_second=dup['first_in_second'])
    rec['cut'] = cut
    share, _ = prereform_share(final_pre)
    rec['gate_share_final_pre'] = round(share, 5)
    rec['v5_gate_share'] = round(v5_share, 5)
    rec['ukrainian'] = ukr
    norm = None
    if share > ORTHO_GATE and not ukr:
        final, nz = normalize_text(final_pre)
        ub, ua = unknown_share(final_pre), unknown_share(final)
        rng = random.Random(int(pid[:8], 16) ^ SEED)
        norm = dict(mode='full', words_changed=nz.changed, words_total=nz.tokens,
                    changed_share=round(nz.changed / max(1, nz.tokens), 4),
                    top_substitutions=[[a, b, c] for (a, b), c in nz.subs.most_common(20)],
                    rules=dict(sorted(nz.rules.items())),
                    ambiguous_endings=[[a, b, c] for (a, b), c in nz.ambiguous.most_common(20)],
                    ambiguous_endings_total=int(sum(nz.ambiguous.values())),
                    unknown_share_before=round(ub, 4), unknown_share_after=round(ua, 4),
                    sentence_pairs=sentence_pairs(final_pre, rng))
    else:
        final, subs = ocr_hard_sign_fix(final_pre)
        if subs:
            norm = dict(mode='ocr_hard_sign', words_changed=int(sum(subs.values())),
                        words_total=len(word_tokens(final_pre)),
                        changed_share=round(sum(subs.values()) / max(1, len(word_tokens(final_pre))), 6),
                        top_substitutions=[[a, b, c] for (a, b), c in subs.most_common(20)],
                        unknown_share_before=None, unknown_share_after=None)
    rec['norm'] = norm
    hg = None
    ms0 = mixed_script_stats(final)
    if ms0['share'] > REVIEW_MIXED_SCRIPT and ms0['count'] >= 20:  # after orthography (Latin i is fixed there)
        fixed, hsubs = fix_homoglyphs(final)
        ms1 = mixed_script_stats(fixed)
        hg = dict(fixes=int(sum(hsubs.values())), mixed_before=ms0, mixed_after=ms1,
                  unknown_share_before=round(unknown_share(final), 4), unknown_share_after=round(unknown_share(fixed), 4),
                  top_substitutions=[[a, b, c] for (a, b), c in hsubs.most_common(20)])
        final = fixed
        if not hsubs:
            hg = None
    rec['homoglyph'] = hg
    rec['residual'] = dict(residual_tokens(final))
    toks = word_tokens(final)
    rec['unknown_share_final'] = round(sum(1 for w in toks if not known(w)) / max(1, len(toks)), 4)
    rec['mixed_script'] = mixed_script_stats(final)
    rec['first_person'] = first_person_profile(final)
    rec['essay'] = essay_markers(summary)
    rec['words_final'] = len(TOKEN_RE.findall(final))
    rec['seconds'] = round(time.time() - t0, 2)
    return pid, final, rec


def stage3_worker(args):
    """8-gram hash set of a final source; returns 1/16 sample and size."""
    pid, text = args
    h, _ = shingle_hashes(text, 8)
    u = np.unique(h)
    return pid, u[(u & np.uint64(15)) == 0], len(u)


def full_set(text):
    h, _ = shingle_hashes(text, 8)
    return np.unique(h)


# ==============================================================================================
# helpers
# ==============================================================================================

def sha256_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def length_stats(values):
    v = sorted(values)
    if not v:
        return {}
    return dict(n=len(v), total=int(sum(v)), mean=round(sum(v) / len(v), 1), median=float(statistics.median(v)),
                p90=float(v[min(len(v) - 1, int(0.9 * len(v)))]), max=int(v[-1]), min=int(v[0]))


def quantiles(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return {}
    q = lambda f: round(float(np.quantile(v, f)), 4)
    return dict(n=len(v), q25=q(0.25), median=q(0.5), q75=q(0.75), max=round(v[-1], 4))


def confusion(pairs, thr):
    tp = sum(1 for s, y in pairs if s >= thr and y == 1)
    fp = sum(1 for s, y in pairs if s >= thr and y == 0)
    fn = sum(1 for s, y in pairs if s < thr and y == 1)
    tn = sum(1 for s, y in pairs if s < thr and y == 0)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return dict(threshold=thr, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(prec, 4) if prec is not None else None,
                recall=round(rec, 4) if rec is not None else None)


def log(msg):
    print(msg, flush=True)


# ==============================================================================================
# main
# ==============================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--v5', default=str(V5_DIR))
    ap.add_argument('--out', default=str(V6_DIR))
    ap.add_argument('--doc', default=str(DOC_PATH))
    ap.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args()
    v5, out = Path(args.v5), Path(args.out)
    t_start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)

    # ---- unit tests of the normaliser ------------------------------------------------------
    fails = run_unit_tests()
    if fails:
        log('UNIT TESTS FAILED: ' + json.dumps(fails, ensure_ascii=False))
        sys.exit(2)
    log(f'[0] normaliser unit tests passed: {len(UNIT_CASES) + 1}')

    # ---- load v5 ----------------------------------------------------------------------------
    rows = [json.loads(l) for l in open(v5 / 'pairs.jsonl', encoding='utf-8')]
    split_of = {}
    split_order = {s: [] for s in SPLITS}
    for s in SPLITS:
        for l in open(v5 / f'{s}.jsonl', encoding='utf-8'):
            d = json.loads(l)
            if d['id'] in split_of:
                raise SystemExit(f'id {d["id"]} in two v5 splits')
            split_of[d['id']] = s
            split_order[s].append(d['id'])
    if set(split_of) != {r['id'] for r in rows} or len(rows) != len(split_of):
        raise SystemExit('v5 pairs.jsonl and split files disagree')
    byid = {r['id']: r for r in rows}
    log(f'[1] loaded v5: {len(rows)} pairs ' + str({s: len(split_order[s]) for s in SPLITS}))

    # ---- stage 1: verse features ----------------------------------------------------------
    with Pool(args.workers) as pool:
        s1 = list(pool.imap(stage1_worker, [(r['id'], r['source_text'], r['title'], r['authors']) for r in rows],
                            chunksize=4))
    vws = {pid: vw for pid, vw, _ in s1}
    v5stat = {pid: st for pid, _, st in s1}
    log(f'[2] verse windows computed: {sum(len(v["wins"]) for v in vws.values())} windows '
        f'({time.time() - t_start:.0f} s)')

    seed_labels = {}
    import pandas as pd
    seed_path = next((q for q in SEED_FEATURES_CANDIDATES if q.exists()), None)
    if seed_path is None:
        raise SystemExit('seed labels not found: ' + ', '.join(map(str, SEED_FEATURES_CANDIDATES)))
    sf = pd.read_csv(seed_path, usecols=['id', 'verse'])
    for i, v in zip(sf['id'], sf['verse']):
        if i in byid:
            seed_labels[i] = int(bool(v))
    labels = dict(seed_labels)
    overrides = []
    for i, (lab, note) in HAND_LABELS.items():
        if i not in byid:
            raise SystemExit(f'hand label id {i} not in v5')
        if i in seed_labels and seed_labels[i] != lab:
            overrides.append(dict(id=i, title=byid[i]['title'], seed=seed_labels[i], hand=lab, note=note))
        labels[i] = lab
    labels = {i: l for i, l in labels.items() if vws[i]['wins']}
    model = fit_verse_model(vws, labels)

    # out-of-fold estimate (5 folds grouped by group_id) for calibration
    from sklearn.model_selection import GroupKFold
    lab_ids = sorted(labels)
    groups = [byid[i]['group_id'] for i in lab_ids]
    oof = {}
    for tr, te in GroupKFold(n_splits=5).split(lab_ids, groups=groups):
        m = fit_verse_model(vws, {lab_ids[j]: labels[lab_ids[j]] for j in tr})
        for j in te:
            oof[lab_ids[j]] = verse_share(vws[lab_ids[j]], m)[0]

    scores = {}
    for r in rows:
        sh, mp = verse_share(vws[r['id']], model)
        scores[r['id']] = dict(share=sh, meanp=mp, n_windows=len(vws[r['id']]['wins']))
    # group-level decision (character-weighted share)
    gmembers = collections.defaultdict(list)
    for r in rows:
        gmembers[r['group_id']].append(r['id'])
    gshare = {}
    for g, ids in gmembers.items():
        w = np.array([byid[i]['source_characters'] for i in ids], float)
        s = np.array([scores[i]['share'] for i in ids])
        gshare[g] = float((w * s).sum() / w.sum()) if w.sum() else 0.0
    verse_removed = {}
    group_overrides = []
    for r in rows:
        i = r['id']
        doc_dec = scores[i]['share'] >= VERSE_REMOVE_SHARE
        grp_dec = gshare[r['group_id']] >= VERSE_REMOVE_SHARE
        if doc_dec != grp_dec:
            group_overrides.append(dict(id=i, title=r['title'], group_id=r['group_id'],
                                        doc_share=round(scores[i]['share'], 4),
                                        group_share=round(gshare[r['group_id']], 4),
                                        decision='remove' if grp_dec else 'keep'))
        if grp_dec:
            verse_removed[i] = 'verse'
    manual_keep_groups = {byid[i]['group_id']: note for i, note in VERSE_MANUAL_KEEP.items()}
    manual_remove_groups = {byid[i]['group_id']: note for i, note in VERSE_MANUAL_REMOVE.items()}
    manual = []
    for r in rows:
        i, g = r['id'], r['group_id']
        if g in manual_keep_groups:
            verse_removed.pop(i, None)
            manual.append(dict(id=i, title=r['title'], split=split_of[i], decision='keep_manual',
                               verse_share=round(scores[i]['share'], 4), group_verse_share=round(gshare[g], 4),
                               note=manual_keep_groups[g]))
        elif g in manual_remove_groups:
            verse_removed[i] = 'verse_manual'
            manual.append(dict(id=i, title=r['title'], split=split_of[i], decision='remove_manual',
                               verse_share=round(scores[i]['share'], 4), group_verse_share=round(gshare[g], 4),
                               note=manual_remove_groups[g]))
    lab_pairs_in = [(scores[i]['share'], labels[i]) for i in lab_ids]
    lab_pairs_oof = [(oof[i], labels[i]) for i in lab_ids]
    hand_ids = [i for i in lab_ids if i in HAND_LABELS]
    calib = dict(
        features=VERSE_FEATURES,
        coefficients=[round(float(c), 4) for c in model.coef_[0]],
        intercept=round(float(model.intercept_[0]), 4),
        window_probability_threshold=VERSE_WINDOW_P,
        remove_share_threshold=VERSE_REMOVE_SHARE,
        review_share_threshold=VERSE_REVIEW_SHARE,
        block_chars=BLOCK_CHARS, min_block_chars=MIN_BLOCK_CHARS, window_blocks=3,
        seed_label_file=seed_path.relative_to(ROOT).as_posix(), n_seed_labels=len(seed_labels), n_seed_verse=sum(seed_labels.values()),
        n_hand_labels=len(HAND_LABELS), n_hand_verse=sum(1 for v in HAND_LABELS.values() if v[0] == 1),
        n_labels_total=len(labels), n_labels_verse=sum(labels.values()),
        seed_overridden_by_hand=overrides,
        in_sample=confusion(lab_pairs_in, VERSE_REMOVE_SHARE),
        out_of_fold=confusion(lab_pairs_oof, VERSE_REMOVE_SHARE),
        out_of_fold_scan=[confusion(lab_pairs_oof, t) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)],
        hand_out_of_fold=confusion([(oof[i], labels[i]) for i in hand_ids], VERSE_REMOVE_SHARE),
        seed_out_of_fold=confusion([(oof[i], labels[i]) for i in lab_ids if i not in HAND_LABELS], VERSE_REMOVE_SHARE),
        hand_labels=[dict(id=i, title=byid[i]['title'], authors=byid[i]['authors'], split=split_of[i],
                          label=HAND_LABELS[i][0], note=HAND_LABELS[i][1],
                          share=round(scores[i]['share'], 4), oof_share=round(oof.get(i, float('nan')), 4))
                     for i in sorted(HAND_LABELS, key=lambda x: scores[x]['share'])],
        oof_errors=[dict(id=i, title=byid[i]['title'], label=labels[i], oof_share=round(oof[i], 4),
                         share=round(scores[i]['share'], 4), source='hand' if i in HAND_LABELS else 'seed')
                    for i in lab_ids if (oof[i] >= VERSE_REMOVE_SHARE) != (labels[i] == 1)],
        group_overrides=group_overrides,
        manual_overrides=manual,
        manual_keep_ids=sorted(m['id'] for m in manual if m['decision'] == 'keep_manual'),
        manual_remove_ids=sorted(m['id'] for m in manual if m['decision'] == 'remove_manual'),
    )
    log(f'[3] verse model: in-sample {calib["in_sample"]}, out-of-fold {calib["out_of_fold"]}; '
        f'removed {len(verse_removed)} pairs ({time.time() - t_start:.0f} s)')

    # ---- stage 2: per-pair processing of retained pairs ------------------------------------
    nonru_removed = {}
    for r in rows:
        i = r['id']
        if i not in verse_removed and v5stat[i]['ukrainian']:
            nonru_removed[i] = dict(language='uk', ukrainian_letters_per_word=round(
                len(UKR_RE.findall(r['source_text'])) / max(1, v5stat[i]['words']), 5),
                rule='є/ї/ґ in > 0.2 % of words')
    retained_ids = [r['id'] for r in rows if r['id'] not in verse_removed and r['id'] not in nonru_removed]
    with Pool(args.workers) as pool:
        s2 = list(pool.imap(stage2_worker, [(i, byid[i]['source_text'], byid[i]['summary']) for i in retained_ids],
                            chunksize=2))
    final_text = {pid: t for pid, t, _ in s2}
    info = {pid: rec for pid, _, rec in s2}
    log(f'[4] dedup/normalisation/review features done ({time.time() - t_start:.0f} s)')

    # ---- identical sources after processing -> duplicate_pair ------------------------------
    dup_removed = {}
    by_norm = collections.defaultdict(list)
    for i in retained_ids:
        by_norm[sha256_text(re.sub(r'\s+', ' ', final_text[i]).strip())].append(i)
    for h, ids in by_norm.items():
        if len(ids) > 1:
            ids_sorted = sorted(ids, key=lambda i: (-(byid[i]['similarity'] or 0), -byid[i]['summary_characters'], i))
            keep = ids_sorted[0]
            for i in ids_sorted[1:]:
                dup_removed[i] = dict(duplicate_of=keep, reason_detail='identical source after normalisation/cut',
                                      similarity=byid[i]['similarity'], kept_similarity=byid[keep]['similarity'],
                                      summary_characters=byid[i]['summary_characters'],
                                      kept_summary_characters=byid[keep]['summary_characters'])
    retained_ids = [i for i in retained_ids if i not in dup_removed]

    # ---- stage 3: cross-pair near duplicates ------------------------------------------------
    with Pool(args.workers) as pool:
        s3 = list(pool.imap(stage3_worker, [(i, final_text[i]) for i in retained_ids], chunksize=4))
    samp = {pid: s for pid, s, _ in s3}
    nuniq = {pid: n for pid, _, n in s3}
    idx = {pid: k for k, pid in enumerate(retained_ids)}
    allh = np.concatenate([samp[i] for i in retained_ids]) if retained_ids else np.zeros(0, np.uint64)
    alld = np.concatenate([np.full(len(samp[i]), idx[i], np.int32) for i in retained_ids])
    order = np.lexsort((alld, allh))
    allh, alld = allh[order], alld[order]
    _, hstart, hcount = np.unique(allh, return_index=True, return_counts=True)
    sel = (hcount >= 2) & (hcount <= 20)   # hashes shared by 2..20 documents (very common n-grams ignored)
    pair_counts = collections.Counter()
    for st, cn in zip(hstart[sel].tolist(), hcount[sel].tolist()):
        seg = alld[st:st + cn]
        if True:
            s = sorted(set(seg.tolist()))
            for a in range(len(s)):
                for b in range(a + 1, len(s)):
                    pair_counts[(s[a], s[b])] += 1
    cands = []
    for (a, b), c in pair_counts.items():
        ia, ib = retained_ids[a], retained_ids[b]
        sa, sb = len(samp[ia]), len(samp[ib])
        jest = c / max(1, sa + sb - c)
        cont = c / max(1, min(sa, sb))
        if c >= 3 and (jest >= 0.5 or cont >= 0.6):
            cands.append((ia, ib))
    need = sorted({i for p in cands for i in p})
    with Pool(args.workers) as pool:
        fs = dict(zip(need, pool.map(full_set, [final_text[i] for i in need])))
    near = []
    containment = []
    for ia, ib in cands:
        A, B = fs[ia], fs[ib]
        inter = len(np.intersect1d(A, B, assume_unique=True))
        jac = inter / max(1, len(A) + len(B) - inter)
        cont = inter / max(1, min(len(A), len(B)))
        rec = dict(id_a=ia, id_b=ib, title_a=byid[ia]['title'], title_b=byid[ib]['title'],
                   group_a=byid[ia]['group_id'], group_b=byid[ib]['group_id'],
                   split_a=split_of[ia], split_b=split_of[ib], jaccard=round(jac, 4), containment=round(cont, 4),
                   same_group=byid[ia]['group_id'] == byid[ib]['group_id'],
                   container=byid[ia]['title'] if len(A) >= len(B) else byid[ib]['title'],
                   container_id=ia if len(A) >= len(B) else ib, contained_id=ib if len(A) >= len(B) else ia)
        if jac >= NEARDUP_JACCARD:
            near.append(rec)
        elif cont >= NEARDUP_JACCARD and not rec['same_group']:
            containment.append(rec)
    near.sort(key=lambda r: (-r['jaccard'], r['id_a'], r['id_b']))
    containment.sort(key=lambda r: (-r['containment'], r['id_a'], r['id_b']))
    near_cross = [r for r in near if not r['same_group']]
    # split leaks: a story contained in a collection of another split is dropped; same split -> review only
    leak_removed = {}
    for rec in containment:
        if rec['split_a'] != rec['split_b']:
            st, ct = rec['contained_id'], rec['container_id']
            rec['action'] = 'contained_removed_leak'
            leak_removed.setdefault(st, dict(container_id=ct, container_title=byid[ct]['title'],
                                             container_split=split_of[ct], container_group_id=byid[ct]['group_id'],
                                             containment=rec['containment'], jaccard=rec['jaccard'],
                                             rule='>= 80 % of the story 8-gram set occurs in the container'))
        else:
            rec['action'] = 'review_same_split'
    retained_ids = [i for i in retained_ids if i not in leak_removed]
    log(f'[5] near-duplicates: candidates {len(cands)}, Jaccard>={NEARDUP_JACCARD}: {len(near)} '
        f'(cross-group {len(near_cross)}), containment-only cross-group {len(containment)} '
        f'({time.time() - t_start:.0f} s)')

    # ---- assemble records --------------------------------------------------------------------
    retained = set(retained_ids)
    v6_records = {}
    for r in rows:
        i = r['id']
        if i not in retained:
            continue
        d = dict(r)
        txt = final_text[i]
        d['source_text'] = txt
        d['source_sha256'] = sha256_text(txt)
        d['source_characters'] = len(txt)
        d['summary_sha256'] = sha256_text(d['summary'])
        d['summary_characters'] = len(d['summary'])
        nz = info[i]['norm']
        hg = info[i]['homoglyph']
        d['dataset_version'] = 'v6'
        d['source_normalized'] = nz is not None or bool(hg and hg['fixes'])
        d['normalization_changed_words'] = (int(nz['words_changed']) if nz else 0) + (hg['fixes'] if hg else 0)
        d['dedup_applied'] = info[i]['cut'] is not None
        v6_records[i] = d

    # ---- removed.jsonl ------------------------------------------------------------------------
    removed = []
    for r in rows:
        i = r['id']
        if i in verse_removed:
            ev = dict(verse_share=round(scores[i]['share'], 4), group_verse_share=round(gshare[r['group_id']], 4),
                      mean_window_probability=round(scores[i]['meanp'], 4), n_windows=scores[i]['n_windows'],
                      threshold=VERSE_REMOVE_SHARE,
                      doc_features=dict(zip(VERSE_FEATURES, [round(x, 4) for x in (vws[i]['docf'] or [])])),
                      label=labels.get(i), label_source=('hand' if i in HAND_LABELS else 'seed' if i in seed_labels else None))
            if verse_removed[i] == 'verse_manual':
                ev['manual_override'] = manual_remove_groups[r['group_id']]
            removed.append(dict(id=i, title=r['title'], authors=r['authors'], group_id=r['group_id'],
                                split=split_of[i], reason=verse_removed[i], evidence=ev))
        elif i in nonru_removed:
            removed.append(dict(id=i, title=r['title'], authors=r['authors'], group_id=r['group_id'],
                                split=split_of[i], reason='non_russian_source', evidence=nonru_removed[i]))
        elif i in leak_removed:
            removed.append(dict(id=i, title=r['title'], authors=r['authors'], group_id=r['group_id'],
                                split=split_of[i], reason='leak_contained_in_other_split', evidence=leak_removed[i]))
        elif i in dup_removed:
            removed.append(dict(id=i, title=r['title'], authors=r['authors'], group_id=r['group_id'],
                                split=split_of[i], reason='duplicate_pair', evidence=dup_removed[i]))

    # ---- review list ----------------------------------------------------------------------------
    near_by_id = collections.defaultdict(list)
    for rec in near_cross:
        near_by_id[rec['id_a']].append((rec['id_b'], rec['jaccard'], rec['split_b']))
        near_by_id[rec['id_b']].append((rec['id_a'], rec['jaccard'], rec['split_a']))
    contained_same = collections.defaultdict(list)
    for rec in containment:
        if rec['action'] == 'review_same_split':
            contained_same[rec['contained_id']].append(dict(container_id=rec['container_id'], container=rec['container'],
                                                            split=split_of[rec['container_id']],
                                                            containment=rec['containment'], jaccard=rec['jaccard']))
    SEV = dict(verse_kept_by_override=2, source_contained_same_split=1, verse_borderline=3, verse_doc_above_threshold_group_kept=3, near_duplicate_source=3,
               repeated_blocks_not_cut=3, non_russian_source=3, summary_source_ratio_high=3, low_similarity=3,
               summary_source_ratio_low=2, high_unknown_word_share=2, critical_essay_reference=2,
               first_person_narration=1, heavy_normalization=1, mixed_script_words=1)
    review = []
    for i in retained_ids:
        d = v6_records[i]
        inf = info[i]
        reasons, ev = [], {}
        sh, gs = scores[i]['share'], gshare[d['group_id']]
        if VERSE_REVIEW_SHARE <= max(sh, gs) < VERSE_REMOVE_SHARE:
            reasons.append('verse_borderline')
            ev['verse_share'] = round(sh, 4)
            ev['group_verse_share'] = round(gs, 4)
        if d['group_id'] in manual_keep_groups:
            reasons.append('verse_kept_by_override')
            ev['verse_share'] = round(sh, 4)
            ev['group_verse_share'] = round(gs, 4)
            ev['override'] = manual_keep_groups[d['group_id']]
        elif sh >= VERSE_REMOVE_SHARE:
            reasons.append('verse_doc_above_threshold_group_kept')
            ev['verse_share'] = round(sh, 4)
            ev['group_verse_share'] = round(gs, 4)
        if i in near_by_id:
            reasons.append('near_duplicate_source')
            ev['near_duplicates'] = [dict(id=o, jaccard=j, split=s) for o, j, s in near_by_id[i]]
        if i in contained_same:
            reasons.append('source_contained_same_split')
            ev['contained_in'] = contained_same[i]
        if inf['dup']['repeat_share'] >= DUP_REPEAT_SHARE and inf['cut'] is None:
            reasons.append('repeated_blocks_not_cut')
            ev['repeat_share'] = inf['dup']['repeat_share']
            ev['aligned_overlap'] = [inf['dup'].get('second_in_first'), inf['dup'].get('first_in_second')]
        if inf['ukrainian']:
            reasons.append('non_russian_source')
            ev['language'] = 'uk (є/ї/ґ frequent); orthography not normalised'
        ratio = d['summary_characters'] / max(1, d['source_characters'])
        if ratio > REVIEW_RATIO_HIGH:
            reasons.append('summary_source_ratio_high')
            ev['ratio'] = round(ratio, 4)
        if ratio < REVIEW_RATIO_LOW:
            reasons.append('summary_source_ratio_low')
            ev['ratio'] = round(ratio, 5)
        if d.get('similarity') is not None and d['similarity'] < REVIEW_SIMILARITY:
            reasons.append('low_similarity')
            ev['similarity'] = d['similarity']
        if inf['unknown_share_final'] > REVIEW_UNKNOWN:
            reasons.append('high_unknown_word_share')
            ev['unknown_share'] = inf['unknown_share_final']
        stems, head = inf['essay']
        if len(stems) >= 2:
            reasons.append('critical_essay_reference')
            ev['essay_markers'] = stems
            ev['reference_start'] = head[:200]
        fp = inf['first_person']
        if not fp['drama'] and fp['first_person_share'] is not None and fp['first_person_share'] > REVIEW_FIRST_PERSON:
            reasons.append('first_person_narration')
            ev['first_person_share'] = fp['first_person_share']
        nz = inf['norm']
        if nz and nz['mode'] == 'full' and nz['changed_share'] > REVIEW_NORM_CHANGED:
            reasons.append('heavy_normalization')
            ev['normalization_changed_share'] = nz['changed_share']
        ms = inf['mixed_script']
        if ms['share'] > REVIEW_MIXED_SCRIPT and ms['count'] >= 20:
            reasons.append('mixed_script_words')
            ev['mixed_script_words'] = ms['count']
            ev['mixed_script_share'] = ms['share']
        if reasons:
            sev = sum(SEV[x] for x in reasons)
            review.append(dict(id=i, title=d['title'], authors='; '.join(d['authors']), group_id=d['group_id'],
                               split=split_of[i], severity=sev, max_severity=max(SEV[x] for x in reasons),
                               reasons=';'.join(reasons), evidence=json.dumps(ev, ensure_ascii=False)))
    review.sort(key=lambda x: (-x['severity'], -x['max_severity'], x['split'], x['title'], x['id']))

    # ---- write outputs ------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    def dump_jsonl(path, recs):
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            for d in recs:
                f.write(json.dumps(d, ensure_ascii=False) + '\n')
    dump_jsonl(out / 'pairs.jsonl', [v6_records[r['id']] for r in rows if r['id'] in retained])
    for s in SPLITS:
        dump_jsonl(out / f'{s}.jsonl', [v6_records[i] for i in split_order[s] if i in retained])
    dump_jsonl(out / 'removed.jsonl', removed)

    with open(out / 'review.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'title', 'authors', 'group_id', 'split', 'severity', 'max_severity',
                                          'reasons', 'evidence'])
        w.writeheader()
        w.writerows(review)

    norm_log = []
    for i in retained_ids:
        nz = info[i]['norm']
        hg = info[i]['homoglyph']
        hgn = hg['fixes'] if hg else 0
        if not nz and not hgn:
            continue
        if not nz:
            e = dict(id=i, title=byid[i]['title'], split=split_of[i], mode='homoglyph_only', words_changed=hgn,
                     homoglyph_fixes=hgn, words_total=len(word_tokens(final_text[i])),
                     changed_share=round(hgn / max(1, len(word_tokens(final_text[i]))), 5),
                     top_substitutions=hg['top_substitutions'],
                     unknown_share_before=hg['unknown_share_before'], unknown_share_after=hg['unknown_share_after'],
                     mixed_script_before=hg['mixed_before'], mixed_script_after=hg['mixed_after'])
            norm_log.append(e)
            continue
        e = dict(id=i, title=byid[i]['title'], split=split_of[i], mode=nz['mode'], words_changed=nz['words_changed'] + hgn,
                 homoglyph_fixes=hgn,
                 words_total=nz['words_total'], changed_share=nz['changed_share'],
                 top_substitutions=nz['top_substitutions'],
                 unknown_share_before=nz['unknown_share_before'], unknown_share_after=nz['unknown_share_after'])
        if hg:
            e.update(homoglyph_top_substitutions=hg['top_substitutions'], mixed_script_before=hg['mixed_before'],
                     mixed_script_after=hg['mixed_after'])
        if nz['mode'] == 'full':
            e.update(rules=nz['rules'], ambiguous_endings_total=nz['ambiguous_endings_total'],
                     ambiguous_endings=nz['ambiguous_endings'],
                     gate_share=info[i]['gate_share_final_pre'], dedup_applied=info[i]['cut'] is not None)
        norm_log.append(e)
    dump_jsonl(out / 'normalization_log.jsonl', norm_log)

    cuts = []
    for i in retained_ids:
        c = info[i]['cut']
        if c:
            cuts.append(dict(id=i, title=byid[i]['title'], split=split_of[i], **c))
    flagged_not_cut = [dict(id=i, title=byid[i]['title'], split=split_of[i], **info[i]['dup'])
                       for i in retained_ids if info[i]['dup']['repeat_share'] >= DUP_REPEAT_SHARE and not info[i]['cut']]
    duplicates = dict(
        internal_rule=dict(shingle_words=6, repeat_share_flag=DUP_REPEAT_SHARE, min_mutual_overlap=DUP_MIN_OVERLAP,
                           note='shingles computed after orthography normalisation and ё->е folding; second copy must '
                                'start at a shingle run aligned with the first 5 % of the text; boundary moved to the '
                                'start of its line; the copy with fewer pymorphy3-unknown words is kept'),
        internal_cuts=cuts,
        internal_flagged_not_cut=flagged_not_cut,
        cross_pair_rule=dict(shingle_words=8, jaccard_threshold=NEARDUP_JACCARD,
                             method='1/16 hash-sampled candidate search, exact Jaccard on full 8-gram sets'),
        cross_pair_near_duplicates=near,
        cross_group_containment_only=containment,
        identical_after_normalisation=[dict(id=i, **v) for i, v in dup_removed.items()],
    )
    with open(out / 'duplicates.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(duplicates, f, ensure_ascii=False, indent=1)

    # verse scores for every v5 pair (used by the validator and the doc)
    with open(out / 'verse_scores.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'title', 'authors', 'group_id', 'split', 'verse_share', 'group_verse_share',
                    'mean_window_probability', 'decision', 'label', 'label_source', 'oof_verse_share'])
        for r in sorted(rows, key=lambda r: (-gshare[r['group_id']], -scores[r['id']]['share'], r['id'])):
            i = r['id']
            w.writerow([i, r['title'], '; '.join(r['authors']), r['group_id'], split_of[i],
                        f"{scores[i]['share']:.4f}", f"{gshare[r['group_id']]:.4f}", f"{scores[i]['meanp']:.4f}",
                        ('remove_manual' if verse_removed.get(i) == 'verse_manual' else 'remove') if i in verse_removed
                        else ('keep_manual' if r['group_id'] in manual_keep_groups else 'keep'),
                        labels.get(i, ''), 'hand' if i in HAND_LABELS else ('seed' if i in labels else ''),
                        f'{oof[i]:.4f}' if i in oof else ''])

    whitelist = []
    for i in retained_ids:
        for tok, c in sorted(info[i]['residual'].items()):
            reason = 'ukrainian_document' if info[i]['ukrainian'] else 'below_gate_kept_as_is'
            whitelist.append(dict(id=i, title=byid[i]['title'], token=tok, count=c, reason=reason))
    with open(out / 'orthography_whitelist.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(dict(rule='tokens with ѣ/і/ѳ/ѵ or a word-final ъ after a consonant left in sources: documents below '
                            'the 0.5 % gate (quotations, letter names, names, OCR noise) and Ukrainian-language '
                            'documents; every token is listed with its document id',
                       tokens=whitelist), f, ensure_ascii=False, indent=1)

    # ---- report ------------------------------------------------------------------------------------
    before = {s: [byid[i] for i in split_order[s]] for s in SPLITS}
    after = {s: [v6_records[i] for i in split_order[s] if i in retained] for s in SPLITS}
    words_v5 = {i: v5stat[i]['words'] for i in byid}
    def lstats(recs, kind):
        if kind == 'source_chars':
            return length_stats([d['source_characters'] for d in recs])
        if kind == 'summary_chars':
            return length_stats([d['summary_characters'] for d in recs])
        if kind == 'source_words_v5':
            return length_stats([words_v5[d['id']] for d in recs])
        if kind == 'source_words_v6':
            return length_stats([info[d['id']]['words_final'] for d in recs])
    gated_v5 = {s: sum(1 for i in split_order[s] if v5stat[i]['prereform_share'] > ORTHO_GATE) for s in SPLITS}
    gated_v5_ukr = [dict(id=i, title=byid[i]['title'], split=split_of[i]) for i in byid
                    if v5stat[i]['prereform_share'] > ORTHO_GATE and v5stat[i]['ukrainian']]
    full_norm = [e for e in norm_log if e['mode'] == 'full']
    ocr_norm = [e for e in norm_log if e['mode'] == 'ocr_hard_sign']
    modern_unknown = [info[i]['unknown_share_final'] for i in retained_ids
                      if info[i]['norm'] is None and not info[i]['ukrainian'] and info[i]['v5_gate_share'] <= ORTHO_GATE]
    review_counts = collections.Counter(x for rv in review for x in rv['reasons'].split(';'))
    removed_by_reason = collections.Counter(r['reason'] for r in removed)
    removed_by_reason_split = {reason: dict(collections.Counter(r['split'] for r in removed if r['reason'] == reason))
                               for reason in removed_by_reason}
    verse_table = sorted([dict(id=r['id'], title=r['title'], authors=r['authors'], split=r['split'],
                               group_id=r['group_id'], verse_share=r['evidence']['verse_share'],
                               group_verse_share=r['evidence']['group_verse_share'],
                               source_characters=byid[r['id']]['source_characters'], reason=r['reason'])
                          for r in removed if r['reason'] in ('verse', 'verse_manual')],
                         key=lambda x: (-x['group_verse_share'], -x['verse_share'], x['title']))
    fp_shares = [info[i]['first_person']['first_person_share'] for i in retained_ids
                 if info[i]['first_person']['first_person_share'] is not None and not info[i]['first_person']['drama']]
    rng = random.Random(SEED)
    sent_pool = []
    for e in full_norm:
        pairs = info[e['id']]['norm']['sentence_pairs']
        if pairs:
            sent_pool.append((e['id'], e['title'], pairs))
    examples = []
    k = 0
    while len(examples) < 30 and sent_pool:
        progressed = False
        for pid, title, pairs in sent_pool:
            if k < len(pairs) and len(examples) < 30:
                examples.append(dict(id=pid, title=title, before=pairs[k][0], after=pairs[k][1]))
                progressed = True
        k += 1
        if not progressed:
            break
    rng.shuffle(examples)
    report = dict(
        dataset='Briefly literary summarization pairs', version='v6', built_from='v5 (датасет_саммаризатора_2026-11-04_v5)',
        version_date=VERSION_DATE, seed=SEED, builder='scripts/05_build_dataset_v6.py',
        counts=dict(before={s: len(split_order[s]) for s in SPLITS} | {'total': len(rows)},
                    after={s: len(after[s]) for s in SPLITS} | {'total': len(retained)},
                    removed=len(removed)),
        removed_by_reason=dict(removed_by_reason), removed_by_reason_and_split=removed_by_reason_split,
        groups=dict(before=len({r['group_id'] for r in rows}),
                    after=len({v6_records[i]['group_id'] for i in retained})),
        verse=dict(removed_pairs=len(verse_removed),
                   removed_by_split=dict(collections.Counter(split_of[i] for i in verse_removed)),
                   removed_groups=len({byid[i]['group_id'] for i in verse_removed}),
                   removed_by_rule=sum(1 for v in verse_removed.values() if v == 'verse'),
                   removed_manual=sum(1 for v in verse_removed.values() if v == 'verse_manual'),
                   review_borderline=review_counts.get('verse_borderline', 0),
                   calibration=calib, removed_ranked=verse_table),
        orthography=dict(
            gate=ORTHO_GATE,
            gated_in_v5_by_split=gated_v5, gated_in_v5_total=sum(gated_v5.values()),
            gated_but_ukrainian=gated_v5_ukr,
            gated_v5_among_removed_other=sum(1 for i in list(nonru_removed) + list(leak_removed)
                                             if v5stat[i]['prereform_share'] > ORTHO_GATE),
            gated_v5_among_verse_removed=sum(1 for i in verse_removed if v5stat[i]['prereform_share'] > ORTHO_GATE),
            normalized_full_by_split=dict(collections.Counter(e['split'] for e in full_norm)),
            normalized_full_total=len(full_norm),
            words_changed_full_total=int(sum(e['words_changed'] for e in full_norm)),
            words_total_in_normalized_docs=int(sum(e['words_total'] for e in full_norm)),
            ambiguous_endings_total=int(sum(e['ambiguous_endings_total'] for e in full_norm)),
            ocr_hard_sign_docs=len(ocr_norm), ocr_hard_sign_words=int(sum(e['words_changed'] for e in ocr_norm)),
            unknown_share_normalized_before=quantiles([e['unknown_share_before'] for e in full_norm]),
            unknown_share_normalized_after=quantiles([e['unknown_share_after'] for e in full_norm]),
            unknown_share_modern_docs=quantiles(modern_unknown),
            unit_tests_passed=len(UNIT_CASES) + 1,
            whitelist_tokens=len(whitelist), whitelist_documents=len({w['id'] for w in whitelist}),
            summaries_with_prereform_tokens=[dict(id=i, tokens=dict(residual_tokens(byid[i]['summary'])))
                                             for i in retained_ids if residual_tokens(byid[i]['summary'])],
            sentence_examples=examples,
            per_document=[dict(id=e['id'], title=e['title'], split=e['split'], words_changed=e['words_changed'],
                               changed_share=e['changed_share'], unknown_share_before=e['unknown_share_before'],
                               unknown_share_after=e['unknown_share_after']) for e in full_norm],
        ),
        duplicates=dict(internal_cuts=len(cuts), internal_cuts_by_split=dict(collections.Counter(c['split'] for c in cuts)),
                        internal_flagged_not_cut=len(flagged_not_cut),
                        cuts=[dict(id=c['id'], title=c['title'], split=c['split'], kept=c['kept'],
                                   chars_before=c['chars_before'], chars_after=c['chars_after'],
                                   boundary_char=c['boundary_char'], repeat_share=c['repeat_share'],
                                   unknown_share_first=c['unknown_share_first'],
                                   unknown_share_second=c['unknown_share_second']) for c in cuts],
                        cross_pair_candidates=len(cands), cross_pair_jaccard_ge_08=len(near),
                        cross_pair_jaccard_ge_08_cross_group=len(near_cross),
                        cross_pair_jaccard_ge_08_cross_split=sum(1 for r in near_cross if r['split_a'] != r['split_b']),
                        cross_group_containment_ge_08=len(containment),
                        cross_split_containment_ge_08=sum(1 for r in containment if r['split_a'] != r['split_b']),
                        containment_containers=sorted({r['container'] for r in containment}),
                        identical_removed=len(dup_removed),
                        leak_removed=len(leak_removed),
                        leak_removed_list=[dict(id=i, title=byid[i]['title'], split=split_of[i], **v)
                                           for i, v in leak_removed.items()],
                        contained_same_split=sum(1 for r in containment if r['action'] == 'review_same_split')),
        homoglyphs=dict(rule='documents where > 0.2 % of Cyrillic words (and >= 20) contain Latin letters: Latin '
                             'a c e o p x y A B C E H K M O P T X inside an otherwise Cyrillic token -> Cyrillic look-alike',
                        documents=[dict(id=i, title=byid[i]['title'], split=split_of[i], fixes=info[i]['homoglyph']['fixes'],
                                        mixed_before=info[i]['homoglyph']['mixed_before'],
                                        mixed_after=info[i]['homoglyph']['mixed_after'],
                                        unknown_share_before=info[i]['homoglyph']['unknown_share_before'],
                                        unknown_share_after=info[i]['homoglyph']['unknown_share_after'],
                                        in_review=any(rv['id'] == i for rv in review),
                                        review_reasons=next((rv['reasons'] for rv in review if rv['id'] == i), ''))
                                   for i in retained_ids if info[i]['homoglyph']]),
        non_russian_removed=[dict(id=i, title=byid[i]['title'], split=split_of[i], **v) for i, v in nonru_removed.items()],
        review=dict(total=len(review), by_reason=dict(sorted(review_counts.items(), key=lambda x: -x[1])),
                    by_split=dict(collections.Counter(r['split'] for r in review)),
                    severity_weights=SEV,
                    thresholds=dict(ratio_high=REVIEW_RATIO_HIGH, ratio_low=REVIEW_RATIO_LOW,
                                    similarity=REVIEW_SIMILARITY, first_person=REVIEW_FIRST_PERSON,
                                    normalization_changed=REVIEW_NORM_CHANGED, unknown_share=REVIEW_UNKNOWN,
                                    mixed_script=REVIEW_MIXED_SCRIPT, verse_borderline=[VERSE_REVIEW_SHARE, VERSE_REMOVE_SHARE]),
                    first_person_share_distribution=quantiles(fp_shares),
                    drama_documents=sum(1 for i in retained_ids if info[i]['first_person']['drama'])),
        lengths=dict(
            before={s: dict(source_chars=lstats(before[s], 'source_chars'), summary_chars=lstats(before[s], 'summary_chars'),
                            source_words=lstats(before[s], 'source_words_v5')) for s in SPLITS},
            after={s: dict(source_chars=lstats(after[s], 'source_chars'), summary_chars=lstats(after[s], 'summary_chars'),
                           source_words=lstats(after[s], 'source_words_v6')) for s in SPLITS},
            before_all=dict(source_chars=lstats(rows, 'source_chars'), summary_chars=lstats(rows, 'summary_chars'),
                            source_words=lstats(rows, 'source_words_v5')),
            after_all=dict(source_chars=lstats(list(v6_records.values()), 'source_chars'),
                           summary_chars=lstats(list(v6_records.values()), 'summary_chars'),
                           source_words=lstats(list(v6_records.values()), 'source_words_v6')),
        ),
        split_check=dict(groups_spanning_splits=0, split_preserved=True),
        new_fields=['dataset_version', 'source_normalized', 'normalization_changed_words', 'dedup_applied'],
    )
    sanity = []
    for pattern, expected, label in SANITY_TITLES:
        rx = re.compile(pattern, re.I)
        hits = [r for r in rows if rx.search(r['title'] + ' | ' + '; '.join(r['authors']))]
        dec = collections.Counter('remove' if r['id'] in verse_removed else 'keep' for r in hits)
        sanity.append(dict(pattern=pattern, label=label, expected=expected, n=len(hits),
                           decisions=', '.join(f'{k} {n}' for k, n in sorted(dec.items())) or '—',
                           group_shares=', '.join(sorted({f"{gshare[r['group_id']]:.2f}" for r in hits})) or '—',
                           ok=all((r['id'] in verse_removed) == (expected == 'remove') for r in hits)))
    report['verse']['sanity'] = sanity
    gsplits = collections.defaultdict(set)
    for i in retained:
        gsplits[v6_records[i]['group_id']].add(split_of[i])
    report['split_check']['groups_spanning_splits'] = sum(1 for v in gsplits.values() if len(v) > 1)
    with open(out / 'report_v6.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    write_schema(v5, out)
    write_readme(v5, out, report)
    write_changelog(out, report)
    write_doc(Path(args.doc), report, duplicates, review)
    write_checksums(out)

    a = report['counts']['after']
    log('')
    log('=== Briefly dataset v6 built ===')
    log(f"pairs: {len(rows)} -> {a['total']}  (train {a['train']}, validation {a['validation']}, test {a['test']})")
    log(f"removed: {dict(removed_by_reason)}; verse by split {report['verse']['removed_by_split']}")
    log(f"homoglyphs: {[(d['title'], d['fixes'], d['mixed_before']['share'], d['mixed_after']['share'], d['in_review']) for d in report['homoglyphs']['documents']]}")
    log(f"orthography: gated in v5 {gated_v5} (total {sum(gated_v5.values())}); normalised (full) "
        f"{report['orthography']['normalized_full_by_split']}, words changed "
        f"{report['orthography']['words_changed_full_total']}; OCR ъ->ь docs {len(ocr_norm)}")
    log(f"duplicate editions cut: {len(cuts)}; cross-pair Jaccard>=0.8: {len(near)} (cross-group {len(near_cross)})")
    log(f"review: {len(review)} pairs; {dict(review_counts)}")
    log(f'output: {out}')
    log(f'time: {time.time() - t_start:.0f} s')


# ==============================================================================================
# documentation writers
# ==============================================================================================

def write_schema(v5, out):
    schema = json.load(open(v5 / 'schema.json', encoding='utf-8'))
    schema['required']['source_sha256'] = 'SHA-256 of exact UTF-8 source_text (recomputed in v6)'
    schema['required']['source_characters'] = 'character count of the v6 source_text, not tokenizer length'
    schema['v6_fields'] = {
        'dataset_version': 'always "v6"',
        'source_normalized': 'true if pre-reform orthography was normalised, OCR ъ->ь fixed or OCR Latin homoglyphs '
                             'replaced in source_text',
        'normalization_changed_words': 'number of word tokens changed by normalisation and homoglyph fixes (0 if none)',
        'dedup_applied': 'true if a duplicated edition inside the source was cut',
    }
    with open(out / 'schema.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)


def write_readme(v5, out, rep):
    base = open(v5 / 'README.txt', encoding='utf-8').read().rstrip('\n')
    base = base.replace('НАБОР ПАР ДЛЯ САММАРИЗАЦИИ ЛИТЕРАТУРЫ — версия 5',
                        'НАБОР ПАР ДЛЯ САММАРИЗАЦИИ ЛИТЕРАТУРЫ — версия 6 (текст версии 5 ниже сохранён)', 1)
    c, o, d = rep['counts'], rep['orthography'], rep['duplicates']
    vr = rep['verse']
    rv = rep['review']
    by = vr['removed_by_split']
    rbr = rep['removed_by_reason']
    hgd = rep['homoglyphs']['documents']
    mk = [m for m in vr['calibration']['manual_overrides'] if m['decision'] == 'keep_manual']
    mr = [m for m in vr['calibration']['manual_overrides'] if m['decision'] == 'remove_manual']
    leaks = d['leak_removed_list']
    text = f"""

ВЕРСИЯ 6 ({VERSION_DATE})
Версия 6 построена из версии 5 одним скриптом scripts/05_build_dataset_v6.py
(репозиторий baselines), проверена скриптом scripts/06_validate_dataset_v6.py.
Подробности, пороги и калибровка — docs/DATASET_V6.md.

Итог: пар было {c['before']['total']} (train {c['before']['train']}, validation {c['before']['validation']}, test {c['before']['test']}),
стало {c['after']['total']} (train {c['after']['train']}, validation {c['after']['validation']}, test {c['after']['test']}).
Каждая оставшаяся пара лежит в той же выборке, что и в версии 5; заново
разбиение не делалось. Группа group_id по-прежнему не пересекает выборки.

Удалено пар: {c['removed']} — по причинам: стихи по правилу (verse) {rbr.get('verse', 0)},
стихи по ручному решению (verse_manual) {rbr.get('verse_manual', 0)}, утечка между выборками
(leak_contained_in_other_split) {rbr.get('leak_contained_in_other_split', 0)}, оригинал не на русском
(non_russian_source) {rbr.get('non_russian_source', 0)}, дубль пары (duplicate_pair) {rbr.get('duplicate_pair', 0)}.
Все удалённые пары с причиной и числами — removed.jsonl.

1. Стихи удалены. Удалено пар: {vr['removed_pairs']} (train {by.get('train', 0)}, validation {by.get('validation', 0)},
test {by.get('test', 0)}), групп: {vr['removed_groups']}. Это поэмы, романы и сказки в стихах, стихотворные пьесы
(в том числе стихотворные переводы), былины, баллады. Детектор оценивает
окна текста по форме строк, метру, рифме и заглавным буквам в начале строк;
пара удаляется, если стихами оказывается не меньше 60 % символов
источника. Решение принимается для всей группы group_id сразу (доля стиха
по группе взвешена по длине), поэтому главы одной поэмы уходят вместе.
Прозаические пьесы и проза со вставными стихами остаются. Пары с долей
стиха 20–60 % оставлены и вынесены в review.csv. Оценки всех пар версии 5 —
в verse_scores.csv. Ручные решения поверх правила: оставлены
{', '.join('«' + m['title'] + '»' for m in mk) or 'нет'} (проза с песенкой); удалены как стихи
(verse_manual) {', '.join('«' + m['title'] + '»' for m in mr) or 'нет'} — стихи, доля
которых занижена прозаическим предисловием или комментарием.

2. Дореформенная орфография в оригиналах приведена к современной. Правило
включается для документа, если ѣ, і, ѳ, ѵ или ъ на конце слова после
согласной есть больше чем в 0,5 % слов. В версии 5 таких документов
{o['gated_in_v5_total']} (train {o['gated_in_v5_by_split']['train']}, validation {o['gated_in_v5_by_split']['validation']}, test {o['gated_in_v5_by_split']['test']}). После удаления стихов
и повторных изданий нормализовано оригиналов: {o['normalized_full_total']}, изменено слов: {o['words_changed_full_total']}.
Замены: ѣ→е, ѳ→ф, ѵ→и, і→и; ъ на конце слова после согласной удаляется;
окончания -аго/-яго/-ыя/-ія → -ого/-его/-ые/-ие и приставки без-/из-/раз-/воз-
перед глухой согласной — только если новую форму знает pymorphy3, а старую
нет; ея→её, нея→неё, онѣ→они, однѣ→одни. Лексика, старые формы глаголов и
заглавные буквы не менялись.
В современных текстах исправлены ошибки распознавания вида «сказатъ» →
«сказать» (документов: {o['ocr_hard_sign_docs']}, слов: {o['ocr_hard_sign_words']}). Пересказы (summary) не менялись. Журнал замен —
normalization_log.jsonl; оставленные старые написания (цитаты, названия
букв, имена) перечислены в orthography_whitelist.json.
В оригиналах, где больше 0,2 % кириллических слов содержат латинские буквы
(документов: {len(hgd)}), латинские a c e o p x y A B C E H K M O P T X внутри
кириллического слова заменены на кириллические двойники (замен:
{sum(x['fixes'] for x in hgd)}; по документам — normalization_log.jsonl, поле homoglyph_fixes).

3. Повторные издания внутри оригинала вырезаны. Оригиналов, содержавших один
текст дважды (дореформенное издание, затем современное): {d['internal_cuts']}. Граница найдена по
совпадающим цепочкам из 6 слов; оставлена копия с меньшей долей слов,
неизвестных pymorphy3. Места разреза — duplicates.json.

4. Почти одинаковые оригиналы разных пар (Жаккар по 8-словным цепочкам
не меньше 0,8) перечислены в duplicates.json; таких пар {d['cross_pair_jaccard_ge_08']}, из них в разных
группах {d['cross_pair_jaccard_ge_08_cross_group']}. Полностью совпавших после обработки оригиналов: {d['identical_removed']}.
Найдены также рассказы, которые целиком (≥ 80 % цепочек) входят в оригинал
другой группы (сборники: {', '.join('«' + t + '»' for t in d['containment_containers'])}). Таких пар
{d['cross_group_containment_ge_08']}, из них в разных выборках {d['cross_split_containment_ge_08']}. Рассказы, чей сборник лежит в другой
выборке, удалены как утечка (leak_contained_in_other_split): {', '.join('«' + x['title'] + '» (' + x['split'] + ')' for x in leaks) or 'нет'};
сборники оставлены. Рассказы, входящие в сборник той же выборки, оставлены
и отмечены в review.csv. Разбиение не менялось.

5. Удалён украиноязычный оригинал (non_russian_source):
{', '.join('«' + x['title'] + '»' for x in rep['non_russian_removed']) or 'нет'}.

6. review.csv — оставленные пары, которые стоит посмотреть человеку (всего {rv['total']})
(доля стиха 20–60 %, пересказ длиннее половины оригинала или короче 0,5 %,
similarity < 0,2, пересказ похож на критическую статью, повествование от
первого лица, сильная нормализация и др.). Они не удалены.

Новые поля: dataset_version ("v6"), source_normalized, normalization_changed_words,
dedup_applied. source_sha256 и source_characters пересчитаны.
Новые файлы: removed.jsonl (удалённые пары с причиной и числами детектора),
review.csv, normalization_log.jsonl, duplicates.json, verse_scores.csv,
orthography_whitelist.json, report_v6.json, CHANGELOG.md, checksums.json.
Файлы версии 5 audit.csv, needs_review.jsonl, excluded.jsonl и др. сюда не
копировались: они описывают сбор пар версии 5 и остаются в её папке.
Выборки версии 6 нельзя смешивать с выборками прежних версий.
"""
    with open(out / 'README.txt', 'w', encoding='utf-8', newline='\n') as f:
        f.write(base + '\n' + text)


def write_changelog(out, rep):
    c, o, d, v, rv = rep['counts'], rep['orthography'], rep['duplicates'], rep['verse'], rep['review']
    lines = [
        '# CHANGELOG', '',
        f'## v6 — {VERSION_DATE}', '',
        f'Built from v5 by `scripts/05_build_dataset_v6.py` (seed {SEED}); validated by `scripts/06_validate_dataset_v6.py`.', '',
        f"- Pairs: {c['before']['total']} → {c['after']['total']} "
        f"(train {c['before']['train']}→{c['after']['train']}, validation {c['before']['validation']}→{c['after']['validation']}, "
        f"test {c['before']['test']}→{c['after']['test']}). Split of every retained pair unchanged.",
        f"- Removed {v['removed_pairs']} verse pairs ({v['removed_groups']} groups; by rule {v['removed_by_rule']}, "
        f"manual override {v['removed_manual']}; manual keep: "
        f"{', '.join(m['title'] for m in v['calibration']['manual_overrides'] if m['decision'] == 'keep_manual') or 'none'}): "
        f"{', '.join(f'{k} {n}' for k, n in sorted(v['removed_by_split'].items()))}. Rule: ≥ 60 % of source characters in verse-like lines of verse windows, decided per group_id (length-weighted).",
        f"- Removed by reason: {json.dumps(rep['removed_by_reason'], ensure_ascii=False)}.",
        f"- Pre-reform orthography normalised in {o['normalized_full_total']} sources "
        f"({json.dumps(o['normalized_full_by_split'])}); {o['words_changed_full_total']} words changed. "
        f"OCR ъ→ь fixed in {o['ocr_hard_sign_docs']} modern sources ({o['ocr_hard_sign_words']} words).",
        f"- Duplicated editions cut inside {d['internal_cuts']} sources.",
        f"- Split leaks removed (`leak_contained_in_other_split`): "
        f"{', '.join(x['title'] + ' (' + x['split'] + ' ⊂ ' + x['container_title'] + ', ' + x['container_split'] + ')' for x in d['leak_removed_list']) or 'none'}.",
        f"- Non-Russian source removed (`non_russian_source`): {', '.join(x['title'] for x in rep['non_russian_removed']) or 'none'}.",
        f"- OCR Latin homoglyphs replaced in {len(rep['homoglyphs']['documents'])} sources "
        f"({sum(x['fixes'] for x in rep['homoglyphs']['documents'])} tokens).",
        f"- Cross-pair near-duplicates (8-gram Jaccard ≥ 0.8): {d['cross_pair_jaccard_ge_08']} pairs "
        f"({d['cross_pair_jaccard_ge_08_cross_group']} across groups); identical sources removed: {d['identical_removed']}. "
        f"Stories contained (≥ 80 % of 8-grams) in a collection of another group: {d['cross_group_containment_ge_08']} pairs, "
        f"{d['cross_split_containment_ge_08']} of them across splits (the contained stories were removed, collections kept; "
        f"same-split cases flagged in review.csv; split unchanged).",
        f"- Review list: {rv['total']} retained pairs (`review.csv`).",
        '- New fields: `dataset_version`, `source_normalized`, `normalization_changed_words`, `dedup_applied`; '
        '`source_sha256`, `source_characters` recomputed.',
        '- New files: removed.jsonl, review.csv, normalization_log.jsonl, duplicates.json, verse_scores.csv, '
        'orthography_whitelist.json, report_v6.json, CHANGELOG.md.',
        '', '## v5 — 2026-11-04', '', '- See README.txt (sections «РАСШИРЕНИЕ ВЕРСИИ 2…5»).', '',
    ]
    with open(out / 'CHANGELOG.md', 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))


def write_checksums(out):
    sums = {}
    for p in sorted(out.iterdir(), key=lambda p: p.name):
        if p.is_file() and p.name != 'checksums.json':
            sums[p.name] = sha256_file(p)
    with open(out / 'checksums.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(sums, f, ensure_ascii=False, indent=2)


def _fmt(x, nd=1):
    if x is None:
        return '—'
    if isinstance(x, float):
        s = f'{x:,.{nd}f}'
    else:
        s = f'{x:,}'
    return s.replace(',', '\u202f').replace('.', ',')


def _pct(x, nd=1):
    return '—' if x is None else _fmt(100 * x, nd) + ' %'


def _md_escape(s):
    return str(s).replace('|', '\\|').replace('\n', ' ')


def write_doc(path, rep, duplicates, review):
    c, o, d, v, rv, L = rep['counts'], rep['orthography'], rep['duplicates'], rep['verse'], rep['review'], rep['lengths']
    cal = v['calibration']
    b = io.StringIO()
    w = lambda s='': b.write(s + '\n')
    w('# Датасет Briefly, версия 6: что изменилось и почему')
    w()
    w('Документ сгенерирован скриптом `scripts/05_build_dataset_v6.py`; все числа взяты из '
      '`report_v6.json` той же сборки. Проверка — `scripts/06_validate_dataset_v6.py`.')
    w()
    w(f'Вход: `датасет_саммаризатора_2026-11-04_v5` ({c["before"]["total"]} пар). '
      f'Выход: `датасет_саммаризатора_2026-11-09_v6` ({c["after"]["total"]} пар).')
    w()
    w('## 1. Итог')
    w()
    rbs = rep['removed_by_reason_and_split']
    reasons = [('verse', 'стихи (правило)'), ('verse_manual', 'стихи (вручную)'),
               ('leak_contained_in_other_split', 'утечка между выборками'), ('non_russian_source', 'не на русском'),
               ('duplicate_pair', 'дубль пары')]
    w('| Выборка | v5 | ' + ' | '.join(f'удалено: {t}' for _, t in reasons) + ' | v6 |')
    w('|---|---|' + '---|' * len(reasons) + '---|')
    for s in SPLITS:
        w(f"| {s} | {c['before'][s]} | " + ' | '.join(str(rbs.get(k, {}).get(s, 0)) for k, _ in reasons) + f" | {c['after'][s]} |")
    w(f"| всего | {c['before']['total']} | " + ' | '.join(str(rep['removed_by_reason'].get(k, 0)) for k, _ in reasons)
      + f" | {c['after']['total']} |")
    w()
    w('Коды причин в `removed.jsonl`: `verse` — стихи по правилу детектора; `verse_manual` — стихи по ручному решению '
      '(раздел 2.6); `leak_contained_in_other_split` — рассказ целиком входит в сборник из другой выборки (раздел 5); '
      '`non_russian_source` — оригинал не на русском языке; `duplicate_pair` — оригинал совпал с оригиналом другой пары.')
    w()
    w(f"Групп `group_id`: {rep['groups']['before']} → {rep['groups']['after']}. Групп, попавших в две выборки: "
      f"{rep['split_check']['groups_spanning_splits']}. Каждая оставшаяся пара лежит в своей выборке версии 5.")
    w()
    w(f"- Нормализована орфография, оригиналов: {o['normalized_full_total']} "
      f"(train {o['normalized_full_by_split'].get('train', 0)}, validation {o['normalized_full_by_split'].get('validation', 0)}, "
      f"test {o['normalized_full_by_split'].get('test', 0)}); изменено слов: {_fmt(o['words_changed_full_total'])} "
      f"из {_fmt(o['words_total_in_normalized_docs'])}.")
    w(f"- Вырезаны повторные издания, оригиналов: {d['internal_cuts']}.")
    w(f"- Почти одинаковые оригиналы разных пар (Жаккар ≥ 0,8): {d['cross_pair_jaccard_ge_08']}; из них в разных группах "
      f"{d['cross_pair_jaccard_ge_08_cross_group']}, в разных выборках {d['cross_pair_jaccard_ge_08_cross_split']}.")
    w(f"- Рассказы, целиком входящие в сборник другой группы: {d['cross_group_containment_ge_08']}; из них в другой выборке "
      f"{d['cross_split_containment_ge_08']} — эти рассказы удалены как утечка из v5 (раздел 5).")
    w(f"- Латинские буквы-двойники заменены в {len(rep['homoglyphs']['documents'])} оригиналах "
      f"(замен: {sum(x['fixes'] for x in rep['homoglyphs']['documents'])}; раздел 3.4).")
    w(f"- Пар в списке на ручную проверку `review.csv`: {rv['total']}.")
    w()
    w('## 2. Стихи')
    w()
    w('### 2.1. Правило')
    w()
    w('Удаляется пара, оригинал которой — стихи любого вида: поэмы, романы и сказки в стихах, стихотворные пьесы '
      '(включая стихотворные переводы Шекспира, Шиллера, Расина, античных трагедий), былины, баллады, басни, песни. '
      'Прозаические пьесы и проза со вставными стихами остаются.')
    w()
    w('Детектор работает по строкам оригинала. Пустые строки, заголовки (глава, действие, римские цифры), строки '
      'с названием и автором, реплики-имена персонажей и ремарки в скобках отбрасываются. Остальные строки '
      f'собираются в блоки не короче {cal["block_chars"]} знаков (у коротких текстов — десятая часть текста, но не меньше '
      f'{cal["min_block_chars"]} знаков), окно — {cal["window_blocks"]} соседних блока со сдвигом в один блок. '
      'Для каждого окна считаются 12 признаков:')
    w()
    feat_desc = {
        'share_len_15_70': 'доля строк длиной 15–70 знаков',
        'share_cap_start': 'доля строк, начинающихся с заглавной буквы',
        'share_no_end_punct': 'доля строк без знака конца предложения (. ! ? …) в конце',
        'cv_vowels': 'коэффициент вариации числа гласных в строке (ровный метр → мало)',
        'rhyme': 'доля строк, у которых две последние буквы совпадают со следующей или через одну строку',
        'log_lines_per_sentence': 'логарифм числа строк на одно предложение',
        'cap_after_open_line': 'доля строк с заглавной буквы после строки без знака конца предложения (стих: высокая; проза с жёстким переносом: низкая)',
        'inline_caps_excess': 'избыток заглавных букв внутри строки после строчной буквы или запятой (сверх 15 на 1000 слов), '
                              'умноженный на min(1, доля служебных слов среди них / 0,25) — ловит стихи, слитые в длинные строки '
                              '(строка стиха часто начинается с «И», «Но», «Как», «Я»); имена (по pymorphy3), часто повторяемые '
                              '«аллегорические» заглавные и заглавные существительные старой прозы («Князь», «Половцы») почти не дают вклада',
        'segment_regularity': '1 − CV числа гласных у отрезков длинных строк, разрезанных по таким заглавным (слитый стих → ровные отрезки)',
        'segment_rhyme': 'рифма между такими отрезками',
        'share_short_open': 'доля коротких строк (≤ 50 знаков) без знака конца предложения (стих лесенкой, народный стих со строчной)',
        'title_marker': 'маркер в названии: стих, поэм, баллад, былин, песн, сонет, ода, элеги, басн, «в стихах», «сказка» у Пушкина, Ершова, Жуковского',
    }
    w('| Признак | Что измеряет | Коэффициент |')
    w('|---|---|---|')
    for f, coef in zip(cal['features'], cal['coefficients']):
        w(f'| `{f}` | {feat_desc[f]} | {_fmt(coef, 2)} |')
    w(f'| свободный член | | {_fmt(cal["intercept"], 2)} |')
    w()
    w(f'Модель — логистическая регрессия (scikit-learn, C = 1) на окнах; метка окна — метка документа, каждый документ '
      f'входит с одинаковым весом, классы уравновешены. Блок считается стихом, если средняя вероятность покрывающих его окон '
      f'≥ {_fmt(cal["window_probability_threshold"], 1)}. Доля стиха документа — доля его символов, приходящихся на строки '
      'таких блоков, похожие на стихотворные: строка не длиннее 100 знаков либо длинная строка, где на каждые 20 слов '
      'есть хотя бы одна заглавная буква начала слитой стихотворной строки. Так длинные прозаические абзацы внутри '
      '«стихотворного» окна (речи в смешанных пьесах, повествование между песнями, примечания) не считаются стихом. '
      f'Решение принимается по группе: доля стиха группы — средняя доля её документов, взвешенная по длине. '
      f'Группа удаляется при доле ≥ {_fmt(cal["remove_share_threshold"], 1)}; при доле от {_fmt(cal["review_share_threshold"], 1)} '
      f'до {_fmt(cal["remove_share_threshold"], 1)} пары остаются и попадают в `review.csv`.')
    w()
    w('### 2.2. Разметка и калибровка')
    w()
    w(f'Обучающая разметка — документы validation и test из error analysis '
      f'(`{cal["seed_label_file"]}`, столбец `verse`; документов {cal["n_seed_labels"]}, стихов {cal["n_seed_verse"]}) '
      f'и ручная разметка (документов {cal["n_hand_labels"]}, стихов {cal["n_hand_verse"]}). Ручная метка — по чтению отрывков на 25, 50 и 80 % '
      'текста: «стихи преобладают» или нет. Документы с явной смесью песен и прозы («Мельник — колдун, обманщик и сват», '
      '«Розана и Любим», «Анюта», «Шакунтала», «Король-олень», «Двенадцатая ночь») в разметку не взяты: их решает правило.')
    if cal['seed_overridden_by_hand']:
        w()
        w('Исправленные метки error analysis:')
        for x in cal['seed_overridden_by_hand']:
            w(f"- «{x['title']}»: было {x['seed']}, стало {x['hand']} — {x['note']}.")
    w()
    w(f'Порог доли {_fmt(cal["remove_share_threshold"], 1)} задан владельцем датасета; проверка на всей разметке '
      f'(документов {cal["n_labels_total"]}, стихов {cal["n_labels_verse"]}):')
    w()
    w('| Оценка | TP | FP | FN | TN | Точность | Полнота |')
    w('|---|---|---|---|---|---|---|')
    for name, cm in (('на обучающей разметке', cal['in_sample']), ('вне выборки, 5 фолдов по group_id', cal['out_of_fold']),
                     ('вне выборки, только ручная разметка', cal['hand_out_of_fold']),
                     ('вне выборки, только разметка error analysis', cal['seed_out_of_fold'])):
        w(f"| {name} | {cm['tp']} | {cm['fp']} | {cm['fn']} | {cm['tn']} | {_fmt(cm['precision'], 3)} | {_fmt(cm['recall'], 3)} |")
    w()
    w('Порог доли стиха вне выборки:')
    w()
    w('| Порог | TP | FP | FN | Точность | Полнота |')
    w('|---|---|---|---|---|---|')
    for cm in cal['out_of_fold_scan']:
        w(f"| {_fmt(cm['threshold'], 1)} | {cm['tp']} | {cm['fp']} | {cm['fn']} | {_fmt(cm['precision'], 3)} | {_fmt(cm['recall'], 3)} |")
    w()
    if cal['oof_errors']:
        w('Ошибки вне выборки при пороге 0,6:')
        w()
        w('| Документ | Метка | Источник метки | Доля стиха вне выборки | Доля стиха итоговой модели |')
        w('|---|---|---|---|---|')
        for e in cal['oof_errors']:
            w(f"| {_md_escape(e['title'])} | {'стихи' if e['label'] else 'проза'} | {e['source']} | {_fmt(e['oof_share'], 3)} | {_fmt(e['share'], 3)} |")
        w()
    w('Ручная разметка (все документы, по возрастанию доли стиха):')
    w()
    w('| Документ | Выборка | Метка | Доля стиха | Вне выборки | Примечание |')
    w('|---|---|---|---|---|---|')
    for h in cal['hand_labels']:
        w(f"| {_md_escape(h['title'])} | {h['split']} | {'стихи' if h['label'] else 'проза'} | {_fmt(h['share'], 3)} | "
          f"{_fmt(h['oof_share'], 3)} | {_md_escape(h['note'])} |")
    w()
    if cal['group_overrides']:
        w('Документы, у которых решение группы расходится с собственной долей стиха:')
        w()
        w('| Документ | Доля документа | Доля группы | Решение |')
        w('|---|---|---|---|')
        for g in cal['group_overrides']:
            w(f"| {_md_escape(g['title'])} | {_fmt(g['doc_share'], 3)} | {_fmt(g['group_share'], 3)} | {g['decision']} |")
        w()
    w('### 2.3. Проверка по названиям')
    w()
    w('Названия из ТЗ; «ожидается» — требование ТЗ. Часть этих проверок повторяет `06_validate_dataset_v6.py`.')
    w()
    w('| Произведения | Ожидается | Найдено пар | Решение | Доля стиха группы |')
    w('|---|---|---|---|---|')
    exp_ru = {'remove': 'удалить', 'keep': 'оставить'}
    for x in v['sanity']:
        dec = x['decisions'].replace('remove', 'удалено').replace('keep', 'оставлено')
        w(f"| {_md_escape(x['label'])} | {exp_ru[x['expected']]} | {x['n']} | {dec} | {x['group_shares'].replace('.', ',')} |")
    w()
    w('### 2.4. Удалённые стихотворные произведения по авторам')
    w()
    by_author = collections.defaultdict(list)
    for x in v['removed_ranked']:
        a = '; '.join(x['authors']) or '(без автора: фольклор)'
        by_author[a].append(x)
    w('Одна запись — одна группа `group_id` (целое произведение и его главы); в скобках выборка и, если пар больше одной, их число.')
    w()
    w('| Автор | Пар | Произведения |')
    w('|---|---|---|')
    for a in sorted(by_author, key=lambda a: (-len(by_author[a]), a)):
        items = by_author[a]
        groups = collections.defaultdict(list)
        for x in items:
            groups[x['group_id']].append(x)
        works = []
        for g, xs in groups.items():
            name = min((x['title'] for x in xs), key=lambda t: (len(t), t))
            if len(name) > 70:
                name = name[:67].rstrip() + '…'
            sp = ', '.join(sorted({x['split'] for x in xs}))
            works.append(f"{_md_escape(name)} ({sp}{', пар: ' + str(len(xs)) if len(xs) > 1 else ''})")
        w(f"| {_md_escape(a)} | {len(items)} | {'; '.join(sorted(works))} |")
    w()
    w('### 2.5. Полный ранжированный список удалённых пар')
    w()
    w('<details><summary>' + f'Все удалённые пары ({len(v["removed_ranked"])}), по убыванию доли стиха группы' + '</summary>')
    w()
    w('| # | Произведение | Автор | Выборка | Доля стиха | Доля группы | Знаков |')
    w('|---|---|---|---|---|---|---|')
    for k, x in enumerate(v['removed_ranked'], 1):
        w(f"| {k} | {_md_escape(x['title'])} | {_md_escape('; '.join(x['authors']))} | {x['split']} | {_fmt(x['verse_share'], 3)} | "
          f"{_fmt(x['group_verse_share'], 3)} | {_fmt(x['source_characters'])} |")
    w()
    w('</details>')
    w()
    w('### 2.6. Ручные решения поверх детектора')
    w()
    w('Два явных списка в скрипте (`VERSE_MANUAL_KEEP`, `VERSE_MANUAL_REMOVE`), решение владельца датасета. '
      'Каждый список применяется ко всей группе `group_id` указанной пары. Оставленные по ручному решению пары стоят '
      'в `review.csv` (`verse_kept_by_override`); удалённые записаны в `removed.jsonl` с причиной `verse_manual`. '
      'В `verse_scores.csv` у них решение `keep_manual` / `remove_manual`.')
    w()
    w('| Список | Пара | Выборка | Доля стиха | Доля группы | Обоснование |')
    w('|---|---|---|---|---|---|')
    for m in cal['manual_overrides']:
        lst = 'оставить (`VERSE_MANUAL_KEEP`)' if m['decision'] == 'keep_manual' else 'удалить (`VERSE_MANUAL_REMOVE`)'
        w(f"| {lst} | {_md_escape(m['title'])} | {m['split']} | {_fmt(m['verse_share'], 3)} | {_fmt(m['group_verse_share'], 3)} | "
          f"{_md_escape(m['note'])} |")
    w()
    w('«Повесть о Ерше Ершовиче» (метка error analysis — стихи, доля стиха по детектору ниже порога) оставлена: это '
      'рифмованная проза, прозаическая сатира. Она остаётся в `review.csv` (`verse_borderline`).')
    w()
    w('## 3. Дореформенная орфография')
    w()
    w('### 3.1. Правило')
    w()
    w(f'Порог включения: доля слов, в которых есть ѣ, і, ѳ, ѵ или ъ на конце после согласной, больше {_pct(o["gate"])}. '
      f'В версии 5 порог проходят документов: {o["gated_in_v5_total"]} (train {o["gated_in_v5_by_split"]["train"]}, '
      f'validation {o["gated_in_v5_by_split"]["validation"]}, test {o["gated_in_v5_by_split"]["test"]}). '
      f'Из них удалены как стихи {o["gated_v5_among_verse_removed"]}; украиноязычный оригинал '
      f'({", ".join("«" + x["title"] + "»" for x in o["gated_but_ukrainian"]) or "нет"}) удалён как `non_russian_source` '
      '(і в нём — буква украинского алфавита, нормализовать его нельзя). У оригиналов с двумя изданиями порог проверяется после разреза: если осталась современная '
      f'копия, нормализация не нужна. Итог: нормализовано оригиналов — {o["normalized_full_total"]}.')
    w()
    w('Правила применяются к каждому слову по порядку:')
    w()
    w('1. Латинская i/I внутри кириллического слова → і/І (встречается в OCR, например «Евгенiя»).')
    w('2. Словарь служебных форм: ея → её, нея → неё, онѣ → они, однѣ → одни, однѣхъ → одних, однѣмъ → одним, однѣми → одними.')
    w('3. Буквы: ѣ → е, ѳ → ф, ѵ → и (и ꙋ → у в древнерусских текстах).')
    w('4. ъ на конце слова после согласной удаляется, в том числе перед дефисом и апострофом (изъ-за → из-за, какъ-то → как-то) '
      'и в предлогах съ, въ, къ, изъ, отъ, надъ, подъ, предъ, объ. ъ внутри слова сохраняется (объявилъ → объявил, съѣздъ → съезд).')
    w('5. Окончания -аго → -ого (если такой формы нет — -аго → -его: хорошаго → хорошего), -яго → -его, -ыя → -ые, -ія → -ие — только если новую форму знает pymorphy3 '
      '(`word_is_known`), а старую (после і → и) нет. Так защищены «благо», «Яго», «Сантьяго», «Чикаго», «Россия», '
      '«внимания». Случаи, где известны обе формы, не меняются и записываются в журнал '
      f'(всего {_fmt(o["ambiguous_endings_total"])}, почти все — родительный падеж на -ия вроде «внимания»).')
    w('6. Приставки без-, из-, раз-, воз-, низ-, чрез-, через- перед глухой согласной: з → с при том же условии pymorphy3 '
      '(разсказъ → рассказ, безполезный → бесполезный). Этого правила не было в ТЗ; добавлено, потому что такие слова '
      'остаются неизвестными pymorphy3 и мешают леммам.')
    w('7. і → и.')
    w()
    w('Лексика, архаичные формы глаголов и заглавные буквы не меняются. Пересказы не меняются: '
      f'в пересказах оставшихся пар дореформенных написаний {len(o["summaries_with_prereform_tokens"])}.')
    w()
    w(f'В современных текстах (ниже порога) отдельно исправлена ошибка распознавания ъ вместо ь на конце слова, если форма с ь '
      f'известна pymorphy3, а с ъ — нет (сказатъ → сказать): документов {o["ocr_hard_sign_docs"]}, слов {o["ocr_hard_sign_words"]}. '
      f'Остальные старые написания ниже порога (цитаты вывесок и титульных листов, название буквы «ѣ» у Гоголя, имена, '
      f'украинские вставки) оставлены как есть и перечислены в `orthography_whitelist.json` (токенов {o["whitelist_tokens"]}, '
      f'документов {o["whitelist_documents"]}).')
    w()
    w(f'Модульный тест внутри скрипта (случаев: {o["unit_tests_passed"]}) проходит целиком '
      '(«въ домѣ стараго князя» → «в доме старого князя», «онѣ были однѣ» → «они были одни», «благо» без изменений, '
      '«Россія» → «Россия», «объявилъ» → «объявил», «изъ-за» → «из-за» и др.).')
    w()
    w('### 3.2. Проверка: доля слов, неизвестных pymorphy3')
    w()
    w('| Документы | n | Q1 | Медиана | Q3 | Максимум |')
    w('|---|---|---|---|---|---|')
    for name, q in (('нормализованные, до', o['unknown_share_normalized_before']),
                    ('нормализованные, после', o['unknown_share_normalized_after']),
                    ('современные (без нормализации)', o['unknown_share_modern_docs'])):
        w(f"| {name} | {q.get('n', 0)} | {_pct(q.get('q25'))} | {_pct(q.get('median'))} | {_pct(q.get('q75'))} | {_pct(q.get('max'))} |")
    w()
    w('<details><summary>По документам</summary>')
    w()
    w('| Документ | Выборка | Изменено слов | Доля | Неизвестных до | после |')
    w('|---|---|---|---|---|---|')
    for e in sorted(o['per_document'], key=lambda e: e['title']):
        w(f"| {_md_escape(e['title'])} | {e['split']} | {_fmt(e['words_changed'])} | {_pct(e['changed_share'])} | "
          f"{_pct(e['unknown_share_before'])} | {_pct(e['unknown_share_after'])} |")
    w()
    w('</details>')
    w()
    w('### 3.3. 30 предложений до и после')
    w()
    w('Случайная выборка (seed 0) предложений с изменёнными словами, по кругу из разных документов.')
    w()
    w('| Документ | До | После |')
    w('|---|---|---|')
    for e in o['sentence_examples']:
        w(f"| {_md_escape(e['title'])} | {_md_escape(e['before'])} | {_md_escape(e['after'])} |")
    w()
    w('### 3.4. Латинские буквы-двойники (OCR)')
    w()
    w('Правило включается для оригинала, где больше 0,2 % кириллических слов (и не меньше 20 слов) содержат латинские '
      'буквы. В таком оригинале латинские a c e o p x y A B C E H K M O P T X заменяются на кириллические двойники, если '
      'после замены слово целиком кириллическое («Кpeспо» → «Креспо», «Hо» → «Но»). Слова с другими латинскими буквами '
      'и латинские слова не трогаются. Число замен по документу — поле `homoglyph_fixes` в `normalization_log.jsonl`; '
      'оно входит в `normalization_changed_words`.')
    w()
    w('| Документ | Выборка | Замен | Слов с латиницей: до | после | Неизвестных pymorphy3: до | после | В review.csv |')
    w('|---|---|---|---|---|---|---|---|')
    for x in rep['homoglyphs']['documents']:
        w(f"| {_md_escape(x['title'])} | {x['split']} | {_fmt(x['fixes'])} | {_pct(x['mixed_before']['share'], 2)} | "
          f"{_pct(x['mixed_after']['share'], 2)} | {_pct(x['unknown_share_before'])} | {_pct(x['unknown_share_after'])} | "
          f"{x['review_reasons'].replace(';', ', ') if x['in_review'] else 'нет'} |")
    w()
    w('## 4. Повторные издания внутри оригинала')
    w()
    w('Текст разбивается на слова (нижний регистр, ё → е) после нормализации орфографии, чтобы дореформенное и современное '
      'издания совпали. Считаются 6-словные цепочки (шинглы). Документ отмечается, если повторяется ≥ 20 % цепочек. '
      'Дальше ищется начало второй копии: первая позиция после первых 20 % текста, с которой начинается серия из 30 цепочек '
      '(≥ 80 % совпадают), впервые встреченных в первых 5 % текста. Разрез делается, только если каждая половина покрывает '
      'другую не меньше чем на 60 %. Граница переносится на начало строки. Оставляется копия с меньшей долей слов, '
      'неизвестных pymorphy3; при равенстве — первая. Пьесы с повторяющимися именами и припевы так не режутся: '
      'у них нет выровненной второй копии.')
    w()
    w('| Документ | Выборка | Повтор цепочек | Знаков до | после | Оставлена копия | Неизвестных: 1-я | 2-я |')
    w('|---|---|---|---|---|---|---|---|')
    for x in d['cuts']:
        w(f"| {_md_escape(x['title'])} | {x['split']} | {_pct(x['repeat_share'])} | {_fmt(x['chars_before'])} | {_fmt(x['chars_after'])} | "
          f"{'вторая' if x['kept'] == 'second' else 'первая'} | {_pct(x['unknown_share_first'])} | {_pct(x['unknown_share_second'])} |")
    w()
    w('Места разреза (100 знаков по обе стороны границы в тексте версии 5):')
    w()
    for x in duplicates['internal_cuts']:
        w(f"- «{x['title']}», знак {_fmt(x['boundary_char'])}: …{_md_escape(x['context_before'][-100:])} ‖ {_md_escape(x['context_after'][:100])}…")
    w()
    if duplicates['internal_flagged_not_cut']:
        w('Отмечены (повтор ≥ 20 %), но не разрезаны — нет выровненной второй копии; вынесены в `review.csv`:')
        w()
        for x in duplicates['internal_flagged_not_cut']:
            w(f"- «{x['title']}» ({x['split']}): повтор {_pct(x['repeat_share'])}, взаимное покрытие "
              f"{_pct(x.get('second_in_first'))} / {_pct(x.get('first_in_second'))}.")
        w()
    w('## 5. Почти одинаковые оригиналы разных пар')
    w()
    w('Для каждого оставшегося оригинала строится множество 8-словных цепочек. Кандидаты ищутся по 1/16 выборке хешей '
      '(хеш делится на 16), затем Жаккар считается точно по полным множествам. Автоматически удаляются только оригиналы, '
      f'совпавшие полностью после нормализации и разрезов (удалено: {d["identical_removed"]}).')
    w()
    w(f'Пар с Жаккаром ≥ 0,8: {d["cross_pair_jaccard_ge_08"]}; в разных группах — {d["cross_pair_jaccard_ge_08_cross_group"]}, '
      f'в разных выборках — {d["cross_pair_jaccard_ge_08_cross_split"]}.')
    w()
    if duplicates['cross_pair_near_duplicates']:
        w('| Пара А | Пара Б | Жаккар | Одна группа | Выборки |')
        w('|---|---|---|---|---|')
        for x in duplicates['cross_pair_near_duplicates']:
            w(f"| {_md_escape(x['title_a'])} | {_md_escape(x['title_b'])} | {_fmt(x['jaccard'], 3)} | "
              f"{'да' if x['same_group'] else 'нет'} | {x['split_a']} / {x['split_b']} |")
        w()
    w(f'Дополнительно (в ТЗ не требовалось): пары из разных групп, где один оригинал почти целиком входит в другой '
      f'(вложенность — доля 8-словных цепочек меньшего текста, найденных в большем, ≥ 0,8 при Жаккаре < 0,8): '
      f'{d["cross_group_containment_ge_08"]}, из них в разных выборках {d["cross_split_containment_ge_08"]}. '
      f"Это рассказы, которые лежат и отдельной парой, и внутри сборника ({', '.join('«' + t + '»' for t in d['containment_containers'])}), "
      'но не объединены в одну группу в v5. Если сборник лежит в другой выборке, это утечка текста между выборками: '
      'такой рассказ удалён (`leak_contained_in_other_split`, в `removed.jsonl` записан id сборника), сборник оставлен. '
      'Рассказы, входящие в сборник той же выборки, оставлены и отмечены в `review.csv` (`source_contained_same_split`). '
      'Разбиение не менялось. Список — `duplicates.json → cross_group_containment_only` (поле `action`).')
    w()
    w('Удалены как утечка:')
    w()
    for x in d['leak_removed_list']:
        w(f"- «{x['title']}» ({x['split']}) входит в «{x['container_title']}» ({x['container_split']}), "
          f"вложенность {_fmt(x['containment'], 3)}.")
    if duplicates['cross_group_containment_only']:
        w()
        w('| Пара А | Пара Б | Вложенность | Жаккар | Выборки | Решение |')
        w('|---|---|---|---|---|---|')
        act = {'contained_removed_leak': 'рассказ удалён', 'review_same_split': 'review.csv'}
        for x in duplicates['cross_group_containment_only']:
            w(f"| {_md_escape(x['title_a'])} | {_md_escape(x['title_b'])} | {_fmt(x['containment'], 3)} | {_fmt(x['jaccard'], 3)} | "
              f"{x['split_a']} / {x['split_b']} | {act[x['action']]} |")
    w()
    w('## 6. Список на ручную проверку (`review.csv`)')
    w()
    w('Пары не удалены. Каждой причине присвоен вес (3 — высокий, 2 — средний, 1 — низкий); список отсортирован по сумме весов.')
    w()
    reason_desc = {
        'verse_borderline': 'доля стиха документа или группы 20–60 %',
        'verse_doc_above_threshold_group_kept': 'доля стиха документа ≥ 60 %, но группа в целом проза',
        'near_duplicate_source': 'оригинал почти совпадает (Жаккар ≥ 0,8) с оригиналом другой группы',
        'source_contained_same_split': 'оригинал на ≥ 80 % входит в сборник из другой группы той же выборки',
        'verse_kept_by_override': 'доля стиха ≥ 60 %, но пара оставлена ручным решением (раздел 2.6)',
        'repeated_blocks_not_cut': 'повтор 6-словных цепочек ≥ 20 % без выровненной второй копии',
        'non_russian_source': 'оригинал на украинском языке (в этой версии такие пары удаляются)',
        'summary_source_ratio_high': 'пересказ длиннее половины оригинала (> 0,5 по знакам)',
        'low_similarity': 'similarity < 0,2',
        'summary_source_ratio_low': 'пересказ короче 0,5 % оригинала',
        'high_unknown_word_share': 'после обработки > 15 % слов неизвестны pymorphy3 (древнерусский, диалект, OCR)',
        'critical_essay_reference': 'в первых двух предложениях пересказа ≥ 2 разных маркеров из «роман», «повесть» '
                                    '(кроме «повествование»), «произведение», «автор», «написан», «сюжет», «образ» '
                                    '(кроме «таким/главным образом», «образ жизни»; «Роман» с заглавной внутри предложения — имя)',
        'first_person_narration': '> 30 % повествовательных предложений с личным глаголом 1-го лица или местоимением '
                                  'я, мы, мне, меня, мной, нас, нам, нами; реплики (строки с тире или кавычки) и цитаты в '
                                  'кавычках не считаются; пьесы (≥ 25 % строк начинаются с имени персонажа) не проверяются',
        'heavy_normalization': 'нормализация изменила > 25 % слов',
        'mixed_script_words': '> 0,2 % кириллических слов содержат латинские буквы (OCR), не меньше 20 слов',
    }
    w('| Причина | Вес | Пар | Правило |')
    w('|---|---|---|---|')
    for reason, n in rv['by_reason'].items():
        w(f"| `{reason}` | {rv['severity_weights'][reason]} | {n} | {reason_desc[reason]} |")
    w()
    w(f"Всего пар в списке: {rv['total']} (train {rv['by_split'].get('train', 0)}, validation {rv['by_split'].get('validation', 0)}, "
      f"test {rv['by_split'].get('test', 0)}). Доля предложений от первого лица (без пьес, {rv['first_person_share_distribution'].get('n', 0)} док.): "
      f"медиана {_pct(rv['first_person_share_distribution'].get('median'))}, Q3 {_pct(rv['first_person_share_distribution'].get('q75'))}.")
    w()
    w('Первые 25 строк списка:')
    w()
    w('| Пара | Выборка | Вес | Причины |')
    w('|---|---|---|---|')
    for x in review[:25]:
        w(f"| {_md_escape(x['title'])} | {x['split']} | {x['severity']} | {x['reasons'].replace(';', ', ')} |")
    w()
    w('## 7. Длины до и после')
    w()
    w('| Выборка | Версия | Пар | Знаков оригинала: медиана | среднее | максимум | Слов оригинала: медиана | всего | Знаков пересказа: медиана |')
    w('|---|---|---|---|---|---|---|---|---|')
    for s in SPLITS:
        for ver, key in (('v5', 'before'), ('v6', 'after')):
            x = L[key][s]
            w(f"| {s} | {ver} | {x['source_chars']['n']} | {_fmt(x['source_chars']['median'], 0)} | {_fmt(x['source_chars']['mean'], 0)} | "
              f"{_fmt(x['source_chars']['max'])} | {_fmt(x['source_words']['median'], 0)} | {_fmt(x['source_words']['total'])} | "
              f"{_fmt(x['summary_chars']['median'], 0)} |")
    for ver, key in (('v5', 'before_all'), ('v6', 'after_all')):
        x = L[key]
        w(f"| всего | {ver} | {x['source_chars']['n']} | {_fmt(x['source_chars']['median'], 0)} | {_fmt(x['source_chars']['mean'], 0)} | "
          f"{_fmt(x['source_chars']['max'])} | {_fmt(x['source_words']['median'], 0)} | {_fmt(x['source_words']['total'])} | "
          f"{_fmt(x['summary_chars']['median'], 0)} |")
    w()
    w('Слова — последовательности букв (кириллица, латиница, дореформенные буквы).')
    w()
    w('## 8. Файлы')
    w()
    w('| Файл | Содержимое |')
    w('|---|---|')
    for name, desc in (('train/validation/test.jsonl, pairs.jsonl', 'оставшиеся пары; выборка каждой — как в v5; новые поля `dataset_version`, `source_normalized`, `normalization_changed_words`, `dedup_applied`'),
                       ('removed.jsonl', 'удалённые пары: id, название, группа, выборка, причина (`verse`, `verse_manual`, `leak_contained_in_other_split`, `non_russian_source`, `duplicate_pair`) и числа'),
                       ('review.csv', 'оставшиеся пары для ручной проверки: причины, вес, числа (JSON)'),
                       ('normalization_log.jsonl', 'по каждому нормализованному оригиналу: изменено слов (в том числе `homoglyph_fixes`), 20 частых замен, доля неизвестных слов до и после, правила, неоднозначные окончания'),
                       ('duplicates.json', 'разрезы повторных изданий (граница, 100 знаков с каждой стороны, какая копия оставлена и почему), почти одинаковые оригиналы разных пар'),
                       ('verse_scores.csv', 'доля стиха каждой пары v5 и её группы, решение, метка разметки'),
                       ('orthography_whitelist.json', 'оставленные старые написания в текстах ниже порога'),
                       ('report_v6.json', 'все числа этой сборки'), ('README.txt', 'README версии 5 и раздел «ВЕРСИЯ 6»'),
                       ('CHANGELOG.md', 'список изменений'), ('schema.json', 'схема v5 и описание новых полей'),
                       ('checksums.json', 'SHA-256 всех файлов')):
        w(f'| `{name}` | {desc} |')
    w()
    w('## 9. Известные ограничения')
    w()
    w(f'- Детектор стиха обучен на разметке error analysis (документов {cal["n_seed_labels"]}) и ручной разметке одного '
      f'разметчика (документов {cal["n_hand_labels"]}), а не на независимой двойной разметке. Ручная метка ставилась по '
      'отрывкам, а не по полному тексту.')
    errs = '; '.join(f"«{e['title']}» ({'стихи' if e['label'] else 'проза'}, доля {_fmt(e['oof_share'], 2)})" for e in cal['oof_errors'])
    w(f'- Ошибки детектора на разметке при пороге 0,6 (до ручных решений): {errs or "нет"}. Стихотворные издания с большим '
      'прозаическим аппаратом (предисловие переводчика, комментарий) могут не дотянуть до 60 % стиха; прозаическая сказка с '
      'многократно повторённой песенкой может его превысить. Найденные случаи исправлены ручными списками (раздел 2.6); '
      'в неразмеченной части корпуса такие ошибки могут остаться. Пары с долей 20–60 % стоят в `review.csv` (`verse_borderline`).')
    w('- Смешанные тексты (комические оперы с песнями, пьесы Гоцци и Калидасы, «Двенадцатая ночь», «Балаганчик») '
      'решаются по доле символов в стихотворных строках стихотворных окон. Окно — около 4 500 знаков, поэтому быстрые '
      'чередования песни и прозы оцениваются грубо.')
    w('- Известная ошибка нормализации: окончание -ыя у прилагательного в родительном падеже единственного числа женского '
      'рода должно становиться -ой, а правило меняет его на -ые как окончание множественного числа (добрыя → «добрые» '
      'вместо «доброй»: «у добрыя женщины» → «у добрые женщины»). В этой версии не исправлено. Кроме того, нормализация не '
      'восстанавливает ё, а архаичные написания и формы («естьли», «щастие», «радостию», «ужь») не трогаются. Древнерусские тексты («Задонщина», «Слово о полку Игореве», '
      '«Поучение Мономаха») после нормализации остаются трудными для pymorphy3 и стоят в `review.csv`.')
    w('- Латинские буквы-двойники исправлены только в оригиналах выше порога 0,2 % (раздел 3.4); в остальных единичные '
      'такие слова остались. Латинские слова, где все буквы — двойники («Hope», «ox»), внутри кириллического текста не '
      'трогаются, потому что не отличимы от настоящих латинских слов.')
    w('- Поиск почти одинаковых оригиналов идёт по 1/16 выборке хешей: пары с Жаккаром около 0,8 и коротким текстом могут быть '
      'пропущены. Семантическая близость (разные переводы одного произведения) этим не ловится.')
    w('- Эвристики `critical_essay_reference` и `first_person_narration` грубые: первая срабатывает и на пересказы с '
      'вводной справкой, вторая не отличает рассказчика-персонажа от авторских отступлений.')
    w()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(b.getvalue())


if __name__ == '__main__':
    main()
