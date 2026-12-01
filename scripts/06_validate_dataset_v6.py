#!/usr/bin/env python
"""Independent validation of the Briefly dataset v6 (does not import the build script).

    $env:PYTHONIOENCODING="utf-8"; $env:PYTHONPATH="src"
    python scripts/06_validate_dataset_v6.py

Exits with code 1 if any check fails. Checks:
  files present; schema and recomputed hashes/lengths; summaries identical to v5; pairs.jsonl == union of splits;
  split of every pair equals its v5 split; no group_id in two splits; no duplicate source/summary sha256;
  no pre-reform letters (ѣ і ѳ ѵ) or word-final ъ after a consonant in sources except whitelisted tokens of documents
  below the 0.5 % gate or of Ukrainian-language documents; no retained pair with group verse share >= threshold;
  sanity titles from the brief; every v5 pair accounted for exactly once in pairs.jsonl or removed.jsonl; counts equal
  report_v6.json; duplicate-edition cuts no longer repeat; normalisation log consistent with fields; review.csv sane;
  checksums.json matches the files.
"""
import argparse
import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V5_DIR = ROOT.parent / 'датасет_саммаризатора_2026-11-04_v5'
V6_DIR = ROOT.parent / 'датасет_саммаризатора_2026-11-09_v6'
SPLITS = ('train', 'validation', 'test')
FILES = ['train.jsonl', 'validation.jsonl', 'test.jsonl', 'pairs.jsonl', 'removed.jsonl', 'review.csv',
         'normalization_log.jsonl', 'duplicates.json', 'checksums.json', 'report_v6.json', 'README.txt', 'CHANGELOG.md',
         'schema.json', 'verse_scores.csv', 'orthography_whitelist.json']
NEW_FIELDS = {'dataset_version': str, 'source_normalized': bool, 'normalization_changed_words': int, 'dedup_applied': bool}
GATE = 0.005
REASONS = ('verse', 'verse_manual', 'duplicate_pair', 'leak_contained_in_other_split', 'non_russian_source')
HOMO = str.maketrans({'a': 'а', 'c': 'с', 'e': 'е', 'o': 'о', 'p': 'р', 'x': 'х', 'y': 'у', 'A': 'А', 'B': 'В', 'C': 'С',
                      'E': 'Е', 'H': 'Н', 'K': 'К', 'M': 'М', 'O': 'О', 'P': 'Р', 'T': 'Т', 'X': 'Х'})
CYR_ONLY = re.compile(r'^[А-Яа-яЁёѢѣІіѲѳѴѵꙊꙋ]+$')
LAT = re.compile(r'[A-Za-z]')
TOK = re.compile(r'[A-Za-zА-Яа-яЁёѢѣІіѲѳѴѵꙊꙋ]+')
CYR = re.compile(r'[А-Яа-яЁёѢѣІіѲѳѴѵꙊꙋ]')
OLD = re.compile(r'[ѢѣІіѲѳѴѵ]')
HARD = re.compile(r'[бвгджзклмнпрстфхцчшщБВГДЖЗКЛМНПРСТФХЦЧШЩ][ъЪ]$')
UKR = re.compile(r'[ЄєЇїҐґ]')
MUST_REMOVE = [r'^Евгений Онегин', r'^Горе от ума', r'^Борис Годунов', r'^Руслан и Людмила', r'^Мцыри',
               r'^Кому на Руси жить хорошо', r'^Илья Муромец', r'^Садко', r'^Дюк Степанович', r'^Чурила Пл[её]нкович']
MUST_KEEP = [r'^Мёртвые души', r'^Война и мир', r'^Ревизор', r'^Вишнёвый сад', r'^Дни Турбиных']

results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok), detail))


def sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def residual(text):
    c = collections.Counter()
    k = n = 0
    for w in TOK.findall(text):
        if CYR.search(w):
            n += 1
            if OLD.search(w) or HARD.search(w):
                k += 1
                c[w] += 1
    return c, (k / n if n else 0.0)


def ukrainian(text):
    return len(UKR.findall(text)) / max(1, len(TOK.findall(text))) > 0.002


def repeat_share6(text):
    toks = re.findall(r'\w+', text.lower().replace('ё', 'е'))
    sh = [tuple(toks[i:i + 6]) for i in range(len(toks) - 5)]
    if not sh:
        return 0.0
    c = collections.Counter(sh)
    return sum(1 for s in sh if c[s] > 1) / len(sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v5', default=str(V5_DIR))
    ap.add_argument('--v6', default=str(V6_DIR))
    a = ap.parse_args()
    v5, v6 = Path(a.v5), Path(a.v6)

    missing = [f for f in FILES if not (v6 / f).exists()]
    check('files present', not missing, f'missing: {missing}' if missing else f'{len(FILES)} files')
    if missing:
        return finish()
    doc = ROOT / 'docs' / 'DATASET_V6.md'
    check('docs/DATASET_V6.md present', doc.exists() and doc.stat().st_size > 5000)

    # ---- v5 reference --------------------------------------------------------------------------
    v5_split, v5_rec = {}, {}
    for s in SPLITS:
        for l in open(v5 / f'{s}.jsonl', encoding='utf-8'):
            d = json.loads(l)
            v5_split[d['id']] = s
            v5_rec[d['id']] = dict(group_id=d['group_id'], summary_sha256=d['summary_sha256'], title=d['title'],
                                   authors=d['authors'], source_text=d['source_text'])
    schema_v5 = json.load(open(v5 / 'schema.json', encoding='utf-8'))
    required = list(schema_v5['required'])

    # ---- v6 records --------------------------------------------------------------------------------
    split_recs = {s: read_jsonl(v6 / f'{s}.jsonl') for s in SPLITS}
    pairs = read_jsonl(v6 / 'pairs.jsonl')
    report = json.load(open(v6 / 'report_v6.json', encoding='utf-8'))
    by_id = {d['id']: d for d in pairs}
    check('pairs.jsonl ids unique', len(by_id) == len(pairs))
    union = {d['id']: (s, d) for s in SPLITS for d in split_recs[s]}
    check('pairs.jsonl == union of split files',
          set(union) == set(by_id) and sum(len(v) for v in split_recs.values()) == len(pairs)
          and all(sha(json.dumps(union[i][1], ensure_ascii=False, sort_keys=True)) ==
                  sha(json.dumps(by_id[i], ensure_ascii=False, sort_keys=True)) for i in by_id))

    # schema (pairs.jsonl and every split file)
    split_all = [d for s in SPLITS for d in split_recs[s]]
    bad = []
    for d in pairs + split_all:
        for k in required:
            if k not in d:
                bad.append((d['id'], f'missing {k}'))
        for k, t in NEW_FIELDS.items():
            if not isinstance(d.get(k), t) or (t is int and isinstance(d.get(k), bool)):
                bad.append((d['id'], f'bad {k}'))
        if d.get('dataset_version') != 'v6':
            bad.append((d['id'], 'dataset_version'))
        if d['source_sha256'] != sha(d['source_text']) or d['summary_sha256'] != sha(d['summary']):
            bad.append((d['id'], 'sha256'))
        if d['source_characters'] != len(d['source_text']) or d['summary_characters'] != len(d['summary']):
            bad.append((d['id'], 'characters'))
        if not d['source_text'].strip():
            bad.append((d['id'], 'empty source'))
        if d['source_normalized'] is False and d['normalization_changed_words'] != 0:
            bad.append((d['id'], 'normalization fields inconsistent'))
    check('schema, hashes and lengths', not bad, str(bad[:5]))
    check('summaries identical to v5', all(d['id'] in v5_rec and d['summary_sha256'] == v5_rec[d['id']]['summary_sha256']
                                           for d in pairs))
    check('split of every pair equals v5 split', all(v5_split.get(i) == union[i][0] for i in union))
    gs = collections.defaultdict(set)
    for i, (s, d) in union.items():
        gs[d['group_id']].add(s)
    span = [g for g, v in gs.items() if len(v) > 1]
    check('no group_id in two splits', not span, str(span[:5]))
    check('group_id unchanged from v5', all(d['group_id'] == v5_rec[d['id']]['group_id'] for d in pairs))
    srcs = collections.Counter(d['source_sha256'] for d in pairs)
    sums = collections.Counter(d['summary_sha256'] for d in pairs)
    check('no duplicate source sha256', max(srcs.values()) == 1)
    check('no duplicate summary sha256', max(sums.values()) == 1)

    # ---- accounting -------------------------------------------------------------------------------
    removed = read_jsonl(v6 / 'removed.jsonl')
    rem_ids = [r['id'] for r in removed]
    check('removed.jsonl ids unique', len(rem_ids) == len(set(rem_ids)))
    check('every v5 pair exactly once in pairs or removed',
          set(rem_ids).isdisjoint(by_id) and set(rem_ids) | set(by_id) == set(v5_split)
          and len(rem_ids) + len(by_id) == len(v5_split),
          f'v5 {len(v5_split)}, kept {len(by_id)}, removed {len(rem_ids)}')
    check('removed.jsonl fields and splits',
          all({'id', 'title', 'group_id', 'split', 'reason', 'evidence'} <= set(r) and r['split'] == v5_split[r['id']]
              and r['reason'] in REASONS and isinstance(r['evidence'], dict) for r in removed))

    # ---- counts vs report --------------------------------------------------------------------------
    after = {s: len(split_recs[s]) for s in SPLITS}
    before = collections.Counter(v5_split.values())
    rc = report['counts']
    check('counts match report',
          all(rc['after'][s] == after[s] and rc['before'][s] == before[s] for s in SPLITS)
          and rc['after']['total'] == len(pairs) and rc['removed'] == len(removed)
          and report['removed_by_reason'] == dict(collections.Counter(r['reason'] for r in removed)),
          f'after {after}, removed {len(removed)}')
    vsplit = collections.Counter(r['split'] for r in removed if r['reason'] in ('verse', 'verse_manual'))
    check('verse removals by split match report', dict(vsplit) == report['verse']['removed_by_split'])

    # ---- verse -------------------------------------------------------------------------------------
    thr = report['verse']['calibration']['remove_share_threshold']
    vs = {r['id']: r for r in csv.DictReader(open(v6 / 'verse_scores.csv', encoding='utf-8-sig'))}
    check('verse_scores.csv covers every v5 pair', set(vs) == set(v5_split))
    cal = report['verse']['calibration']
    mkeep, mrem = set(cal['manual_keep_ids']), set(cal['manual_remove_ids'])
    bad_keep = [i for i in by_id if not (
        (vs[i]['decision'] == 'keep' and float(vs[i]['group_verse_share']) < thr)
        or (vs[i]['decision'] == 'keep_manual' and i in mkeep))]
    check(f'no retained pair with group verse share >= {thr} (except the manual keep list)', not bad_keep, str(bad_keep[:5]))
    bad_rm = [r['id'] for r in removed if (r['reason'] == 'verse' and (
        float(vs[r['id']]['group_verse_share']) < thr or vs[r['id']]['decision'] != 'remove'))
        or (r['reason'] == 'verse_manual' and (r['id'] not in mrem or vs[r['id']]['decision'] != 'remove_manual'))]
    check('every verse removal above threshold or on the manual remove list', not bad_rm, str(bad_rm[:5]))
    check('manual verse lists applied', mkeep <= set(by_id) and mrem <= set(rem_ids),
          f'keep {len(mkeep)}, remove {len(mrem)}')
    groups_dec = collections.defaultdict(set)
    for i, r in vs.items():
        groups_dec[r['group_id']].add(r['decision'])
    check('verse decision consistent within group_id', all(len(v) == 1 for v in groups_dec.values()))
    title_of = {i: v5_rec[i]['title'] for i in v5_split}
    sanity_fail = []
    for pat in MUST_REMOVE:
        for i, t in title_of.items():
            if re.search(pat, t) and i in by_id:
                sanity_fail.append(f'kept {t}')
    for pat in MUST_KEEP:
        for i, t in title_of.items():
            if re.search(pat, t) and i not in by_id:
                sanity_fail.append(f'removed {t}')
    chekhov = [i for i in v5_split if 'Антон Чехов' in v5_rec[i]['authors']]
    sanity_fail += [f'removed Chekhov {title_of[i]}' for i in chekhov if i not in by_id]
    check('sanity titles (verse removed, prose kept)', not sanity_fail and chekhov, str(sanity_fail[:5]))

    # ---- orthography -------------------------------------------------------------------------------
    wl = json.load(open(v6 / 'orthography_whitelist.json', encoding='utf-8'))['tokens']
    wl_set = {(w['id'], w['token']) for w in wl}
    gate_fail, tok_fail, wl_fail = [], [], []
    for d in split_all + [d for d in pairs if d['id'] not in union]:
        c, share = residual(d['source_text'])
        ukr = ukrainian(d['source_text'])
        if share > GATE and not ukr:
            gate_fail.append((d['title'], round(share, 4)))
        for tok in c:
            if not ukr and (d['id'], tok) not in wl_set:
                tok_fail.append((d['title'], tok))
    for w in wl:
        d = by_id.get(w['id'])
        if d is None or (w['token'] not in d['source_text']):
            wl_fail.append((w['id'], w['token']))
    check('no source above the pre-reform gate (except Ukrainian-language)', not gate_fail, str(gate_fail[:5]))
    check('no pre-reform letters / word-final ъ outside the whitelist', not tok_fail, str(tok_fail[:8]))
    check('whitelist entries exist in retained sources', not wl_fail, str(wl_fail[:5]))
    nlog = read_jsonl(v6 / 'normalization_log.jsonl')
    nl = {e['id']: e for e in nlog}
    check('normalization_log matches source_normalized / normalization_changed_words',
          set(nl) == {d['id'] for d in pairs if d['source_normalized']}
          and all(nl[i]['words_changed'] == by_id[i]['normalization_changed_words'] for i in nl))
    full = [e for e in nlog if e['mode'] == 'full']
    check('normalised documents count matches report',
          len(full) == report['orthography']['normalized_full_total']
          and sum(e['words_changed'] for e in full) == report['orthography']['words_changed_full_total'])
    check('unknown-word share falls after normalisation',
          all(e['unknown_share_after'] < e['unknown_share_before'] for e in full),
          str([(e['title'], e['unknown_share_before'], e['unknown_share_after']) for e in full
               if e['unknown_share_after'] >= e['unknown_share_before']][:3]))

    # ---- split leaks: recompute containment of each removed story in its container -----------------
    def grams8(text):
        toks = re.findall(r'\w+', text.lower().replace('ё', 'е'))
        return {tuple(toks[i:i + 8]) for i in range(len(toks) - 7)}
    leak_bad = []
    for r in removed:
        if r['reason'] != 'leak_contained_in_other_split':
            continue
        ct = r['evidence'].get('container_id')
        if ct not in by_id or union[ct][0] == r['split']:
            leak_bad.append((r['title'], 'container missing or same split'))
            continue
        a, b = grams8(v5_rec[r['id']]['source_text']), grams8(by_id[ct]['source_text'])
        cont = len(a & b) / max(1, len(a))
        if cont < 0.8:
            leak_bad.append((r['title'], round(cont, 3)))
    check('leak removals: story >= 80 % contained in a kept collection of another split', not leak_bad, str(leak_bad))
    dups_c = json.load(open(v6 / 'duplicates.json', encoding='utf-8'))['cross_group_containment_only']
    left = [(x['title_a'], x['title_b']) for x in dups_c if x['split_a'] != x['split_b']
            and (x['contained_id'] in by_id or x['container_id'] not in by_id)]
    check('no cross-split contained story left in the dataset', not left, str(left))
    check('no Ukrainian-language source retained', not [d['title'] for d in pairs if ukrainian(d['source_text'])])

    # ---- homoglyphs ------------------------------------------------------------------------------------
    hg_left = []
    for e in nlog:
        if e.get('homoglyph_fixes'):
            d = by_id[e['id']]
            n = sum(1 for w in TOK.findall(d['source_text'])
                    if CYR.search(w) and LAT.search(w) and CYR_ONLY.match(w.translate(HOMO)))
            if n:
                hg_left.append((d['title'], n))
    check('homoglyph-fixed sources have no fixable Latin look-alikes left', not hg_left, str(hg_left))
    check('homoglyph fixes logged for every fixed document',
          len([e for e in nlog if e.get('homoglyph_fixes')]) == len(report['homoglyphs']['documents']))

    # ---- duplicates --------------------------------------------------------------------------------
    dups = json.load(open(v6 / 'duplicates.json', encoding='utf-8'))
    cut_ids = {c['id'] for c in dups['internal_cuts']}
    check('duplicates.json cuts == dedup_applied', cut_ids == {d['id'] for d in pairs if d['dedup_applied']})
    still = [(by_id[i]['title'], round(repeat_share6(by_id[i]['source_text']), 3)) for i in cut_ids
             if repeat_share6(by_id[i]['source_text']) >= 0.2]
    check('cut sources no longer repeat (6-gram repeat share < 0.2)', not still, str(still))
    check('cut sources shorter than in v5',
          all(len(by_id[i]['source_text']) < len(v5_rec[i]['source_text']) for i in cut_ids))
    check('duplicate_pair removals logged', {r['id'] for r in removed if r['reason'] == 'duplicate_pair'} ==
          {x['id'] for x in dups['identical_after_normalisation']})

    # ---- review ------------------------------------------------------------------------------------
    rv = list(csv.DictReader(open(v6 / 'review.csv', encoding='utf-8-sig')))
    sev = [int(r['severity']) for r in rv]
    check('review.csv ids are retained pairs and sorted by severity',
          all(r['id'] in by_id for r in rv) and sev == sorted(sev, reverse=True) and len({r['id'] for r in rv}) == len(rv)
          and len(rv) == report['review']['total'])
    ev_ok = True
    for r in rv:
        try:
            json.loads(r['evidence'])
        except Exception:
            ev_ok = False
    check('review.csv evidence is JSON', ev_ok)

    # ---- checksums ---------------------------------------------------------------------------------
    cs = json.load(open(v6 / 'checksums.json', encoding='utf-8'))
    files_now = sorted(p.name for p in v6.iterdir() if p.is_file() and p.name != 'checksums.json')
    bad_cs = [n for n in files_now if cs.get(n) != sha_file(v6 / n)]
    check('checksums.json matches files', not bad_cs and set(cs) == set(files_now), str(bad_cs))
    readme = open(v6 / 'README.txt', encoding='utf-8').read()
    check('README has section «ВЕРСИЯ 6»', 'ВЕРСИЯ 6' in readme and 'РАСШИРЕНИЕ ВЕРСИИ 5' in readme)
    return finish()


def finish():
    w = max(len(n) for n, _, _ in results)
    nfail = 0
    for name, ok, detail in results:
        print(f"{'OK  ' if ok else 'FAIL'}  {name.ljust(w)}  {detail if (detail and not ok) or name.startswith(('files', 'every v5', 'counts')) else ''}")
        nfail += not ok
    print(f'\n{len(results) - nfail}/{len(results)} checks passed')
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
