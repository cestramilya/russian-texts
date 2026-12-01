import json, math, statistics, csv

def load(run):
    m = json.load(open(run + '/metrics.json', encoding='utf-8'))
    return {d['id']: d for d in m['per_doc']}

def spearman(a, b):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                rk[s[k]] = avg
            i = j + 1
        return rk
    ra, rb = rank(a), rank(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float('nan')

def partial(x, y, z):
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))

runs = {
    'test': dict(h='runs/ext_hierext/test/seed42', r='runs/ext_random/test/seed42', o='runs/ext_oracle/test/seed0'),
    'validation': dict(h='runs/ext_hierext/validation/seed42', r='runs/ext_random/validation/seed42', o='runs/ext_oracle/validation/seed0'),
}
pool = dict(h={}, r={}, o={})
for split, paths in runs.items():
    try:
        hs, rs, os_ = load(paths['h']), load(paths['r']), load(paths['o'])
    except FileNotFoundError as e:
        print('MISSING', split, e)
        continue
    ids = sorted(set(hs) & set(rs) & set(os_))
    H = [hs[i]['rouge2_lemma_f'] for i in ids]
    R = [rs[i]['rouge2_lemma_f'] for i in ids]
    O = [os_[i]['rouge2_lemma_f'] for i in ids]
    comp = [hs[i]['ref_words'] / max(1, hs[i]['src_words']) for i in ids]
    logc = [math.log(max(1e-6, c)) for c in comp]
    print(split, 'n', len(ids), 'meanH %.2f meanR %.2f meanO %.2f' % (
        statistics.mean(H), statistics.mean(R), statistics.mean(O)))
    print('  raw rho(H,R) %.3f rho(H,O) %.3f | rho(comp,H) %.3f rho(comp,R) %.3f rho(comp,O) %.3f' % (
        spearman(H, R), spearman(H, O), spearman(comp, H), spearman(comp, R), spearman(comp, O)))
    print('  partial rho(H,R|comp) %.3f rho(H,O|comp) %.3f' % (
        partial(H, R, logc), partial(H, O, logc)))
    sc = sorted(range(len(ids)), key=lambda i: comp[i])
    q = len(sc) // 4
    for k in range(4):
        part = sc[k * q:(k + 1) * q] if k < 3 else sc[3 * q:]
        Hq = [H[i] for i in part]; Rq = [R[i] for i in part]; Oq = [O[i] for i in part]
        print('  Q%d n=%d H %.2f R %.2f O %.2f rho(H,R) %.3f rho(H,O) %.3f' % (
            k + 1, len(part), statistics.mean(Hq), statistics.mean(Rq), statistics.mean(Oq),
            spearman(Hq, Rq), spearman(Hq, Oq)))
    for i in ids:
        pool['h'][i] = hs[i]; pool['r'][i] = rs[i]; pool['o'][i] = os_[i]

ids = sorted(pool['h'])
H = [pool['h'][i]['rouge2_lemma_f'] for i in ids]
R = [pool['r'][i]['rouge2_lemma_f'] for i in ids]
O = [pool['o'][i]['rouge2_lemma_f'] for i in ids]
comp = [pool['h'][i]['ref_words'] / max(1, pool['h'][i]['src_words']) for i in ids]
logc = [math.log(max(1e-6, c)) for c in comp]
print('POOLED n', len(ids), 'meanH %.2f meanR %.2f meanO %.2f' % (
    statistics.mean(H), statistics.mean(R), statistics.mean(O)))
print('  raw rho(H,R) %.3f rho(H,O) %.3f | rho(comp,H) %.3f rho(comp,R) %.3f rho(comp,O) %.3f' % (
    spearman(H, R), spearman(H, O), spearman(comp, H), spearman(comp, R), spearman(comp, O)))
print('  partial rho(H,R|comp) %.3f rho(H,O|comp) %.3f' % (partial(H, R, logc), partial(H, O, logc)))

rows = list(csv.DictReader(open('results/summary_test.csv', encoding='utf-8')))
want = ('R2_lemma_mean', 'R2_lemma_ci_lo', 'R2_lemma_ci_hi', 'words_mean', 'R1_lemma_mean',
        'BERTScore_F1_mean', 'char_coverage_mean', 'n_seeds', 'seeds')
for row in rows:
    if row['experiment'] in ('ext_hierext', 'ext_hierext_ranknb', 'ext_oracle', 'ext_random',
                             'ext_textrank', 'ext_lexrank', 'ext_lead', 'abs_mlongt5', 'abs_rut5_summn'):
        print(row['experiment'], ' '.join('%s=%s' % (k, row[k] if k == 'seeds' else round(float(row[k]), 3)) for k in want if k in row and row[k] != ''))
