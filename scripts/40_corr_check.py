import json, math, statistics, csv
from itertools import product

def load(run):
    m = json.load(open(run + '/metrics.json', encoding='utf-8'))
    return {d['id']: d for d in m['per_doc']}

h = load('runs/ext_hierext/test/seed42')
r = load('runs/ext_random/test/seed42')
o = load('runs/ext_oracle/test/seed0')

ids = sorted(set(h) & set(r) & set(o))
print('docs', len(ids))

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

def partial_spearman(x, y, z):
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))

H = [h[i]['rouge2_lemma_f'] for i in ids]
R = [r[i]['rouge2_lemma_f'] for i in ids]
O = [o[i]['rouge2_lemma_f'] for i in ids]
comp = [h[i]['ref_words'] / max(1, h[i]['src_words']) for i in ids]
logc = [math.log(max(1e-6, c)) for c in comp]

print('raw rho(H,R) %.3f  rho(H,O) %.3f' % (spearman(H, R), spearman(H, O)))
print('rho(comp,H) %.3f rho(comp,R) %.3f rho(comp,O) %.3f' % (
    spearman(comp, H), spearman(comp, R), spearman(comp, O)))
print('partial rho(H,R|logcomp) %.3f  partial rho(H,O|logcomp) %.3f' % (
    partial_spearman(H, R, logc), partial_spearman(H, O, logc)))

# quartiles by compression
sc = sorted(ids, key=lambda i: comp[ids.index(i)])
q = len(sc) // 4
for k in range(4):
    part = sc[k * q:(k + 1) * q] if k < 3 else sc[3 * q:]
    Hq = [h[i]['rouge2_lemma_f'] for i in part]
    Rq = [r[i]['rouge2_lemma_f'] for i in part]
    Oq = [o[i]['rouge2_lemma_f'] for i in part]
    print('Q%d n=%d meanH %.2f meanR %.2f meanO %.2f rho(H,R) %.3f rho(H,O) %.3f' % (
        k + 1, len(part), statistics.mean(Hq), statistics.mean(Rq), statistics.mean(Oq),
        spearman(Hq, Rq), spearman(Hq, Oq)))

# CIs from summary_test.csv
rows = list(csv.DictReader(open('results/summary_test.csv', encoding='utf-8')))
for row in rows:
    if row['experiment'] in ('ext_hierext', 'ext_hierext_ranknb', 'ext_oracle', 'ext_random',
                             'ext_textrank', 'ext_lexrank', 'ext_lead', 'abs_mlongt5', 'abs_rut5_summn'):
        print(row['experiment'], row['seed'], 'R2', row['R2_lemma_mean'][:6], 'CI',
              row['R2_lemma_ci_lo'][:6], row['R2_lemma_ci_hi'][:6],
              'words', row['words_mean'][:7])
