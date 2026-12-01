import json, statistics, math
from pathlib import Path

ROOT = Path(r'C:\Users\Azim\Desktop\брифли\baselines')
SEEDS = ['7', '13', '42', '99', '2024']


def means(pattern):
    out = {}
    for s in SEEDS:
        m = json.load(open(ROOT / pattern.format(s=s) / 'metrics.json', encoding='utf-8'))
        out[s] = statistics.mean(d['rouge2_lemma_f'] for d in m['per_doc'])
    return out


def t_p(diffs):
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    t = mean / (sd / math.sqrt(n))
    from scipy import stats as st
    p = 2 * (1 - st.t.cdf(abs(t), n - 1))
    return mean, sd, t, p


for split in ('test', 'validation'):
    b = means(f'runs/ext_hierext/{split}/seed{{s}}')
    v = means(f'runs/ext_hierext_ranknb/{split}/seed{{s}}')
    diffs = [v[s] - b[s] for s in SEEDS]
    m, sd, t, p = t_p(diffs)
    print(split, 'per-seed diffs', [round(d, 3) for d in diffs])
    print('  mean %.3f sd %.3f t %.2f p %.4f' % (m, sd, t, p))
    print('  baseline mean %.3f variant mean %.3f' % (statistics.mean(b.values()), statistics.mean(v.values())))

for name, run in (('rank only', 'runs/ext_hierext_rank'), ('no block only', 'runs/ext_hierext_mmr')):
    for split in ('test', 'validation'):
        vals = []
        for s in SEEDS:
            try:
                m = json.load(open(ROOT / run / split / f'seed{s}' / 'metrics.json', encoding='utf-8'))
                vals.append(statistics.mean(d['rouge2_lemma_f'] for d in m['per_doc']))
            except FileNotFoundError:
                pass
        if vals:
            print(name, split, 'n_seeds', len(vals), 'mean %.3f' % statistics.mean(vals),
                  'per seed', [round(x, 3) for x in vals])
