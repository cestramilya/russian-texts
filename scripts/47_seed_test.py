import json, statistics, math
from pathlib import Path

ROOT = Path(r'C:\Users\Azim\Desktop\брифли\baselines')
SEEDS = ['7', '13', '42', '99', '2024']


def means(run, seeds):
    out = {}
    for s in seeds:
        m = json.load(open(ROOT / run / 'metrics.json', encoding='utf-8'))
        vals = [d['rouge2_lemma_f'] for d in m['per_doc']]
        out[s] = statistics.mean(vals)
    return out


def t_p(diffs):
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    t = mean / (sd / math.sqrt(n))
    # two-sided p via incomplete beta (df = n-1)
    from scipy import stats as st
    p = 2 * (1 - st.t.cdf(abs(t), n - 1))
    return mean, sd, t, p


for split in ('test', 'validation'):
    b = means(f'runs/ext_hierext/{split}/seedSEED'.replace('seedSEED', 'seed{s}'), SEEDS)
    v = means(f'runs/ext_hierext_ranknb/{split}/seedSEED'.replace('seedSEED', 'seed{s}'), SEEDS)
    diffs = [v[s] - b[s] for s in SEEDS]
    m, sd, t, p = t_p(diffs)
    print(split, 'per-seed diffs', [round(d, 3) for d in diffs])
    print('  mean %.3f sd %.3f t %.2f p %.4f' % (m, sd, t, p))
    print('  baseline mean %.3f variant mean %.3f' % (statistics.mean(b.values()), statistics.mean(v.values())))

# ablation numbers
for name, run, split in (
    ('rank only', 'runs/ext_hierext_rank', 'test'),
    ('rank only', 'runs/ext_hierext_rank', 'validation'),
    ('no block only', 'runs/ext_hierext_mmr', 'test'),
    ('no block only', 'runs/ext_hierext_mmr', 'validation'),
):
    seeds = SEEDS if split == 'test' else ['42']
    vals = []
    for s in seeds:
        try:
            m = json.load(open(ROOT / run / split / f'seed{s}' / 'metrics.json', encoding='utf-8'))
            vals.append(statistics.mean(d['rouge2_lemma_f'] for d in m['per_doc']))
        except FileNotFoundError:
            pass
    if vals:
        print(name, split, 'n_seeds', len(vals), 'mean %.3f' % statistics.mean(vals),
              'per seed', [round(x, 3) for x in vals])
