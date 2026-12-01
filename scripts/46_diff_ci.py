import json, random, statistics
from pathlib import Path

ROOT = Path(r'C:\Users\Azim\Desktop\брифли\baselines')
SEEDS = ['7', '13', '42', '99', '2024']


def per_doc(run):
    m = json.load(open(ROOT / run / 'metrics.json', encoding='utf-8'))
    return {d['id']: d['rouge2_lemma_f'] for d in m['per_doc']}


deltas = {}
for s in SEEDS:
    b = per_doc(f'runs/ext_hierext/test/seed{s}')
    v = per_doc(f'runs/ext_hierext_ranknb/test/seed{s}')
    ids = sorted(set(b) & set(v))
    d = [v[i] - b[i] for i in ids]
    deltas[s] = d
    print('seed', s, 'n', len(d), 'mean delta %.3f' % statistics.mean(d),
          'docs better %d' % sum(1 for x in d if x > 0))

pool = [x for s in SEEDS for x in deltas[s]]
print('pooled n', len(pool), 'mean %.4f' % statistics.mean(pool))

random.seed(0)
means = []
for _ in range(2000):
    samp = [pool[random.randrange(len(pool))] for _ in range(len(pool))]
    means.append(statistics.mean(samp))
means.sort()
print('95%% CI of pooled difference: [%.3f, %.3f]' % (means[50], means[-51]))

# per-seed mean difference CI (docs resampled within seed, then averaged over seeds)
seed_means = []
for _ in range(2000):
    acc = []
    for s in SEEDS:
        d = deltas[s]
        samp = [d[random.randrange(len(d))] for _ in range(len(d))]
        acc.append(statistics.mean(samp))
    seed_means.append(statistics.mean(acc))
seed_means.sort()
print('95%% CI of seed-averaged difference: [%.3f, %.3f]' % (seed_means[50], seed_means[-51]))
print('share of seed-doc pairs where variant wins: %.3f' % (sum(1 for x in pool if x > 0) / len(pool)))
