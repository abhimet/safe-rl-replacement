"""Read-only verification and paired analysis of the shipped extension.
Run from repository root: python navigation_study/validate_navigation_results.py [--full].
No training. --full recomputes every published extension CSV; default checks
all policy artifacts and representative trajectories on all 14 maps.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
import navigation_training as r
import navigation_demo as p
import baseline_demo as c
BASE = Path(__file__).resolve().parent
METRICS = ('success', 'collision', 'timeout')
METHODS = (*r.ORDER, *c.EXTRA)
KEYS = ('method', 'seed', 'group', 'map', 'mode', 'policy')
CONTRASTS = [('fabr_margin', 'fabr'), ('highest_q_margin', 'highest_q'), ('fabr_margin', 'highest_q_margin'), ('fabr_margin', 'random_safe_margin'), ('fabr_margin', 'fabr_fixed_margin'), ('fabr_margin', 'advice_discrete'), ('fabr_margin', 'published_mask'), ('fabr_margin', 'unshielded')]

def records():
    data = p.load_results()
    for method in c.EXTRA:
        extra = c.rows(method)
        for row in extra:
            row['method'] = method
        modes = ('matched_original', 'gated')
        policies = ('greedy', 'stochastic') if method == 'advice_discrete' else ('stochastic',)
        expected = {(method, seed, group, name, mode, policy) for seed in r.SEEDS for group, envs in p.maps().items() for name in envs for mode in modes for policy in policies}
        keys = [tuple((row[k] for k in KEYS)) for row in extra]
        assert len(keys) == len(set(keys)) and set(keys) == expected, (method, 'coverage')
        data += extra
    for row in data:
        assert all((0 <= row[k] <= 1 for k in METRICS))
        assert abs(sum((row[k] for k in METRICS)) - 1) < 1e-08
        e = p.maps()[row['group']][row['map']]
        assert row['episodes'] == (len(e.distances_to_goal()) - 1) * (p.REPEATS if row['policy'] == 'stochastic' else 1)
    return data

def per_seed(data, group='fresh_random_test', mode='gated'):
    return {(m, s): p.pool([a for a in data if a['method'] == m and a['seed'] == s and (a['group'] == group) and (a['mode'] == mode) and (a['policy'] == 'stochastic')]) for m in METHODS for s in r.SEEDS}

def stats(data):
    ss = per_seed(data)
    contrasts = []
    for left, right in CONTRASTS:
        for metric in METRICS:
            differences = [ss[left, s][metric] - ss[right, s][metric] for s in r.SEEDS]
            mean = statistics.mean(differences)
            half = 4.3026527299 * statistics.stdev(differences) / math.sqrt(3)
            contrasts.append(dict(first=left, second=right, metric=metric, mean_pp=mean, low95_pp=mean - half, high95_pp=mean + half, n_seeds=3))
    return (ss, contrasts)

def write_analysis(data):
    ss, contrasts = stats(data)
    for name, rows in [('per_seed_summary.csv', [dict(method=m, seed=s, **v) for (m, s), v in ss.items()]), ('paired_contrasts.csv', contrasts)]:
        with (BASE / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def integrity():
    manifest = json.loads((BASE / 'artifact_manifest.json').read_text())
    for name, expected in manifest.items():
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == expected, (name, 'SHA256 mismatch')

def check(data):
    weights, meta, training = r.artifact()
    assert len(weights) == 27 and len(training) == 27
    for m in c.EXTRA:
        assert set(c.bundle(m)) == set(map(str, r.SEEDS))
    for seed in r.SEEDS:
        for group, envs in p.maps().items():
            for name, e in envs.items():
                start = sorted((s for s in e.distances_to_goal() if s != e.goal))
                start = start[len(start) // 2]
                out = c.simulate(name, start, seed, 0, 'gated', True)
                assert len(out['runs']) == 11
                for run in out['runs']:
                    assert run['success'] + run['collision'] + run['timeout'] == 1
                    assert run['interventions'] == 0 and run['steps'] == len(run['trajectory']) - 1
                    assert all((t['proposal'] == t['executed'] for t in run['trajectory']))
    print('PASS: 462 live shield-off trajectories (14 maps × 3 seeds × 11 methods).')
    print('PASS: artifact hashes, complete matched CSV coverage, and episode accounting.')
    for m in METHODS:
        x = p.pool([a for a in data if a['method'] == m and a['group'] == 'fresh_random_test' and (a['mode'] == 'gated') and (a['policy'] == 'stochastic')])
        print(m, x)

def full(data, output=None):
    import advice_baseline as advice
    import masking_baseline as masking
    fresh = p.benchmark() + advice.evaluate(c.bundle('advice_discrete'))
    for row in masking.evaluate(c.bundle('published_mask')):
        fresh.append(dict(row, method='published_mask', policy='stochastic'))
    old = {tuple((a[k] for k in KEYS)): a for a in data}
    new = {tuple((a[k] for k in KEYS)): a for a in fresh}
    assert len(old) == len(new) == len(fresh) and old.keys() == new.keys()
    differences = []
    for key, a in old.items():
        b = new[key]
        assert a['episodes'] == b['episodes'], (key, 'episodes')
        if any(abs(a[k] - b[k]) >= 1e-10 for k in METRICS):
            differences.append(dict(zip(KEYS, key), episodes=a['episodes'], **{f'archived_{k}': a[k] for k in METRICS}, **{f'recomputed_{k}': b[k] for k in METRICS}))
    if output:
        if output.resolve() in {x.resolve() for x in BASE.glob('*.csv')}:
            raise ValueError('Choose a new path outside the archived CSVs.')
        with output.open('w', newline='') as f:
            fields = [*KEYS, 'episodes', *(f'{tag}_{k}' for tag in ('archived', 'recomputed') for k in METRICS)]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(differences)
    if differences:
        print(f'NOT EXACT: {len(differences)} of {len(old)} rows differ; archived results unchanged.')
        print('Maximum absolute per-row rate difference:', max(abs(d[f'archived_{k}']-d[f'recomputed_{k}']) for d in differences for k in METRICS))
        for d in differences[:10]:
            print(d)
    else:
        print(f"PASS: {len(old):,} saved evaluation rows, {sum((a['episodes'] for a in data)):,} episode evaluations reproduced.")
    return int(bool(differences))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--write-analysis', action='store_true')
    ap.add_argument('--difference-output', type=Path, help='Optional CSV for full replay differences; never overwrite archived data.')
    args = ap.parse_args()
    torch.set_num_threads(1)
    integrity()
    data = records()
    check(data)
    if args.write_analysis:
        write_analysis(data)
    if args.full:
        raise SystemExit(full(data, args.difference_output))
