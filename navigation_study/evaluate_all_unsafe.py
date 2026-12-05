"""Evaluate the all-unsafe feedback refinement on a fixed independent suite.
No retraining, tuning, planner or safety mask at inference.
"""
import argparse
import csv
import json
from pathlib import Path
import torch
import navigation_training as r
import navigation_demo as p
import preference_study as s
import preference_demo as pd
from evaluate_preferences import metrics

OUT = s.BASE / 'all_unsafe_pilot'
SEED = 20261213
NEW = 'safe_preference_all_unsafe'
METHODS = (*s.METHODS, NEW, *r.ORDER, 'advice_discrete', 'published_mask', 'recreated_warmstart')

def maps():
    avoid = list(p.excluded_walls())
    for path in (s.BASE / 'generalization_maps.json', s.OUT / 'maps.json'):
        prior = json.loads(path.read_text())
        avoid.extend(w for m in prior.values() for w in p.wall_symmetries(m['obstacles']))
    result = {}
    for family, density, seed in [('ordinary', (.12, .28), SEED), ('dense', (.28, .38), SEED + 1)]:
        for i, (_, env) in enumerate(r.generate_training_pool(n=3, seed=seed, densities=density, avoid=avoid)):
            result[f'{family}_{i + 1}'] = env
        avoid.extend(w for e in result.values() for w in p.wall_symmetries(e.obstacles))
    return result

def model(method, seed, mode):
    if method != NEW:
        return pd.model(method, seed, 'gated' if mode == 'gated' else 'matched_original')
    net = r.network_from_weights(torch.load(OUT / f'{NEW}_seed{seed}.pt', weights_only=True, map_location='cpu')).eval()
    return p.GoalConditionedQ(net).eval() if mode == 'gated' else net

def run(output):
    torch.set_num_threads(1)
    suite = maps()
    manifest = json.loads(json.dumps(r.map_manifest(suite)))
    saved = OUT / 'maps.json'
    if saved.exists():
        assert json.loads(saved.read_text()) == manifest, 'Frozen map manifest differs'
    else:
        saved.write_text(json.dumps(manifest, indent=2) + '\n')
    rows = []
    for method in METHODS:
        for seed in s.SEEDS:
            for mode in ('raw', 'gated'):
                net = model(method, seed, mode)
                for i, (name, env) in enumerate(suite.items()):
                    for greedy in (True, False):
                        rows.append(dict(method=method, seed=seed, mode=mode, policy='greedy' if greedy else 'boltzmann', map=name, **metrics(net, env, seed*100 + i, greedy)))
        print('evaluated', method, flush=True)
    assert len(rows) == len(METHODS)*len(s.SEEDS)*2*len(suite)*2
    assert len({tuple(row[k] for k in ('method', 'seed', 'mode', 'policy', 'map')) for row in rows}) == len(rows)
    assert all(z['success'] + z['collision'] + z['timeout'] == z['episodes'] for z in rows)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    with output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for mode in ('raw', 'gated'):
        for policy in ('greedy', 'boltzmann'):
            print(mode, policy)
            for method in METHODS:
                a = [z for z in rows if z['method'] == method and z['mode'] == mode and z['policy'] == policy]
                n = sum(z['episodes'] for z in a)
                print(method, n, *(round(100*sum(z[k] for z in a) / n, 2) for k in ('success', 'collision', 'timeout', 'spl_sum')))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    run(a.output)
