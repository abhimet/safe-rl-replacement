"""Reproduce the additional six-map evaluation from saved checkpoints."""
import csv
import json
from pathlib import Path
import torch
import navigation_training as r
import navigation_demo as p
import baseline_demo as c

BASE = Path(__file__).resolve().parent
AUDIT_SEED = 20261207
MODES = ('matched_original', 'gated')

def audit_maps():
    avoid = list(p.excluded_walls())
    result = {}
    for family, density, seed in [('ordinary', (.10, .30), AUDIT_SEED), ('dense', (.30, .40), AUDIT_SEED + 1)]:
        for i, (_, env) in enumerate(r.generate_training_pool(n=3, seed=seed, densities=density, avoid=avoid)):
            result[f'{family}_{i + 1}'] = env
        avoid.extend(w for e in result.values() for w in p.wall_symmetries(e.obstacles))
    canon = lambda e: min(tuple(sorted(w)) for w in p.wall_symmetries(e.obstacles))
    assert len({canon(e) for e in result.values()}) == len(result)
    return result

def run(output=None):
    torch.set_num_threads(1)
    maps = audit_maps()
    assert json.loads(json.dumps(r.map_manifest(maps))) == json.loads((BASE / 'generalization_maps.json').read_text()), "Map manifest mismatch"
    rows = []
    for method in (*r.ORDER, *c.EXTRA):
        for seed in r.SEEDS:
            for mode in MODES:
                net = p.model_for(method, seed, mode) if method in r.ORDER else c.model(method, seed, mode)
                for i, (name, env) in enumerate(maps.items()):
                    counts, n = r.rollout_batch(net, env, .15, seed*100 + i, 5)
                    rows.append(dict(method=method, seed=seed, mode=mode, map=name, episodes=n, success=int(counts[1]), collision=int(counts[2]), timeout=int(counts[0])))
        print(method, flush=True)
    # These are separately recreated initialization checkpoints, not the original weights.
    for seed in r.SEEDS:
        init = BASE / 'warmstart_audit' / str(seed) / 'common_init.pt'
        net = r.network_from_weights(torch.load(init, map_location='cpu', weights_only=True)).eval()
        for mode in MODES:
            m = p.GoalConditionedQ(net).eval() if mode == 'gated' else net
            for i, (name, env) in enumerate(maps.items()):
                counts, n = r.rollout_batch(m, env, .15, seed*100 + i, 5)
                rows.append(dict(method='recreated_warmstart', seed=seed, mode=mode, map=name, episodes=n, success=int(counts[1]), collision=int(counts[2]), timeout=int(counts[0])))
    with (BASE / 'generalization_results.csv').open(newline='') as f:
        recorded = list(csv.DictReader(f))
    assert len(rows) == len(recorded) == 432
    actual = [{k: str(v) for k, v in row.items()} for row in rows]
    key = ('method', 'seed', 'mode', 'map', 'episodes')
    assert all(tuple(a[k] for k in key) == tuple(b[k] for k in key) for a, b in zip(actual, recorded)), 'Audit scenario coverage mismatch'
    assert all(sum(a[k] for k in ('success', 'collision', 'timeout')) == a['episodes'] for a in rows)
    differences = [(a, b) for a, b in zip(actual, recorded) if a != b]
    if output:
        with output.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if differences:
        print(f'NOT EXACT: {len(differences)} of {len(rows)} rows differ; archived results remain unchanged.')
        for a, b in differences:
            print({k: a[k] for k in key}, 'recomputed:', [a[k] for k in ('success', 'collision', 'timeout')], 'archived:', [b[k] for k in ('success', 'collision', 'timeout')])
    else:
        print('PASS: all 432 matched audit rows reproduced; no training.')
    for method in dict.fromkeys(a['method'] for a in rows):
        subset = [a for a in rows if a['method'] == method and a['mode'] == 'gated']
        n = sum(a['episodes'] for a in subset)
        print(method, n, *(round(100*sum(a[k] for a in subset) / n, 2) for k in ('success', 'collision', 'timeout')))

    return int(bool(differences))

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, help='Optional destination for recomputed rows (never overwrites archived results).')
    args = ap.parse_args()
    if args.output and args.output.resolve() == (BASE / 'generalization_results.csv').resolve():
        ap.error('Choose a different path from the archived results.')
    raise SystemExit(run(args.output))
