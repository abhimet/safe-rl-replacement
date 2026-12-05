"""Evaluate frozen preference pilot and existing baselines on independent maps."""
import argparse, csv, json, io
from pathlib import Path
import numpy as np
import torch
import preference_study as s
import navigation_training as r
import navigation_demo as p
import baseline_demo as c

def maps():
    avoid = list(p.excluded_walls())
    audit = json.loads((s.BASE / 'generalization_maps.json').read_text())
    avoid.extend(w for v in audit.values() for w in p.wall_symmetries(v['obstacles']))
    return {f'new_{i + 1}': e for i, (_, e) in enumerate(r.generate_training_pool(n=6, seed=s.TEST_SEED, densities=(.12, .38), avoid=avoid))}

def metrics(model, env, seed, greedy=False):
    dist = env.distances_to_goal()
    cells = sorted(v for v in dist if v != env.goal)
    lookup = {v: i for i, v in enumerate(cells)}
    obs = []
    dest = np.zeros((len(cells), 4), int)
    outcome = np.zeros_like(dest)
    unsafe = np.zeros_like(dest, bool)
    for i, v in enumerate(cells):
        obs.append(env.reset(options={'start': v})[0])
        unsafe[i] = ~np.isin(np.arange(4), env.safe_actions())
        for a in range(4):
            env.reset(options={'start': v})
            _, _, _, _, info = env.step(a)
            dest[i, a] = lookup.get(env.position, i)
            outcome[i, a] = 1 if info['success'] else 2 if info['collision'] else 0
    with torch.no_grad():
        q = model(torch.tensor(np.asarray(obs), dtype=torch.float32)).numpy().astype(float)
    probs = np.exp((q - q.max(1, keepdims=True)) / .15)
    probs /= probs.sum(1, keepdims=True)
    cdf = probs.cumsum(1)
    rng = np.random.default_rng(seed)
    pos = np.tile(np.arange(len(cells)), 1 if greedy else 5)
    initial = pos.copy()
    status = np.zeros(len(pos), int)
    steps = np.zeros(len(pos), int)
    for _ in range(env.max_steps):
        ix = np.flatnonzero(status == 0)
        if not len(ix):
            break
        cur = pos[ix]
        a = q[cur].argmax(1) if greedy else (rng.random(len(ix))[:, None] > cdf[cur, :-1]).sum(1)
        status[ix] = outcome[cur, a]
        pos[ix] = dest[cur, a]
        steps[ix] += 1
    ok = status == 1
    shortest = np.asarray([dist[v] for v in cells])[initial]
    spl = np.where(ok, shortest / np.maximum(steps, shortest), 0.)
    return dict(episodes=len(pos), success=int(ok.sum()), collision=int((status == 2).sum()), timeout=int((status == 0).sum()), spl_sum=float(spl.sum()), successful_steps=int(steps[ok].sum()), unsafe_states=int(unsafe[np.arange(len(cells)), q.argmax(1)].sum()), states=len(cells))

def evaluate(output=None):
    torch.set_num_threads(1)
    test = maps()
    s.OUT.mkdir(exist_ok=True)
    map_path = s.OUT / 'maps.json'
    manifest = json.loads(json.dumps(r.map_manifest(test)))
    if map_path.exists():
        assert json.loads(map_path.read_text()) == manifest, 'Frozen map manifest mismatch'
    else:
        map_path.write_text(json.dumps(manifest, indent=2))
    rows = []
    for method in (*s.METHODS, *r.ORDER, *c.EXTRA, 'recreated_warmstart'):
        for seed in s.SEEDS:
            if method in s.METHODS:
                net = r.network_from_weights(torch.load(s.OUT / f'{method}_seed{seed}.pt', weights_only=True, map_location='cpu')).eval()
            elif method == 'recreated_warmstart':
                net = r.network_from_weights(torch.load(s.BASE / 'warmstart_audit' / str(seed) / 'common_init.pt', weights_only=True, map_location='cpu')).eval()
            elif method in r.ORDER:
                net = r.net(method, seed)
            else:
                net = c.model(method, seed, 'matched_original')
            for mode in ('raw', 'gated'):
                model = net if mode == 'raw' else p.GoalConditionedQ(net).eval()
                for i, (name, e) in enumerate(test.items()):
                    for greedy in (False, True):
                        rows.append(dict(method=method, seed=seed, mode=mode, policy='greedy' if greedy else 'boltzmann', map=name, **metrics(model, e, seed*100 + i, greedy)))
        print('evaluated', method, flush=True)
    buffer = io.StringIO(newline='')
    w = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    recorded = s.OUT / 'results.csv'
    data = buffer.getvalue().encode()
    if output is not None:
        if output.resolve() == recorded.resolve():
            raise ValueError('Do not overwrite archived results')
        output.write_bytes(data)
    if recorded.exists():
        exact = recorded.read_bytes() == data
        print('PASS: exact archived replay' if exact else 'NOT EXACT: archived results unchanged; use --output to inspect differences')
    else:
        recorded.write_bytes(data)
        exact = True
    for mode in ('raw', 'gated'):
        for policy in ('greedy', 'boltzmann'):
            print(mode, policy)
            for method in (*s.METHODS, *r.ORDER, *c.EXTRA, 'recreated_warmstart'):
                a = [z for z in rows if z['method'] == method and z['mode'] == mode and z['policy'] == policy]
                n = sum(z['episodes'] for z in a)
                print(method, *(round(100*sum(z[k] for z in a) / n, 2) for k in ('success', 'collision', 'timeout', 'spl_sum')))

    return int(not exact)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    raise SystemExit(evaluate(a.output))
