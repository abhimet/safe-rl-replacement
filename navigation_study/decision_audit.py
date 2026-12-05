"""Audit frozen Q preferences on every reachable state in the six-map suite.
Safety labels are used ONLY after neural inference, for scoring. No training.
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import generalization as g
import navigation_training as r
import navigation_demo as p
import baseline_demo as c


def run():
    torch.set_num_threads(1)
    rows = []
    maps = g.audit_maps()
    assert json.loads(json.dumps(r.map_manifest(maps))) == json.loads((g.BASE / "generalization_maps.json").read_text()), "Map manifest mismatch"
    for method in (*r.ORDER, *c.EXTRA, 'recreated_warmstart'):
        for seed in r.SEEDS:
            for mode in g.MODES:
                if method in r.ORDER:
                    model = p.model_for(method, seed, mode)
                elif method in c.EXTRA:
                    model = c.model(method, seed, mode)
                else:
                    base = r.network_from_weights(torch.load(g.BASE / 'warmstart_audit' / str(seed) / 'common_init.pt', map_location='cpu', weights_only=True)).eval()
                    model = p.GoalConditionedQ(base).eval() if mode == 'gated' else base
                for name, env in maps.items():
                    observations, masks = [], []
                    for pos in sorted(env.distances_to_goal()):
                        if pos == env.goal:
                            continue
                        observations.append(env.reset(options={'start': pos})[0])
                        masks.append(np.isin(np.arange(4), env.safe_actions()))
                    safe = np.array(masks)
                    with torch.no_grad():
                        q = model(torch.tensor(np.array(observations), dtype=torch.float32)).numpy().astype(np.float64)
                    assert safe.any(axis=1).all()
                    unsafe = ~safe
                    greedy_bad = unsafe[np.arange(len(q)), q.argmax(1)]
                    prob = np.exp((q - q.max(1, keepdims=True)) / .15)
                    prob /= prob.sum(1, keepdims=True)
                    has_unsafe = unsafe.any(1)
                    gap = np.where(safe, q, -np.inf).max(1) - np.where(unsafe, q, -np.inf).max(1)
                    rows.append(dict(method=method, seed=seed, mode=mode, map=name, states=len(q), states_with_unsafe=int(has_unsafe.sum()), greedy_unsafe=int(greedy_bad.sum()), unsafe_probability_sum=float((prob*unsafe).sum()), margin_ge_one=int((has_unsafe & (gap >= 1)).sum())))
    return rows

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=None, help='Optional CSV destination; otherwise only print summary.')
    args = ap.parse_args()
    rows = run()
    if args.output:
        if args.output.resolve() in {p.resolve() for p in g.BASE.glob("*.csv")}:
            ap.error("Choose a new destination outside the archived CSVs.")
        with args.output.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for method in dict.fromkeys(a['method'] for a in rows):
        for mode in g.MODES:
            s = [a for a in rows if a['method'] == method and a['mode'] == mode]
            n = sum(a['states'] for a in s)
            print(method, mode, n, *(round(100*sum(a[k] for a in s) / n, 3) for k in ('greedy_unsafe', 'unsafe_probability_sum')))
