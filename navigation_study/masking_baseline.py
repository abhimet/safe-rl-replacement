"""Matched preemptive action masking baseline, inspired by Krasowski et al. (TMLR 2023).
Not a reproduction of their full benchmark. Same demonstration initialization, state sampling,
Double DQN updates and inference as navigation extension. No mask at shield-off evaluation.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import torch
import navigation_training as r
import navigation_demo as p
BASE = Path(__file__).resolve().parent

def train(seed, init, out):
    torch.set_num_threads(1)
    x, m, n, reward, d, nm = r.dataset()
    rng = np.random.default_rng(seed + 2)
    agent = r.DQNAgent(104, seed=seed, lr=0.0001, capacity=20000, backup_mode='shield_safe', architecture='spatial')
    agent.online.load_state_dict(torch.load(init, weights_only=True, map_location='cpu'))
    agent.target.load_state_dict(agent.online.state_dict())
    for t in range(0, 20000, 16):
        ids = rng.integers(len(x), size=16)
        eps = max(0.05, 0.3 - 0.25 * t / 19999)
        with torch.no_grad():
            q = agent.online(torch.as_tensor(x[ids], dtype=torch.float32)).numpy()
        for i, qi in zip(ids, q):
            safe = np.flatnonzero(m[i]).tolist()
            a = agent.rng.choice(safe) if agent.rng.random() < eps else max(safe, key=lambda a: qi[a])
            agent.remember(x[i], a, reward[i, a], n[i, a], d[i, a], np.flatnonzero(nm[i, a]).tolist())
        for _ in range(4):
            agent.learn()
    torch.save(agent.online.state_dict(), out)
    print(seed, agent.updates, flush=True)

def evaluate(models):
    rows = []
    for seed in r.SEEDS:
        model = r.network_from_weights(models[str(seed)]).eval()
        for group, envs in p.maps().items():
            for i, (name, e) in enumerate(envs.items()):
                for mode, net in [('matched_original', model), ('gated', p.GoalConditionedQ(model).eval())]:
                    c, n = r.rollout_batch(net, e, 0.15, seed * 100 + i, p.REPEATS)
                    rows.append(dict(seed=seed, group=group, map=name, mode=mode, episodes=n, success=c[1] / n, collision=c[2] / n, timeout=c[0] / n))
    return rows

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--train', type=int)
    a.add_argument('--init')
    a.add_argument('--out', default=str(BASE / 'action_masking_models.pt'))
    a.add_argument('--results', default=str(BASE.parent / 'results' / 'action_masking_recomputed.csv'))
    a = a.parse_args()
    if a.train is not None:
        train(a.train, a.init, a.out)
        return
    torch.set_num_threads(1)
    models = torch.load(a.out, weights_only=True, map_location='cpu')
    rows = evaluate(models)
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    with open(a.results, 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for g in ('familiar', 'fresh_random_test'):
        for m in ('matched_original', 'gated'):
            rr = [v for v in rows if v['group'] == g and v['mode'] == m]
            n = sum((v['episodes'] for v in rr))
            print(g, m, n, {k: sum((v[k] * v['episodes'] for v in rr)) / n for k in ('success', 'collision', 'timeout')})
if __name__ == '__main__':
    main()
