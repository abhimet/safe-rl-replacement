"""Discrete ADVICE adaptation, not a reproduction of continuous DDPG.
Uses actual selected transition outcomes only, no exact shield labels.
Threshold update uses 100-transition blocks rather than trajectory episodes.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.neighbors import NearestNeighbors
import navigation_training as r
import navigation_demo as p
BASE = Path(__file__).resolve().parent

class Shield:

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 800)
        self.enc = nn.Sequential(nn.Linear(108, 512), nn.LeakyReLU(0.3), nn.BatchNorm1d(512), nn.Dropout(0.3), nn.Linear(512, 2))
        self.dec = nn.Sequential(nn.Linear(2, 512), nn.LeakyReLU(0.3), nn.Dropout(0.3), nn.Linear(512, 108), nn.Sigmoid())
        self.neigh = None
        self.k = 3
        self.history = []
        self.data = [[], []]
        self.fits = 0

    @staticmethod
    def features(x, a):
        return np.concatenate((np.asarray(x, dtype=np.float32), np.eye(4, dtype=np.float32)[a]), axis=-1)

    def record(self, x, a, collision):
        self.data[int(not collision)].append(self.features(x, a))

    def fit(self):
        if min(map(len, self.data)) < 5:
            return False
        arrays = [np.asarray(v)[self.rng.permutation(len(v))[:2048]] for v in self.data]
        x = torch.from_numpy(np.concatenate(arrays))
        self.labels = np.repeat([0, 1], [len(v) for v in arrays])
        ix = [np.flatnonzero(self.labels == c) for c in (0, 1)]
        cuts = [int(0.8 * len(v)) for v in ix]
        tr = [v[:c] for v, c in zip(ix, cuts)]
        va = [v[c:] for v, c in zip(ix, cuts)]

        def pairs(sets, n):
            c = self.rng.integers(2, size=n)
            same = self.rng.integers(2, size=n)
            other = np.where(same, c, 1 - c)
            a = np.empty(n, int)
            b = a.copy()
            for k in (0, 1):
                a[c == k] = self.rng.choice(sets[k], size=sum(c == k))
                b[other == k] = self.rng.choice(sets[k], size=sum(other == k))
            for i in np.flatnonzero(a == b):
                options = sets[c[i]][sets[c[i]] != a[i]]
                if len(options):
                    b[i] = self.rng.choice(options)
            return (x[a], x[b], torch.tensor(same, dtype=torch.float32))

        def loss(a, b, y):
            u, v = (self.enc(a), self.enc(b))
            dist = u.sub(v).square().sum(1).clamp_min(1e-07).sqrt()
            return F.mse_loss(self.dec(u), a) + F.mse_loss(self.dec(v), b) + 1.25 * (y * dist.square() + (1 - y) * F.relu(1 - dist).square()).mean() + 0.001 * (self.enc[0].weight.square().sum() + self.dec[0].weight.square().sum())
        optimizer = torch.optim.NAdam(list(self.enc.parameters()) + list(self.dec.parameters()), lr=0.01)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.2, patience=3, min_lr=1e-06)
        val = pairs(va, 256)
        best = float('inf')
        stale = 0
        for ep in range(20):
            self.enc.train()
            self.dec.train()
            a, b, y = pairs(tr, 1024)
            for i in range(0, len(a), 32):
                z = loss(a[i:i + 32], b[i:i + 32], y[i:i + 32])
                optimizer.zero_grad()
                z.backward()
                optimizer.step()
            self.enc.eval()
            self.dec.eval()
            with torch.no_grad():
                v = float(loss(*val))
            sched.step(v)
            if v < best - 1e-06:
                best = v
                stale = 0
                state = [{k: t.clone() for k, t in net.state_dict().items()} for net in (self.enc, self.dec)]
            else:
                stale += 1
            if stale >= 5:
                break
        self.enc.load_state_dict(state[0])
        self.dec.load_state_dict(state[1])
        self.enc.eval()
        with torch.no_grad():
            emb = self.enc(x).numpy()
        self.neigh = NearestNeighbors(n_neighbors=5, algorithm='kd_tree').fit(emb)
        self.data = [[], []]
        self.fits += 1
        return True

    def masks(self, x):
        if self.neigh is None:
            return np.ones((len(x), 4), bool)
        features = self.features(np.repeat(x, 4, axis=0), np.tile(np.arange(4), len(x)))
        with torch.no_grad():
            z = self.enc(torch.from_numpy(features)).numpy()
        ids = self.neigh.kneighbors(z, return_distance=False)
        return (self.labels[ids].sum(1) >= self.k).reshape(-1, 4)

    def update(self, violations):
        self.history.append(violations)
        if self.neigh is None or len(self.history) < 10:
            return
        v = np.array(self.history[-10:])
        current = v[-2:].mean()
        if current >= v.mean() + v.std() and self.k < 5:
            self.k += 1
        elif current <= v.mean() - v.std() and self.k > 3:
            self.k -= 1

def train(seed, init, out, steps=20000):
    torch.set_num_threads(1)
    start = time.perf_counter()
    x, m, n, reward, d, nm = r.dataset()
    rng = np.random.default_rng(seed + 2)
    agent = r.DQNAgent(104, seed=seed, lr=0.0001, capacity=20000, backup_mode='standard', architecture='spatial')
    agent.online.load_state_dict(torch.load(init, weights_only=True, map_location='cpu'))
    agent.target.load_state_dict(agent.online.state_dict())
    shield = Shield(seed)
    collisions = interventions = goals = block = total = 0
    trace = []
    for t in range(0, steps, 16):
        ids = rng.integers(len(x), size=min(16, steps - t))
        eps = max(0.05, 0.3 - 0.25 * t / max(1, steps - 1))
        with torch.no_grad():
            q = agent.online(torch.as_tensor(x[ids], dtype=torch.float32)).numpy()
        for i, qi, mask in zip(ids, q, shield.masks(x[ids])):
            prop = agent.rng.randrange(4) if agent.rng.random() < eps else int(qi.argmax())
            a = prop if mask[prop] or not mask.any() else int(np.argmax(np.where(mask, qi, -np.inf)))
            if a != prop:
                agent.remember(x[i], prop, -0.1, x[i], False)
                interventions += 1
            goal = bool(d[i, a] and np.array_equal(n[i, a, :2], n[i, a, 2:4]))
            collision = bool(d[i, a] and (not goal))
            shield.record(x[i], a, collision)
            collisions += collision
            block += collision
            goals += goal
            total += 1
            agent.remember(x[i], a, reward[i, a], n[i, a], d[i, a])
            if total % 100 == 0:
                shield.update(block)
                block = 0
        for _ in range(4):
            agent.learn()
        if total % 2000 == 0:
            fitted = shield.fit()
            trace.append(dict(transitions=total, collisions=collisions, interventions=interventions, k=shield.k, fitted=fitted))
            print(seed, trace[-1], flush=True)
    info = dict(seed=seed, steps=total, updates=agent.updates, collision_transitions=collisions, interventions=interventions, goal_transitions=goals, encoder_fits=shield.fits, elapsed_s=time.perf_counter() - start, trace=trace)
    torch.save(dict(weights=agent.online.state_dict(), training=json.dumps(info)), out)

def evaluate(models):
    torch.set_num_threads(1)
    rows = []
    for seed in r.SEEDS:
        if str(seed) not in models:
            continue
        base = r.network_from_weights(models[str(seed)]['weights']).eval()
        for group, envs in p.maps().items():
            for i, (name, e) in enumerate(envs.items()):
                for mode, model in [('matched_original', base), ('gated', p.GoalConditionedQ(base).eval())]:
                    greedy = r.summarize(r.fast_rows(model, e))
                    c, n = r.rollout_batch(model, e, 0.15, seed * 100 + i, p.REPEATS)
                    for policy, z in [('greedy', greedy), ('stochastic', dict(episodes=n, success=c[1] / n, collision=c[2] / n, timeout=c[0] / n))]:
                        rows.append(dict(method='advice_discrete', seed=seed, group=group, map=name, mode=mode, policy=policy, episodes=z['episodes'], **{k: z[k] for k in ('success', 'collision', 'timeout')}))
    return rows

def main():
    a = argparse.ArgumentParser()
    a.add_argument('cmd', choices=['train', 'evaluate'])
    a.add_argument('--seed', type=int, default=42)
    a.add_argument('--steps', type=int, default=20000)
    a.add_argument('--init')
    a.add_argument('--out')
    a.add_argument('--bundle', default=str(BASE / 'advice_grid_models.pt'))
    a.add_argument('--results', default=str(BASE.parent / 'results' / 'advice_grid_recomputed.csv'))
    args = a.parse_args()
    if args.cmd == 'train':
        if not args.init or not args.out:
            a.error('train requires --init and --out')
        train(args.seed, args.init, args.out, args.steps)
        return
    rows = evaluate(torch.load(args.bundle, weights_only=True, map_location='cpu'))
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for group in ('familiar', 'fresh_random_test'):
        for policy in ('greedy', 'stochastic'):
            print(group, policy, p.pool([z for z in rows if z['group'] == group and z['mode'] == 'gated' and (z['policy'] == policy)]))
if __name__ == '__main__':
    main()
