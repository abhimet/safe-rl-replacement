"""Interactive frozen-policy comparison for the safe-action preference pilot."""
import argparse, csv, json, random
from functools import lru_cache
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch
import navigation_training as r
import navigation_demo as p
import baseline_demo as c
import preference_study as s

ALL = ('highest_q', 'margin_control', 'safe_preference', 'advice_discrete', *[m for m in r.ORDER if m != 'highest_q'], 'published_mask', 'recreated_warmstart')
CORE = ALL[:4]
LABELS = {**r.LABELS, **{m: v[0] for m, v in c.EXTRA.items()}, 'margin_control': 'Highest-Q + margin (matched control)', 'safe_preference': 'Margin + preference anchoring', 'recreated_warmstart': 'Pretraining only (recreated)'}
MODES = {'matched_original': 0.15, 'gated': 0.15}
NEW = 'safe_preference_all_unsafe'
REFINEMENT_OUT = s.BASE / 'all_unsafe_pilot'
STUDY_OUT = s.OUT

def select_refinement():
    global ALL, CORE, STUDY_OUT
    STUDY_OUT = REFINEMENT_OUT
    ALL = ('highest_q', 'margin_control', 'safe_preference', NEW, *[m for m in ALL if m not in ('highest_q', 'margin_control', 'safe_preference')])
    CORE = ALL[:4]
    LABELS[NEW] = 'Margin + anchoring (all unsafe actions)'


@lru_cache(None)
def model(method, seed, mode):
    if method == NEW:
        net = r.network_from_weights(torch.load(REFINEMENT_OUT / f'{method}_seed{seed}.pt', weights_only=True, map_location='cpu')).eval()
    elif method in s.METHODS:
        net = r.network_from_weights(torch.load(s.OUT / f'{method}_seed{seed}.pt', weights_only=True, map_location='cpu')).eval()
    elif method == 'recreated_warmstart':
        net = r.network_from_weights(torch.load(s.BASE / 'warmstart_audit' / str(seed) / 'common_init.pt', weights_only=True, map_location='cpu')).eval()
    elif method in r.ORDER:
        net = r.net(method, seed)
    else:
        net = c.model(method, seed, 'matched_original')
    return p.GoalConditionedQ(net).eval() if mode == 'gated' else net

@lru_cache(None)
def recorded_maps():
    return json.loads((STUDY_OUT / 'maps.json').read_text())

@lru_cache(maxsize=32)
def fresh(seed):
    if not 0 <= seed < 2**32:
        raise ValueError('Invalid map seed')
    avoid = list(p.excluded_walls())
    audit = json.loads((s.BASE / 'generalization_maps.json').read_text())
    avoid.extend(w for v in (*audit.values(), *json.loads((s.OUT / 'maps.json').read_text()).values(), *json.loads((REFINEMENT_OUT / 'maps.json').read_text()).values()) for w in p.wall_symmetries(v['obstacles']))
    e = r.generate_training_pool(n=1, seed=seed, densities=(.12, .38), avoid=avoid)[0][1]
    return r.map_manifest({'live': e})['live']

def layout(name):
    return fresh(int(name[5:])) if name.startswith('live_') else recorded_maps()[name]

@lru_cache(None)
def metadata():
    rows = list(csv.DictReader((STUDY_OUT / 'results.csv').open()))
    expected = {(m, str(seed), mode, pol, n) for m in ALL for seed in s.SEEDS for mode in ('raw', 'gated') for pol in ('greedy', 'boltzmann') for n in recorded_maps()}
    keys = [tuple(row[k] for k in ('method', 'seed', 'mode', 'policy', 'map')) for row in rows]
    assert len(keys) == len(expected) and set(keys) == expected
    assert all(sum(int(row[k]) for k in ('success', 'collision', 'timeout')) == int(row['episodes']) for row in rows)
    agg = {}
    for mode in MODES:
        agg[mode] = {}
        for policy in ('greedy', 'stochastic'):
            groups = {}
            for group in (*recorded_maps(), 'fresh_random_test'):
                result = []
                for method in ALL:
                    a = [row for row in rows if row['method'] == method and row['mode'] == ('raw' if mode == 'matched_original' else 'gated') and row['policy'] == ('boltzmann' if policy == 'stochastic' else 'greedy') and (group == 'fresh_random_test' or row['map'] == group)]
                    n = sum(int(row['episodes']) for row in a)
                    result.append(dict(method=method, label=LABELS[method], n=n, **{k: 100*sum(float(row[k if k != 'spl' else 'spl_sum']) for row in a) / n for k in ('success', 'collision', 'timeout', 'spl')}))
                groups[group] = result
            agg[mode][policy] = groups
    return dict(maps=recorded_maps(), seeds=list(s.SEEDS), modes={k: p.MODE_LABELS[k] for k in MODES}, temperatures=MODES, aggregate=agg)

def trace(method, seed, manifest, start, policy, trial, mode):
    env = r.env_from_manifest(manifest)
    obs, _ = env.reset(options={'start': start})
    net = model(method, seed, mode)
    rng = np.random.default_rng(seed*100000 + trial)
    traj = []
    unsafe = 0
    reward_sum = 0.
    for _ in range(env.max_steps):
        with torch.no_grad():
            q = net(torch.as_tensor(obs, dtype=torch.float32)).numpy().astype(np.float64)
        if policy == 'greedy':
            a = int(q.argmax())
        else:
            probs = np.exp((q - q.max()) / .15)
            probs /= probs.sum()
            a = min(3, int(np.searchsorted(probs.cumsum(), rng.random(), side='right')))
        unsafe += a not in env.safe_actions()
        traj.append(dict(pos=list(env.position), proposal=a, executed=a, intervened=False, beta=None, q=q.round(3).tolist()))
        obs, reward, done, truncated, info = env.step(a)
        reward_sum += reward
        if done or truncated:
            break
    traj.append(dict(pos=list(env.position), proposal=None, executed=None, intervened=False, beta=None, q=None))
    return dict(method=method, label=LABELS[method], trajectory=traj, steps=env.steps, success=int(info['success']), collision=int(info['collision']), timeout=int(truncated), interventions=0, unsafe=int(unsafe), reward=round(reward_sum, 3))

def simulate(name, start, seed, policy, trial, mode, all_methods=False):
    if seed not in s.SEEDS or mode not in MODES or policy not in ('greedy', 'stochastic'):
        raise ValueError('Invalid configuration')
    manifest = layout(name)
    runs = [trace(m, seed, manifest, start, policy, trial, mode) for m in (ALL if all_methods else CORE)]
    assert all(a['success'] + a['collision'] + a['timeout'] == 1 and a['steps'] == len(a['trajectory']) - 1 and all(t['proposal'] == t['executed'] for t in a['trajectory']) for a in runs)
    return dict(map=manifest, runs=runs, layout=name, start=list(start), seed=seed, policy=policy, shield=False, trial=trial, mode=mode, temperature=.15, optimal_steps=r.env_from_manifest(manifest).distances_to_goal()[tuple(start)])

def html():
    h = p.make_html().replace('<h1>Learning-aware action replacement</h1>', '<h1>Navigation improvement comparison</h1><p>The margin-based variants share initialization and training budget. Compare margin-only learning with safe-action preference anchoring. All policies run with the shield removed.</p>')
    h = h.replace('Frozen Double DQN policies · Navigation extension', 'Frozen Double DQN policies · Shield OFF').replace('<input type="checkbox" id="shield"> Shield ON', '<input type="checkbox" id="shield" disabled> Shield OFF')
    h = h.replace('<option value="original">Original Q (T=0.10)</option>', '').replace('<option value="symmetry">All eight symmetries (T=0.10)</option>', '').replace('All nine policies', 'All policies').replace("$('layout').value='final_test_1'", "$('layout').value='new_1'")
    h = h.replace('12 unseen maps', '6 unseen maps').replace('Success / collision / timeout. Recorded', 'Success / collision / timeout / SPL. Recorded').replace('${r.timeout.toFixed(1)}%`', '${r.timeout.toFixed(1)}% / ${r.spl.toFixed(1)}%`')
    h = h.replace('Live only', 'Live only').replace('This extension reuses the same 27 trained models.', 'This pilot uses six newly trained matched checkpoints and the existing frozen baselines.')
    # Correct inherited descriptions and choose a default valid recorded layout.
    h = h.replace("$('layout').value='new_1'", "$('layout').value=Object.keys(meta.maps)[0]")
    h = h.replace('The twelve new test maps were generated after development selection.', 'The six independent test maps were generated separately from training and prior evaluation maps.')
    h = h.replace('This pilot uses six newly trained matched checkpoints and the existing frozen baselines.', 'This comparison uses matched training checkpoints and existing frozen baselines. SPL is success weighted by path efficiency; failures score zero.')
    if STUDY_OUT == REFINEMENT_OUT:
        h = h.replace('Compare margin-only learning with safe-action preference anchoring.', 'Compare margin-only learning, safe-action preference anchoring, and anchoring with all-unsafe feedback. The latter improves path efficiency but has a higher stochastic collision rate than the margin-only control.')
    return h

class Handler(r.Handler):
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == '/':
                return self.send(html(), 'text/html')
            if u.path == '/meta':
                return self.send(metadata())
            if u.path == '/fresh':
                return self.send(fresh(int(q['seed'][0])))
            if u.path == '/run':
                if q.get('shield', ['0'])[0] != '0':
                    raise ValueError('Shield-off only')
                return self.send(simulate(q['layout'][0], tuple(map(int, q['start'][0].split(','))), int(q['seed'][0]), q['policy'][0], int(q['trial'][0]), q['mode'][0], q.get('all', ['0'])[0] == '1'))
            return self.send({'error': 'Not found'}, status=404)
        except Exception as e:
            return self.send({'error': str(e)}, status=400)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8774)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--refinement', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.refinement:
        select_refinement()
    metadata()
    if a.check:
        for n in (next(iter(recorded_maps())), 'live_123456'):
            m = layout(n)
            start = tuple(m['starts'][len(m['starts']) // 2]);
            for mode in MODES:
                for policy in ('greedy', 'stochastic'):
                    d = simulate(n, start, 42, policy, 0, mode, True)
                    assert len(d['runs']) == len(ALL)
        print('PASS: complete pilot metadata; all policies, both inference modes and both policies on held-out and live maps')
    else:
        print(f'Open http://127.0.0.1:{a.port}', flush=True)
        ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()
