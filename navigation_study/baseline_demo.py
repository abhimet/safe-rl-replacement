"""Unified shield-off comparison. No training or external safety assistance."""
import argparse, csv, random
from functools import lru_cache
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch
import navigation_demo as p
import navigation_training as r
BASE = Path(__file__).resolve().parent
EXTRA = {'advice_discrete': ('ADVICE (discrete adaptation)', 'advice_grid_models.pt', 'advice_grid_results.csv'), 'published_mask': ('Mask-trained DQN (mask removed)', 'action_masking_models.pt', 'action_masking_results.csv')}

@lru_cache(None)
def bundle(method):
    return torch.load(BASE / EXTRA[method][1], map_location='cpu', weights_only=True)

@lru_cache(None)
def model(method, seed, mode):
    w = bundle(method)[str(seed)]
    if method == 'advice_discrete':
        w = w['weights']
    q = r.network_from_weights(w).eval()
    return p.GoalConditionedQ(q).eval() if mode == 'gated' else q

@lru_cache(None)
def rows(method):
    with (BASE / EXTRA[method][2]).open(newline='') as f:
        data = list(csv.DictReader(f))
    for a in data:
        a['seed'] = int(a['seed'])
        a['episodes'] = int(a['episodes'])
        a.setdefault('policy', 'stochastic')
        for k in ('success', 'collision', 'timeout'):
            a[k] = float(a[k])
    return data

@lru_cache(None)
def metadata():
    m = p.metadata()
    result = {**m, 'modes': {'gated': p.MODE_LABELS['gated'], 'matched_original': p.MODE_LABELS['matched_original']}, 'aggregate': {}}
    for mode in result['modes']:
        result['aggregate'][mode] = {'stochastic': {}}
        for group, base in m['aggregate'][mode]['stochastic'].items():
            data = list(base)
            for method, (label, _, __) in EXTRA.items():
                subset = [a for a in rows(method) if a['mode'] == mode and a['policy'] == 'stochastic' and (a['group'] == group or a['map'] == group)]
                assert len(subset) > 0 and {a['seed'] for a in subset} == set(r.SEEDS)
                data.append(dict(method=method, label=label, **p.pool(subset)))
            result['aggregate'][mode]['stochastic'][group] = data
    return result

def extra_trace(method, seed, layout, start, trial, mode):
    env = r.env_from_manifest(p.layout_manifest(layout))
    obs, _ = env.reset(options={'start': start})
    net = model(method, seed, mode)
    rng = np.random.default_rng(seed * 100000 + int(trial))
    traj = []
    unsafe = 0
    reward_sum = 0.0
    for _ in range(env.max_steps):
        with torch.no_grad():
            q = net(torch.as_tensor(obs, dtype=torch.float32)).numpy().astype(np.float64)
        probs = np.exp((q - q.max()) / 0.15)
        probs /= probs.sum()
        a = min(3, int(np.searchsorted(probs.cumsum(), rng.random(), side='right')))
        unsafe += a not in env.safe_actions()
        traj.append(dict(pos=list(env.position), proposal=a, executed=a, intervened=False, beta=None, q=q.round(3).tolist()))
        obs, reward, done, truncated, info = env.step(a)
        reward_sum += reward
        if done or truncated:
            break
    traj.append(dict(pos=list(env.position), proposal=None, executed=None, intervened=False, beta=None, q=None))
    return dict(method=method, label=EXTRA[method][0], trajectory=traj, steps=env.steps, success=int(info['success']), collision=int(info['collision']), timeout=int(truncated), interventions=0, unsafe=int(unsafe), reward=round(reward_sum, 3))

def simulate(layout, start, seed, trial, mode, all_methods=False):
    if mode not in ('gated', 'matched_original'):
        raise ValueError('Unsupported mode')
    out = p.simulate(layout, start, seed, 'stochastic', False, trial, mode, all_methods)
    if not all_methods:
        out['runs'] = [a for a in out['runs'] if a['method'] in ('highest_q', 'highest_q_margin', 'fabr_margin')]
    out['runs'] += [extra_trace(m, seed, layout, start, trial, mode) for m in EXTRA]
    assert all((a['interventions'] == 0 and a['success'] + a['collision'] + a['timeout'] == 1 and all((t['proposal'] == t['executed'] for t in a['trajectory'])) for a in out['runs']))
    return out

def html():
    h = p.make_html()
    h = h.replace('<option value="greedy">Greedy argmax</option>', '').replace('<option value="original">Original Q (T=0.10)</option>', '').replace('<option value="symmetry">All eight symmetries (T=0.10)</option>', '').replace('<input type="checkbox" id="shield"> Shield ON', '<input type="checkbox" id="shield" disabled> Shield OFF (all methods)').replace('All nine policies', 'All eleven policies')
    h = h.replace('Frozen Double DQN policies · Navigation extension', 'Frozen Double DQN policies · Shield-off baseline adaptations')
    h = h.replace('<h1>Learning-aware action replacement</h1>', '<h1>Published-method comparison</h1><p>All policies are evaluated without safety assistance, including the mask-trained policy and the ADVICE adaptation. ADVICE uses a learned shield during training; the other shielded methods use exact safety information. These are matched-task adaptations, not reproductions of the published benchmarks.</p>')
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
                return self.send(p.live_map(int(q['seed'][0])))
            if u.path == '/run':
                if q.get('shield', ['0'])[0] != '0':
                    raise ValueError('Shield-on is not supported in this comparison')
                return self.send(simulate(q['layout'][0], tuple(map(int, q['start'][0].split(','))), int(q['seed'][0]), int(q['trial'][0]), q.get('mode', ['gated'])[0], q.get('all', ['0'])[0] == '1'))
            self.send({'error': 'Not found'}, status=404)
        except Exception as e:
            self.send({'error': str(e)}, status=400)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--port', type=int, default=8773)
    a.add_argument('--check', action='store_true')
    args = a.parse_args()
    torch.set_num_threads(1)
    m = metadata()
    if args.check:
        for layout in ('rooms', 'final_test_1'):
            starts = m['maps'][layout]['starts']
            out = simulate(layout, starts[len(starts) // 2], 42, 0, 'gated', True)
            print(layout, [(a['method'], a['success'], a['collision'], a['timeout']) for a in out['runs']])
        print('PASS: metadata and live shield-off trajectories')
    else:
        for method in EXTRA:
            bundle(method)
        print(f'Open http://127.0.0.1:{args.port}', flush=True)
        ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
