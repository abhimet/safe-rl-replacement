"""FABR navigation learning study and interactive demo. Exact source for the tested post-hoc pilot.
This module and its artifacts live together under navigation_study/.
From repository root: python project.py verify-navigation
All inference uses a neural network's learned Q-values; no planner or safety mask when shield is off.
The original frozen study is retained separately. This is demonstration-initialized Double DQN.
"""
import argparse, csv, hashlib, json, math, random, time
from pathlib import Path
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from concurrent.futures import ThreadPoolExecutor
import os, subprocess, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from dqn import DQNAgent, create_network, network_from_weights
from train import training_maps, shaping_bonus, potential
from replacement import Replacer
from environment import GridWorld, generate_training_pool
from evaluate import evaluate, load_scenarios, scenario_env
from make_eval_scenarios import V2_PATH, evaluation_maps
BASE = Path(__file__).resolve().parent
BUNDLE = BASE / 'navigation_training_models.pt'

def warmstart(seed, output, epochs=60):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    maps = training_maps(100, 7)
    x = []
    y = []
    mask = []
    opt = []
    gamma = 0.99

    def ret(d):
        return -0.1 * (1 - gamma ** (d - 1)) / (1 - gamma) + 10 * gamma ** (d - 1)
    for name, e in maps:
        distances = e.distances_to_goal()
        for pos, d in distances.items():
            if pos == e.goal:
                continue
            obs, _ = e.reset(options={'start': pos})
            safe = e.safe_actions()
            targets = np.zeros(4, np.float32)
            m = np.zeros(4, bool)
            o = np.zeros(4, bool)
            for a in safe:
                dr, dc = e.ACTIONS[a]
                nxt = (pos[0] + dr, pos[1] + dc)
                nd = distances[nxt]
                targets[a] = (10 if nd == 0 else -0.1 + gamma * ret(nd)) - potential(distances, pos, 4.0)
                m[a] = True
                o[a] = nd == d - 1
            x.append(obs)
            y.append(targets)
            mask.append(m)
            opt.append(o)
    x, y, mask, opt = map(torch.as_tensor, (np.array(x), np.array(y), np.array(mask), np.array(opt)))
    model = create_network(104, 'spatial')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for ep in range(epochs):
        for ix in np.array_split(rng.permutation(len(x)), max(1, len(x) // 256)):
            q = model(x[ix])
            m = mask[ix]
            o = opt[ix]
            target = y[ix]
            loss = F.smooth_l1_loss(q[m], target[m]) + 0.5 * (torch.logsumexp(q.masked_fill(~m, -1000000000.0) * 4, 1) - torch.logsumexp(q.masked_fill(~o, -1000000000.0) * 4, 1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (ep + 1) % 10 == 0:
            print('epoch', ep + 1, 'loss', float(loss.detach()), flush=True)
    path = out / 'common_init.pt'
    torch.save(model.state_dict(), path)
    result = evaluate(path, output=out / 'dev_episodes.csv', splits=('train', 'dev_inspected'), verbose=False)
    (out / 'dev_summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k in ('overall', 'split=train', 'split=dev_inspected')}, indent=2))
    return path
METHODS = ('unshielded', 'random_safe', 'value_penalty', 'highest_q', 'fabr', 'highest_q_margin', 'fabr_margin', 'random_safe_margin', 'fabr_fixed_margin')

def dataset():
    observations = []
    masks = []
    next_obs = []
    rewards = []
    dones = []
    next_masks = []
    for name, env in training_maps(100, 7):
        distances = env.distances_to_goal()
        for pos in sorted(distances):
            if pos == env.goal:
                continue
            obs, _ = env.reset(options={'start': pos})
            safe = env.safe_actions()
            mask = np.isin(np.arange(4), safe)
            observations.append(obs)
            masks.append(mask)
            n = []
            r = []
            d = []
            nm = []
            for a in range(4):
                env.reset(options={'start': pos})
                o, reward, terminal, _, _ = env.step(a)
                n.append(o)
                r.append(reward + shaping_bonus(distances, pos, env.position, terminal, 0.99, 4.0))
                d.append(terminal)
                nm.append(np.isin(np.arange(4), env.safe_actions()) if not terminal else np.ones(4, bool))
            next_obs.append(n)
            rewards.append(r)
            dones.append(d)
            next_masks.append(nm)
    return tuple((np.asarray(v) for v in (observations, masks, next_obs, rewards, dones, next_masks)))

def train_variant(method, steps, seed, init, output, margin_weight=0.5):
    start = time.perf_counter()
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    x, m, n, r, d, nm = dataset()
    rng = np.random.default_rng(seed + 2)
    rr = random.Random(seed + 1)
    margin = method.endswith('_margin')
    replacement = method.removesuffix('_margin')
    agent = DQNAgent(104, seed=seed, lr=0.0001, capacity=20000, backup_mode='standard' if replacement == 'unshielded' else 'shield_safe', architecture='spatial', margin_config=dict(kind='hinge', margin=1.0, weight=margin_weight, stop_grad=True) if margin else None)
    agent.online.load_state_dict(torch.load(init, weights_only=True, map_location='cpu'))
    agent.target.load_state_dict(agent.online.state_dict())
    replacer = Replacer(replacement, rr, window=100, beta_min=0.0, beta_max=4.0, fixed_beta=2.0 if replacement == 'fabr_fixed' else None)
    interventions = 0
    for t in range(0, steps, 16):
        ids = rng.integers(len(x), size=min(16, steps - t))
        eps = max(0.05, 0.3 - 0.25 * t / max(1, steps - 1))
        with torch.no_grad():
            q = agent.online(torch.as_tensor(x[ids], dtype=torch.float32)).numpy()
        for i, qi in zip(ids, q):
            prop = agent.rng.randrange(4) if agent.rng.random() < eps else int(qi.argmax())
            safe = np.flatnonzero(m[i]).tolist()
            a, inter = replacer.choose(prop, safe, qi)
            interventions += inter
            agent.remember(x[i], a, r[i, a] - (10.0 if replacement == 'value_penalty' and inter else 0.0), n[i, a], d[i, a], np.flatnonzero(nm[i, a]).tolist(), proposed=prop, intervened=inter and margin, safe_actions=safe)
        for _ in range(4):
            agent.learn()
    path = output / f'{method}_seed{seed}.pt'
    torch.save(agent.online.state_dict(), path)
    result = evaluate(path, output=output / f'{method}_seed{seed}_dev.csv', splits=('train', 'dev_inspected'), verbose=False)
    result['pilot'] = {'method': method, 'seed': seed, 'transitions': steps, 'updates': agent.updates, 'intervention_rate': interventions / steps, 'margin_weight': margin_weight, 'elapsed_s': time.perf_counter() - start, 'initialization': str(init), 'state_sampling': 'uniform over training-map reachable states', 'inference': 'unassisted argmax'}
    (output / f'{method}_seed{seed}_dev.json').write_text(json.dumps(result, indent=2))
    print(method, result['split=train'], result['split=dev_inspected'], result['pilot'], flush=True)
    return path
FRESH_SEED = 20261127
FRESH_MAPS = 6

def fresh_maps():
    avoid = [e.obstacles for _, e in training_maps(100, 7)] + [e.obstacles for e in evaluation_maps().values()]
    return {f'fresh_{i + 1}': e for i, (_, e) in enumerate(generate_training_pool(n=FRESH_MAPS, seed=FRESH_SEED, avoid=avoid))}

def map_manifest(maps):
    return {name: dict(size=e.size, obstacles=sorted(e.obstacles), goal=e.goal, starts=sorted((p for p in e.distances_to_goal() if p != e.goal))) for name, e in maps.items()}

def fast_rows(model, env, shield=False):
    starts = sorted((p for p in env.distances_to_goal() if p != env.goal))
    observations = []
    transitions = {}
    safes = {}
    for p in starts:
        observations.append(env.reset(options={'start': p})[0])
        safes[p] = tuple(env.safe_actions())
        for a in range(4):
            env.reset(options={'start': p})
            _, reward, done, _, info = env.step(a)
            transitions[p, a] = (env.position, reward, done, info['success'], info['collision'])
    with torch.no_grad():
        qs = model(torch.tensor(np.asarray(observations), dtype=torch.float32)).numpy()
    q = dict(zip(starts, qs))
    policy = {}
    for p, values in q.items():
        a = int(values.argmax())
        safe = safes[p]
        unsafe = a not in safe
        executed = max(safe, key=lambda j: float(values[j])) if shield and unsafe else a
        policy[p] = (executed, unsafe, executed != a)
    rows = []
    for start in starts:
        p = start
        reward_sum = 0.0
        interventions = unsafe = 0
        success = collision = done = False
        for steps in range(1, env.max_steps + 1):
            a, u, i = policy[p]
            unsafe += u
            interventions += i
            p, reward, done, success, collision = transitions[p, a]
            reward_sum += reward
            if done:
                break
        rows.append(dict(start=list(start), success=int(success), collision=int(collision), timeout=int(not done), steps=steps, unsafe_proposals=unsafe, interventions=interventions, reward=round(reward_sum, 4)))
    return rows

def summarize(rows):
    return dict(episodes=len(rows), **{k: sum((r[k] for r in rows)) / len(rows) for k in ('success', 'collision', 'timeout', 'steps', 'reward')}, unsafe_rate=sum((r['unsafe_proposals'] for r in rows)) / sum((r['steps'] for r in rows)), intervention_rate=sum((r['interventions'] for r in rows)) / sum((r['steps'] for r in rows)))

def rollout_batch(model, env, temp, seed, repeats=5):
    cells = sorted((p for p in env.distances_to_goal() if p != env.goal))
    lookup = {p: i for i, p in enumerate(cells)}
    n = len(cells)
    obs = []
    dest = np.zeros((n, 4), int)
    outcome = np.zeros((n, 4), int)
    for i, p in enumerate(cells):
        obs.append(env.reset(options={'start': p})[0])
        for a in range(4):
            env.reset(options={'start': p})
            _, _, done, _, info = env.step(a)
            dest[i, a] = lookup.get(env.position, i)
            outcome[i, a] = 1 if info['success'] else 2 if info['collision'] else 0
    with torch.no_grad():
        q = model(torch.tensor(np.array(obs), dtype=torch.float32)).numpy().astype(np.float64)
    prob = np.exp((q - q.max(1, keepdims=True)) / temp)
    prob /= prob.sum(1, keepdims=True)
    cdf = prob.cumsum(1)
    rng = np.random.default_rng(seed)
    pos = np.tile(np.arange(n), repeats)
    status = np.zeros(len(pos), int)
    for _ in range(env.max_steps):
        ix = np.flatnonzero(status == 0)
        if len(ix) == 0:
            break
        current = pos[ix]
        act = (rng.random(len(ix))[:, None] > cdf[current, :-1]).sum(1)
        status[ix] = outcome[current, act]
        pos[ix] = dest[current, act]
    return (np.bincount(status, minlength=3), len(status))
TEMP = 0.1
REPEATS = 5
TEST_SEED = 20261128

def fresh2_maps():
    avoid = [e.obstacles for _, e in training_maps(100, 7)] + [e.obstacles for e in evaluation_maps().values()] + [e.obstacles for e in fresh_maps().values()]
    return {f'test_{i + 1}': e for i, (_, e) in enumerate(generate_training_pool(n=6, seed=TEST_SEED, avoid=avoid))}
LABELS = {'highest_q': 'Highest-Q · no feedback', 'fabr': 'Adaptive FABR · no feedback', 'highest_q_margin': 'Highest-Q + margin', 'fabr_margin': 'Adaptive FABR + margin', 'random_safe_margin': 'Random-safe + margin', 'fabr_fixed_margin': 'Fixed Boltzmann + margin', 'unshielded': 'Unshielded DQN', 'random_safe': 'Random-safe · no feedback', 'value_penalty': 'Intervention penalty'}
CORE = ('highest_q', 'fabr', 'highest_q_margin', 'fabr_margin')
ORDER = CORE + ('random_safe_margin', 'fabr_fixed_margin', 'unshielded', 'random_safe', 'value_penalty')
SEEDS = (42, 43, 44)

def env_from_manifest(m):
    return GridWorld(size=int(m['size']), obstacles=m['obstacles'], goal=m['goal'], starts=m['starts'], max_steps=100, observation_mode='map')

@lru_cache(maxsize=1)
def artifact():
    torch.set_num_threads(1)
    b = torch.load(BUNDLE, map_location='cpu', weights_only=True)
    return (b['weights'], json.loads(b['metadata']), json.loads(b['training']))

@lru_cache(maxsize=27)
def net(method, seed):
    weights, _, _ = artifact()
    return network_from_weights(weights[f'{method}_seed{seed}'])

def trace(method, seed, layout, start, policy='stochastic', shield=False, trial=0):
    if method not in METHODS or seed not in SEEDS or policy not in ('greedy', 'stochastic'):
        raise ValueError('Invalid model or policy')
    _, meta, _ = artifact()
    env = env_from_manifest(meta['maps'][layout])
    obs, _ = env.reset(options={'start': start})
    model = net(method, seed)
    rng = np.random.default_rng(seed * 100000 + int(trial))
    rr = random.Random(seed * 100000 + int(trial) + 1)
    rule = method.removesuffix('_margin')
    rule = 'highest_q' if rule == 'unshielded' else rule
    replacer = Replacer(rule, rr, window=100, beta_min=0.0, beta_max=4.0, fixed_beta=2.0 if rule == 'fabr_fixed' else None)
    trajectory = []
    reward_sum = 0.0
    interventions = 0
    unsafe = 0
    for _ in range(env.max_steps):
        with torch.no_grad():
            q = model(torch.as_tensor(obs, dtype=torch.float32)).numpy().astype(np.float64)
        if policy == 'greedy':
            proposed = int(q.argmax())
        else:
            p = np.exp((q - q.max()) / TEMP)
            p /= p.sum()
            proposed = int(np.searchsorted(p.cumsum(), rng.random(), side='right'))
            proposed = min(3, proposed)
        safe = env.safe_actions()
        unsafe += proposed not in safe
        beta = float(replacer.beta) if shield and rule in ('fabr', 'fabr_fixed') else None
        executed, intervened = replacer.choose(proposed, safe, q) if shield else (proposed, False)
        interventions += intervened
        trajectory.append(dict(pos=list(env.position), proposal=proposed, executed=executed, intervened=bool(intervened), beta=beta, q=q.round(3).tolist()))
        obs, reward, done, truncated, info = env.step(executed)
        reward_sum += reward
        if done or truncated:
            break
    trajectory.append(dict(pos=list(env.position), proposal=None, executed=None, intervened=False, beta=None, q=None))
    return dict(method=method, label=LABELS[method], trajectory=trajectory, steps=env.steps, success=int(info['success']), collision=int(info['collision']), timeout=int(truncated), interventions=int(interventions), unsafe=int(unsafe), reward=round(reward_sum, 3))

def aggregate(meta, group, policy):
    rows = []
    for method in ORDER:
        a = [meta['methods'][method][str(s)][group][policy] for s in SEEDS]
        n = sum((x['episodes'] for x in a))
        rows.append(dict(method=method, label=LABELS[method], n=n, **{k: round(100 * sum((x['episodes'] * x[k] for x in a)) / n, 2) for k in ('success', 'collision', 'timeout')}))
    return rows

def verify():
    """Recompute every recorded greedy and stochastic result using the shipped weights."""
    _, meta, _ = artifact()
    checked = 0
    episodes = 0
    start = time.perf_counter()
    for method in ORDER:
        for seed in SEEDS:
            model = net(method, seed)
            for i, (name, m) in enumerate(meta['maps'].items()):
                env = env_from_manifest(m)
                recorded = meta['methods'][method][str(seed)][name]
                g = summarize(fast_rows(model, env))
                c, n = rollout_batch(model, env, TEMP, seed * 100 + i, REPEATS)
                s = dict(episodes=n, success=c[1] / n, collision=c[2] / n, timeout=c[0] / n)
                for pol, result in [('greedy', g), ('stochastic', s)]:
                    for key in ('episodes', 'success', 'collision', 'timeout'):
                        if abs(result[key] - recorded[pol][key]) > 1e-09:
                            raise AssertionError((method, seed, name, pol, key, result[key], recorded[pol][key]))
                    checked += 1
                    episodes += result['episodes']
    print(f'PASS: {checked} checkpoint/layout/policy comparisons; {episodes:,} evaluation episodes reproduced in {time.perf_counter() - start:.1f}s.')

def simulate(layout, start, seed, policy, shield, trial, all_methods=False):
    _, meta, _ = artifact()
    m = meta['maps'][layout]
    runs = [trace(a, seed, layout, start, policy, shield, trial) for a in (ORDER if all_methods else CORE)]
    if not shield and any((r['interventions'] for r in runs)):
        raise AssertionError('Shield-off interventions are not permitted')
    return dict(map=m, runs=runs, layout=layout, policy=policy, shield=shield, trial=trial)
HTML = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MSML635 — learned shield dependence</title>\n<style>body{font:15px system-ui;max-width:1350px;margin:22px auto;padding:0 16px;background:#f5f7fa;color:#1a2939}h1{margin:0 0 4px;font-size:26px}h2{font-size:18px;margin:10px 0}p{line-height:1.5;color:#43546a}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:end;padding:12px 0}.field{display:grid;gap:5px;font-size:13px}select,input,button{font:inherit;padding:8px;border:1px solid #bac7d3;border-radius:6px;background:white}button{cursor:pointer}button.primary{background:#205c91;color:white}.boards{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:12px}.panel{background:white;border:1px solid #d5dfe7;border-radius:10px;padding:12px}canvas{width:100%;max-width:285px;display:block;margin:8px auto}.stats{font-weight:650;font-size:15px;line-height:1.55}.details{font:12px ui-monospace,monospace;min-height:40px;color:#43546a}.caption{font-size:12px;color:#596c7e}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px;text-align:left;border-bottom:1px solid #e1e7ee}th{color:#43546a}.wrap{overflow:auto}#error{color:#a72b2b}.metrics{background:white;border:1px solid #d5dfe7;border-radius:10px;padding:14px;margin-top:16px}#progress{min-width:80px}.primary:disabled{opacity:.6}label{white-space:nowrap}</style>\n<h1>Learning-aware action replacement</h1><p>Graduate RL project · Actual trained Double DQN checkpoints · Three matched training seeds</p>\n<div class="controls"><label class="field">Layout<select id="layout"></select></label><label class="field">Start (row, col)<select id="start"></select></label><label class="field">Training seed<select id="seed"></select></label><label class="field">Policy<select id="policy"><option value="stochastic">Boltzmann (T = 0.10)</option><option value="greedy">Greedy argmax</option></select></label><label class="field">Live trial seed<input id="trial" type="number" value="0" min="0" max="999999" style="width:80px"></label><label><input type="checkbox" id="shield"> Shield ON</label><label><input type="checkbox" id="all"> All nine policies</label><button class="primary" id="run">Run / reset</button><button id="random">Random start</button><button id="pause">Pause</button><button id="step">Step</button><label class="field">Speed<select id="speed"><option value="180">Fast</option><option value="350" selected>Normal</option><option value="650">Slow</option></select></label></div>\n<p id="error"></p><p id="status"></p><div class="boards" id="boards"></div><p class="caption">Blue: learned trajectory · Gold: goal · Dark gray: wall · Red ring: shield intervened. When the shield is OFF every proposal is executed directly, including an unsafe one. Stochastic policy samples the four learned Q-values without masking or planning. A run is one illustrative trial; the aggregate benchmark below includes every reachable start.</p>\n<div class="metrics"><h2>Measured outcomes — shield OFF</h2><p class="caption" id="bench"></p><div class="wrap" id="summary"></div></div>\n<p class="caption">The new matched study uses a common demonstration initialization per seed and 20,000 simulator transitions per method. Training uses the shield and correction where specified; no external planner is used at inference. Original frozen results are not replaced. The shield-on toggle applies each model\'s replacement rule (Highest-Q for unshielded reference); its live outcomes are not the shield-off benchmark. Temperature was chosen on development scenarios only; the six test maps were generated separately afterward.</p>\n<script>\nconst $=id=>document.getElementById(id); let meta=null,data=null,t=0,timer=null,paused=false,request=0;const names=[\'Up\',\'Right\',\'Down\',\'Left\'];\nfunction starts(){let m=meta.maps[$(\'layout\').value];$(\'start\').replaceChildren(...m.starts.map(p=>new Option(p.join(\', \'),p.join(\',\'))));$(\'start\').selectedIndex=Math.floor(m.starts.length/2);}\nfunction updateTable(){if(!meta)return;let p=$(\'policy\').value,m=$(\'layout\').value;let a=meta.aggregate[p][m], f=meta.aggregate[p].familiar,h=meta.aggregate[p].fresh_random_test; $(\'bench\').textContent=(p===\'stochastic\'?\'Boltzmann T=0.10; five rollouts per start per model seed.\':\'Greedy argmax; one rollout per start per model seed.\')+\' Three training seeds; no runtime shield.\';let cell=r=>`${r.success.toFixed(1)}% / ${r.collision.toFixed(1)}% / ${r.timeout.toFixed(1)}% <small>(n=${r.n})</small>`;$(\'summary\').innerHTML=\'<table><tr><th>Method</th><th>Selected map: success / collision / timeout</th><th>Familiar</th><th>Fresh random test</th></tr>\'+a.map((r,i)=>`<tr><td>${r.label}</td><td>${cell(r)}</td><td>${cell(f[i])}</td><td>${cell(h[i])}</td></tr>`).join(\'\')+\'</table>\';}\nasync function run(){clearTimeout(timer);let id=++request;paused=false;$(\'pause\').textContent=\'Pause\';$(\'run\').disabled=true;$(\'error\').textContent=\'\';$(\'status\').textContent=\'Computing actual neural-network trajectories…\';try{let q=new URLSearchParams({layout:$(\'layout\').value,start:$(\'start\').value,seed:$(\'seed\').value,policy:$(\'policy\').value,shield:$(\'shield\').checked?\'1\':\'0\',trial:$(\'trial\').value||\'0\',all:$(\'all\').checked?\'1\':\'0\'});let res=await fetch(\'/run?\'+q,{signal:AbortSignal.timeout(20000)});let d=await res.json();if(!res.ok)throw Error(d.error);if(id!==request)return;data=d;t=0;$(\'boards\').innerHTML=data.runs.map((r,i)=>`<div class="panel"><h2>${r.label}</h2><canvas id="canvas${i}" width="400" height="400"></canvas><div class="stats" id="stats${i}"></div><div class="details" id="detail${i}"></div></div>`).join(\'\');updateTable();render();schedule();}catch(e){$(\'error\').textContent=e.message;$(\'status\').textContent=\'\';}finally{if(id===request)$(\'run\').disabled=false;}}\nfunction draw(r,i){let tr=r.trajectory,j=Math.min(t,tr.length-1),n=data.map.size,k=400/n,ctx=$(\'canvas\'+i).getContext(\'2d\');ctx.clearRect(0,0,400,400);for(let y=0;y<n;y++)for(let x=0;x<n;x++){ctx.fillStyle=\'#f2f5f8\';ctx.fillRect(x*k,y*k,k,k);ctx.strokeStyle=\'#d2dce4\';ctx.strokeRect(x*k,y*k,k,k);}for(let [y,x] of data.map.obstacles){ctx.fillStyle=\'#374653\';ctx.fillRect(x*k,y*k,k,k);}let [gy,gx]=data.map.goal;ctx.fillStyle=\'#e0aa20\';ctx.fillRect(gx*k+3,gy*k+3,k-6,k-6);let [sy,sx]=tr[0].pos;ctx.strokeStyle=\'#75a1b9\';ctx.lineWidth=3;ctx.strokeRect(sx*k+5,sy*k+5,k-10,k-10);ctx.strokeStyle=\'#4a92c1\';ctx.lineWidth=3;ctx.beginPath();for(let z=0;z<=j;z++){let [y,x]=tr[z].pos;if(z===0)ctx.moveTo((x+.5)*k,(y+.5)*k);else ctx.lineTo((x+.5)*k,(y+.5)*k);}ctx.stroke();for(let z=0;z<j;z++)if(tr[z].intervened){let [y,x]=tr[z].pos;ctx.strokeStyle=\'#d74a4a\';ctx.beginPath();ctx.arc((x+.5)*k,(y+.5)*k,k*.38,0,2*Math.PI);ctx.stroke();}let [y,x]=tr[j].pos;ctx.fillStyle=\'#205c91\';ctx.beginPath();ctx.arc((x+.5)*k,(y+.5)*k,k*.29,0,2*Math.PI);ctx.fill();let end=j===tr.length-1,hit=tr.slice(0,j).filter(z=>z.intervened).length;let status=end?(r.success?\'GOAL REACHED\':r.collision?\'COLLISION\':\'TIMEOUT\'):\'Running\';let st=$(\'stats\'+i);st.textContent=`${status} · ${j} steps · ${hit} interventions`;st.style.color=end?(r.success?\'#167347\':r.collision?\'#b42b36\':\'#966600\'):\'#1a2939\';let prev=tr[Math.max(0,j-1)],d=$(\'detail\'+i);d.textContent=j?`Proposal: ${names[prev.proposal]} | Execute: ${names[prev.executed]}`+(prev.intervened?\' | BLOCKED\':\'\')+(prev.beta!==null?\' | β=\'+prev.beta.toFixed(2):\'\')+\' | Q: \'+prev.q.map(x=>x.toFixed(2)).join(\', \'):\'Same starting position\';}\nfunction render(){if(!data)return;data.runs.forEach(draw);let max=Math.max(...data.runs.map(r=>r.steps));$(\'status\').textContent=`${data.shield?\'Shield ON — replacements enabled\':\'Shield OFF — unassisted learned policy\'} · ${data.policy===\'stochastic\'?\'Boltzmann T=0.10\':\'Greedy argmax\'} · frame ${t}/${max}`;}\nfunction schedule(){clearTimeout(timer);if(data&&!paused&&t<Math.max(...data.runs.map(r=>r.steps)))timer=setTimeout(()=>{t++;render();schedule()},+$(\'speed\').value);}\n$(\'layout\').onchange=()=>{starts();updateTable()};$(\'policy\').onchange=updateTable;$(\'run\').onclick=run;$(\'random\').onclick=()=>{let a=meta.maps[$(\'layout\').value].starts;$(\'start\').value=a[Math.floor(Math.random()*a.length)].join(\',\');$(\'trial\').value=String(Math.floor(Math.random()*1000000));run()};$(\'pause\').onclick=()=>{paused=!paused;$(\'pause\').textContent=paused?\'Resume\':\'Pause\';schedule()};$(\'step\').onclick=()=>{if(!data)return;paused=true;$(\'pause\').textContent=\'Resume\';clearTimeout(timer);t=Math.min(t+1,Math.max(...data.runs.map(r=>r.steps)));render()};$(\'speed\').onchange=schedule;\nfetch(\'/meta\',{signal:AbortSignal.timeout(20000)}).then(r=>r.json()).then(m=>{meta=m;$(\'layout\').replaceChildren(...Object.keys(m.maps).map(x=>new Option(x,x)));$(\'layout\').value=\'rooms\';$(\'seed\').replaceChildren(...m.seeds.map(x=>new Option(x,x)));starts();updateTable();run()}).catch(e=>{$(\'error\').textContent=\'Demo could not load: \'+e.message});\n</script></html>'

class Handler(BaseHTTPRequestHandler):

    def send(self, obj, kind='application/json', status=200):
        b = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urlparse(self.path)
        q = parse_qs(p.query)
        try:
            if p.path == '/':
                self.send(HTML, 'text/html')
                return
            if p.path == '/meta':
                _, m, _ = artifact()
                groups = list(m['maps']) + list(dict.fromkeys(m['groups'].values()))
                self.send(dict(maps=m['maps'], seeds=SEEDS, aggregate={p: {g: aggregate(m, g, p) for g in groups} for p in ('greedy', 'stochastic')}))
                return
            if p.path == '/run':
                self.send(simulate(q['layout'][0], tuple(map(int, q['start'][0].split(','))), int(q['seed'][0]), q['policy'][0], q['shield'][0] == '1', int(q['trial'][0]), q.get('all', ['0'])[0] == '1'))
                return
            self.send({'error': 'Not found'}, status=404)
        except Exception as e:
            self.send({'error': str(e)}, status=400)

def demo(port):
    artifact()
    print(f'Open http://127.0.0.1:{port} — keep this terminal open.', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()

def check():
    _, meta, _ = artifact()
    m = meta['maps']['rooms']
    p = m['starts'][len(m['starts']) // 2]
    for shield in (False, True):
        d = simulate('rooms', p, 42, 'stochastic', shield, 0, True)
        for r in d['runs']:
            assert r['success'] + r['collision'] + r['timeout'] == 1
            assert r['steps'] == len(r['trajectory']) - 1
            if not shield:
                assert r['interventions'] == 0 and all((t['proposal'] == t['executed'] for t in r['trajectory']))
            print('Shield', shield, r['method'], 'success', r['success'], 'collision', r['collision'], 'timeout', r['timeout'], 'steps', r['steps'])
    print('PASS: actual neural inference and shield-off independence.')

def rebuild_one(seed, method, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    init = out / f'warm_seed{seed}' / 'common_init.pt'
    if not init.exists():
        warmstart(seed, init.parent, 60)
    return train_variant(method, 20000, seed, init, out, 0.5)
if __name__ == '__main__':
    os.chdir(BASE)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('demo', 'check', 'verify', 'train-one'), nargs='?', default='demo')
    p.add_argument('--port', type=int, default=8770)
    p.add_argument('--method', choices=METHODS, default='fabr_margin')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', default='results/navigation_reproduced')
    a = p.parse_args()
    if a.command == 'demo':
        demo(a.port)
    elif a.command == 'check':
        check()
    elif a.command == 'verify':
        verify()
    else:
        rebuild_one(a.seed, a.method, a.output)
