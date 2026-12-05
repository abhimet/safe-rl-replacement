"""FABR navigation inference extension. Uses the 27 existing navigation checkpoints.
Lives beside navigation_training.py and navigation_training_models.pt in navigation_study/.
Optional symmetry_policy_results.csv provides the measured benchmark table immediately.
Commands: python navigation_demo.py demo; python navigation_demo.py verify; python navigation_demo.py check.
No retraining, planner, action mask, or recovery controller in shield-off inference.
"""
import argparse, csv, hashlib, json, random, time
from functools import lru_cache
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch
from torch import nn
import navigation_training as r
from navigation_study import demo as demo_ui
BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'symmetry_policy_results.csv'
TEST_SEED = 20261201
MODES = {'original': 0.1, 'matched_original': 0.15, 'gated': 0.15, 'symmetry': 0.1}
MODE_LABELS = {'original': 'Original Q (T=0.10)', 'matched_original': 'Original Q (T=0.15)', 'gated': 'Goal-conditioned symmetry (T=0.15)', 'symmetry': 'All eight symmetries (T=0.10)'}
REPEATS = 5

def transform_observation(x, flip, k):
    size = int((x.shape[1] - 4) ** 0.5)
    pos = x[:, :4].reshape(-1, 2, 2)
    walls = x[:, 4:].reshape(-1, size, size)
    perm = torch.arange(4, device=x.device)
    if flip:
        pos = torch.stack((pos[:, :, 0], 1 - pos[:, :, 1]), -1)
        walls = walls.flip(-1)
        perm = -perm % 4
    for _ in range(k):
        pos = torch.stack((1 - pos[:, :, 1], pos[:, :, 0]), -1)
        walls = walls.rot90(1, (-2, -1))
        perm = (perm - 1) % 4
    return (torch.cat((pos.reshape(-1, 4), walls.reshape(-1, size * size)), 1), perm)

class SymmetricQ(nn.Module):
    # Average neural Q predictions after undoing each action permutation.

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, observation):
        single = observation.ndim == 1
        x = observation[None] if single else observation
        pairs = [transform_observation(x, f, k) for f in (False, True) for k in range(4)]
        q = self.base(torch.cat([p[0] for p in pairs], 0)).reshape(8, len(x), 4)
        q = torch.stack([q[i].index_select(1, p[1]) for i, p in enumerate(pairs)]).mean(0)
        return q[0] if single else q

class GoalConditionedQ(nn.Module):
    # Fixed, shared inference heuristic. Keep original orientation for corner goals.
    # Otherwise average eight equivalent coordinate frames. It sees only the input
    # observation; it never computes a path or tests whether an action is safe.
    # The two familiar layouts have corner goals, motivating this retention rule.

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.sym = SymmetricQ(base)

    def forward(self, observation):
        single = observation.ndim == 1
        x = observation[None] if single else observation
        goal = x[:, 2:4]
        corner = ((goal == 0) | (goal == 1)).all(1)
        q = torch.empty((len(x), 4), dtype=x.dtype, device=x.device)
        if corner.any():
            q[corner] = self.base(x[corner])
        if (~corner).any():
            q[~corner] = self.sym(x[~corner])
        return q[0] if single else q

@lru_cache(maxsize=108)
def model_for(method, seed, mode):
    base = r.net(method, seed)
    if mode == 'gated':
        return GoalConditionedQ(base).eval()
    if mode == 'symmetry':
        return SymmetricQ(base).eval()
    if mode in ('original', 'matched_original'):
        return base
    raise ValueError('Unknown inference mode')

def wall_symmetries(walls, size=10):
    for flip in (False, True):
        for k in range(4):
            result = set()
            for y, x in walls:
                if flip:
                    x = size - 1 - x
                for _ in range(k):
                    y, x = (size - 1 - x, y)
                result.add((y, x))
            yield result

@lru_cache(maxsize=1)
def maps():
    _, meta, _ = r.artifact()
    base_avoid = [e.obstacles for _, e in r.training_maps(100, 7)] + [m['obstacles'] for m in meta['maps'].values()]
    dev = [e for _, e in r.generate_training_pool(n=8, seed=20261129, avoid=base_avoid)]
    avoid = base_avoid + [e.obstacles for e in dev]
    allsym = [a for walls in avoid for a in wall_symmetries(walls)]
    pilot = [e for _, e in r.generate_training_pool(n=6, seed=20261130, avoid=allsym)]
    allsym = [a for walls in avoid + [e.obstacles for e in pilot] for a in wall_symmetries(walls)]
    fresh = {f'final_test_{i + 1}': e for i, (_, e) in enumerate(r.generate_training_pool(n=12, seed=TEST_SEED, avoid=allsym))}
    fam = {n: r.env_from_manifest(meta['maps'][n]) for n in ('rooms', 'zigzag')}
    return {'familiar': fam, 'fresh_random_test': fresh}

@lru_cache(maxsize=1)
def excluded_walls():
    _, meta, _ = r.artifact()
    known = [e.obstacles for _, e in r.training_maps(100, 7)] + [m['obstacles'] for m in meta['maps'].values()]
    dev = [e for _, e in r.generate_training_pool(n=8, seed=20261129, avoid=known)]
    known += [e.obstacles for e in dev]
    pilot = [e for _, e in r.generate_training_pool(n=6, seed=20261130, avoid=[w for a in known for w in wall_symmetries(a)])]
    known += [e.obstacles for e in pilot]
    known += [e.obstacles for group in maps().values() for e in group.values()]
    return tuple(frozenset(w) for a in known for w in wall_symmetries(a))

@lru_cache(maxsize=32)
def live_map(seed):
    if not 0 <= seed < 2**32:
        raise ValueError('Map seed must be an unsigned 32-bit integer')
    audit = json.loads((BASE / 'generalization_maps.json').read_text())
    avoid = excluded_walls() + tuple(frozenset(w) for m in audit.values() for w in wall_symmetries(m['obstacles']))
    env = r.generate_training_pool(n=1, seed=seed, avoid=avoid)[0][1]
    return r.map_manifest({'live': env})['live']

def layout_manifest(layout):
    if layout.startswith('live_'):
        return live_map(int(layout[5:]))
    return metadata()['maps'][layout]

def manifest():
    return r.map_manifest({name: e for group in maps().values() for name, e in group.items()})

def filehash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

@lru_cache(maxsize=1)
def protocol_hash():
    return hashlib.sha256(json.dumps({'maps': manifest(), 'modes': MODES, 'repeats': REPEATS, 'models': filehash(r.BUNDLE), 'version': 1}, sort_keys=True).encode()).hexdigest()

def benchmark():
    rows = []
    for group, envs in maps().items():
        for method in r.ORDER:
            for seed in r.SEEDS:
                for mode, temp in MODES.items():
                    model = model_for(method, seed, mode)
                    for i, (name, env) in enumerate(envs.items()):
                        greedy = r.summarize(r.fast_rows(model, env))
                        counts, n = r.rollout_batch(model, env, temp, seed * 100 + i, REPEATS)
                        for policy, s in [('greedy', greedy), ('stochastic', dict(episodes=n, success=counts[1] / n, collision=counts[2] / n, timeout=counts[0] / n))]:
                            rows.append(dict(protocol=protocol_hash(), group=group, map=name, method=method, seed=seed, mode=mode, policy=policy, temperature=temp if policy == 'stochastic' else 0.0, episodes=int(s['episodes']), **{k: float(s[k]) for k in ('success', 'collision', 'timeout')}))
    return rows

def validate_rows(rows):
    expected = {(group, name, method, seed, mode, p) for group, envs in maps().items() for name in envs for method in r.ORDER for seed in r.SEEDS for mode in MODES for p in ('greedy', 'stochastic')}
    keys = [(a['group'], a['map'], a['method'], a['seed'], a['mode'], a['policy']) for a in rows]
    assert len(keys) == len(set(keys)) and set(keys) == expected, 'Incomplete benchmark'
    for a in rows:
        assert a['protocol'] == protocol_hash(), 'Benchmark does not match models or maps'
        assert abs(a['success'] + a['collision'] + a['timeout'] - 1) < 1e-08
        assert a['episodes'] > 0

def load_results():
    with RESULTS.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for a in rows:
        for k in ('seed', 'episodes'):
            a[k] = int(a[k])
        for k in ('success', 'collision', 'timeout', 'temperature'):
            a[k] = float(a[k])
    validate_rows(rows)
    return rows

def save_results(rows):
    validate_rows(rows)
    with RESULTS.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def pool(rows):
    n = sum((a['episodes'] for a in rows))
    return dict(n=n, **{k: 100 * sum((a[k] * a['episodes'] for a in rows)) / n for k in ('success', 'collision', 'timeout')})

def aggregate(rows, mode, policy, group):
    return [dict(method=m, label=r.LABELS[m], **pool([a for a in rows if a['method'] == m and a['mode'] == mode and (a['policy'] == policy) and (a['group'] == group or a['map'] == group)])) for m in r.ORDER]

def print_results(rows):
    for group in maps():
        print('\n' + group + ' — shield off, stochastic. Success / collision / timeout (%)')
        for method in r.ORDER:
            vals = []
            for mode in MODES:
                x = pool([a for a in rows if a['group'] == group and a['method'] == method and (a['mode'] == mode) and (a['policy'] == 'stochastic')])
                vals.append(mode + ': ' + ' / '.join((f'{x[k]:.2f}' for k in ('success', 'collision', 'timeout'))))
            print(method + ' | ' + ' | '.join(vals))

def verify():
    t = time.perf_counter()
    existing = load_results() if RESULTS.exists() else None
    rows = benchmark()
    validate_rows(rows)
    if existing is not None:
        for a, b in zip(existing, rows):
            assert all((a[k] == b[k] for k in a if k not in ('success', 'collision', 'timeout')))
            assert all((abs(a[k] - b[k]) < 1e-10 for k in ('success', 'collision', 'timeout'))), (a, b)
        print('PASS: saved benchmark reproduced.')
    save_results(rows)
    print_results(rows)
    print(f"{len(rows)} matched checkpoint/map/inference comparisons, {sum((a['episodes'] for a in rows)):,} episode evaluations; {time.perf_counter() - t:.1f}s.")
    return rows

@lru_cache(maxsize=1)
def metadata():
    if RESULTS.exists():
        rows = load_results()
    else:
        raise FileNotFoundError(f'Missing recorded benchmark: {RESULTS}. Restore the shipped CSV or run verify explicitly.')
    m = manifest()
    groups = [*m, *maps()]
    return dict(maps=m, seeds=list(r.SEEDS), modes=MODE_LABELS, temperatures=MODES, aggregate={mode: {p: {g: aggregate(rows, mode, p, g) for g in groups} for p in ('greedy', 'stochastic')} for mode in MODES})

def trace(method, seed, layout, start, policy, shield, trial, mode):
    if method not in r.METHODS or seed not in r.SEEDS or policy not in ('greedy', 'stochastic') or (mode not in MODES):
        raise ValueError('Invalid run configuration')
    env = r.env_from_manifest(layout_manifest(layout))
    obs, _ = env.reset(options={'start': start})
    model = model_for(method, seed, mode)
    rng = np.random.default_rng(seed * 100000 + int(trial))
    rr = random.Random(seed * 100000 + int(trial) + 1)
    rule = method.removesuffix('_margin')
    rule = 'highest_q' if rule == 'unshielded' else rule
    replacer = r.Replacer(rule, rr, window=100, beta_min=0.0, beta_max=4.0, fixed_beta=2.0 if rule == 'fabr_fixed' else None)
    traj = []
    reward_sum = 0.0
    interventions = unsafe = 0
    for _ in range(env.max_steps):
        with torch.no_grad():
            q = model(torch.as_tensor(obs, dtype=torch.float32)).numpy().astype(np.float64)
        if policy == 'greedy':
            proposed = int(q.argmax())
        else:
            p = np.exp((q - q.max()) / MODES[mode])
            p /= p.sum()
            proposed = min(3, int(np.searchsorted(p.cumsum(), rng.random(), side='right')))
        safe = env.safe_actions()
        unsafe += proposed not in safe
        beta = float(replacer.beta) if shield and rule in ('fabr', 'fabr_fixed') else None
        executed, intervened = replacer.choose(proposed, safe, q) if shield else (proposed, False)
        interventions += intervened
        traj.append(dict(pos=list(env.position), proposal=proposed, executed=executed, intervened=bool(intervened), beta=beta, q=q.round(3).tolist()))
        obs, reward, done, truncated, info = env.step(executed)
        reward_sum += reward
        if done or truncated:
            break
    traj.append(dict(pos=list(env.position), proposal=None, executed=None, intervened=False, beta=None, q=None))
    return dict(method=method, label=r.LABELS[method], trajectory=traj, steps=env.steps, success=int(info['success']), collision=int(info['collision']), timeout=int(truncated), interventions=int(interventions), unsafe=int(unsafe), reward=round(reward_sum, 3))

def simulate(layout, start, seed, policy, shield, trial, mode, all_methods=False, methods=None):
    selected = tuple(methods) if methods is not None else (r.ORDER if all_methods else r.CORE)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(r.METHODS):
        raise ValueError('Invalid methods')
    # The six-policy presentation preserves the unshielded control even with protection enabled.
    runs = [trace(m, seed, layout, start, policy, shield and (methods is None or m != 'unshielded'), trial, mode) for m in selected]
    if methods is not None:
        for run in runs:
            run['shield'] = bool(shield and run['method'] != 'unshielded')
    if not shield:
        assert all((not x['interventions'] and all((t['proposal'] == t['executed'] for t in x['trajectory'])) for x in runs))
    # Reference distance is computed after all trajectories, solely for display.
    manifest = layout_manifest(layout)
    optimal_steps = r.env_from_manifest(manifest).distances_to_goal()[tuple(start)]
    return dict(map=manifest, runs=runs, layout=layout, start=list(start), seed=seed, policy=policy, shield=shield, trial=trial, mode=mode, temperature=MODES[mode], optimal_steps=optimal_steps)

def check():
    torch.set_num_threads(1)
    env = r.env_from_manifest(manifest()['rooms'])
    x = torch.tensor(env.reset(options={'start': (5, 3)})[0])[None]
    for flip in (False, True):
        for k in range(4):
            ox, perm = transform_observation(x, flip, k)
            for a, (dr, dc) in enumerate(env.ACTIONS):
                if flip:
                    dc = -dc
                for _ in range(k):
                    dr, dc = (-dc, dr)
                assert env.ACTIONS[int(perm[a])] == (dr, dc)
            assert ox.shape == x.shape and len(set(perm.tolist())) == 4
    print('PASS: action permutations match physical grid rotations and reflections.')
    m = sym = model_for('fabr_margin', 42, 'symmetry')
    with torch.no_grad():
        q = m(x)
        for flip in (False, True):
            for k in range(4):
                tx, p = transform_observation(x, flip, k)
                assert torch.allclose(m(tx).index_select(1, p), q, atol=1e-05, rtol=1e-05)
    print('PASS: neural symmetry equivariance.')
    for layout in ('rooms', 'final_test_1'):
        start = metadata()['maps'][layout]['starts']
        start = start[len(start) // 2]
        for shield in (True, False):
            for mode in ('original', 'gated'):
                data = simulate(layout, start, 42, 'stochastic', shield, 0, mode, True)
                for a in data['runs']:
                    assert a['success'] + a['collision'] + a['timeout'] == 1 and a['steps'] == len(a['trajectory']) - 1
                print(layout, mode, 'shield', shield, [(a['method'], 'goal' if a['success'] else 'collision' if a['collision'] else 'timeout', a['steps']) for a in data['runs'][:4]])
    print('PASS: actual neural inference, both shield modes, and outcome accounting.')

def make_html():
    h = r.HTML
    h = h.replace('Three matched training seeds', 'Three matched training seeds · independent inference extension')
    h = h.replace('<label class="field">Policy<select id="policy">', '<label class="field">Inference<select id="mode"><option value="gated" selected>Goal-conditioned symmetry (T=0.15)</option><option value="original">Original Q (T=0.10)</option><option value="matched_original">Original Q (T=0.15)</option><option value="symmetry">All eight symmetries (T=0.10)</option></select></label><label class="field">Policy<select id="policy">')
    h = h.replace('Boltzmann (T = 0.10)', 'Boltzmann sampling')
    h = h.replace("The new matched study uses a common demonstration initialization per seed and 20,000 simulator transitions per method. Training uses the shield and correction where specified; no external planner is used at inference. Original frozen results are not replaced. The shield-on toggle applies each model's replacement rule (Highest-Q for unshielded reference); its live outcomes are not the shield-off benchmark. Temperature was chosen on development scenarios only; the six test maps were generated separately afterward.", 'This extension reuses the same 27 trained models. The goal-conditioned mode uses the original learned Q-values for corner goals and averages Q-values over eight rotated/reflected coordinate frames for all other goals. It does not check action safety or plan a route. Identical inference rules are applied to every method. The twelve new test maps were generated after development selection. Original frozen results and training claims are unchanged.')
    h = h.replace('let a=meta.aggregate[p][m], f=meta.aggregate[p].familiar,h=meta.aggregate[p].fresh_random_test;', "let mode=$('mode').value, a=meta.aggregate[mode][p][m], f=meta.aggregate[mode][p].familiar,h=meta.aggregate[mode][p].fresh_random_test, base=meta.aggregate.matched_original[p].fresh_random_test;")
    h = h.replace("'Boltzmann T=0.10; five rollouts per start per model seed.'", "'Boltzmann T='+meta.temperatures[mode].toFixed(2)+'; five rollouts per start per model seed.'")
    h = h.replace('<th>Fresh random test</th></tr>', '<th>12 new maps: selected inference</th><th>12 new maps: original T=0.15 control</th></tr>')
    h = h.replace('${cell(h[i])}</td></tr>', '${cell(h[i])}</td><td>${cell(base[i])}</td></tr>')
    h = h.replace("policy:$('policy').value,shield:", "policy:$('policy').value,mode:$('mode').value,shield:")
    h = h.replace("'Boltzmann T=0.10':'Greedy argmax'", "'Boltzmann T='+data.temperature.toFixed(2):'Greedy argmax'")
    h = h.replace("$('policy').onchange=updateTable;", "$('policy').onchange=updateTable;$('mode').onchange=()=>{updateTable();run()};")
    h = h.replace("$('layout').value='rooms';", "$('layout').value='final_test_1';")
    h = h.replace('<button id="random">Random start</button>', '<button id="random">Random start</button><button id="fresh">New unseen map</button>')
    # Compact benchmark: show only the policies currently displayed, with full controls retained.
    a = h.index('function updateTable(){')
    b = h.index('async function run(){', a)
    h=h[:a]+"""function updateTable(){if(!meta)return;let mode=$('mode').value,p=$('policy').value,m=$('layout').value;let groups=meta.aggregate[mode][p],a=groups[m],held=groups.fresh_random_test,base=meta.aggregate.matched_original[p].fresh_random_test;let visible=data?new Set(data.runs.map(r=>r.method)):null;let cell=r=>r?`${r.success.toFixed(1)}% / ${r.collision.toFixed(1)}% / ${r.timeout.toFixed(1)}%`:'Live only';$('bench').textContent='Success / collision / timeout. Shield OFF; three training seeds. '+(p==='stochastic'?'Five rollouts per start.':'One greedy rollout per start.');$('summary').innerHTML='<table><tr><th>Method</th><th>Selected map</th><th>12 unseen maps</th><th>Without symmetry (T=0.15)</th></tr>'+held.map((r,i)=>visible&&!visible.has(r.method)?'':`<tr><td>${r.label}</td><td>${cell(a&&a[i])}</td><td>${cell(r)}</td><td>${cell(base[i])}</td></tr>`).join('')+'</table>';}
"""+h[b:]
    h = h.replace("$('pause').onclick=", "$('fresh').onclick=async()=>{try{const seed=crypto.getRandomValues(new Uint32Array(1))[0];const name='live_'+seed;const res=await fetch('/fresh?seed='+seed);const map=await res.json();if(!res.ok)throw Error(map.error);meta.maps[name]=map;$('layout').add(new Option('Live unseen '+seed,name));$('layout').value=name;starts();run()}catch(e){$('error').textContent=e.message}};$('pause').onclick=")
    h = h.replace('Three matched training seeds · independent inference extension', 'Double DQN · Frozen policies')
    h = h.replace('<style>', '<style>.advanced .field{display:inline-grid;margin:4px 8px 4px 0}.details{display:none}body:has(#advanced[open]) .details{display:block}#advanced{margin:4px 0 12px;color:#43546a}#advanced summary{cursor:pointer} ')
    # Put specialist controls in one expandable section; keep all functionality.
    import re
    advanced = []
    for pattern in [r'<label class="field">Training seed.*?</label>', r'<label class="field">Inference.*?</label>', r'<label class="field">Policy.*?</label>', r'<label class="field">Live trial seed.*?</label>', r'<label><input type="checkbox" id="all">.*?</label>', r'<button id="step">.*?</button>', r'<label class="field">Speed.*?</label>']:
        match = re.search(pattern, h)
        if match:
            advanced.append(match.group())
            h = h.replace(match.group(), '', 1)
    h = h.replace('<p id="error">', '<details id="advanced" class="advanced"><summary>Advanced settings</summary>' + ''.join(advanced) + '</details><p id="error">', 1)

    h = h.replace('<h2>Measured outcomes — shield OFF</h2>', '<h2>Recorded benchmark — shield OFF</h2>')
    h = h.replace('A run is one illustrative trial; the aggregate benchmark below includes every reachable start.', 'A live run is illustrative, not a benchmark. New unseen maps are generated without training or outcome selection.')
    # Keep the benchmark and animated trajectories tied to the run that actually executed.
    h = h.replace('Graduate RL project · Actual trained Double DQN checkpoints · Double DQN · Frozen policies', 'Frozen Double DQN policies · Navigation extension')
    h = h.replace("let mode=$('mode').value,p=$('policy').value,m=$('layout').value;", "let mode=data?data.mode:$('mode').value,p=data?data.policy:$('policy').value,m=data?data.layout:$('layout').value;")
    h = h.replace("'Success / collision / timeout. Shield OFF; three training seeds. '", "'Success / collision / timeout. Recorded shield-off benchmark; three training seeds. '+meta.modes[mode]+'. '")
    h = h.replace('<th>Without symmetry (T=0.15)</th>', '<th>Original Q (T=0.15 control)</th>')
    h = h.replace("$('layout').onchange=()=>{starts();updateTable()};$('policy').onchange=updateTable;$('mode').onchange=()=>{updateTable();run()};", "$('layout').onchange=()=>{starts();run()};$('policy').onchange=run;$('mode').onchange=run;['start','seed','trial','shield','all'].forEach(k=>$(k).onchange=run);")
    # An overlapping line does not show backtracking. Label repeated visits without changing paths.
    h = h.replace("ctx.stroke();for(let z=0;z<j;z++)if(tr[z].intervened)", "ctx.stroke();let visits=new Map();for(let z=0;z<=j;z++){let key=tr[z].pos.join(',');if(z===0||key!==tr[z-1].pos.join(','))visits.set(key,(visits.get(key)||0)+1);}for(let [key,count] of visits){if(count<2)continue;let [vy,vx]=key.split(',').map(Number);ctx.fillStyle='#754a12';ctx.font='bold 12px system-ui';ctx.textAlign='right';ctx.fillText('×'+count,(vx+1)*k-3,vy*k+13);}for(let z=0;z<j;z++)if(tr[z].intervened)")
    h = h.replace("${status} · ${j} steps · ${hit} interventions", "${status} · ${j} steps · ${hit} interventions · ${[...visits.values()].reduce((sum,v)=>sum+v-1,0)} revisits${end?' · '+r.unsafe+' unsafe proposals':''}")
    h = h.replace("· frame ${t}/${max}", "· ${meta.modes[data.mode]} · start (${data.start.join(', ')}) · seed ${data.seed} · trial ${data.trial} · frame ${t}/${max}")
    h = h.replace('Blue: learned trajectory · Gold: goal · Dark gray: wall · Red ring: shield intervened.', 'Blue: learned trajectory · Gold: goal · Dark gray: wall · Red ring: shield intervened · ×N: number of visits to a cell (backtracking).')
    # A collision leaves the position unchanged; draw the attempted direction explicitly.
    h = h.replace("let st=$('stats'+i);", "if(end&&r.collision){let [dy,dx]=[[-1,0],[0,1],[1,0],[0,-1]][tr[j-1].executed];let cx=(x+.5)*k,cy=(y+.5)*k,tx=Math.max(7,Math.min(393,cx+dx*k*.8)),ty=Math.max(7,Math.min(393,cy+dy*k*.8));ctx.strokeStyle='#b42b36';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(tx,ty);ctx.moveTo(tx-5,ty-5);ctx.lineTo(tx+5,ty+5);ctx.moveTo(tx-5,ty+5);ctx.lineTo(tx+5,ty-5);ctx.stroke();}let st=$('stats'+i);")
    h = h.replace("· frame ${t}/${max}", "· shortest possible: ${data.optimal_steps} steps (reference only) · frame ${t}/${max}")
    h = h.replace("×N: number of visits to a cell (backtracking).", "×N: number of visits to a cell (backtracking) · Red X: attempted collision. Shortest-path length is calculated after the runs for comparison only.")
    # Ignore obsolete requests so a late failure cannot overwrite a newer result.
    h = h.replace("}catch(e){$('error').textContent=e.message;$('status').textContent='';}finally", "}catch(e){if(id===request){$('error').textContent=e.message;$('status').textContent='';$('boards').replaceChildren();data=null;}}finally")
    h = h.replace("<th>Original Q (T=0.15 control)</th>", "<th>Original Q control</th>")
    return h

class Handler(r.Handler):
    default_preset = "baselines"

    def do_GET(self):
        p = urlparse(self.path)
        q = parse_qs(p.query)
        try:
            if p.path == '/':
                self.send(demo_ui.demo_html(default_preset=self.default_preset), 'text/html')
                return
            if p.path == '/advanced':
                return self.send(make_html(), 'text/html')
            if p.path == '/results':
                return self.send(demo_ui.results_html(), 'text/html')
            if p.path == '/meta':
                self.send(metadata())
                return
            if p.path == '/fresh':
                return self.send(live_map(int(q['seed'][0])))
            if p.path == '/run':
                self.send(simulate(q['layout'][0], tuple(map(int, q['start'][0].split(','))), int(q['seed'][0]), q['policy'][0], q['shield'][0] == '1', int(q['trial'][0]), q.get('mode', ['gated'])[0], q.get('all', ['0'])[0] == '1', methods=q['methods'][0].split(',') if 'methods' in q else None))
                return
            self.send({'error': 'Not found'}, status=404)
        except Exception as e:
            self.send({'error': str(e)}, status=400)

def demo(port, default_preset="baselines"):
    Handler.default_preset = default_preset
    metadata()
    print(f'Open http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('demo', 'verify', 'check'), nargs='?', default='demo')
    p.add_argument('--port', type=int, default=8772)
    p.add_argument('--default-preset', choices=('shield-on', 'shield-off', 'margin', 'baselines'), default='baselines')
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.command == 'verify':
        verify()
    elif a.command == 'check':
        check()
    else:
        demo(a.port, a.default_preset)
