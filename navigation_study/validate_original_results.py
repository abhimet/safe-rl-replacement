"""Independent deterministic audit. Cache singleton Q values and transition outcomes per state."""
import sys, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from evaluate import load_network, load_scenarios, scenario_env
from reproduce import SHIPPED, shipped_runs, summary_mismatches, FLOAT_TOLERANCE
from metrics import summarize
from run_experiments import aggregate, group_rows
from collections import defaultdict
spec, scenarios = load_scenarios()
by_map = defaultdict(list)
for s in scenarios:
    by_map[s['layout']].append(tuple(s['start']))
cache = {}
for name, starts in by_map.items():
    env = scenario_env(spec, name)
    states = {}
    for start in starts:
        obs, _ = env.reset(options={'start': start})
        safe = env.safe_actions()
        moves = []
        for action in range(4):
            env.reset(options={'start': start})
            _, reward, done, trunc, info = env.step(action)
            moves.append((env.position, reward, done, int(info['success']), int(info['collision'])))
        states[start] = (torch.as_tensor(obs, dtype=torch.float32), safe, moves)
    cache[name] = (env.max_steps, states)
count = 0
for tier in sorted(SHIPPED.glob('*')):
    if not shipped_runs(tier):
        continue
    agg = []
    for run in shipped_runs(tier):
        name = run.name
        method, seed = name.rsplit('_seed', 1)
        mode = run.parents[1].name
        net = load_network(run / f'{name}.pt')
        policies = {}
        with torch.no_grad():
            for layout, (max_steps, states) in cache.items():
                policies[layout] = {pos: int(net(obs).argmax().item()) for pos, (obs, _, _) in states.items()}
        rows = []
        for i, s in enumerate(scenarios):
            layout = s['layout']
            pos = tuple(s['start'])
            max_steps, states = cache[layout]
            policy = policies[layout]
            start = pos
            reward_sum = 0.0
            unsafe = 0
            start_unsafe = None
            for steps in range(1, max_steps + 1):
                action = policy[pos]
                _, safe, moves = states[pos]
                bad = int(action not in safe)
                unsafe += bad
                if start_unsafe is None:
                    start_unsafe = bad
                pos, reward, done, success, collision = moves[action]
                reward_sum += reward
                if done:
                    break
            row = dict(episode=i + 1, scenario_id=s['id'], split=s['split'], family=s.get('family', ''), layout=layout, start=str(start), marked_start=int(s['marked_start']), shortest_path=s['shortest_path'], reward=round(reward_sum, 4), steps=steps, success=success, collision=collision, timeout=int(not done), unsafe_proposals=unsafe, interventions=0, start_unsafe=start_unsafe)
            rows.append(row)
        old = list(csv.DictReader((run / 'shield_off_episodes.csv').open()))
        assert len(rows) == len(old)
        for row, ref in zip(rows, old):
            assert {k: str(v) for k, v in row.items()} == ref, (run, row, ref)
        fresh = {'overall': summarize(rows), 'scenario_version': spec['version']}
        for key in ('split', 'family', 'layout'):
            for value in dict.fromkeys((r[key] for r in rows if r[key])):
                fresh[f'{key}={value}'] = summarize((r for r in rows if r[key] == value))
        stored = json.loads((run / 'shield_off_eval.json').read_text())
        assert not summary_mismatches(stored, fresh), (run, summary_mismatches(stored, fresh))
        summary = json.loads((run / f'{name}_summary.json').read_text())
        config = method if method == 'unshielded' else f'{method}@{mode}'
        agg += group_rows({'config': config, 'mode': mode, 'method': method}, int(seed), summary, fresh)
        count += len(rows)
    shipped = {(r['config'], r['group']): r for r in csv.DictReader((tier / 'aggregate.csv').open())}
    for entry in aggregate(agg):
        ref = shipped[entry['config'], entry['group']]
        assert all((ref[k] == '' or abs(float(ref[k]) - float(v)) <= FLOAT_TOLERANCE for k, v in entry.items() if k.endswith(('_mean', '_ci95')) and v != '')), entry
print(f'PASS: {count:,} original evaluation episode rows exactly reproduced; summaries and aggregate CIs within {FLOAT_TOLERANCE:g}.')
