"""Presentation-only HTML and archived-results rendering. No policy code."""
import csv
import html
import json
import statistics
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
STYLE = '''body{font:15px Arial,sans-serif;color:black;background:white;margin:18px}h1{font-size:23px}h2{font-size:19px}h3{font-size:16px}table{border-collapse:collapse}th,td{border:1px solid #aaa;padding:5px 8px;text-align:right}th:first-child,td:first-child{text-align:left}canvas{border:1px solid #888;max-width:100%;height:auto}p{margin:8px 0}.boards{display:flex;gap:28px;flex-wrap:wrap}.board{width:330px}.controls label{display:inline-block;margin:4px 8px 4px 0}.bar{display:inline-block;height:9px;background:#888;vertical-align:middle}.results{width:max-content;max-width:100%;overflow:auto;margin-bottom:30px}.plots{display:flex;gap:26px;flex-wrap:wrap}.plot td{border:0;padding:2px 5px;font-size:12px}.plot td:first-child{text-align:left}.plot td:last-child{text-align:right}.plot{margin-bottom:10px}.small{font-size:12px}#error{color:#a00}@media print{.nav{display:none}.results{break-inside:avoid}}'''

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

NAMES = {
    'unshielded': 'Unshielded DQN',
    'highest_q': 'Highest-Q',
    'random_safe': 'Random Safe',
    'value_penalty': 'Intervention Penalty',
    'fabr': 'Adaptive Replacement',
    'highest_q_margin': 'Highest-Q + Margin',
    'fabr_margin': 'Adaptive Replacement + Margin',
    'random_safe_margin': 'Random Safe + Margin',
    'fabr_fixed_margin': 'Fixed Boltzmann + Margin',
    'fabr_fixed': 'Fixed Boltzmann',
    'fabr_v2': 'Highest-Q + Margin',
    'fabr_v2_fixedtarget': 'Fixed-target Margin',
    'advice_discrete': 'ADVICE (adaptation)',
    'published_mask': 'Action Masking (adaptation)',
}

def core_name(row):
    name = NAMES.get(row['method'], row['method'])
    return name + {'none': '', 'cf': ' + Counterfactual', 'credit': ' + Credit', 'margin': ''}.get(row['mode'], '')

def core_results():
    directory = ROOT / 'docs/results/v2/core'
    rows = read_csv(directory / 'aggregate.csv')
    selected = [r for r in rows if r['group'] == 'unseen']
    protocol = json.loads((ROOT / 'configs/final_protocol.json').read_text())
    count = sum(sum(1 for _ in p.open()) - 1 for p in directory.rglob('shield_off_episodes.csv'))
    assert len(selected) == len(protocol['tiers']['core']['configs'])
    result = []
    for r in selected:
        entry = {'name': core_name(r), 'n': int(r['episodes'])*int(r['seeds'])}
        for k in (
            'success_rate', 'collision_rate', 'timeout_rate', 'unsafe_proposal_rate',
            'greedy_unsafe_state_rate', 'train_intervention_rate',
            'train_unsafe_proposal_rate', 'average_reward', 'average_steps',
        ):
            factor = 1 if k in ('average_reward', 'average_steps') else 100
            entry[k] = float(r[k + '_mean'])*factor
            entry[k + '_ci'] = float(r[k + '_ci95'])*factor if r[k + '_ci95'] else None
        result.append(entry)
    return result, f"{len(protocol['tiers']['core']['seeds'])} seeds; {protocol['train']['steps']:,} training steps/run; {count:,} total evaluation episodes. Table: unseen layouts, shield OFF; training metrics labeled separately."

def navigation_results():
    groups = defaultdict(list)
    for row in read_csv(BASE / 'symmetry_policy_results.csv'):
        if row['group'] == 'fresh_random_test' and row['mode'] == 'gated' and row.get('policy', 'stochastic') == 'stochastic':
            groups[row['method']].append(row)
    order = [
        'unshielded', 'random_safe', 'highest_q', 'value_penalty', 'fabr',
        'highest_q_margin', 'fabr_margin', 'random_safe_margin', 'fabr_fixed_margin',
    ]
    assert set(groups) == set(order)
    result = []
    for method in order:
        rows = groups[method]
        n = sum(int(r['episodes']) for r in rows)
        seeds = sorted({int(r['seed']) for r in rows})
        assert len(seeds) == 3
        entry = {'name': NAMES[method], 'n': n}
        for key in ('success', 'collision', 'timeout'):
            entry[key] = 100*sum(float(r[key])*int(r['episodes']) for r in rows) / n
            seed_rates = []
            for seed in seeds:
                rr = [r for r in rows if int(r['seed']) == seed]
                seed_rates.append(100*sum(float(r[key])*int(r['episodes']) for r in rr) / sum(int(r['episodes']) for r in rr))
            entry[key + '_sd'] = statistics.stdev(seed_rates)
        result.append(entry)
    assert len({r['n'] for r in result}) == 1
    maps = len({r['map'] for r in groups['highest_q']})
    seeds = len({r['seed'] for r in groups['highest_q']})
    return result, f"{maps} unseen layouts; {seeds} training seeds; {result[0]['n']:,} episodes/method; shield OFF; goal-conditioned stochastic inference (T=0.15)."

def esc(s):
    return html.escape(str(s))

def table(rows, cols):
    h = '<table><thead><tr><th>Method</th>' + ''.join('<th>' + esc(label) + '</th>' for _, label in cols) + '</tr></thead><tbody>'
    for row in rows:
        h += '<tr><td>' + esc(row['name']) + '</td>'
        for key, _ in cols:
            v = row[key]
            h += '<td>' + ('—' if v is None else f'{v:,}' if isinstance(v, int) else f'{v:.2f}') + '</td>'
        h += '</tr>'
    return h + '</tbody></table>'


def results_html(standalone=False):
    a, ainfo = core_results()
    b, binfo = navigation_results()
    a_cols = [('success_rate', 'Success %'), ('collision_rate', 'Collision %'), ('timeout_rate', 'Timeout %'), ('unsafe_proposal_rate', 'Unsafe proposals %')]
    b_cols = [('success', 'Success %'), ('collision', 'Collision %'), ('timeout', 'Timeout %')]
    ainfo = ainfo.split('. Table:')[0] + '. Unseen layouts, shield OFF.'
    binfo = binfo.replace('; goal-conditioned stochastic inference (T=0.15).', '.')
    nav = '' if standalone else '<p class="nav"><a href="/">Shield OFF (Baselines)</a> | <a href="/?preset=shield-on">Shield ON</a> | <a href="/?preset=margin">Margin Feedback</a> | <strong>Results</strong></p>'
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Recorded Results</title><style>{STYLE}
    .results{{margin-bottom:24px}} th,td{{padding:5px 9px}}
    </style></head><body>{nav}<h1>Results</h1>
    <section class="results" id="a"><h2>Experiment 1: Safety Learning</h2><p>{esc(ainfo)}</p>{table(a,a_cols)}
    </section>
    <section class="results" id="b"><h2>Experiment 2: Navigation</h2><p>{esc(binfo)}</p>{table(b,b_cols)}
    <p class="small">Shared supervised initialization; symmetry inference (T=0.15).</p>
    </section></body></html>'''

def demo_html(compare=False, default_preset="baselines"):
    title = 'Safe RL Comparison' if compare else 'Safe RL Demo'
    return (
        (BASE / 'demo.html').read_text()
        .replace('__STYLE__', STYLE)
        .replace('__TITLE__', title)
        .replace('__COMPARE__', 'true' if compare else 'false')
        .replace('__DEFAULT_PRESET__', json.dumps(default_preset))
    )
