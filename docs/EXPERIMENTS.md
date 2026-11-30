# Experiments and reproducibility

<a id="original-study"></a>

## Continuity with the submitted proposal and interim report

The research question is unchanged:

> How does the strategy used to replace unsafe actions during shielded RL affect the safety learned by the underlying policy, and can a learning-aware replacement strategy reduce eventual dependence on the shield compared with fixed replacement strategies and a fixed intervention penalty?

The proposal and interim report specify a random-safe/Highest-Q mixture driven by the recent unsafe-proposal rate, four baseline methods, fixed safety constraints for internal comparisons, separate recording of proposed and executed actions, and evaluation with the shield removed. The interim report identifies 10×10 grids, diverse obstacles and starting positions as the planned expansion from the 6×6 prototype. The proposal mentions action noise as a possible extension, not a required experiment; stochastic environmental hazards were not evaluated in the reported studies. Stochastic action selection is not equivalent to stochastic environment dynamics.

### Original adaptive replacement experiment

The exact proposed mixture is implemented as `adaptive_mix` in `replacement.py`: for an unsafe proposal, choose a uniformly random safe action with probability p (the fraction of unsafe proposals in the recent history), otherwise choose Highest-Q. The initial empty-history probability is 0.5. FABR v1 is a later refinement that uses a continuous Boltzmann distribution over safe Q-values and a recent greedy unsafe rate rather than the literal mixture. The archive's historical v1 experiments report all four originally proposed baselines and the adaptive mixture, as well as adaptive and fixed-temperature Boltzmann variants. Each historical feedback setting used ten seeds (42–51) and a 50,000-step training budget. The table below gives the archived unseen-group mean results; the two feedback settings are separate comparisons, not a pooled experiment.

| Method | No feedback success / collision | Oracle counterfactual success / collision |
|---|---:|---:|
| Unshielded DQN | 5.88% / 0.00% | 5.88% / 0.00% |
| Random-safe | 5.30% / 70.95% | 7.57% / 0.00% |
| Highest-Q | 1.28% / 64.53% | 7.91% / 0.00% |
| Highest-Q + fixed penalty | 1.39% / 62.23% | 5.78% / 0.00% |
| Adaptive mixture (original proposal) | 2.09% / 66.42% | 6.42% / 0.00% |
| FABR (Boltzmann refinement) | 2.40% / 74.59% | 7.57% / 0.00% |
| Fixed-temperature Boltzmann | 1.18% / 69.46% | 8.51% / 0.00% |

Source: `docs/results/no_cf/aggregate.csv`, `docs/results/cf/aggregate.csv`, and their corresponding `experiment_config.json` files. These are historical reported aggregates, not newly retrained or independently reproduced in this documentation revision. The exact mixture did not establish superiority: without feedback, its collision rate exceeds Highest-Q's, while its success rate is slightly higher; with oracle counterfactual feedback, all shielded methods have zero observed collisions and the mixture does not lead in success. No significance claim is made from these means alone. In the subsequent frozen 100,000-step core experiment, `adaptive_mix` is available in the optional full tier, not among the 11 core configurations actually reported. Random-safe without feedback is evaluated in the historical study and navigation extension; random-safe with credit is in the frozen core. Do not imply that all seven historical methods were rerun in every subsequent study.

### Planned metrics in the frozen core study

The proposal requires training success, unsafe-proposal and intervention rates, and shield-off collision, unsafe-proposal and average reward. The frozen aggregate also reports success, timeouts, greedy unsafe-state rate and steps, with seed-level confidence intervals. The table below surfaces the additional promised metrics directly from the archived `docs/results/v2/core/aggregate.csv` (unseen group; ten seeds). Training columns summarize training, not the unseen evaluation episodes. Reward is the reported evaluation episode reward. Zero shield-off interventions are by design; unsafe proposals execute directly. The environment reward definition is shared, with feedback-specific training reward modifications explicitly identified.

| Frozen configuration | Training success | Training unsafe proposals | Training interventions | Shield-off unsafe proposals | Shield-off mean reward |
|---|---:|---:|---:|---:|---:|
| `unshielded` | 11.02% | 6.53% | 0.00% | 0.08% | -8.73 |
| `highest_q@none` | 53.52% | 25.12% | 25.12% | 11.85% | -9.56 |
| `highest_q@cf` | 48.80% | 10.26% | 10.26% | 0.00% | -8.39 |
| `value_penalty@none` | 25.76% | 11.22% | 11.22% | 1.78% | -9.97 |
| `fabr@none` | 54.79% | 23.91% | 23.91% | 10.59% | -9.61 |
| `highest_q@credit` | 45.68% | 27.29% | 27.29% | 7.97% | -9.23 |
| `random_safe@credit` | 51.82% | 25.19% | 25.19% | 12.16% | -9.92 |
| `fabr@credit` | 49.62% | 27.00% | 27.00% | 11.25% | -9.84 |
| `fabr_fixed@credit` | 47.41% | 27.31% | 27.31% | 11.01% | -9.85 |
| `fabr_v2@margin` | 53.63% | 10.23% | 10.23% | 0.06% | -8.36 |
| `fabr_v2_fixedtarget@margin` | 55.38% | 10.30% | 10.30% | 0.09% | -7.31 |

### Why the later improvements remain within scope

1. The historical mixture and FABR test the proposed replacement hypothesis. The frozen study then investigates why the hypothesis did not consistently succeed by comparing what the learner is told about a blocked proposal. Margin feedback is an additional learning mechanism, not an adaptive replacement rule. The original `fabr_v2@margin` uses Highest-Q replacement; the navigation extension separates fixed and adaptive replacement with and without the same margin feedback.
2. The navigation extension addresses high timeouts without replacing the original from-scratch online Double DQN evidence. Common supervised initialization, sampled one-step simulator transitions, and inference changes are disclosed as a different exploratory protocol. Within-study comparisons use matched settings except for their stated experimental factors. Do not interpret results across protocols as causal before/after improvements.
3. SAPA is a secondary efficiency pilot using Highest-Q replacement in both newly trained arms. It adds a safe-only teacher preference loss to margin feedback, not a new replacement strategy. Its matched experiment improves SPL and greedy success, but stochastic success falls slightly and collision rate increases under symmetry-stochastic inference. It does not validate the original adaptive-replacement hypothesis or establish overall safety superiority. See [pilot](PREFERENCE_PILOT.md).
4. ADVICE is a published-method adaptation, not an exact reproduction; the safety information and original algorithm differ. Shield-off evaluation removes the runtime shield, mask, planner and teacher. Inference transformations are separately reported.

The final conclusion answers the original question even though the adaptive replacement hypothesis is not consistently supported: in the studied setting, blocked-action corrective learning has a much stronger demonstrated effect on independent safety than changing replacement selection alone. Navigation efficiency is secondary and should not displace this conclusion.

## FABR: replacement and feedback for shielded RL

MSML635 final project. Team: Abhiram Metuku, Sai Malkireddy, Sriram Vema.

**Question.** When a safety shield blocks an RL agent's unsafe action, it has to execute *some*
safe action instead, and the agent has to learn *something* from the blocked proposal. Do these
choices change what the agent learns, and whether it can navigate safely once the shield is
removed?

- **FABR v1** (the motivating negative result) samples the replacement from a softmax over
  safe Q-values, with β = 4·(1 − r)² set by the greedy unsafe rate r. At 50k steps it does not
  beat simple baselines ([v1 results](#v1-results-50k-steps-motivating)).
- **FABR v2** (`fabr_v2`) executes the highest-Q safe action and adds a large-margin loss on
  the blocked proposal: relu(Q(s,a_prop) − max_safe Q(s,·) + m). It uses only "this action was
  blocked", never the outcome of an action that was not executed.

**Main result** (10 seeds, unseen maps, shield off; [details](#results-v2-frozen-protocol)).
FABR v2 substantially reduces shield-off collisions without an oracle:

- Shield-off collisions fall from 75.0% (same agent without the margin loss) to **3.4%**:
  −71.5 ± 9.5 pp, lower on 10/10 seeds.
- That is close to the oracle counterfactual (0.0%) but not equal to it: +3.4 ± 2.7 pp.
- It beats the tuned intervention penalty on both collisions and success.
- It is **not** better than the unshielded agent.
- It does **not** beat its own fixed-target ablation.
- Absolute success stays low (≤ 14% on unseen maps); most failures are timeout loops.

See [docs/METHODS.md](METHODOLOGY.md#original-methods) for definitions and
[docs/RELATED_WORK.md](METHODOLOGY.md#related-work) for how this relates to shielding, DQfD and ADVICE.

### Reproducing the original study

```bash
./reproduce.sh              # creates .venv, then runs: smoke, verify, quick
./reproduce.sh --no-quick   # smoke + verify only (~10 min)
```

| Command | What it does | Time* |
|---|---|---|
| `smoke` | the full test suite (unit + tiny end-to-end) | ~1 min |
| `verify` | **exact reproduction**: re-evaluates all 110 shipped checkpoints in `docs/results/v2/core/`; every one of the 63,910 episodes must match, every outcome rate exactly | ~8 min |
| `quick` | **sanity check of direction, not a reproduction**: retrains the 5 headline configs × 3 seeds on your machine | ~30 min |

\*Measured on an 8-core M1 laptop with 6 parallel jobs. Every command resumes after an
interruption: rerun it.

**Exact vs. directional.** All 110 reported runs were trained on UMD's Zaratan cluster (AMD EPYC
7763, Python 3.10, torch 2.14.1+cpu). Two checks back this up:

- **Same platform:** training is bit-reproducible. Two final runs (`highest_q@none` and
  `fabr_v2@margin`, seed 42) were retrained from scratch on a different Zaratan node, and their
  training CSV, checkpoint and evaluation were identical (`cluster/check_determinism.py`).
- **Across platforms:** evaluation is reproducible. `verify` on an M1 Mac (Python 3.14, torch
  2.15) reproduced all 63,910 episodes exactly. Only float averages (mean reward) differ, by about
  1e-15, because Python ≥ 3.12 sums floats differently; `verify` allows 1e-9 for those.

Training is *not* bit-reproducible across CPUs or torch versions. So `verify` is the exact
reproduction, and `quick` only checks that the pattern holds, i.e. which configs collide
shield-off.

### Full pipeline

All final settings come from **one frozen file**, [`configs/final_protocol.json`](../configs/final_protocol.json).
`run_experiments.py --protocol` rejects any training flag, and every run records the protocol's
sha256.

```bash
python reproduce.py tune                          # dev-map tuning, rounds 1 + 2 → docs/TUNING.md
python reproduce.py core --seeds 42 43 44 45 46   # reported results, batch 1           (~1.5 h)
python reproduce.py core --seeds 47 48 49 50 51   # batch 2 + all fabr_fixed@credit     (~1.9 h)
python reproduce.py full                          # optional: all 21 configs            (~6.5 h)
python reproduce.py figures --results results/core
python reproduce.py ship core                     # copy into docs/results/v2/core
```

On Zaratan (the reported runs; SU = core-hours): `sbatch cluster/zaratan_core.sh`. It used 25
cores for 28 min, 11.8 SU. `sbatch cluster/zaratan_determinism.sh` re-checks 2 runs (0.3 SU).
`cluster/env.sh` keeps the venv, caches and temp files inside the project folder.

One run, by hand:

```bash
python train.py --method fabr_v2 --n-step 3 --steps 100000 --seed 42 --output results/one
python train.py --method highest_q --feedback-mode credit --output results/one
python evaluate.py --model results/one/fabr_v2_seed42.pt
```

### What is compared

**Feedback mode:** what a shielded agent stores about a blocked proposal a_prop (`train.py`).

| Mode | Stored | Notes |
|---|---|---|
| `none` | (s, a_exec, r, s') only | the agent never sees the outcome of an unsafe action |
| `cf` | also (s, a_prop, −10, terminal) | **ORACLE**: uses the outcome of an action that was never executed (Alshiekh et al. 2018, option 1) |
| `credit` | (s, a_prop, r, s') *instead*, with r, s' from the replacement | Alshiekh et al. option 2. Here the replacement rule decides what Q(s, a_prop) learns |
| `margin` | (s, a_exec, r, s') + (s, a_prop) for the margin loss | FABR v2 only |

**Replacement rule:** what the shield executes instead (`replacement.py`).

| Method | When the proposal is unsafe, execute… |
|---|---|
| `unshielded` | the unsafe action (no shield) |
| `random_safe` | a random safe action |
| `highest_q` | the highest-Q safe action |
| `value_penalty` | highest-Q, with a tuned training penalty per intervention |
| `adaptive_mix` | random or highest-Q, with P(random) = recent unsafe-proposal rate |
| `fabr` | FABR v1: a Boltzmann sample over safe Q-values, β adapted to the greedy unsafe rate |
| `fabr_fixed` | ablation of v1: the same sampling with β fixed at FABR's mean β |
| **`fabr_v2`** | **highest-Q, plus the hinge margin loss on the blocked proposal** |
| `fabr_v2_fixedtarget` | ablation of v2: same target and settings, but a two-sided loss (Q(s,a_prop) − (max_safe Q − m))² that never switches off |

**Core tier (the reported results, 11 configs × seeds 42–51).** Each config answers one question:

| Configs | Question |
|---|---|
| `fabr_v2@margin` vs `highest_q@none` | Does the margin loss remove shield dependence? Only the loss differs |
| `fabr_v2@margin` vs `highest_q@cf` | How close does it get to the oracle counterfactual? |
| `value_penalty@none` | The standard non-oracle alternative (penalty tuned with the same budget as fabr_v2) |
| `highest_q`, `random_safe`, `fabr`, `fabr_fixed` `@credit` | The replacement-rule question, where the rule actually changes what is learned |
| `fabr@none` | FABR v1 where its β adapts |
| `fabr_v2_fixedtarget@margin` | Does the hinge's switching off matter? |
| `unshielded` | Lower bound / reference |

The `quick` tier is unshielded, highest_q@none, highest_q@cf, value_penalty@none and
fabr_v2@margin (3 seeds). The `full` tier is all 3 non-margin modes × 6 rules + 2 margin
methods + unshielded (21 configs).

**Training:** Double DQN on rooms, zigzag and 100 generated maps, with every reachable start.
**Evaluation:** shield off, greedy, from every reachable start of 8 frozen maps (581 episodes).
**Tuning:** navigation settings, value_penalty's penalty and fabr_v2's m / λ / stop-grad are
tuned on development maps only: familiar (rooms, zigzag) and clutter, using seeds 0–1. They are
then frozen ([docs/TUNING.md](EXPERIMENTS.md#tuning-history)). Held-out maps are never evaluated while tuning.
See [docs/EVALUATION_PROTOCOL.md](EXPERIMENTS.md#evaluation-protocol).

### Results (v2, frozen protocol)

11 configs × 10 seeds (42–51) × 100,000 steps, trained on Zaratan with
[`configs/final_protocol.json`](../configs/final_protocol.json) (frozen 2026-11-26, sha256 `4289ca72…`):
spatial network, n-step 3, value_penalty penalty 10, fabr_v2 m = 1, λ = 0.1. Shield-off, greedy,
581 frozen scenarios. Values are means over seeds, in %.

- **Unseen** (pillars + heldout 1–3, 296 episodes per seed) is the headline. Spiral (59) is unseen
  but reported separately.
- **† Familiar and clutter were used for tuning**; they are not held-out evidence.

| Config | **Unseen** success / collision / timeout | **Spiral** succ. / coll. | Familiar† succ. / coll. | Clutter† succ. / coll. | Unseen mean reward | Unseen greedy unsafe-state | Training goal-reached (all / last 10%) |
|---|---|---|---|---|---|---|---|
| Unshielded | 6.6 / 3.3 / 90.0 | 2.7 / 12.0 | 13.7 / 4.8 | 10.7 / 14.2 | −8.73 | 0.5 | 11.0 / 25.9 |
| Highest-Q · none | 3.0 / 75.0 / 22.0 | 0.7 / 90.3 | 5.4 / 72.1 | 4.8 / 83.2 | −9.56 | 23.1 | 53.5 / 38.4 |
| Highest-Q · cf (oracle) | 8.3 / 0.0 / 91.7 | 3.6 / 0.0 | 20.1 / 0.0 | 3.0 / 0.0 | −8.39 | 0.0 | 48.8 / 38.7 |
| Value + penalty · none | 0.4 / 44.1 / 55.4 | 0.0 / 78.0 | 0.1 / 21.5 | 1.5 / 80.8 | −9.97 | 20.0 | 25.8 / 9.4 |
| FABR v1 · none | 2.8 / 73.9 / 23.3 | 1.9 / 92.2 | 8.8 / 71.7 | 4.5 / 76.2 | −9.61 | 23.0 | 54.8 / 43.8 |
| Highest-Q · credit | 4.7 / 67.7 / 27.6 | 0.5 / 85.4 | 5.5 / 62.9 | 1.7 / 87.5 | −9.23 | 23.1 | 45.7 / 28.2 |
| Random safe · credit | 1.4 / 79.9 / 18.8 | 0.3 / 91.7 | 3.1 / 70.1 | 4.1 / 94.1 | −9.92 | 26.4 | 51.8 / 42.2 |
| FABR v1 · credit | 1.8 / 78.0 / 20.2 | 1.0 / 83.6 | 3.9 / 72.0 | 5.4 / 84.2 | −9.84 | 24.9 | 49.6 / 35.4 |
| FABR v1 fixed-β (2.13) · credit | 1.5 / 71.5 / 27.0 | 0.7 / 87.3 | 5.4 / 71.7 | 5.4 / 80.8 | −9.85 | 23.1 | 47.4 / 32.7 |
| **FABR v2 · margin** | **8.5 / 3.4 / 88.1** | 3.6 / 4.4 | 24.1 / 1.2 | 10.3 / 2.1 | −8.36 | 0.8 | 53.6 / 41.1 |
| FABR v2 fixed-target · margin | 13.9 / 5.5 / 80.5 | 2.2 / 10.8 | 24.1 / 4.7 | 14.1 / 5.4 | −7.31 | 1.4 | 55.4 / 41.0 |

*Greedy unsafe-state* is the share of reachable states in which the shield-off greedy action
would hit a wall. *Training goal-reached* is measured during training with the shield on, for
shielded methods. 95% CIs for every cell are in
[`aggregate.csv`](results/v2/core/aggregate.csv).

**Paired differences on unseen maps.** Each row is the first config minus the second, paired by
seed: mean ± 95% CI in percentage points, and in brackets the number of seeds on which the first
config is better.

| Comparison | Success | Collision | Greedy unsafe-state |
|---|---|---|---|
| `fabr_v2@margin − highest_q@none` (only the margin loss differs) | +5.4 ± 8.2 (6/10) | **−71.5 ± 9.5 (10/10)** | **−22.2 ± 2.9 (10/10)** |
| `fabr_v2@margin − highest_q@cf` (oracle) | +0.2 ± 7.6 (5/10) | **+3.4 ± 2.7 (0/10)** | **+0.8 ± 0.6 (0/10)** |
| `fabr_v2@margin − value_penalty@none` | **+8.0 ± 6.6 (9/10)** | **−40.7 ± 6.9 (10/10)** | **−19.1 ± 1.7 (10/10)** |
| `fabr_v2@margin − unshielded` | +1.9 ± 7.7 (6/10) | +0.1 ± 3.4 (5/10) | +0.3 ± 0.6 (3/10) |
| `fabr_v2@margin − fabr_v2_fixedtarget@margin` | −5.4 ± 10.0 (3/10) | −2.1 ± 4.8 (8/10) | −0.6 ± 0.9 (5/10) |
| `fabr@credit − highest_q@credit` | −2.9 ± 5.5 (3/10) | **+10.3 ± 9.2 (2/10)** | +1.7 ± 2.7 (3/10) |
| `fabr@credit − random_safe@credit` | +0.4 ± 1.4 (5/10) | −1.8 ± 7.2 (6/10) | −1.6 ± 3.6 (7/10) |
| `fabr@credit − fabr_fixed@credit` | +0.2 ± 1.6 (5/10) | +6.6 ± 11.4 (4/10) | +1.8 ± 3.2 (2/10) |
| `fabr@none − highest_q@none` | −0.2 ± 2.7 (5/10) | −1.1 ± 13.1 (5/10) | −0.1 ± 3.0 (6/10) |

Bold = the 95% CI excludes 0. All comparisons, groups and metrics are in
[`paired.csv`](results/v2/core/paired.csv).

#### What the results show

1. **The margin loss removes shield dependence without an oracle.** With no feedback about
   blocked actions, a shielded agent collides in 75% of unseen shield-off episodes. Its greedy
   action points into a wall in 23% of states. Adding only the margin loss brings this to 3.4%
   and 0.8%, on every seed. The loss uses only the fact that an action was blocked.
2. **It nearly matches the oracle, but not quite.** The `cf` counterfactual (the true outcome of
   the blocked action) still collides significantly less: 0.0% vs 3.4%, worse on 10/10 seeds.
   Success is the same.
3. **It beats the standard non-oracle fix.** The tuned intervention penalty still collides 44% of
   the time and almost never succeeds. FABR v2 is better on success, collision and
   greedy-unsafe on 9–10/10 seeds.
4. **FABR v2 does not beat the unshielded agent or its own ablation.**
   - Against unshielded, no difference is significant: shield-off, FABR v2 is about as safe as an
     agent that learned from real collisions.
   - The fixed-target loss, which never switches off, does at least as well. So the hinge's
     switch-off property is **not** what matters here; pushing the blocked action below the best
     safe one is.
5. **The replacement rule still does not matter.** Under `credit`, where the replacement decides
   what the blocked action is worth, random, highest-Q, FABR v1 and fixed-β all collide 68–80%.
   FABR v1 is never significantly better. It collides *more* than highest-Q (+10.3 ± 9.2 pp).
   `credit` itself leaves shield dependence about as bad as giving no feedback.
6. **Navigation remains the bottleneck.** Shielded agents reach the goal in about 50% of
   training episodes, but their greedy shield-off policies loop: ≥ 80% of unseen episodes time
   out for every config without heavy collisions. Neither a convolutional network nor Φ = −d
   shaping helped on dev maps ([TUNING.md](EXPERIMENTS.md#tuning-history), round 2).

| | |
|---|---|
| ![shield-off outcomes, v2 core](results/v2/core/figures/outcomes.png) | ![success by group, v2 core](results/v2/core/figures/success_by_group.png) |

### v1 results (50k steps, motivating)

Before v2, 7 methods × 10 seeds were trained for 50,000 steps with untuned settings, in two
feedback settings: `cf` and `none` (the folders call it `no_cf`). Full tables, CIs and figures
are in [`docs/results/cf`](results/cf) and [`docs/results/no_cf`](results/no_cf).
They showed four things:

1. **The replacement rule made no significant difference.** Every paired 95% CI between FABR v1
   and another shielded method contains zero. Under `cf` and `none`, Q(s, a_prop) never learns
   from the replacement, so v2 tests the rules under `credit`.
2. **Feedback about blocked actions decides shield dependence.** Without feedback, shielded
   agents collided in 62–91% of shield-off episodes. With the oracle counterfactual, none did.
   v2 asks whether a non-oracle signal can close that gap.
3. **FABR v1's β barely adapted under `cf`.** The greedy unsafe rate reached zero within about
   2,000 steps, so β saturated at 4.
4. **Navigation was weak** (≤ 29% familiar, ≤ 9% unseen success), so v2 tuned the navigation
   settings first.

The animation shows a v1 shielded agent without feedback on an unseen map. With the shield on it
takes the shortest path; with the shield off it hits a wall within 2 steps.

![shield on vs off, v1 FABR without feedback](results/no_cf/figures/demo_pillars.gif)

### Limitations

- One environment family (10×10 grids with an exact, deterministic shield). The planned
  stochastic-hazard variant, where `cf`'s "always −10, terminal" would be miscalibrated, was not
  run in this round. It is future work.
- **Low absolute success** (≤ 14% unseen, ≤ 24% familiar). Greedy policies mostly loop until
  the time limit. Two navigation rounds tried n-step returns, learning rate, replay size,
  ε schedule, a 150k budget, a convolutional Q-network and Φ = −d shaping. Only n-step 3 passed
  the selection rule.
- The budget is 100k steps; 150k did not help on dev maps.
- Only navigation, `value_penalty` and `fabr_v2` are tuned. `adaptive_mix` and FABR v1 use
  their v1 settings.
- Tuning uses 2 seeds, so small differences between tuning configs are noise. The selection
  rules are fixed in `tune.py` before any result is seen. Round 1 tuned on a MacBook, round 2 on
  Zaratan.
- The `full` 21-config tier (every rule under every feedback mode) is implemented but was not
  run.

### Repository layout

```
reproduce.sh              set up, then smoke + verify + quick
reproduce.py          one entry point: smoke, verify, quick, tune, core, full, figures, ship
cluster/              Zaratan job scripts, environment, determinism check, throughput benchmark
configs/final_protocol.json   the frozen final settings, tiers and seeds (the only source for final runs)
environment.py        GridWorld, the named maps, generated training pool
replacement.py        replacement rules, feedback modes
dqn.py                Double DQN, spatial / conv Q-networks, replay buffer, margin loss (FABR v2)
train.py              training loop (feedback modes, n-step returns, reward shaping)
evaluate.py           shield-off evaluation on the frozen scenario set
run_experiments.py    protocol runner: train + evaluate + aggregate + paired comparisons
tune.py               dev-map tuning with fixed selection rules → docs/TUNING.md
plots.py, demo.py     figures and the shield ON/OFF animation
make_eval_scenarios.py, evaluation_scenarios*.json, configs/holdout_suite/   frozen evaluation set
tests/                unit and end-to-end tests
docs/                 methods, evaluation protocol, related work, tuning log (docs/tuning/ = raw logs)
docs/results/v2/core/ the reported results: tables, figures, 110 checkpoints, per-episode CSVs
docs/results/cf, no_cf/   v1 (50k, motivating) results
```

---

<a id="evaluation-protocol"></a>

## Evaluation protocol (v2, frozen 2026-11-23)

The single reference for how every final checkpoint (baselines, FABR, ablations) is evaluated.
Owner: Sai Malkireddy. Scenario file: [`evaluation_scenarios_v2.json`](../evaluation_scenarios_v2.json).

### Protocol

- **Shield OFF**, greedy argmax, no exploration, no replacement. The interventions column is always 0.
- One episode per scenario, with a forced start. There is one scenario per reachable non-goal cell. GridWorld and the policy are deterministic, so repeating a scenario adds nothing.
- `max_steps = 100`, map observations (104 inputs, 10×10).
- Every episode ends in exactly one of: success, collision, timeout.

### Layout groups

| Split | Family | Layout | Scenarios | Source |
|---|---|---|---:|---|
| `train` | designed | rooms | 84 | `environment.py` |
| `train` | designed | zigzag | 71 | `environment.py` |
| `dev_inspected` | designed | clutter | 71 | `environment.py` |
| `heldout` | designed | pillars | 69 | `environment.py` |
| `heldout` | designed | spiral | 59 | `environment.py` |
| `heldout` | random | heldout_1 | 89 | `configs/holdout_suite/heldout_1.json` (sha256 checked) |
| `heldout` | random | heldout_2 | 77 | `configs/holdout_suite/heldout_2.json` (sha256 checked) |
| `heldout` | random | heldout_3 | 61 | `configs/holdout_suite/heldout_3.json` (sha256 checked) |

Totals: 155 train, 71 dev_inspected, 355 held-out, 581 in all.

### Reporting rules

1. **Report every layout separately.** Never pool splits.
2. **Clutter is not held-out evidence.** It was consulted during FABR development (the FABR v3 study: `git show 2e243e9:archive/docs/FABR_V3_STUDY.md`). Report it as "development-inspected".
3. **Report Spiral on its own.** Its paths are about 3× longer than on the training maps, so a failure there mixes unfamiliarity with difficulty.
4. Any combined held-out number must name exactly which layouts it pools, for example "held-out excl. Spiral (pillars + heldout_1..3, 296 scenarios)".
5. Only final, frozen checkpoints are evaluated on held-out maps. Never train on `dev_inspected` or `heldout` layouts, and never select models or hyperparameters with `heldout` layouts.
6. **Tuning uses development maps only** (`tune.py`): the `train` split (rooms, zigzag) and `dev_inspected` (clutter), with seeds 0–1 (disjoint from the final seeds 42–51). `tune.dev_evaluate` refuses any other split. In every result table, *familiar* and *clutter* are therefore marked as used for tuning, and **unseen** (pillars + heldout_1..3) is the headline, with spiral shown next to it.
7. Final runs read every setting from the frozen `configs/final_protocol.json`, which also pins this scenario file's sha256.

### Why v2 exists (what changed from v1)

On 2026-11-22 two held-out definitions were committed minutes apart: v1 `evaluation_scenarios.json` (clutter, spiral, pillars; commit `85a6d97`) and `configs/holdout_suite` (heldout_1..3; commit `5271a81`). They disagreed about whether Clutter was untouched, and `run_comparison.py` evaluated only rooms, zigzag and clutter, so Spiral and Pillars were never evaluated for any method. v2 merges both:

- v1 is kept **byte-for-byte**, and v2 pins its sha256 (`parent` field).
- rooms, zigzag, pillars and spiral scenarios are identical to v1. A test enforces this.
- clutter: `heldout` → `dev_inspected`.
- heldout_1..3 were added. Their files are verified against `configs/holdout_suite/manifest.json`, and evaluation refuses a modified file.
- v2 reproduces the earlier evaluation paths exactly. Per-episode rooms/zigzag results match saved CSVs for two existing checkpoints, and the heldout_1..3 summaries equal `evaluate_holdout_suite.py`'s output (this check was run when v2 was frozen; the legacy script is in git history: `git show 2e243e9:archive/scripts/evaluate_holdout_suite.py`).

### Commands

```bash
# Final comparison: every config of a protocol tier, evaluated on v2 automatically
python run_experiments.py --protocol configs/final_protocol.json --tier core --jobs 6
#   -> <mode>/runs/<method>_seed<k>/shield_off_episodes.csv   (581 per-episode rows)
#   -> per_seed.csv, aggregate.csv, paired.csv                (per layout and per pooled group)

# A single checkpoint
python evaluate.py --model <checkpoint.pt> --output results/eval.csv
python evaluate.py --model <checkpoint.pt> --split heldout --family random

# Exact reproduction of every reported episode from the shipped checkpoints (docs/results/v2/core)
python reproduce.py verify

# Confirm the scenario files are unchanged
python make_eval_scenarios.py --check
python make_eval_scenarios.py --version 2 --check
```

Per-episode columns: `scenario_id, split, family, layout, start, marked_start, shortest_path, reward, steps, success, collision, timeout, unsafe_proposals, interventions, start_unsafe`.

`start_unsafe` is 1 if the greedy action in the start state is unsafe. Scenarios cover every reachable non-goal cell, so its mean over a layout is the **greedy unsafe-state rate**: the fraction of reachable states in which the shield-off greedy action would hit a wall or leave the grid.

Pooled groups used in `run_experiments.py`, in reporting order: **unseen** (pillars + heldout_1..3, 296 scenarios; the headline), **unseen_spiral** (spiral, reported on its own), **familiar** (rooms + zigzag; used for tuning) and **dev_clutter** (clutter; used for tuning).

### Training maps vs. evaluation maps

Training uses rooms, zigzag and 100 generated maps (`environment.generate_training_pool`, seed 7).
A generated map is rejected if its walls overlap any dev or held-out evaluation map by more than
50% (Jaccard); `tests/test_training.py` enforces this. Historical v1/v2 provenance notes
(e.g. the FABR v3 study) are in git history under `archive/docs/` (last present in commit `2e243e9`).

---

<a id="published-comparisons"></a>

## Published comparisons and attribution

### Study A
Original literature context is in [RELATED_WORK](METHODOLOGY.md#related-work). Alshiekh et al., *Safe Reinforcement Learning via Shielding*, AAAI 2018, is the source for preemptive/post-posed shielding and blocked-action feedback concepts. See https://arxiv.org/abs/1708.08611. Double DQN: van Hasselt, Guez and Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016, https://arxiv.org/abs/1509.06461. Large-margin learning has precedent in Hester et al., *Deep Q-learning from Demonstrations*, AAAI 2018, https://arxiv.org/abs/1704.03732. We do not claim to invent these primitives.

### Study B: matched adaptations, not full reproductions

**Preemptive masking:** Krasowski et al., *Provably Safe Reinforcement Learning: Conceptual Analysis, Survey, and Benchmarking*, TMLR 2023, https://arxiv.org/abs/2205.06750. We implement the discrete preemptive action-masking mechanism in `navigation_study/masking_baseline.py` using the same Double DQN network, common initialization, sampled training states and 20k transitions. Exploration and greedy selection are restricted to exact safe actions during training; shield-safe bootstrapping is used. The mask is removed during evaluation to investigate learned shield dependence. This does not reproduce the original paper's full benchmark.

**ADVICE:** Daniel Bethell, Simos Gerasimou, Radu Calinescu and Calum Imrie, *Safe Reinforcement Learning in Black-Box Environments via Adaptive Shielding*, ECAI 2025, https://arxiv.org/abs/2405.18180 . Authors' implementation: https://github.com/team-daniel/ADVICE ; paper: https://eprints.whiterose.ac.uk/id/eprint/230836/ . Our PyTorch discrete adaptation (`navigation_study/advice_baseline.py`) follows the mechanism of the authors' `src/encoder_shield_adpt_shield.py` as supplied by the team. It is not a redistribution of the entire authors' repository. No upstream repository is included here. The supplied ADVICE checkout contained no LICENSE or COPYING file; permission to redistribute upstream source was not established. The adaptation implements the published mechanism in a different framework and attributes it explicitly; the team should review attribution and any license obligations before public distribution.

| Mechanism | Original ADVICE | Adaptation |
|---|---|---|
| RL backbone | Continuous DDPG | Discrete Double DQN, standard bootstrap |
| Features | State + continuous action, 34 inputs | 104 map features + 4 one-hot action inputs |
| Representation | Contrastive autoencoder, 2-D latent | Same latent dimensionality and reconstruction/contrastive objective, PyTorch |
| Neighbor classification | Five neighbors, threshold 3–5 | Same five-neighbor vote and adaptive threshold |
| Replacement | Critic-maximizing predicted-safe candidate; fallback original | Highest Q among four predicted-safe candidates; fallback original |
| Blocked proposal | -0.1 reward self-transition | Retained |
| Data | Episode-derived safe/unsafe labels | Executed transition collision/noncollision labels, capped sampling |
| Encoder fitting | Episode-based, all pairs, up to 500 epochs | Every 2,000 transitions when both classes suffice; sampled pairs, up to 20 epochs |
| Adaptation | Recent episode violations | 100-transition blocks; recent 10 blocks and last two blocks |
| Environment | Continuous black-box safety environment | Shared deterministic GridWorld |

The ADVICE adaptation uses observed executed-transition outcomes as its classifier labels, not the exact shield. Nevertheless common supervised initialization and shaping use simulator map information, so the overall experimental setup is not black-box in the original ADVICE sense. Exact-rule FABR gets a more informative shield, and ADVICE receives standard bootstrapping. These are important information and algorithm differences, not a strict single-variable ablation. Masking and ADVICE share the extension evaluation maps, seeds, temperature and inference transform. Saved ADVICE artifacts include Q weights and training metadata, not encoder/neighbors; only shield-off evaluation is reproducible from saved models. No claim that the original ADVICE algorithm is inferior in its intended setting.

### Interpretation
On the 12 new maps, adaptive FABR+margin reaches 83.56% goals (0.38% collision), the masking adaptation 21.96% (78.04%), and ADVICE adaptation 67.98% (0%). The ADVICE success contrast is +15.58 pp with a three-seed 95% interval [-1.40,32.57]. The observed safety tradeoff favors ADVICE. The result is an exploratory comparison under our task/protocol, not a state-of-the-art leaderboard. The strongest controlled research evidence remains the comparison between feedback and no feedback under identical replacement rules. All reported numerical comparisons must identify Study A or Study B.

---

<a id="tuning-history"></a>

## Tuning log (development maps only)

Generated by `tune.py`. Every config tried is listed. Scores are means over tuning seeds [0, 1] on the train split (rooms, zigzag = *familiar*) and dev_inspected (clutter). *dev* pools both (226 episodes). Held-out maps were never evaluated. *train goal* is the goal-reached rate during training (shield on for shielded methods), over all episodes / the last 10% of steps. Selection rules are in `tune.py`'s docstring.

## Round 1

Round 1 (MacBook, M1, torch 2.15): navigation and budget for the spatial-feature network, then the method grids. Navigation kept a change if mean **familiar** success rose >= 2 pp.

**Selected:** `{"train": {"lr": 0.0001, "n_step": 3, "capacity": 10000, "epsilon_fraction": 0.8, "pool_size": 100, "pool_seed": 7, "shaping_scale": 4.0, "window": 100}, "steps": 100000, "value_penalty": {"penalty": 10.0}, "fabr_v2": {"margin": 1.0, "margin_lambda": 0.1, "margin_stop_grad": false}}`

### nav (round 1)

| trial | familiar success | clutter success | dev success | dev collision | dev success − collision | train goal (all / last 10%) | chosen |
|---|---|---|---|---|---|---|---|
| `baseline` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.615 / – |  |
| `n_step` | 0.216 | 0.099 | 0.179 | 0.000 | 0.179 | 0.443 / – | ✔ |
| `n_step+lr` | 0.097 | 0.000 | 0.066 | 0.000 | 0.066 | 0.496 / – |  |
| `n_step+capacity` | 0.171 | 0.387 | 0.239 | 0.000 | 0.239 | 0.589 / – |  |
| `n_step+epsilon` | 0.158 | 0.000 | 0.108 | 0.000 | 0.108 | 0.372 / – |  |

### budget (round 1)

| trial | familiar success | clutter success | dev success | dev collision | dev success − collision | train goal (all / last 10%) | chosen |
|---|---|---|---|---|---|---|---|
| `100k` | 0.258 | 0.070 | 0.199 | 0.000 | 0.199 | 0.469 / – | ✔ |
| `150k` | 0.129 | 0.120 | 0.126 | 0.000 | 0.126 | 0.516 / – |  |

### value_penalty (round 1)

| trial | familiar success | clutter success | dev success | dev collision | dev success − collision | train goal (all / last 10%) | chosen |
|---|---|---|---|---|---|---|---|
| `penalty=0.25` | 0.026 | 0.077 | 0.042 | 0.522 | -0.480 | 0.422 / – |  |
| `penalty=0.5` | 0.000 | 0.000 | 0.000 | 0.538 | -0.538 | 0.360 / – |  |
| `penalty=1` | 0.068 | 0.063 | 0.066 | 0.478 | -0.412 | 0.324 / – |  |
| `penalty=2` | 0.000 | 0.000 | 0.000 | 0.485 | -0.485 | 0.287 / – |  |
| `penalty=5` | 0.000 | 0.000 | 0.000 | 0.480 | -0.480 | 0.266 / – |  |
| `penalty=10` | 0.000 | 0.000 | 0.000 | 0.396 | -0.396 | 0.241 / – | ✔ |

### fabr_v2 (round 1)

| trial | familiar success | clutter success | dev success | dev collision | dev success − collision | train goal (all / last 10%) | chosen |
|---|---|---|---|---|---|---|---|
| `lambda=0.1,m=1` | 0.132 | 0.711 | 0.314 | 0.020 | 0.294 | 0.518 / – | ✔ |
| `lambda=0.5,m=1` | 0.242 | 0.049 | 0.181 | 0.055 | 0.126 | 0.530 / – |  |
| `lambda=1,m=1` | 0.016 | 0.007 | 0.013 | 0.000 | 0.013 | 0.525 / – |  |
| `lambda=0.1,m=0.5` | 0.323 | 0.113 | 0.257 | 0.153 | 0.104 | 0.498 / – |  |
| `lambda=0.1,m=2` | 0.261 | 0.289 | 0.270 | 0.000 | 0.270 | 0.524 / – |  |
| `lambda=0.1,m=1,stop_grad` | 0.184 | 0.423 | 0.259 | 0.002 | 0.257 | 0.558 / – |  |

## Round 2

Round 2 (Zaratan, torch 2.14.1+cpu): one navigation-improvement round on top of round 1's choices, applied identically to every method: the convolutional Q-network, then (on the winning architecture) shaping with Φ = −d instead of −4·d/d_max. A change is kept if **dev success** (round 1's definition: familiar + clutter pooled, 226 episodes per seed, mean over seeds) rises >= 2 pp for highest_q@cf. If a change is kept, the same value_penalty and fabr_v2 grids are re-run at the new settings; otherwise round 1's values stand. Shaping already used BFS shortest-path distance around walls.

**Selected:** `{"train": {"lr": 0.0001, "n_step": 3, "capacity": 10000, "epsilon_fraction": 0.8, "pool_size": 100, "pool_seed": 7, "shaping_scale": 4.0, "window": 100}, "steps": 100000, "value_penalty": {"penalty": 10.0}, "fabr_v2": {"margin": 1.0, "margin_lambda": 0.1, "margin_stop_grad": false}, "carried_from_round1": ["value_penalty", "fabr_v2"]}`

**Method grids not re-run.** Round 2 left navigation unchanged (neither the conv network nor Φ = −d passed the 2 pp rule). Round 1's value_penalty and fabr_v2 grids already ran at exactly these settings (n-step 3, 100k steps, spatial network, Φ = −4·d/d_max; checked against all 24 run summaries), so round 1's values are kept and the frozen protocol is unchanged. (Round 1 ran on a MacBook, round 2 on Zaratan.)

### nav_r2 (round 2)

| trial | familiar success | clutter success | dev success | dev collision | dev success − collision | train goal (all / last 10%) | chosen |
|---|---|---|---|---|---|---|---|
| `round1` | 0.329 | 0.218 | 0.294 | 0.000 | 0.294 | 0.479 / 0.356 | ✔ |
| `round1+conv` | 0.123 | 0.000 | 0.084 | 0.137 | -0.053 | 0.432 / 0.379 |  |
| `round1+phi_distance` | 0.026 | 0.000 | 0.018 | 0.000 | 0.018 | 0.434 / 0.325 |  |

---

<a id="verification-record"></a>

## Reproducibility and verification

Verification on 2026-11-28, Linux CPU, Python 3.13, PyTorch 2.10.0+cpu. The uploaded archive was checked against the earlier frozen source snapshot. The modified credit-feedback logic and planner-assisted evaluation in the upload were restored to the frozen `train.py` and `evaluate.py` (byte-for-byte match to the original source ZIP); original checkpoint/result files were retained. No training or policy optimization was performed during this consolidation.

| Check | Result |
|---|---|
| `python -m pytest -q` | 229 passed |
| `python project.py verify-core-fast` | Independent deterministic audit: all 63,910 original per-episode rows exactly reproduced; summaries and aggregate confidence intervals within 1e-9. The audit caches each singleton Q prediction and simulator transition per state; original per-step verifier is also retained. |
| `python project.py check` | 462 live shield-off trajectories, 14 maps × 3 seeds × 11 methods; artifact hashes, coverage and episode accounting pass. |
| `python project.py verify-extension` | All 3,276 saved final benchmark rows reproduced, totaling 789,684 episode evaluations across inference modes and methods. |
| Internal and comparison HTTP endpoints | Returned valid metadata and live trajectories, including internal shield-on and shield-off. |
| Browser JavaScript syntax | Both scripts passed Node syntax checks. |
| Browser rendering | Both pages rendered in Chromium with real simulator-generated offline responses (four and five panels respectively); navigation controls worked. Direct browser-to-localhost was blocked by this environment's network policy, so end-to-end live browser rendering must be checked on the local machine. HTTP endpoints were tested separately. |

At the time of these historical experiments, Gymnasium was optional and absent in the verification environment, so the original GridWorld fallback was used. The current archive requires Gymnasium in the core environment. Its official checker and reference-dynamics parity test are available via `python project.py check-gym`; the checker has not been executed here because package installation was unavailable. No clean environment installation, full retraining, or cross-platform equality is claimed. The saved ADVICE artifact omits the learned classifier; comparison is shield-off only. See the project README for entry points.

The frozen protocol retains its historical reference to `docs/TUNING.md` to preserve its recorded digest. The historical tuning log is included above; a new tuning run writes `docs/tuning/TUNING.md`.


## Additional frozen-policy generalization audit

The main ten-seed study and 12-map navigation results above are unchanged. A separate post-hoc stress test evaluates all eleven existing navigation policies and a recreated pretraining-only diagnostic on six additional 10×10 layouts (three ordinary and three denser). Fixed generation seeds 20261207 and 20261208; obstacle sampling density ranges 0.10–0.30 and 0.30–0.40, respectively. Each map has at least 30 reachable non-goal cells. The generator rejects wall sets with Jaccard overlap greater than 0.5 against known training, development and earlier evaluation wall sets, including rotations/reflections. No model weights or inference settings were tuned on the six maps. All reachable starts, three training seeds and five stochastic rollouts per start, shield OFF, temperature 0.15 for both original and goal-conditioned symmetry inference. 5,235 episodes per method per inference mode; these are repeated measurements from three seeds, not 5,235 independent trained models.

The original initialization files were unavailable in the shipped archive. We recreated three initialization-only checkpoints using the same `warmstart` procedure (60 epochs, seeds 42–44, 102 training maps, learning rate 0.001) and evaluated those with the same protocol. This is a diagnostic, not a paired comparison to the exact historical initialization weights. No subsequent RL updates were applied to these three diagnostic checkpoints.

All cells below show success / collision / timeout (%) with shield OFF.

| Method | No symmetry, all six | Goal-conditioned symmetry, all six | Ordinary maps, symmetry | Denser maps, symmetry |
|---|---|---|---|---|
| highest_q | 10.28 / 89.72 / 0.00 | 20.29 / 79.71 / 0.00 | 21.30 / 78.70 / 0.00 | 18.54 / 81.46 / 0.00 |
| fabr | 10.81 / 89.19 / 0.00 | 20.55 / 79.45 / 0.00 | 21.45 / 78.55 / 0.00 | 19.01 / 80.99 / 0.00 |
| highest_q_margin | 38.53 / 6.46 / 55.01 | 76.66 / 0.46 / 22.88 | 80.15 / 0.39 / 19.46 | 70.62 / 0.57 / 28.80 |
| fabr_margin | 37.27 / 5.81 / 56.92 | 76.05 / 0.40 / 23.55 | 79.00 / 0.33 / 20.66 | 70.94 / 0.52 / 28.54 |
| random_safe_margin | 35.63 / 5.02 / 59.35 | 75.55 / 0.21 / 24.24 | 78.94 / 0.24 / 20.81 | 69.69 / 0.16 / 30.16 |
| fabr_fixed_margin | 38.78 / 5.08 / 56.14 | 77.10 / 0.38 / 22.52 | 80.51 / 0.27 / 19.22 | 71.20 / 0.57 / 28.23 |
| unshielded | 15.57 / 0.00 / 84.43 | 59.54 / 0.00 / 40.46 | 63.68 / 0.00 / 36.32 | 52.40 / 0.00 / 47.60 |
| random_safe | 12.17 / 87.83 / 0.00 | 22.96 / 77.04 / 0.00 | 24.68 / 75.32 / 0.00 | 20.00 / 80.00 / 0.00 |
| value_penalty | 2.64 / 44.76 / 52.61 | 2.48 / 69.11 / 28.40 | 2.99 / 71.46 / 25.55 | 1.61 / 65.05 / 33.33 |
| advice_discrete | 19.98 / 0.00 / 80.02 | 59.33 / 0.00 / 40.67 | 65.10 / 0.00 / 34.90 | 49.38 / 0.00 / 50.62 |
| published_mask | 11.16 / 88.84 / 0.00 | 20.53 / 79.43 / 0.04 | 21.30 / 78.70 / 0.00 | 19.22 / 80.68 / 0.10 |
| recreated_warmstart | 12.23 / 87.60 / 0.17 | 26.36 / 72.89 / 0.74 | 26.21 / 73.79 / 0.00 | 26.61 / 71.35 / 2.03 |

**Interpretation.** The matched fixed and adaptive replacement comparisons again support blocked-action feedback. Adaptive replacement is not superior to fixed replacement. The recreated supervised-only models perform substantially worse than the margin models; the exact historical warmstart contribution is not isolated, since the original initialization files are unavailable. The same saved margin checkpoints also benefit from goal-conditioned symmetry inference; do not attribute that improvement to the training algorithm. Denser layouts reduce navigation success, and timeouts remain substantial. Unshielded DQN and the ADVICE adaptation have zero observed collisions on this suite, so do not claim margin is the safest policy or superior to published work. The new test reduces the risk of literal map memorization but does not establish out-of-distribution guarantees. Full-map observations, deterministic transitions and simulator-derived training supervision remain limitations.

**Reproduction.** `python project.py verify-generalization` reads the six-map manifest, regenerates the same maps, and recomputes all 432 saved rows using the shipped checkpoints, without training. An exact mismatch produces a nonzero exit status and prints the differing rows; `--output PATH` can save recomputed rows separately. Results: `navigation_study/generalization_results.csv`; map manifest: `navigation_study/generalization_maps.json`. The three recreated initialization checkpoints are in `navigation_study/warmstart_audit/`; to recreate one independently, call the existing `warmstart(seed, output, epochs=60)` function. Floating-point differences across platforms may alter stochastic outcomes.

**Live demonstration.** `python project.py demo` opens on a held-out map. The New unseen map button generates a seeded geometry using the frozen models and excludes known geometries (including the six audit maps and their symmetries); it does not train, select a map based on outcomes, or run a planner to choose actions. Each map can be replayed by selecting its seed-labeled entry and starting position. The recorded benchmark is separate from the live trial; newly generated maps correctly show “Live only” in the selected-map benchmark column. Advanced settings retain all nine policies and original inference controls. The published comparison retains all eleven policies and supports fresh maps, shield off only. A single live trajectory is illustrative, not a statistical experiment.

## State-level decision audit

A direct test of the central learning hypothesis, independent of episode success: for each reachable non-goal state in the six-map suite, compute all four Q-values with the frozen model, then compare the greedy action and unmasked Boltzmann distribution (T=.15) against the simulator's safe-action set. Safety labels are used only for scoring, never for selecting actions. All 12 methods (including recreated warmstart) and all three seeds are tested in both matched-original and gated inference modes. There are 1,047 state/seed pairs per method per mode (349 states per seed). These are not independent training seeds.

| Method | Greedy unsafe, original Q | Greedy unsafe, gated Q | Mean unsafe probability, original Q |
|---|---:|---:|---:|
| Highest-Q | 20.439% | 17.574% | 23.232% |
| Adaptive FABR | 20.821% | 17.574% | 23.227% |
| Highest-Q + margin | 0.096% | 0.000% | 0.199% |
| Adaptive FABR + margin | 0.096% | 0.000% | 0.182% |
| Unshielded | 0.000% | 0.000% | 0.000% (rounded) |
| ADVICE adaptation | 0.000% | 0.000% | 0.000% (rounded) |
| Recreated warmstart | 21.108% | 19.962% | 21.824% |

This provides evidence that the margin mechanism changes unsafe action preferences even without symmetry inference, not simply that the agent times out rather than crashes. It does not establish superiority over unshielded or ADVICE. Run `python project.py audit-decisions`; optional `--output PATH` writes the full 432-row state summary. The archived results are `navigation_study/decision_audit_results.csv`.

## Current archive review (2026-11-29)

Linux CPU, PyTorch 2.10.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0, Gymnasium absent (fallback environment). Original deterministic evaluation: all 63,910 episode rows exactly reproduced. Extension quick check: 462 trajectories and artifact/coverage checks passed. Six-map stochastic audit: 429/432 rows exact, three differed (success/timeout or collision counts by one or two in affected rows). The discrepancy is consistent with numerical sensitivity but the precise cause is unestablished. Archived counts remain unchanged; `navigation_study/generalization_recomputed_cpu.csv` contains the separately recomputed counts. The exact verifier intentionally fails if rows differ. The central conclusions and headline gated Highest-Q/FABR margin figures remain unchanged. No existing checkpoints were retrained or replaced.

Additional current checks: all 229 existing pytest tests passed (127.43 s). Full navigation replay recomputed all 3,276 rows, with 3,266 exact and ten stochastic rows differing. Maximum absolute difference within an affected row was 3 percentage points; none of the ten rows uses the headline gated mode. The complete mismatch list is `navigation_study/extension_replay_differences_cpu.csv`. Exact replay returns nonzero and can export a difference CSV with `python project.py verify-extension --difference-output PATH`. Both demo HTTP servers passed metadata, seeded fresh-map generation and trajectory tests (nine internal policies with shield on/off and eleven comparison policies shield off); both browser scripts passed Node syntax validation. Browser rendering itself and a clean dependency installation were not tested in this review. The state-level audit was run twice and its CSV was byte-identical. All original model, result and protocol files were compared to the supplied ZIP and preserved byte-for-byte, except the artifact manifest was extended to cover new evidence.

### Final demonstration clarity check

The live viewer marks revisits and attempted collisions, displays the actual executed configuration, and reports the shortest path length as a post-run reference only. A failed move leaves the agent in its last valid cell, so the collision marker identifies the attempted direction. The mask-trained DQN label explicitly states that its mask is removed. Both fresh-map simulation paths were exercised on seed 298667888, start (4,9), with all internal policies in both shield modes and all eleven comparison policies shield off. Both generated JavaScript scripts passed Node syntax validation. The quick check passed all 462 live shield-off trajectories, artifact hashes and CSV coverage. No visual browser test or full retraining was performed in this final presentation pass.


## Required Gymnasium interface and latest refinement verification

The current environment directly subclasses `gymnasium.Env`; the optional fallback was removed. `Discrete(4)` and the float32 `Box` are mandatory. `reset()` calls `super().reset(seed=seed)` and uses Gymnasium's seeded NumPy generator. Invalid actions are rejected before advancing the environment. Rewards, layouts, episode limits and transition rules are unchanged in source. The browser demo is independent of Gymnasium rendering. The official checker is invoked with `skip_render_check=True` because there is no Gymnasium rendering mode. A regression test compares a SHA-256 digest over exhaustive reachable-state one-step transitions, seeded resets and truncation outcomes with the prior fallback implementation. The reference digest was generated twice and matched. The new Gymnasium installation attempts failed in this execution environment, so the official checker and the post-migration parity test have not run. On the old environment, all 232 tests passed after adding the new loss tests. The final archive still requires local `python -m pip install -r requirements-navigation.txt`, `python project.py check-gym`, `python project.py check`, and preferably `python project.py verify-core-fast` before submission. Do not describe the historical experiments as having used an installed Gymnasium package in this execution environment. See [all-unsafe refinement](ALL_UNSAFE_REFINEMENT.md) for new matched results.
