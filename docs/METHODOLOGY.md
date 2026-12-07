# Methodology

This document describes the implementation used in Study A and the nine reported Study B configurations. See [EXPERIMENTS.md](EXPERIMENTS.md) for results, tuning records and evaluation protocols, and the [README](../README.md) for execution instructions.

<a id="methodology-overview"></a>

## Research question and contribution

Can learning-aware action replacement reduce dependence on a safety shield? We investigate two separate mechanisms: adaptive selection of safe replacement actions and corrective margin feedback on rejected actions. The framework combines these mechanisms with Double DQN so their effects can be compared under common conditions within each study.

Double DQN provides action-value estimates for the four discrete actions while reducing overestimation bias. The shield is post-posed: it observes the proposed action before replacing it if necessary. This preserves information about rejected actions for learning.

<a id="original-methods"></a>

## Environment and observations

The environment (`environment.py`) is a deterministic 10 × 10 GridWorld with four actions (up, right, down, left). The agent receives +10 for reaching the goal, −10 for a collision and −0.1 otherwise. Moving into a wall or outside the grid terminates the episode. Episodes are truncated after 100 steps. The discount factor is 0.99.

The observation contains 104 values: normalized agent and goal coordinates and 100 binary wall indicators. The spatial Q-network expands these into 331 features using agent and goal one-hot planes, a 5 × 5 local wall patch and two goal-relative coordinates. Two hidden layers of 128 units produce four Q-values. The policy does not observe remaining episode time.

Training uses rooms, zigzag and 100 generated layouts (pool seed 7), with obstacle densities of 10–30% and at least 30 reachable cells. Generated maps with wall-set Jaccard similarity above 0.5 to reserved evaluation maps are rejected. Study A cycles through shuffled reachable starting positions.

### Reward shaping

Both studies use training-only potential-based reward shaping:

```
Phi(s) = -4 * d(s) / d_max
F(s, s') = gamma * Phi(s') - Phi(s)
```

Here `d(s)` is the shortest-path distance to the goal, `d_max` is the maximum reachable distance on the map, and terminal potential is zero. The shaped training reward is `R + F`, with an additional intervention penalty for the penalty baseline. Evaluation rewards, where reported, are unshaped. Shortest-path information is not used to choose actions during shield-off evaluation.

## Shielded learning architecture

```mermaid
flowchart TD
    A[Observation] --> B[Double DQN]
    B --> C[Proposed action]
    C --> D{Safe action?}
    D -->|Yes| E[Execute action]
    D -->|No| F[Replacement rule]
    F --> E
    E --> G[Transition and reward]
    G --> H[Replay buffer]
    D -->|Intervention information| H
    H --> I[TD loss and optional corrective feedback]
    I --> B
```

The diagram shows shielded training. The exact shield checks whether the proposed move stays in bounds and avoids walls. Safe proposals pass through; unsafe proposals are replaced. The replay buffer retains the relevant transition and intervention information. Replacement determines what the agent executes, while feedback determines what it learns about the rejected proposal. At shield-off evaluation, the policy's selected action is executed directly.

## Action replacement (`replacement.py`)

| Identifier | Rule |
|---|---|
| `unshielded` | Execute the proposed action without a shield. |
| `random_safe` | Choose a safe action uniformly at random. |
| `highest_q` | Choose the safe action with the highest Q-value. |
| `value_penalty` | Highest-Q with a training reward penalty of 10 per intervention in the final studies. |
| `adaptive_mix` | Original proposal: choose Random Safe with probability equal to the recent unsafe-proposal rate, otherwise Highest-Q. |
| `fabr` | Adaptive Boltzmann replacement over standardized safe-action Q-values. |
| `fabr_fixed` | Boltzmann replacement with a fixed selection parameter. |
| `fabr_v2`, `fabr_v2_fixedtarget` | Highest-Q replacement with different corrective margin objectives in Study A. |

### Adaptive replacement

The original mixture uses a window of 100 proposals, with an initial random replacement probability of 0.5. The refined adaptive strategy (`fabr`) samples over safe actions using:

```
P(a) proportional to exp(beta * standardized_Q(s, a))
beta = 4 * (1 - r)^2
```

Here `r` is the fraction of the last 100 decisions where the greedy action was unsafe (initially 1). A low beta encourages exploration among safe alternatives; a higher beta favors higher-valued safe actions. Fixed Boltzmann uses beta 2.13 in the reported Study A credit comparison and 2.0 in Study B.

## Corrective feedback (`train.py`, `dqn.py`)

Let `a_prop` denote the blocked proposal and `a_exec` the executed safe action. The reward and next state below belong to the executed action unless otherwise stated.

| Feedback | Training information |
|---|---|
| None (`none`) | Store the executed transition only. |
| Counterfactual (`cf`) | Store the executed transition and a hypothetical terminal collision for `a_prop` with reward −10. |
| Credit (`credit`) | Attribute the executed reward and next state to `a_prop` instead of `a_exec`. |
| Margin (`margin`) | Retain the executed transition and the blocked-action information for a corrective loss. |

Counterfactual feedback uses the known outcome of the unexecuted action and is therefore an oracle baseline in this deterministic environment. Margin feedback requires the blocked-action label and safe-action set, not the hypothetical outcome.

### Margin objective

```
L_margin = mean(max(0, Q(s, a_prop) - max_safe Q(s, a) + m))
L_total = L_TD + lambda * L_margin
```

The mean is over intervened replay samples; the margin loss is zero if there are none. The objective encourages the rejected action to have a value at least `m` below the best safe action. Study A allows gradients through both Q-value terms. Study B stops gradients through the best safe-action value in this auxiliary loss.

The Study A fixed-target variant replaces the hinge loss with:

```
(Q(s, a_prop) - (max_safe Q(s, a) - m))^2
```

Unlike the hinge loss, this pulls the rejected value toward the target from either direction. Study A's `fabr_v2` uses Highest-Q replacement, not adaptive Boltzmann replacement; Study B tests adaptive replacement with margin feedback separately as `fabr_margin`.

## Training configuration

| Setting | Study A | Study B |
|---|---|---|
| Independent seeds | 42–51 | 42–44 |
| Configurations | 11 | 9 |
| Initialization | From scratch | Shared pretrained network per seed |
| Training budget | 100,000 environment steps | 20,000 sampled transitions |
| TD returns | 3-step | 1-step |
| Optimizer | Adam, lr 0.0001 | Adam, lr 0.0001 |
| Discount | 0.99 | 0.99 |
| Batch size | 64 | 64 |
| Replay capacity | 10,000 | 20,000 |
| Exploration | 1.0 to 0.05 | 0.30 to 0.05 |
| Target network sync | Every 100 updates | Every 100 updates |
| Margin m / weight lambda | 1 / 0.1 | 1 / 0.5 |
| Margin reference gradient | Enabled | Stopped |

Study A uses Huber TD loss, gradient clipping at 10 and epsilon decay over the first 80% of training. Its frozen settings are in `configs/final_protocol.json`. Shielded configurations select only safe next actions when calculating TD targets; the unshielded baseline considers all actions.

## Study B: navigation extension

Study A reduced unsafe actions but often timed out. Study B (`navigation_study/navigation_training.py`) addresses navigation using additional mechanisms shared across its nine configurations:

- **Pretraining:** Within each seed, all methods start from the same network trained for 60 epochs (Adam, lr 0.001) using safe-action return targets and shortest-path supervision on the 102 training maps. Unsafe-action values receive no direct supervised targets.
- **State sampling:** Training collects one-step simulator transitions from sampled reachable non-goal states instead of complete episodes. Four optimizer updates follow each batch of 16 transitions after replay warm-up.
- **Symmetry averaging:** At evaluation, the network predicts Q-values for eight rotations and reflections of the grid. Action indices are mapped back before averaging. For corner goals, the original predictions are retained using a hand-designed rule selected during development.
- **Action selection:** The final evaluation samples from the unmasked Boltzmann distribution with T = 0.15. Greedy and other sampling settings are also evaluated for comparison.

These are shared navigation mechanisms, not adaptive-replacement-specific contributions. The pretraining and simulator-derived supervision mean Study B is not purely from-scratch model-free learning. No planner, safety mask, path lookup or recovery controller chooses shield-off actions.

<a id="historical-navigation-training"></a>

Earlier six-map navigation benchmarks were development experiments and are not interchangeable with the final twelve-map evaluation. See [EXPERIMENTS.md](EXPERIMENTS.md) for experimental records and the final protocol.

## Evaluation and reproducibility

| Setting | Study A | Study B |
|---|---|---|
| Evaluation layouts | 8 frozen layouts | 12 unseen layouts |
| Starting states | 581 | 951 |
| Rollouts per start and seed | 1 | 5 |
| Episodes per configuration | 5,810 | 14,265 |
| Action selection | Greedy | Boltzmann sampling |
| Shield | Off | Off |

Study A reports pillars and heldout_1–3 as its primary unseen group (296 starts), with spiral reported separately. Rooms, zigzag and clutter were used in development and are not held-out evidence. Tuning used seeds 0–1 and development environments only. See the [evaluation protocol](EXPERIMENTS.md#evaluation-protocol) and [tuning records](EXPERIMENTS.md#tuning-history).

Study B's final twelve-map pool uses generation seed 20261201. A separate six-map audit tests additional layouts, including denser obstacles, and measures unsafe-action preferences without symmetry averaging.

Success, collision and timeout rates describe episode outcomes. Greedy unsafe-state rate measures how often the highest-valued action is unsafe across reachable evaluation states. Results are averaged across independent training seeds; repeated rollouts are not independent trained models. Study A and Study B differ in training and inference, so their results should not be treated as a matched before/after comparison.

<a id="related-work"></a>

## Related work and scope

- **Safety shielding:** Alshiekh et al. (AAAI 2018) distinguish preemptive and post-posed shielding and discuss updates following blocked actions. Our framework uses post-posed shielding and compares replacement and feedback choices. [Paper](https://arxiv.org/abs/1708.08611)
- **ADVICE:** Bethell et al. (ECAI 2025) learn a safety classifier in black-box environments. Our work assumes known safety constraints and studies replacement and corrective learning. [Paper](https://arxiv.org/abs/2405.18180)
- **DQfD:** Hester et al. (AAAI 2018) use large-margin learning with expert demonstrations. Our auxiliary objective instead ranks a blocked action below the highest-valued safe action. [Paper](https://arxiv.org/abs/1704.03732)
- **HACO:** Li et al. (ICLR 2022) also contrast human corrections with rejected actions. Our approach uses an automated shield's safe set and a hinge objective alongside task-reward Double DQN. [Paper](https://arxiv.org/abs/2202.10341)
- **Double DQN:** van Hasselt et al. (AAAI 2016) separate action selection from target-value estimation. [Paper](https://arxiv.org/abs/1509.06461)
- **Potential-based reward shaping:** Ng, Harada and Russell (ICML 1999) provide the basis for the training-only shaping reward.

Published systems are compared methodologically rather than numerically in the final report. Porting systems designed for different assumptions into this GridWorld could confound the comparison with implementation changes. The technical contributions are the specific adaptive selection rule, the adaptation of margin learning to rejected actions and their integration into a common framework; no claim of literature-wide priority is made.

## Running the project

```bash
python project.py
python project.py verify
python project.py figures
python reproduce.py core
```

The main demo illustrates shield-on and shield-off behavior for matched policies. Individual trajectories are illustrative; aggregate saved results support the reported conclusions. See [EXPERIMENTS.md](EXPERIMENTS.md#verification-record) for detailed verification commands and cross-platform replay limitations.
