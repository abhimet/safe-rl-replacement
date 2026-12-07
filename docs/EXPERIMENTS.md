# Experiments and reproducibility

The final report presents two studies: the frozen ten-seed controlled experiment (Study A) and the nine-method exploratory navigation experiment (Study B). Earlier experiments are retained as supporting records. See the [README](../README.md) for installation and the main demo, and [METHODOLOGY.md](METHODOLOGY.md) for implementation details.

<a id="original-study"></a>

## Original proposal and preliminary experiments

The original proposal investigates whether learning-aware replacement of unsafe actions reduces dependence on a safety shield compared with fixed replacement rules and an intervention penalty.

The proposed adaptive mixture (`adaptive_mix` in `replacement.py`) selects a random safe action with probability equal to the recent unsafe-proposal rate, otherwise selecting Highest-Q. The initial probability is 0.5. The later adaptive strategy (`fabr`) instead samples safe actions using a Boltzmann distribution with a selection parameter based on recent greedy unsafe-action preferences.

The preliminary experiments used ten seeds (42–51), 50,000 training steps and separate no-feedback and counterfactual-feedback settings. Neither adaptive strategy established a consistent advantage over the fixed baselines. Counterfactual feedback eliminated observed collisions in the shielded configurations, but goal completion remained low. These results motivated the controlled investigation of corrective feedback.

Records: [`docs/results/no_cf/`](results/no_cf/) and [`docs/results/cf/`](results/cf/).

## Study A: Controlled safety evaluation

- 11 configurations, 10 seeds (42–51), 100,000 training steps per run.
- Double DQN trained from scratch on 102 layouts, using three-step returns.
- Frozen settings: [`configs/final_protocol.json`](../configs/final_protocol.json), dated November 26, 2026.
- Shield-off evaluation uses greedy action selection and 581 frozen starting scenarios per checkpoint (63,910 episodes in total).
- The primary unseen group contains 296 starting scenarios per seed; spiral is reported separately.

### Replacement and feedback configurations

The code uses historical method identifiers. The following names correspond to the final report.

| Report method | Configuration |
|---|---|
| Unshielded | `unshielded` |
| Highest-Q | `highest_q@none` |
| Highest-Q + Counterfactual | `highest_q@cf` |
| Intervention Penalty | `value_penalty@none` |
| Adaptive Replacement | `fabr@none` |
| Highest-Q + Credit | `highest_q@credit` |
| Random Safe + Credit | `random_safe@credit` |
| Adaptive Replacement + Credit | `fabr@credit` |
| Fixed Boltzmann + Credit | `fabr_fixed@credit` |
| Highest-Q + Margin | `fabr_v2@margin` |
| Fixed-target Margin | `fabr_v2_fixedtarget@margin` |

In Study A, `fabr_v2` uses Highest-Q replacement, not adaptive replacement. The margin objective learns from rejected actions without requiring their hypothetical collision outcomes. The counterfactual configuration uses the known collision outcome of the rejected action.

### Results

Primary unseen layouts, averaged over ten seeds, with the shield disabled:

| Method | Success (%) | Collision (%) | Timeout (%) | Greedy unsafe-state (%) |
|---|---:|---:|---:|---:|
| Unshielded | 6.62 | 3.34 | 90.03 | 0.54 |
| Highest-Q | 3.04 | 74.97 | 21.99 | 23.07 |
| Highest-Q + Counterfactual | 8.31 | 0.00 | 91.69 | 0.00 |
| Intervention Penalty | 0.44 | 44.12 | 55.44 | 19.97 |
| Adaptive Replacement | 2.80 | 73.85 | 23.34 | 23.01 |
| Highest-Q + Credit | 4.66 | 67.74 | 27.60 | 23.14 |
| Random Safe + Credit | 1.35 | 79.86 | 18.78 | 26.42 |
| Adaptive Replacement + Credit | 1.76 | 78.04 | 20.20 | 24.86 |
| Fixed Boltzmann + Credit | 1.52 | 71.49 | 26.99 | 23.07 |
| Highest-Q + Margin | 8.48 | 3.45 | 88.07 | 0.84 |
| Fixed-target Margin | 13.92 | 5.54 | 80.54 | 1.42 |

Margin feedback substantially reduces collision rates relative to Highest-Q without feedback. The unshielded and counterfactual baselines remain important safety references. Adaptive replacement does not consistently outperform fixed strategies, and timeouts limit goal completion.

The [aggregate results](results/v2/core/aggregate.csv), [per-seed results](results/v2/core/per_seed.csv) and [paired comparisons](results/v2/core/paired.csv) retain additional metrics, including training success, unsafe proposals, interventions, evaluation rewards and confidence intervals. The saved checkpoints and episode-level records are in [`results/v2/core/`](results/v2/core/).

<a id="evaluation-protocol"></a>

## Frozen evaluation protocol

Study A uses deterministic evaluation with the shield off, a 100-step limit, and one rollout from each reachable non-goal starting cell. Every episode ends in success, collision or timeout.

| Group | Layouts | Starting scenarios | Used for tuning? |
|---|---|---:|---|
| Familiar | rooms, zigzag | 155 | Yes |
| Development | clutter | 71 | Yes |
| Primary unseen | pillars, heldout_1, heldout_2, heldout_3 | 296 | No |
| Unseen spiral | spiral | 59 | No |
| Total | 8 layouts | 581 | |

Spiral is reported separately because its longer paths make it a more difficult navigation task. Familiar and clutter results are not held-out evidence.

The original scenario file is retained, and the [v2 scenario file](../evaluation_scenarios_v2.json) preserves its provenance and adds the held-out suite. The training pool contains rooms, zigzag and 100 generated maps. Generated maps are rejected when obstacle-location Jaccard similarity exceeds 50% against development or held-out evaluation maps.

The greedy unsafe-state rate measures the fraction of reachable states where the highest-valued action is unsafe. Safety labels are used for evaluation, not action selection when the shield is disabled.

<a id="tuning-history"></a>

## Hyperparameter tuning

Study A tuning used rooms, zigzag and clutter with seeds 0–1, separate from the final seeds 42–51. Held-out maps were not used to choose hyperparameters. The tuning procedure and selection rules are implemented in `tune.py`.

| Round | Alternatives evaluated | Outcome |
|---|---|---|
| 1: Navigation | n-step returns, learning rate, replay capacity and exploration schedule | Three-step returns selected |
| 1: Training budget | 100k and 150k steps | 100k selected |
| 1: Intervention penalty | 0.25, 0.5, 1, 2, 5, 10 | 10 selected |
| 1: Margin | Loss weights 0.1, 0.5, 1; margins 0.5, 1, 2; stop-gradient variant | Weight 0.1, margin 1, gradients through both values |
| 2: Navigation | Convolutional network and alternative distance shaping | Neither met the selection rule; round 1 settings retained |

The penalty and margin configurations were selected using equal tuning budgets. Full trial records and selected settings remain in [`tuning/round1/`](tuning/round1/) and [`tuning/round2/`](tuning/round2/). The frozen protocol retains its historical documentation reference to preserve its recorded digest; a new tuning run writes its log under `docs/tuning/`.

## Study B: Exploratory navigation extension

Study B addresses the high timeout rates observed in Study A while retaining the replacement and feedback research question.

- Nine reported configurations, three seeds (42–44), 20,000 training transitions per run.
- Common pretrained initialization within each seed, using safe-action targets and shortest-path information on training layouts.
- Training experience collected by sampling reachable states directly.
- Evaluation uses Boltzmann sampling (T = 0.15) and averages Q-values across eight rotated and reflected grid orientations, except for corner goals.
- Twelve unseen layouts, 951 starting states and five rollouts per start and seed: 14,265 episodes per configuration.

These settings are shared across the compared configurations. No external planner, safety masking or action replacement is used during shield-off evaluation. Study A and Study B are separate protocols, not a matched before-and-after comparison.

| Method | Success (%) | Collision (%) | Timeout (%) |
|---|---:|---:|---:|
| Unshielded | 68.26 | 0.00 | 31.74 |
| Random Safe | 23.07 | 76.90 | 0.03 |
| Highest-Q | 21.27 | 78.72 | 0.01 |
| Intervention Penalty | 2.67 | 57.67 | 39.66 |
| Adaptive Replacement | 21.18 | 78.80 | 0.01 |
| Highest-Q + Margin | 83.39 | 0.33 | 16.28 |
| Adaptive Replacement + Margin | 83.56 | 0.38 | 16.06 |
| Random Safe + Margin | 85.16 | 0.26 | 14.58 |
| Fixed Boltzmann + Margin | 83.46 | 0.31 | 16.23 |

All four margin configurations achieve similar observed navigation performance. Additional training and inference techniques also contribute to goal completion, so navigation improvements should not be attributed entirely to margin feedback.

Records: `navigation_study/navigation_training_results.csv`, `navigation_training_models.pt`, `per_seed_summary.csv`, `paired_contrasts.csv` and `symmetry_policy_results.csv` in the same directory.

## Additional generalization and learned-safety audits

The saved Study B policies were evaluated on six additional layouts: three with obstacle sampling densities of 0.10–0.30 and three with densities of 0.30–0.40. The generation seeds were 20261207 and 20261208. Map filtering also checks rotated and reflected obstacle configurations. Neither model weights nor inference settings were tuned on these layouts.

Each method was evaluated from 349 reachable starts across the six maps, using three training seeds and five rollouts per start (5,235 episodes per inference mode). Margin-based configurations maintained success above 75% and collisions below 0.5% with goal-conditioned symmetry inference.

A separate decision audit measures unsafe-action preferences without requiring successful navigation. It checks all four Q-values for each reachable state without symmetry averaging, as well as the symmetry-based predictions. There are 1,047 state/seed pairs per method per inference mode. Safety labels are used only for scoring. Low greedy unsafe-state rates for margin-based policies support learned safety independently of the inference enhancement.

The audit includes a recreated pretraining-only diagnostic (three seeds, 60 epochs). The exact historical initialization files were unavailable, so this is not a paired comparison against the original initialization weights. The nine reported configurations remain the primary comparisons.

Records in `navigation_study/`:

- `generalization_maps.json`, `generalization_results.csv`: six-map audit.
- `decision_audit_results.csv`: state-level measurements.
- `warmstart_audit/`: recreated initialization-only diagnostic.
- `generalization_recomputed_cpu.csv`, `extension_replay_differences_cpu.csv`: historical stochastic replay differences.

<a id="published-comparisons"></a>

## Published-method comparisons

The report discusses published shielding methods and their relationship to this framework. ADVICE and action-masking adaptations were explored but are not part of the final quantitative comparisons. Their original assumptions and training conditions differ from this GridWorld setting. The reported comparisons instead use replacement and feedback strategies implemented under common conditions. See [METHODOLOGY.md](METHODOLOGY.md) and the final report for attribution.

<a id="verification-record"></a>

## Reproduction and verification

Run from the repository root after installing dependencies as described in the README.

```bash
python project.py verify          # Environment, saved artifacts and Study A evaluation
python project.py figures         # Generate figures from saved results
python reproduce.py core          # Retrain the controlled Study A experiment
```

The verification command checks the Gymnasium interface and reference dynamics, artifact integrity and coverage, 378 live shield-off trajectories (14 maps × 3 seeds × 9 methods), and the original 63,910-episode deterministic evaluation. No retraining is required.

Additional checks:

```bash
python project.py verify-extension       # Full Study B replay
python project.py verify-generalization  # Six-map audit replay
python project.py audit-decisions        # Learned action preferences
python reproduce.py smoke                # Test suite
python reproduce.py verify               # Full Study A checkpoint evaluation
python reproduce.py tune                 # Development-map tuning
python make_eval_scenarios.py --version 2 --check
```

The original Study A checkpoint evaluation was reproduced exactly across platforms, according to the archived verification record. Retraining is not guaranteed to be bit-identical across hardware and software versions. Stochastic Study B replay can also differ across platforms; exact replay checks report mismatches without overwriting archived results.

The controlled training runs were conducted on UMD's Zaratan cluster using `cluster/zaratan_core.sh`. The cluster scripts and frozen configuration are retained for reproduction.

<a id="gymnasium-interface"></a>

## Environment interface

The environment implements `gymnasium.Env` with a discrete four-action space and float32 observations. The Gymnasium migration preserved rewards, layouts, episode limits and transitions. The verification command includes the official environment checker and a regression check against reference dynamics.
