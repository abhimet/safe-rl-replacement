# Safe-action preference anchoring (SAPA): exploratory matched pilot

## Motivation and contribution

This pilot is secondary to the [original replacement research question](EXPERIMENTS.md#continuity-with-the-submitted-proposal-and-interim-report). It uses Highest-Q replacement in both arms, so it does not directly test the proposed adaptive mixture. The original study shows that blocked-action margin feedback substantially reduces unsafe preferences, but the navigation extension can still revisit cells excessively. We test one additional auxiliary loss during the existing demonstration-initialized Double DQN training. The original online RL study, all previous checkpoints, and their results are unchanged. This pilot is not an online-from-scratch RL experiment.

Let S(s) be the shield-approved action set, Q0 the frozen initialization, and Q the current network. The new objective is

```
L = L_DDQN + 0.5 L_margin + 0.5 KL(p0(.|s,S) || pQ(.|s,S))
p0 = softmax(Q0(s,S)/0.05)
pQ = softmax(Q(s,S)/0.15)
```

The KL term is evaluated on replay states, including states where no intervention occurred. It uses only approved actions and gives no direct gradient to unsafe logits; shared network parameters can still affect unsafe predictions indirectly. The teacher is detached and frozen. Different temperatures sharpen the teacher's preferences; this is not exact preservation of absolute Q-values. The existing margin corrects blocked proposals (margin 1, stop-gradient through best safe Q). The teacher and masks are training-only; no additional model, action mask, planner or controller is used during shield-off inference. The objective may reinforce inaccurate teacher preferences and does not guarantee optimality or safety.

Related foundations: [Policy Distillation (Rusu et al., 2015)](https://arxiv.org/abs/1511.06295), [Kickstarting Deep Reinforcement Learning (Schmitt et al., 2018)](https://arxiv.org/abs/1803.03835), [Reinforcement Learning by Guided Safe Exploration](https://repository.tudelft.nl/file/File_6eea55a2-6c8a-4e16-a5f7-071f5844fdfc?preview=1), and [Online Shielding for Reinforcement Learning](https://link.springer.com/article/10.1007/S11334-022-00480-4). Distillation, safe teacher guidance and intervention feedback have precedents. The specific experiment here separates within-safe-set preference anchoring from blocked-action correction in the existing shielded DDQN pipeline; global novelty has not been established. This post-hoc pilot extends, rather than replaces, the original research question. It is not evidence that adaptive Boltzmann replacement is superior.

## Matched experiment

Six new checkpoints: paired margin-only and margin+SAPA for seeds 42, 43, 44, each with the same recreated supervised initialization within seed (included in warmstart_audit), 20,000 sampled simulator transitions and 4,988 optimizer updates. Highest-Q replacement, identical replay, epsilon schedule, network, loss weight for the margin, state-sampling procedure, and inference rules; the sole intervention is the extra loss with weight 0.5. The original historical initializations were not available, so the new matched control is freshly trained rather than using the archived margin model as the exact paired control. Hyperparameters were fixed before generating the new test suite; no tuning on these six maps. Existing frozen baselines are additional contextual comparisons.

Independent test suite: six 10×10 random maps generated with seed 20261210 and obstacle density range 0.12–0.38, rejecting overlap >0.5 with previously known training, development, and test geometries and their symmetries. All 377 reachable non-goal starts per training seed; one greedy rollout or five stochastic rollouts per start. 1,131 greedy or 5,655 stochastic episodes per method/mode. Both original Q and shared goal-conditioned symmetry inference are evaluated. Stochastic temperature is 0.15. Episode counts are not independent training seeds.

SPL = mean over episodes of S * optimal_steps / max(optimal_steps, actual_steps), where S=1 on success, else 0. It penalizes both failure and inefficient paths. Optimal distances are used exclusively for evaluation scoring, not policy action selection.

## Results (percent)

| Inference | Method | Success | Collision | Timeout | SPL |
|---|---|---:|---:|---:|---:|
| Raw greedy | Margin control | 11.32 | 0.00 | 88.68 | 11.26 |
| Raw greedy | SAPA | 16.09 | 0.00 | 83.91 | 16.07 |
| Raw stochastic | Margin control | 46.86 | 2.71 | 50.43 | 20.72 |
| Raw stochastic | SAPA | 46.40 | 2.33 | 51.26 | 25.06 |
| Symmetry greedy | Margin control | 20.51 | 0.00 | 79.49 | 20.45 |
| Symmetry greedy | SAPA | 32.10 | 0.00 | 67.90 | 32.00 |
| Symmetry stochastic | Margin control | 74.01 | 1.43 | 24.56 | 32.63 |
| Symmetry stochastic | SAPA | 72.84 | 2.86 | 24.30 | 43.36 |

Under the shared symmetry stochastic configuration, SPL improved in every seed (percentage-point gains 6.62, 14.18, 11.40; mean 10.73). The mean steps among successful episodes dropped from 26.56 to 18.69 (see CSV; successful-only means have selection bias, so SPL is the principal efficiency metric). Success dropped by 1.17 points and collisions increased by 1.43 points. Raw greedy success improved in every seed and neither method collided, but timeout rates remain high. This is an efficiency/safety tradeoff, not an across-the-board improvement. The three-seed pilot is exploratory and requires further replication. The original ten-seed safety result remains the main evidence. All baselines and raw results are included in `navigation_study/preference_pilot/results.csv`.

## Commands

```
python project.py demo-preferences         # separate pilot demo, port 8774
python project.py demo-preferences --check # metadata and live trajectory checks
python project.py evaluate-preferences     # replay saved pilot evaluation, does not overwrite archive
python project.py train-preferences --seed 42 --method margin_control
python project.py train-preferences --seed 42 --method safe_preference
```

Repeat training commands for seeds 43 and 44. New training outputs default to `results/preference_retrained` and do not replace shipped checkpoints. Existing `demo`, `compare`, and original verification commands are unchanged. The pilot demo includes all previous baselines via advanced settings and supports fresh-map generation. It is shield-off only. The live demonstration illustrates individual outcomes; the aggregate table is the scientific evidence.
