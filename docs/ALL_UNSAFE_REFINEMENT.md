# Safe-action preference anchoring: all-unsafe feedback refinement

## Motivation

The proposal asks whether replacement strategies reduce shield dependence, and the original online study remains the main answer. A later matched SAPA pilot found that preserving safe navigation preferences improves path efficiency, but collision rates can rise. A further exploratory refinement changes only the safety auxiliary loss: instead of updating the proposed action only when an intervention occurs, correct the highest-Q unsafe alternative in each sampled state. This uses the existing exact shield action labels in replay; no unsafe transition or counterfactual reward is needed by the auxiliary loss. It is a stronger form of training-time safety supervision, not an identical-information comparison to a learned shield that provides only intervention labels. Other methods already study safety classification, relative preferences, and intervention learning; no worldwide novelty claim is made.

For states containing both safe and unsafe actions, the new loss is `relu(max(Q_unsafe) - stopgrad(max(Q_safe)) + 1)`, averaged over those states. For states without unsafe actions the term is zero. The reference and unsafe maximum are computed from the student network; the safe-action KL term from SAPA is unchanged, with teacher temperature 0.05, student temperature 0.15 and weight 0.5. The new hinge replaces (not adds to) the previous intervention-only margin, keeping its coefficient 0.5. The TD objective and sampling procedure are unchanged. At inference there is no teacher, planner or mask. The shared network can still change safe values indirectly; neither loss guarantees safety.

## Experimental protocol

Three new training runs (42, 43, 44), each with 20,000 sampled simulator transitions and 4,988 updates, using the same recreated initialization, Highest-Q replacement, spatial Double DQN, seed protocol and optimizer settings as the previous matched SAPA and margin-control runs. The prior two arms are frozen and reused. This is demonstration-initialized sampled-transition RL, not a new from-scratch online study. Three seeds are exploratory; repeated rollouts are not independent training runs.

Six new maps, three ordinary (density 0.12–0.28, generator seed 20261213) and three denser (0.28–0.38, seed 20261214), with prior training, development and evaluation geometries and their symmetries excluded at Jaccard wall overlap > 0.5. The fixed loss and evaluation settings were specified before evaluation; no tuning on these six maps. All 404 reachable non-goal starts per seed; five stochastic rollouts or one greedy rollout per start. Shared original and goal-conditioned symmetry inference; temperature 0.15. The original two pilot arms and all existing baselines are evaluated on this same new suite (15 methods total, 1,080 result rows and 218,160 rollouts across modes). Raw data: `navigation_study/all_unsafe_pilot/results.csv`, map manifest and three new checkpoints in the same directory.

## Results (%; each configuration has 1,212 greedy or 6,060 stochastic episodes per method)

| Inference | Method | Success | Collision | Timeout | SPL |
|---|---|---:|---:|---:|---:|
| Raw greedy | Margin control | 15.51 | 0.00 | 84.49 | 14.84 |
| Raw greedy | SAPA | 13.53 | 1.57 | 84.90 | 13.27 |
| Raw greedy | SAPA + all-unsafe margin | 16.34 | 1.57 | 82.10 | 15.54 |
| Raw stochastic | Margin control | 40.74 | 3.60 | 55.66 | 19.20 |
| Raw stochastic | SAPA | 50.07 | 3.63 | 46.30 | 23.82 |
| Raw stochastic | SAPA + all-unsafe margin | 53.78 | 3.20 | 43.02 | 24.67 |
| Symmetry greedy | Margin control | 28.05 | 0.00 | 71.95 | 27.87 |
| Symmetry greedy | SAPA | 31.35 | 0.00 | 68.65 | 31.09 |
| Symmetry greedy | SAPA + all-unsafe margin | 33.66 | 0.00 | 66.34 | 33.11 |
| Symmetry stochastic | Margin control | 74.14 | 0.64 | 25.21 | 32.67 |
| Symmetry stochastic | SAPA | 74.41 | 1.49 | 24.11 | 41.85 |
| Symmetry stochastic | SAPA + all-unsafe margin | 77.10 | 1.72 | 21.19 | 43.64 |

Symmetry-stochastic SPL improves relative to SAPA in every seed (42: 38.41 → 41.36; 43: 45.99 → 46.65; 44: 41.15 → 42.91). Mean success is higher but not in every seed. Collision rate is higher than both controls in the pooled symmetry-stochastic comparison; unshielded DQN and ADVICE still recorded zero collisions under that configuration. In raw stochastic inference, success and SPL improve and pooled collisions decrease relative to SAPA, but raw greedy collisions remain nonzero. The results show a navigation efficiency gain, not a universally safer or superior algorithm. SPL assigns zero to failures, so it is not a successful-only metric. The original proposal's adaptive replacement hypothesis remains unsupported by the original experiments; this extension changes the learning signal, not the replacement rule.

## Reproduce and demonstrate

```bash
python project.py navigation
python project.py navigation --check
python project.py evaluate-refinement --output results_refinement_replay.csv
python project.py train-preferences --seed 42 --method safe_preference_all_unsafe
```

Repeat training for seeds 43 and 44. Replays never overwrite the archived results. The new training runs, gradient tests and evaluation used the previous fallback environment because Gymnasium could not be installed in the execution environment; a new required-Gymnasium implementation and official API checker are provided separately. No claim that the new checkpoint replay or checker passed under Gymnasium. Existing saved checkpoints/results are preserved. The demo check exercised all policies in both inference modes on a recorded and a newly generated map under the previous environment; JS syntax passed. No visual browser test or second full replay was performed.
