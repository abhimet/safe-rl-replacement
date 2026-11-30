# Learning-Aware Action Replacement for Reducing Shield Dependence in Reinforcement Learning

MSML635 — University of Maryland

Abhiram Metuku, Sai Malkireddy, Sriram Vema

## Quick start

Python 3.10+ is required. Extract the archive, open a terminal in the project folder, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-navigation.txt
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\activate` instead (PowerShell: `.venv\Scripts\Activate.ps1`).

| Command | What it opens |
|---|---|
| `python project.py` | **Main safety demonstration** — [localhost:8772](http://127.0.0.1:8772) |
| `python project.py compare` | **Published-method comparison** — [localhost:8773](http://127.0.0.1:8773) |
| `python project.py navigation` | **Navigation improvement comparison** — [localhost:8774](http://127.0.0.1:8774) |
| `python project.py verify` | Gymnasium API, reference dynamics, saved-model trajectory checks and original ten-seed evaluation (no training) |

Open the indicated URL in a browser. Keep the terminal open while using the demo; press Ctrl+C to stop it before launching another. `python project.py demo` is equivalent to the default command. All demos use included trained checkpoints; no training is needed.

Start with the main safety demonstration. Run the four policies with the shield on, then turn the shield off on the same map and starting position. Use **New unseen map** to test frozen policies on a newly generated layout. The recorded benchmark, not a single live trajectory, is the research evidence. The navigation comparison directly opens the newest matched experiment (margin-only control, preference anchoring, and all-unsafe feedback), with all prior baselines available under Advanced settings. The two comparison demos are shield-off only. The mask-trained baseline is evaluated with its mask removed. No planner or mask chooses actions in shield-off evaluation.

**Verification status:** Gymnasium is mandatory. The official Gymnasium checker and post-migration dynamics regression test have not yet been executed in the development environment because installation failed. Run `python project.py verify` locally before relying on the new environment. Historical deterministic results reproduced exactly; a small number of stochastic extension outcomes differed on replay. See the [verification record](docs/EXPERIMENTS.md#current-archive-review-2026-11-29).

## Research question

How does the strategy used to replace unsafe actions during shielded RL affect the safety learned by the underlying policy, and can a learning-aware replacement strategy reduce eventual dependence on the shield compared with fixed replacement strategies and a fixed intervention penalty?

We use Double DQN in a 10×10 GridWorld and evaluate trained policies with the shield removed. The exact originally proposed random-safe/Highest-Q mixture (`adaptive_mix`) is included in the historical seven-method, ten-seed, 50,000-step comparisons. FABR refines that mixture with adaptive Boltzmann sampling. The later margin and SAPA experiments investigate limitations revealed by the original hypothesis; they do not replace it. See [proposal continuity and promised metrics](docs/EXPERIMENTS.md#continuity-with-the-submitted-proposal-and-interim-report).

## Central contribution

An executed-transition-only shield can correct an action without directly correcting the agent's preference for the rejected action. Existing intervention-learning approaches also address this issue; our contribution is a specific margin-based modification and its controlled comparison with replacement and other feedback mechanisms. We investigate both **adaptive replacement** and **blocked-action margin feedback**, isolating their effects under matched conditions. The hinge loss ranks a blocked action below the highest-valued safe alternative by a margin, without observing the unsafe action's counterfactual outcome. The strongest supported result is the effect of corrective feedback, not adaptive replacement superiority. Double DQN is used because the four-action problem and margin objective are naturally value-based. See [research gap and related work](docs/METHODOLOGY.md#contribution-and-research-gap).

## Results

The original ten-seed study found that adaptive replacement alone did not consistently help. Adding margin feedback to Highest-Q reduced unseen-map collisions from 75.0% to 3.4%, although goal completion remained low (8.5%).

A separate exploratory navigation study uses common demonstration initialization, simulator-state sampling and symmetry-based inference. Results on 12 new maps (three seeds, shield off):

| Method | Success | Collision |
|---|---:|---:|
| Highest-Q | 21.27% | 78.72% |
| FABR | 21.18% | 78.80% |
| Highest-Q + margin | 83.39% | 0.33% |
| FABR + margin | 83.56% | 0.38% |
| Random-safe + margin | 85.16% | 0.26% |
| Unshielded | 68.26% | 0.00% |
| ADVICE adaptation | 67.98% | 0.00% |
| Action masking adaptation | 21.96% | 78.04% |

Corrective feedback is the strongest supported finding; adaptive replacement superiority is not established. The studies use different protocols and must not be pooled. Published baselines are adaptations, not exact reproductions or claims of SOTA superiority.

## Additional generalization check

On six more unseen maps (three denser layouts), frozen Highest-Q + margin and FABR + margin reached 76.66% and 76.05% success with 0.46% and 0.40% collisions, respectively. A separately recreated pretraining-only diagnostic reached 26.36% success and 72.89% collisions. The original initialization checkpoints were unavailable, so this is not an exact paired warmstart ablation. No existing policies were retrained. Results include all eleven existing baselines and both matched-temperature inference modes. See [Experiments](docs/EXPERIMENTS.md#additional-frozen-policy-generalization-audit).

A separate state-level decision audit checks every reachable non-goal state in the six-map suite. With the original Q network (no symmetry), the greedy unsafe-action rate is 20.44% for Highest-Q and 0.10% with margin; the adaptive counterpart is 20.82% versus 0.10%. This measures safety preference directly, without conflating it with navigation timeouts. The unshielded and ADVICE controls have zero observed greedy unsafe choices on this suite. See [decision audit](docs/EXPERIMENTS.md#state-level-decision-audit).

## Exploratory preference-anchoring pilot

A separate matched extension tests **safe-action preference anchoring (SAPA)**, a training-only distillation term over shield-approved actions added to the blocked-action margin objective. On six independent new maps, symmetry-stochastic SPL improved from 32.63% to 43.36%, while success fell from 74.01% to 72.84% and collisions rose from 1.43% to 2.86%. Greedy goal completion improved with zero observed collisions for both matched methods, but timeouts remained common. This is an efficiency tradeoff, not proof of overall superiority or unprecedented novelty. The original safety study remains the primary result. See [pilot methodology and results](docs/PREFERENCE_PILOT.md).

## Optional all-unsafe feedback refinement

A further three-seed pilot replaces proposal-only margin supervision with a worst-unsafe-action hinge over the existing shield labels at each replay state, while retaining SAPA. On six new maps, shared symmetry-stochastic success/SPL rose from 74.14%/32.67% (matched margin control) and 74.41%/41.85% (SAPA) to 77.10%/43.64%; collisions rose to 1.72% from 0.64%/1.49%. This is an exploratory efficiency tradeoff, not a safety guarantee or a new adaptive replacement result. See [refinement protocol and full results](docs/ALL_UNSAFE_REFINEMENT.md). The original proposal and ten-seed safety evidence remain central. Run `python project.py navigation` for the matched comparison.

## Research reproduction (optional)

The following commands are for detailed verification and training, not required for the demonstrations.

| Command | Purpose |
|---|---|
| `python project.py check-gym` | Gymnasium API and dynamics parity |
| `python project.py check` | Archived artifact integrity and safety trajectories |
| `python project.py verify-core-fast` | Original saved-model evaluation |
| `python project.py verify-extension` | Full navigation replay; reports numerical differences |
| `python project.py verify-generalization` | Six-map audit replay |
| `python project.py audit-decisions` | State-level unsafe preference audit |
| `python project.py test-core` | Original test workflow |

Detailed navigation training and replay commands are in [preference anchoring](docs/PREFERENCE_PILOT.md) and [all-unsafe feedback](docs/ALL_UNSAFE_REFINEMENT.md).


Run the original study from the repository root:

```bash
bash reproduce.sh --no-quick  # tests and saved-model evaluation
bash reproduce.sh             # additionally retrains a small sanity-check tier
python reproduce.py core      # full original training protocol
```

For the navigation study, train one variant and the published-method adaptations with a common initialization:

```bash
OUT="$PWD/results/navigation_retrain"
python project.py train-extension --method fabr_margin --seed 42 --output "$OUT"
python navigation_study/advice_baseline.py train --seed 42 --init "$OUT/warm_seed42/common_init.pt" --out "$OUT/advice_seed42.pt"
python navigation_study/masking_baseline.py --train 42 --init "$OUT/warm_seed42/common_init.pt" --out "$OUT/mask_seed42.pt"
```

Repeat for seeds 43 and 44 and the nine variants: `unshielded`, `random_safe`, `value_penalty`, `highest_q`, `fabr`, `highest_q_margin`, `fabr_margin`, `random_safe_margin`, `fabr_fixed_margin`. The initialization is reused within each seed. These commands save individual new models, not replacements for the shipped checkpoint bundles. Fresh training can produce different weights across platforms. `python project.py verify-navigation` reproduces the earlier navigation benchmark from saved weights.

## Documentation

- [Methodology](docs/METHODOLOGY.md): MDP, learning algorithms and safety mechanisms.
- [Experiments](docs/EXPERIMENTS.md): evaluation, results, tuning and verification records.
- [Contributors](docs/TEAM_CONTRIBUTIONS.md).

## References

- Alshiekh et al., Safe Reinforcement Learning via Shielding (2018).
- Bethell et al., Safe Reinforcement Learning in Black-Box Environments via Adaptive Shielding (2025).
- Further references and adaptation details are in the methodology and experiments documents.
