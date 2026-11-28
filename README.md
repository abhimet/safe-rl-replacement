# Learning-aware action replacement for reducing shield dependence in reinforcement learning

MSML635 — Graduate Reinforcement Learning, University of Maryland. Team: Abhiram Metuku, Sai Malkireddy, Sriram Vema.

**Research question:** Can a learning-aware safe-action replacement strategy reduce reliance on a safety shield and produce safer independent policies than fixed replacement strategies? We additionally investigate what information about a blocked action must be learned to achieve that objective.

## Main findings

1. **Frozen study:** Adaptive replacement alone did not show consistent superiority. Highest-Q replacement with a non-oracle margin loss (FABR v2) reduced unseen shield-off collisions from 75.0% to 3.4% across ten seeds. Navigation remained weak (8.5% success, 88.1% timeout). [Original results and reproduction](README_FROZEN.md).
2. **Exploratory extension:** Shared demonstration initialization, uniform simulator-state sampling, and goal-conditioned symmetry inference improve navigation. Under the extension's common evaluation protocol, adaptive FABR + margin reaches 83.56% of goals on 12 new maps, with 0.38% collisions. Fixed replacement with margin performs comparably. The paired analysis supports corrective feedback, not a claim of adaptive replacement superiority.
3. **Literature-based comparisons:** An action-masking baseline and discrete adaptation of ADVICE (ECAI 2025) are evaluated with the extension's common neural backbone and inference protocol. ADVICE adaptation reaches 67.98% of goals with zero observed collisions; the three-seed success difference is not statistically conclusive. The adaptation uses a learned shield whereas our method receives exact safety information. This is not an exact reproduction or claim of overall SOTA superiority.

## Run the project

Python 3.10+ recommended. Use the existing environment if dependencies are installed, or `python -m pip install -r requirements-extension.txt`.

```bash
python project.py check          # extension integrity and live trajectory checks; no training
python project.py demo           # shield ON/OFF; four principal internal policies
python project.py compare        # shield OFF; eleven methods including published adaptations
python project.py verify-core-fast # exact deterministic audit of original 110 checkpoints
python project.py verify-core    # original slower per-step verification
python project.py verify-extension # all extension CSVs from 33 checkpoints; no training
```

Open http://127.0.0.1:8772 for the internal demo, or http://127.0.0.1:8773 for the literature comparison. Keep the terminal running. Live runs use the trained neural networks; the benchmark table is computed from archived evaluation results. The browser is not training the policies. The shield-off proposal is always the executed action. The internal shield-on toggle applies the specified replacement rule; it is not the ADVICE learned shield.

For the original frozen study, `./grade.sh --no-quick` runs original tests and verification; `./grade.sh` additionally retrains a small sanity tier. Its environment is separate from the extension dependencies; install the extension requirements into that environment if using it for both. Cross-platform training need not be bit-identical, and stochastic evaluation can be affected by numerical differences.

## Two distinct experiments — do not pool their results

| | A: frozen study | B: exploratory extension |
|---|---|---|
| Training seeds | 42–51 | 42–44 |
| Training | 100k environment steps, 3-step returns | 60-epoch common supervised initialization + 20k sampled one-step transitions |
| Feedback | Frozen margin settings (m=1, λ=0.1, no stop-grad) | m=1, λ=0.5, stop-grad |
| Evaluation | Greedy, original frozen suite | Greedy and stochastic; goal-conditioned symmetry inference on separately generated 12-map set |
| Primary evidence | Effect of blocked-action feedback | Navigation extension and factorial controls; literature adaptations |

The extension was developed after the original study; the original 110 checkpoints and all frozen results remain unchanged. The 8.5% and 83.56% success figures are not a controlled before/after comparison. For the controlled inference-only comparison at the same temperature on the same 12 maps, see [final study](docs/FINAL_STUDY.md).

## Repository guide

- `environment.py`, `dqn.py`, `replacement.py`, `train.py`, `evaluate.py`: original core learning code.
- `configs/`, `cluster/`, `tests/`, `docs/results/`: original frozen protocol, cluster infrastructure, tests and experiments.
- `README_FROZEN.md`: original study README retained verbatim, including its historical claims and limitations; the current summary here supersedes broad wording.
- `extensions/`: separate post-hoc training and inference protocol, 33 checkpoints, result CSVs, demonstrations and verification.
- [Final study, MDP and architecture](docs/FINAL_STUDY.md)
- [Published comparison and limitations](docs/PUBLISHED_COMPARISON.md)
- [Original methods](docs/METHODS.md), [original protocol](docs/EVALUATION_PROTOCOL.md), [original tuning](docs/TUNING.md), [original related work](docs/RELATED_WORK.md) (these describe the frozen study only).
- [Team contributions and submission checklist](docs/TEAM_CONTRIBUTIONS.md): team must complete and approve the factual attribution before submission.

## Verification and optional training

See [verification record](docs/VERIFICATION.md) for tests run on this consolidated version, including the complete frozen and extension benchmarks. See [extension reproduction](extensions/README.md) for optional training commands. Training is not necessary for the demos or verification.

## Academic scope

No planner or safety mask selects actions in shield-off evaluation. Shortest-path distances are used during training for shaping and common demonstration targets; the newer inference policy also uses spatial transformations and a corner-goal gating heuristic. The extension therefore is not from-scratch online RL. Cite the published mechanisms, describe adaptations, and disclose AI assistance as required by the course. The learned ADVICE shield is not included in the saved model artifact; only its shield-off learned Q-policy is reproduced here.
