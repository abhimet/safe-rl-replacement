# Learning-Aware Action Replacement for Reducing Shield Dependence in Reinforcement Learning

**Abhiram Metuku, Sai Malkireddy, Sriram Vema**

University of Maryland — MSML635: Reinforcement Learning

## Overview

This project investigates whether adaptive action replacement and corrective margin feedback can reduce safety shield dependence in reinforcement learning using Double DQN in a 10×10 GridWorld. The main contribution is the systematic comparison of adaptive replacement and corrective learning from safety interventions. Our results indicate that corrective margin feedback reduces shield dependence more consistently than adaptive replacement alone.

## Installation

Requires Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-navigation.txt
```

On Windows, activate the environment using `.venv\Scripts\activate`.

## Demo

```bash
python project.py
```

Open http://127.0.0.1:8772 in your browser.

The demo supports:

- Shield ON and Shield OFF comparisons
- Replacement strategies with margin feedback
- Recorded experimental results
- Newly generated unseen layouts

Pretrained checkpoints are included. No retraining is required.

## Recommended Demo Walkthrough

Open http://127.0.0.1:8772 once the server is ready.

1. Select a layout, starting position, and training seed.
2. Enable the shield and run the agents to observe safe navigation with external assistance.
3. Disable the shield and rerun using the same settings.
4. Compare Highest-Q and Adaptive Replacement with their corresponding margin-based configurations.
5. Select an unseen layout to examine generalization.

Observe the proposed actions, executed actions, collisions, goal completion, and Q-values. Compare the live behavior alongside the aggregate benchmark results.

The demonstration uses saved model weights and requires no retraining. Individual runs illustrate agent behavior, while the reported experimental results summarize performance across multiple layouts and training seeds.

## Results

### Study A — Controlled Safety Evaluation

10 seeds, 100,000 training steps per run, and 63,910 evaluation episodes.

Corrective margin feedback reduces the shield-off collision rate of Highest-Q from 74.97% to 3.45%, although frequent timeouts limit navigation success.

### Study B — Exploratory Navigation

3 seeds, 20,000 training transitions per run, and 12 unseen layouts.

| Method | Success | Collision |
|---|---:|---:|
| Unshielded | 68.26% | 0.00% |
| Random Safe | 23.07% | 76.90% |
| Highest-Q | 21.27% | 78.72% |
| Intervention Penalty | 2.67% | 57.67% |
| Adaptive Replacement | 21.18% | 78.80% |
| Highest-Q + Margin | 83.39% | 0.33% |
| Adaptive Replacement + Margin | 83.56% | 0.38% |
| Random Safe + Margin | 85.16% | 0.26% |
| Fixed Boltzmann + Margin | 83.46% | 0.31% |

Corrective margin feedback improves independently learned safety across replacement strategies. Adaptive replacement alone shows no consistent advantage over fixed strategies.

## Verification

```bash
python project.py verify
```

Verifies environment dynamics, saved policies, and archived evaluation results without retraining.

## Figures

```bash
python project.py figures
```

Generates experimental plots in `figures/` using saved results.

## Reproduce Training

```bash
python reproduce.py core
```

Reproduces the controlled training experiment from scratch. Results may vary across hardware and software environments.


## References

- Alshiekh, M., et al. (2018). [Safe Reinforcement Learning via Shielding](https://doi.org/10.1609/aaai.v32i1.11797). AAAI.
- Hester, T., et al. (2018). [Deep Q-Learning from Demonstrations](https://doi.org/10.1609/aaai.v32i1.11757). AAAI.
- Mnih, V., et al. (2015). [Human-Level Control Through Deep Reinforcement Learning](https://doi.org/10.1038/nature14236). Nature.
- Ng, A. Y., Harada, D., & Russell, S. J. (1999). Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping. ICML.
- Van Hasselt, H., Guez, A., & Silver, D. (2016). [Deep Reinforcement Learning with Double Q-Learning](https://doi.org/10.1609/aaai.v30i1.10295). AAAI.
