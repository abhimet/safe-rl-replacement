# Learning-Aware Action Replacement for Reducing Shield Dependence in Reinforcement Learning

**Abhiram Metuku, Sai Malkireddy, Sriram Vema**

University of Maryland — MSML635: Reinforcement Learning

## Overview

This project investigates how unsafe-action replacement strategies influence independently learned safety in reinforcement learning. Using Double DQN in a 10×10 GridWorld, we evaluate whether adaptive action replacement and intervention-conditioned corrective feedback can reduce dependence on a safety shield.

The central research question is whether an agent trained with safety shielding can learn to navigate safely when the shield is removed.

## Installation

Requires Python 3.10 or later.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-navigation.txt
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\activate`.

## Quick Start

Pretrained model checkpoints are included. No training is required to run the interactive demonstration.

```bash
python project.py
```

Open [http://localhost:8772](http://localhost:8772) in your browser.

The interactive demonstration includes:

- **Shield ON:** Policy behavior with safety shielding enabled.
- **Shield OFF:** Independent policy behavior without shield intervention.
- **Margin Feedback:** Comparison of replacement strategies with and without corrective feedback.
- **Results:** Recorded experimental benchmarks.
- **New Unseen Map:** Evaluation of frozen policies on newly generated layouts.

Switching between evaluation modes preserves the environment and starting conditions for direct behavioral comparisons. The default scenario is a fixed illustrative example; use **New unseen map** to explore additional layouts.

Keep the terminal running while using the demonstration. Press `Ctrl+C` to stop the server.

## Methodology

The agent uses Double DQN with an action-replacement safety shield. When an unsafe action is proposed, the shield selects a safe alternative before execution.

We investigate two primary mechanisms:

- **Adaptive Replacement:** Adjusts the preference for safe replacement actions based on recent unsafe-action proposals.
- **Corrective Margin Feedback:** Introduces a hinge-loss objective that ranks rejected unsafe actions below the highest-valued safe alternative, allowing the agent to learn from rejected actions without executing them.

These mechanisms are evaluated against unshielded learning, fixed replacement strategies, intervention penalties, and alternative feedback mechanisms.

All shield-off evaluations use frozen policies without a safety shield, action mask, or external planner selecting their actions.

## Experimental Results

### Experiment 1: Safety Learning

- 10 training seeds
- 100,000 training steps per run
- 63,910 total evaluation episodes

On unseen layouts with the shield removed, corrective margin feedback substantially reduced collisions.

| Method | Success ↑ | Collision ↓ | Timeout ↓ |
|---|---:|---:|---:|
| Highest-Q | 3.04% | 74.97% | 21.99% |
| Adaptive Replacement | 2.80% | 73.85% | 23.34% |
| Intervention Penalty | 0.44% | 44.12% | 55.44% |
| Highest-Q + Margin | 8.48% | 3.45% | 88.07% |
| Fixed-Target Margin | 13.92% | 5.54% | 80.54% |

Corrective feedback improved independently learned safety, although frequent timeouts indicated limited navigation capability.

### Experiment 2: Navigation

- 3 training seeds
- Shared supervised initialization
- 20,000 sampled training transitions per run
- Symmetry-based inference
- 12 unseen layouts
- 14,265 evaluation episodes per method

| Method | Success ↑ | Collision ↓ | Timeout ↓ |
|---|---:|---:|---:|
| Unshielded DQN | 68.26% | 0.00% | 31.74% |
| Random Safe | 23.07% | 76.90% | 0.03% |
| Highest-Q | 21.27% | 78.72% | 0.01% |
| Intervention Penalty | 2.67% | 57.67% | 39.66% |
| Adaptive Replacement | 21.18% | 78.80% | 0.01% |
| Highest-Q + Margin | 83.39% | 0.33% | 16.28% |
| Adaptive Replacement + Margin | 83.56% | 0.38% | 16.06% |
| Random Safe + Margin | 85.16% | 0.26% | 14.58% |
| Fixed Boltzmann + Margin | 83.46% | 0.31% | 16.23% |

### Key Findings

Corrective margin feedback is the strongest supported mechanism for reducing shield dependence. Adaptive replacement alone does not consistently outperform fixed replacement strategies.

The two experiments use distinct training and evaluation protocols. Their results demonstrate the importance of distinguishing independently learned safety from successful navigation.

## Reproducibility

The repository includes trained checkpoints, experimental results, and verification utilities.

```bash
python project.py verify
```

This workflow checks the Gymnasium environment, reference dynamics, saved-model trajectories, and original ten-seed evaluation without retraining.

## Figures

```bash
python project.py figures
```

Generates the Study A plots and Study B outcomes in `figures/` using saved CSVs, without retraining. Use `training_curves_focused.png` for the three-method comparison in the report, or `training_curves.png` for all eleven configurations. The archived result files remain unchanged.

## Training From Scratch (Optional)

To reproduce the original controlled training protocol:

```bash
python reproduce.py core
```

Retraining is not required for the interactive demonstration or saved-model verification. Results from fresh training runs may vary across hardware and software environments.

## Technologies

- Python
- PyTorch
- Gymnasium
- NumPy
- Matplotlib
- HTML and JavaScript
