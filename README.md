
# Learning-Aware Action Replacement for Reducing Shield Dependence in Reinforcement Learning

**Abhiram Metuku, Sai Malkireddy, Sriram Vema**

This project investigates how unsafe-action replacement strategies influence the safety learned by a reinforcement learning agent. Using Double DQN in a 10×10 GridWorld, we evaluate whether adaptive action replacement and intervention-conditioned corrective feedback can reduce dependence on a safety shield.

The objective is to learn policies that maintain safe behavior independently when the shield is removed during deployment.

## Installation

**Requirements:** Python 3.10 or later.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-navigation.txt
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\activate`.

## Quick Start

Pretrained model checkpoints are included in the repository. No training is required to run the interactive demonstrations.

```bash
python project.py
```

Open **http://localhost:8772** in your browser.

The interactive interface allows users to:

- Compare trained policies with the safety shield enabled and disabled.
- Evaluate policies under identical environments and starting conditions.
- Generate unseen layouts to examine policy generalization.
- Compare corrective feedback and navigation refinement strategies.

Keep the terminal running while using the interface. Press `Ctrl+C` to stop the server.

Individual demonstration trajectories illustrate policy behavior; quantitative findings are based on recorded experimental benchmarks.

## Methodology

The agent uses Double DQN with an action-replacement safety shield. When an unsafe action is proposed, the shield selects a safe alternative before execution.

The investigated methods include:

| Method | Description |
|---|---|
| Random-Safe | Uniform sampling among safe replacement actions. |
| Highest-Q | Selection of the highest-valued safe action. |
| Intervention Penalty | Penalization of shield interventions during training. |
| Adaptive Mixture | Learning-aware adjustment between Random-Safe and Highest-Q replacement. |
| FABR | Adaptive Boltzmann sampling over safe replacement actions. |
| Corrective Margin Feedback | Explicitly ranks blocked unsafe actions below the highest-valued safe alternative. |
| SAPA | Safe-action preference anchoring to improve preferences among safe actions. |
| All-Unsafe Feedback | Extends corrective margin supervision across shield-identified unsafe actions. |

All shield-off evaluations use frozen policies without a safety shield, action mask, or external planner selecting actions.

## Experimental Results

### Controlled Safety Evaluation

The original controlled study evaluates replacement and feedback strategies across ten training seeds using 50,000 training steps per run.

Adding corrective margin feedback to Highest-Q replacement reduced unseen-map collisions from **75.0% to 3.4%**. Goal completion remained limited to 8.5%, motivating further investigation of navigation performance.

### Navigation Evaluation

A separate exploratory study incorporates demonstration-based initialization, simulator-state sampling, and symmetry-based inference.

Shield-off results across 12 unseen layouts and three training seeds:

| Method | Success ↑ | Collision ↓ |
|---|---:|---:|
| Unshielded | 68.26% | 0.00% |
| Highest-Q | 21.27% | 78.72% |
| FABR | 21.18% | 78.80% |
| Highest-Q + Margin | 83.39% | 0.33% |
| FABR + Margin | 83.56% | 0.38% |
| Random-Safe + Margin | 85.16% | 0.26% |

### Generalization

Frozen policies were evaluated on six additional unseen layouts without retraining.

| Method | Success ↑ | Collision ↓ |
|---|---:|---:|
| Highest-Q + Margin | 76.66% | 0.46% |
| FABR + Margin | 76.05% | 0.40% |

A state-level decision audit additionally found that corrective margin feedback reduced greedy unsafe-action selection from approximately 20% to 0.10%.

### Navigation Refinement

A separate three-seed exploratory experiment evaluates preference anchoring and extended corrective feedback across six new layouts.

| Method | Success ↑ | SPL ↑ | Collision ↓ |
|---|---:|---:|---:|
| Margin | 74.14% | 32.67% | 0.64% |
| Margin + SAPA | 74.41% | 41.85% | 1.49% |
| All-Unsafe + SAPA | 77.10% | 43.64% | 1.72% |

SPL (Success weighted by Path Length) measures navigation efficiency while accounting for successful goal completion.

### Key Findings

- Corrective margin feedback substantially reduces unsafe behavior across replacement strategies.
- Adaptive replacement alone does not consistently outperform fixed replacement.
- Reduced collision rates do not necessarily translate into successful navigation.
- Preference anchoring and extended corrective feedback improve navigation efficiency in exploratory experiments, with accompanying safety tradeoffs.

The controlled and exploratory navigation studies use distinct experimental protocols and are evaluated separately.

## Reproducibility

Run the verification workflow using the included checkpoints:

```bash
python project.py verify
```

This verifies the Gymnasium environment, reference dynamics, saved-model trajectories, and original ten-seed evaluation without retraining.

Additional benchmark reproduction commands:

```bash
python project.py verify-navigation
python project.py verify-generalization
python project.py audit-decisions
```

## Full Retraining (Optional)

To reproduce the original controlled training protocol from scratch:

```bash
python reproduce.py core
```

Retraining is not required for interactive demonstrations or saved-model evaluation. Newly trained models may produce numerical differences across hardware platforms and software environments.
