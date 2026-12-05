
# Learning-Aware Action Replacement for Reducing Shield Dependence in Reinforcement Learning

**Abhiram Metuku · Sai Malkireddy · Sriram Vema**

This project investigates how unsafe-action replacement strategies influence the safety learned by a reinforcement learning agent. Using Double DQN in a 10×10 GridWorld, we evaluate whether adaptive action replacement and intervention-conditioned corrective feedback can reduce dependence on a safety shield during deployment.

Our experiments compare fixed and adaptive replacement strategies, intervention penalties, corrective margin feedback, and adaptations of existing safe reinforcement learning methods.

## Installation

**Requirements:** Python 3.10+

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-navigation.txt
```

For Windows, use `py -m venv .venv` and `.venv\Scripts\activate`.

## Quick Start

Pretrained checkpoints are included in the repository. All interactive demonstrations can be run without retraining.

| Command | Demonstration | URL |
|---|---|---|
| `python project.py` | Shield-on/off policy evaluation | http://localhost:8772 |
| `python project.py compare` | Comparison with existing safety methods | http://localhost:8773 |
| `python project.py navigation` | Navigation and corrective feedback comparison | http://localhost:8774 |

Open the corresponding URL in a browser.

The main demonstration allows users to compare trained policies with and without safety shielding under identical starting conditions. Select **New unseen map** to evaluate frozen policies on a newly generated environment.

Press `Ctrl+C` to terminate the server before launching another demonstration.

## Methodology

The underlying agent uses Double DQN with an action-replacement safety shield. When the agent proposes an unsafe action, the shield selects a safe alternative before execution.

We investigate the following mechanisms:

- **Fixed Action Replacement:** Random-safe and Highest-Q replacement strategies.
- **Adaptive Action Replacement (FABR):** Learning-aware Boltzmann sampling over safe replacement actions.
- **Intervention Penalty:** Penalization of shield interventions during training.
- **Corrective Margin Feedback:** A hinge-loss objective that explicitly ranks blocked unsafe actions below the highest-valued safe alternative.
- **Safe-Action Preference Anchoring (SAPA):** A training-only objective that encourages useful preferences among shield-approved actions.
- **All-Unsafe Feedback:** Extended margin supervision over unsafe actions identified by the shield.

Safety and navigation performance are evaluated using frozen policies with the shield removed. No external planner or action mask selects actions during evaluation.

## Experimental Results

### Controlled Safety Evaluation

The original controlled experiment evaluates replacement and feedback strategies across ten training seeds using 50,000 training steps.

Adding corrective margin feedback to Highest-Q replacement reduced unseen-map collisions from **75.0% to 3.4%**. Goal completion remained limited to 8.5%, motivating further investigation of navigation performance.

### Navigation Evaluation

A separate exploratory experiment incorporates demonstration-based initialization, simulator-state sampling, and symmetry-based inference.

The following results are obtained across 12 unseen layouts and three training seeds with the shield removed.

| Method | Success ↑ | Collision ↓ |
|---|---:|---:|
| Unshielded | 68.26% | 0.00% |
| Highest-Q | 21.27% | 78.72% |
| FABR | 21.18% | 78.80% |
| Highest-Q + Margin | 83.39% | 0.33% |
| FABR + Margin | 83.56% | 0.38% |
| Random-Safe + Margin | 85.16% | 0.26% |
| ADVICE Adaptation | 67.98% | 0.00% |
| Action Masking Adaptation | 21.96% | 78.04% |

### Generalization

On six additional unseen layouts, Highest-Q + Margin and FABR + Margin achieved success rates of 76.66% and 76.05%, respectively, with collision rates below 0.5%.

A state-level decision audit further demonstrated that corrective margin feedback reduced greedy unsafe-action selection from approximately 20% to 0.10%.

### Findings

Corrective margin feedback consistently improves independently learned safety across replacement strategies. Adaptive replacement alone does not establish superiority over fixed replacement.

Exploratory preference-anchoring and all-unsafe feedback experiments demonstrate potential improvements in navigation efficiency, with accompanying safety and completion tradeoffs.

The controlled and exploratory navigation studies use distinct experimental protocols. Existing safety-method baselines are evaluated as adaptations rather than exact reproductions.

## Reproducibility

Verify the Gymnasium environment, reference dynamics, saved-model trajectories, and original ten-seed evaluation:

```bash
python project.py verify
```

Individual evaluation and verification commands:

| Command | Description |
|---|---|
| `python project.py check-gym` | Environment and dynamics validation |
| `python project.py verify-core-fast` | Original controlled evaluation |
| `python project.py verify-navigation` | Navigation benchmark evaluation |
| `python project.py verify-generalization` | Additional unseen-layout evaluation |
| `python project.py audit-decisions` | State-level safety evaluation |
| `python project.py test-core` | Core test suite |

These commands use included checkpoints and do not require retraining.

## Training

To reproduce the original controlled training protocol:

```bash
python reproduce.py core
```

To run the original tests and saved-model evaluation:

```bash
bash reproduce.sh --no-quick
```

To train a navigation variant:

```bash
python project.py train-extension --method fabr_margin --seed 42 --output results/navigation_retrain
```

Full retraining is optional. Newly trained models may differ numerically across hardware platforms and software environments.
