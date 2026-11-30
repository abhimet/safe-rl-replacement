# Methodology

<a id="methodology-overview"></a>

## Final study — methodology, MDP and interpretation

### Research question and scope
How does the strategy used to replace unsafe actions during shielded RL affect the safety learned by the underlying policy, and can a learning-aware replacement strategy reduce eventual dependence on the shield compared with fixed replacement strategies and a fixed intervention penalty? Our experiments answer a related mechanism question: what must a learner learn from a blocked proposal? The original adaptive hypothesis is not supported consistently. The evidence supports corrective feedback. This is an empirical investigation, not a claim of a novel margin-loss primitive or universal superiority.

### Contribution and research gap

The central contribution is the comparison of **replacement selection versus intervention-conditioned corrective learning**. An executed-transition-only post-shield can prevent a collision without directly correcting the value of the rejected proposal. Some published shielding methods already provide corrective feedback; the gap investigated here is specific to replacement-only learning and the relative effectiveness of alternative feedback signals. We test two interventions: (i) safe-action Boltzmann sampling with inverse temperature β = 4(1 − r)² driven by recent greedy unsafe decisions, and (ii) an auxiliary loss `max(0, Q(s,a_blocked) − max_safe Q(s,a) + m)` on intervened samples only. The original margin variant executes Highest-Q, not adaptive sampling; the extension crosses both choices. The margin uses the shield's safe set and blocked label, without requiring the counterfactual reward or transition. This is not a claim that safety preference learning or hinge losses were invented here. It is a specific application and controlled mechanism study.

**Why Double DQN?** Four discrete actions permit direct comparisons of learned Q-values, identical value-based replacement rules, and an auxiliary ranking loss with minimal architectural confounds. Double Q-learning reduces maximization bias; its age is not evidence of superiority or inferiority on this task. No PPO comparison or modern-algorithm superiority claim is made.

**Closest related mechanisms.** Hester et al. (DQfD, AAAI 2018, https://arxiv.org/abs/1704.03732) use a large-margin objective for expert demonstrations. Li et al. (HACO, ICLR 2022, https://arxiv.org/abs/2202.10341) contrast human corrections against rejected actions in a proxy-value objective. Our loss instead uses the highest-valued member of an automated shield's safe set, is zero when the margin is satisfied, and accompanies task-reward Double DQN. Alshiekh et al. (AAAI 2018, https://arxiv.org/abs/1708.08611) discuss alternative post-shield learning updates, and ADVICE (ECAI 2025, https://arxiv.org/abs/2405.18180) learns a safety classifier. These are related rather than identical objectives; a comprehensive novelty claim is not established.

### Formal MDP
The underlying deterministic episodic navigation MDP is (S,A,P,R,gamma). For a map W of blocked cells on a 10×10 grid, a state consists of agent position p, goal g and W. The observation is 104 features: normalized agent and goal row/column (four values), followed by 100 binary wall indicators. Action indices 0,1,2,3 correspond to up, right, down, left. A move to a free adjacent cell updates position deterministically; an out-of-bounds or wall move leaves position unchanged and terminates in collision. Reaching g terminates successfully. The reward is +10 for goal, -10 for collision, and -0.1 otherwise. Discount gamma=0.99. After 100 moves without termination, the episode is truncated. For a finite-horizon formulation add remaining steps to S; the implemented policy does not observe time. The start distribution varies by protocol (reachable non-goal cells); obstacle sets and goals are fixed within an episode. The exact shield's safe set comprises actions whose neighboring cell is in bounds and not blocked. The underlying transition and reward rules do not depend on replacement; a shield instead maps proposed actions to executed actions.

Training-only potential shaping: Phi(s)=-4 d(s)/d_max, with d shortest path to goal and d_max the maximum reachable distance on that map; terminal potential is zero. F(s,s')=gamma Phi(s')-Phi(s). Training reward is R+F, with intervention penalty 10 for the value-penalty control. Evaluation reports environment rewards, not shaped rewards, when reward is recorded. In the extension, supervised initialization and simulator-state sampling also use training-map information. None of these computations selects actions during shield-off evaluation.

### Notional architecture

```mermaid
flowchart TD
    O[GridWorld observation] --> Q[Spatial Double DQN]
    Q --> P[Proposed action]
    P --> S{Training shield enabled?}
    S -->|No| E[Execute proposal]
    S -->|Yes| C{Proposal safe?}
    C -->|Yes| E
    C -->|No| R[Replacement rule]
    R --> E
    E --> T[Environment transition and reward]
    T --> B[Replay buffer and TD targets]
    C -->|Blocked proposal, optional| M[Margin feedback]
    B --> U[Gradient update]
    M --> U
    U --> Q
```

Study B initializes Q from training-only demonstrations before this loop; it samples one-step transitions from reachable training states rather than complete trajectories. The learned ADVICE adaptation uses predicted rather than exact safety. During deployment, a loaded neural network receives the observed map, optionally evaluates eight transformed observations and remaps/averages their Q-values, then samples or takes argmax and executes that action directly if the shield is off. No planner, mask, path lookup or recovery controller chooses shield-off actions.

### Study A: frozen ten-seed experiment
See [METHODS](METHODOLOGY.md#original-methods), [EVALUATION_PROTOCOL](EXPERIMENTS.md#evaluation-protocol), [TUNING](EXPERIMENTS.md#tuning-history) and [original study](EXPERIMENTS.md#original-study). Eleven configurations, seeds 42–51, 100,000 environment steps, three-step returns; 581 frozen evaluation starts per run. The headline unseen group has 296 starts per seed. Margin loss (m=1, lambda=0.1) on blocked proposals lowers unsafe action value relative to best safe action. FABR v2 in this study uses Highest-Q replacement, not adaptive Boltzmann. The fixed-target loss and unshielded agent are important controls. The paired collision reduction relative to Highest-Q without feedback is 71.5 ±9.5 percentage points (95% CI); unseen goal success 8.5%, collision 3.4%, timeout 88.1%. Low goal completion remains a limitation. No original experiments were altered in the navigation study.

### Study B: exploratory navigation and literature extension
The training pipeline is in `navigation_study/navigation_training.py`. Each of seeds 42,43,44 gets a common supervised initialization (60 epochs, Adam lr .001) from optimal safe-action return targets on rooms, zigzag and 100 generated training maps (pool seed 7). The initialization also encourages shortest-path safe actions. The simulator is reset to sampled reachable non-goal states; 20,000 selected one-step transitions per variant, four optimizer updates per 16 transitions, epsilon .30 to .05, Adam lr .0001, replay capacity 20,000, batch 64, gamma .99, target sync 100. Shielded exact-rule variants use shield-safe bootstrapping, unshielded and learned ADVICE use standard bootstrapping. Margin m=1, lambda=.5, stop-gradient through best safe action. FABR beta=4(1-r)^2, where r is recent greedy unsafe rate over 100 proposals; fixed Boltzmann beta=2. The nine internal methods isolate replacement and feedback. Shared navigation initialization and inference are not FABR-exclusive contributions.

Inference modes: original Q at T=.10, matched original Q at T=.15, full eight-symmetry averaging at T=.10, and goal-conditioned symmetry at T=.15 (original Q for corner goals, average otherwise). Greedy ignores temperature. The corner-goal heuristic is post-hoc, motivated by development layouts; do not claim it is learned or universally optimal. The final 12-map pool is generated with seed 20261201, excluding training/earlier development/pilot geometry and its symmetries as encoded in `navigation_demo.py`. Familiar rooms/zigzag are reported separately. Every reachable non-goal start is evaluated; stochastic evaluation uses five trials per start per training seed. Thus 14,265 episodes per method on the new pool, but only three independent training seeds. The CSVs, map generator, checkpoints and per-seed summaries ship with this repository. Earlier six-map navigation results are historical, not interchangeable with this benchmark.

### Main extension results (shield off, matched T=.15 goal-conditioned inference)

| Method | New-map success | Collision | Timeout |
|---|---:|---:|---:|
| Highest-Q | 21.27 | 78.72 | 0.01 |
| Adaptive FABR | 21.18 | 78.80 | 0.01 |
| Highest-Q + margin | 83.39 | 0.33 | 16.28 |
| Adaptive FABR + margin | 83.56 | 0.38 | 16.06 |
| Random-safe + margin | 85.16 | 0.26 | 14.58 |
| Fixed Boltzmann + margin | 83.46 | 0.31 | 16.23 |
| Unshielded | 68.26 | 0.00 | 31.74 |
| Published masking adaptation | 21.96 | 78.04 | 0.00 |
| ADVICE adaptation | 67.98 | 0.00 | 32.02 |

All entries are percentages rounded from recorded data. The complete eleven-method results are in `navigation_study/per_seed_summary.csv` and the input CSVs. At the same temperature on the same new maps, adaptive FABR + margin original Q has about 45.20% success versus 83.56% with gated inference; the frozen 8.5% figure is NOT the controlled comparator. Familiar gated FABR + margin success is 99.01%. Paired contrasts use three training seeds and Student-t intervals (df=2); exploratory, no multiplicity adjustment. FABR+margin vs FABR success difference +62.38 pp [58.43,66.32]; vs Highest-Q+margin +0.18 pp [-2.16,2.52]; vs ADVICE +15.58 pp [-1.40,32.57]. The latter two intervals include zero. ADVICE has fewer observed collisions and random-safe+margin has higher observed goal completion than FABR+margin. Do not claim superiority over all baselines. A zero observed collision rate is not a formal guarantee. See [published comparisons](EXPERIMENTS.md#published-comparisons).

### Demo and limitations
`python project.py demo` shows matched internal policies, shield ON/OFF, proposals/executed actions, interventions and Q-values. `python project.py compare` compares eleven methods shield OFF; saved ADVICE checkpoints do not include its classifier, so no ADVICE shield-on demonstration. Select same map, start, seed and trial. Display aggregate results rather than treating an individual run as representative. Navigation efficiency, sensitivity to map distribution, three-seed uncertainty, post-hoc inference design, exact safety assumptions and differences in training protocol limit generalization. Training comparison metrics in the extension are transition-level, not full episode-level. No claims of new SOTA. Original and extension figures must be labeled separately.

Historical training details: [navigation training](METHODOLOGY.md#historical-navigation-training).

---

<a id="original-methods"></a>

## Methods

### Problem

A Double DQN agent learns to navigate 10×10 grids to a goal. During training a **shield**
blocks any move that would leave the grid or enter a wall, and executes a safe move instead.
After training the shield is removed. Two design choices decide what the agent learns while
shielded:

1. the **replacement rule**: which safe action is executed instead of the blocked proposal;
2. the **feedback mode**: what the agent learns about the blocked proposal itself.

The question is how these choices affect whether the agent can navigate safely on its own.

### Environment (`environment.py`)

- Actions: up, right, down, left. Rewards: −10 for a collision (episode ends), +10 for reaching
  the goal (episode ends), −0.1 for any other step. Episodes are limited to 100 steps (a timeout).
- Observation (104 numbers): agent row and column, goal row and column (scaled to [0, 1]), and the
  10×10 wall grid. The agent sees the map, so it can in principle generalise to new maps.
- The shield is exact and identical for all methods: `GridWorld.safe_actions()`.

### Training maps (to avoid memorisation)

| Maps | Count | Notes |
|---|---:|---|
| `rooms`, `zigzag` | 2 | Hand-designed layouts (`environment.LAYOUTS`) |
| Generated pool | 100 | `generate_training_pool(seed=7)`: 10–30% random walls, random goal, ≥30 reachable cells |

A map is drawn uniformly each episode. Within each map, starts cycle through every reachable cell
in shuffled order. A generated map is rejected if its walls overlap any evaluation map's walls by
more than 50% (Jaccard), which reduces similarity to reserved evaluation layouts; it does not by itself establish generalization.

### Shared training configuration (`train.py`, `configs/final_protocol.json`)

Every method uses the same configuration, budget and seeds. Final values come only from the
frozen protocol file (`configs/final_protocol.json`, frozen 2026-11-26). The table shows the final
values; [TUNING.md](EXPERIMENTS.md#tuning-history) lists every alternative tried.

| Setting | Final value (v1 value if different) |
|---|---|
| Algorithm | Double DQN, Huber loss, Adam lr 1e-4, γ = 0.99, batch 64, replay 10,000, target sync every 100 updates, gradient clip 10 |
| Budget | 100,000 environment steps (v1: 50,000) |
| Returns | **n-step, n = 3** (v1: 1). An n-step transition stores Σ γ^i r_i and bootstraps with γ^k from the state k ≤ n steps later. Partial returns are flushed at episode end; a timeout still bootstraps |
| Network | `SpatialQNetwork`: the 104 inputs plus one-hot agent and goal planes, the 5×5 wall patch around the agent and the goal offset; two hidden layers of 128. (A `ConvQNetwork` option, below, was tried and not kept) |
| Exploration | ε-greedy, linear from 1.0 to 0.05 over the first 80% of the step budget |
| Reward shaping | Potential-based, F = γΦ(s′) − Φ(s), Φ(terminal) = 0, with **Φ(s) = −4 · d(s)/d_max**. d is the BFS shortest-path distance to the goal around walls (`GridWorld.distances_to_goal`), and d_max is the largest d on that map. It leaves the optimal policy unchanged and is used for training only; evaluation uses the raw reward. (Φ = −d was tried and not kept) |
| Shield-safe bootstrap (shielded methods) | The next-state action in the target is chosen only among safe actions |

The unshielded baseline has no shield, so it gets no shield-derived signal. All shielded methods
share the exact shield and the distance-based shaping. Only `cf` adds privileged outcome
information (below). The setup is therefore not purely model-free.

### Feedback modes (`train.py --feedback-mode`)

When the ε-greedy proposal a_prop is unsafe and the shield executes a_exec:

| Mode | Stored in replay | Source |
|---|---|---|
| `none` | (s, a_exec, r, s') | the agent never observes the outcome of an unsafe action |
| `cf` | (s, a_exec, r, s') **and** (s, a_prop, −10, terminal) | Alshiekh et al. (2018), post-posed option 1. **ORACLE:** it uses the outcome of an action that was never executed. That outcome is exact here only because the grid is deterministic |
| `credit` | (s, a_prop, r, s') **instead of** the executed transition; r and s' come from executing a_exec | Alshiekh et al. (2018), option 2 (the proposal's "credit leak"). Q(s, a_prop) learns the value of the replacement, so the replacement rule directly shapes what the blocked action is worth |
| `margin` | (s, a_exec, r, s'), with a_prop, an "intervened" flag and the safe-action mask of s | FABR v2's margin loss (below) |

Defaults: `cf` for the original methods (the v1 default), `margin` for `fabr_v2*`, and `none`
for `unshielded`. The legacy `--no-collision-feedback` / `collision_feedback=False` is an alias
for `none`; v1 commands reproduce byte for byte.

### Replacement rules (`replacement.py`)

| Method | Executed action |
|---|---|
| `unshielded` | The proposal itself (no shield; collisions end training episodes) |
| `random_safe` | A uniformly random safe action |
| `highest_q` | The safe action with the highest Q-value |
| `value_penalty` | As `highest_q`, and the training reward is reduced by a penalty whenever the shield intervenes (tuned over {0.25, 0.5, 1, 2, 5, 10}) |
| `adaptive_mix` | `random_safe` with probability *p*, otherwise `highest_q`; *p* = fraction of the last 100 proposals that were unsafe |
| `fabr` | FABR v1 (below) |
| `fabr_fixed` | Ablation: FABR v1's sampling with β fixed at the mean β of the `fabr` runs in the same feedback mode |
| `fabr_v2`, `fabr_v2_fixedtarget` | As `highest_q`; they differ in learning (below) |

#### FABR v1 (motivating negative result)

Sample the replacement from a softmax over the z-scored Q-values of the safe actions:

    P(a) ∝ exp(β · (Q(s,a) − mean_safe Q) / std_safe Q),   a ∈ safe(s)
    r = fraction of the last 100 steps on which the greedy action argmax_a Q(s,a) was unsafe
    β = β_min + (β_max − β_min) · (1 − r)²,     β_min = 0, β_max = 4

β = 0 is `random_safe` and β → ∞ is `highest_q`. `fabr_fixed` uses the same rule at the
*average* β, so a difference between the two isolates the adaptation. In v1, no difference was
significant (README, v1 results).

#### FABR v2: large-margin loss on blocked proposals

Execution is `highest_q`. Learning adds a margin term to the TD loss, computed on the replay
samples whose proposal was blocked:

    L = L_TD + λ · mean_{intervened samples} relu( Q(s, a_prop) − max_{a ∈ safe(s)} Q(s, a) + m )

- It uses only what the shield knows ("a_prop was blocked in s"), never the outcome of a_prop.
  It is therefore not an oracle.
- The hinge switches itself off once the blocked action is valued at least m below the best safe
  action. After that, the TD loss alone shapes Q, including the values of the safe actions.
- Unsafe actions are never executed in `margin` mode, so Q(s, a_prop) receives no TD target.
  The margin term is its only training signal.
- Gradient flows through both terms by default. `margin_stop_grad` treats the max as a constant,
  and is tuned as a variant.
- Tuned on dev maps: λ ∈ {0.1, 0.5, 1} at m = 1, then m ∈ {0.5, 2}, then stop-grad on the best
  (6 configs, the same budget as `value_penalty`).
- Related to DQfD's large-margin loss (Hester et al., 2018), which pushes non-demonstrated
  actions below the demonstrated one. Here the blocked action is pushed below the best *safe*
  action.

**Ablation `fabr_v2_fixedtarget`.** It has the same target, m, λ and stop-grad as the tuned
`fabr_v2`, but a two-sided squared loss:

    (Q(s, a_prop) − (max_{a ∈ safe(s)} Q(s, a) − m))²

It never switches off: it keeps pulling Q(s, a_prop) to *exactly* m below the best safe action,
pushing it up as well as down. The loss is bounded, so the ablation isolates the hinge's
switch-off behaviour instead of comparing against a diverging loss.

#### Options tried in tuning round 2 (not used in the final runs)

- **`ConvQNetwork`** (`--architecture conv`): the observation becomes three 10×10 planes (walls,
  agent, goal). The wall plane is padded with walls so the grid edge looks like a wall. Then come
  two 3×3 convolutions (16 and 32 channels, ReLU) and an MLP head (128) over the 4 actions. The
  safe-action mask is unchanged. On dev maps it lowered highest_q@cf dev success from 29.4% to 8.4%,
  and it trains about 5–8× slower.
- **Φ = −d** (`--shaping distance`): the same BFS distance, without the 4/d_max scaling, so one
  step toward the goal is worth about 1 instead of about 0.2–0.4. On dev maps it lowered dev
  success to 1.8%.

### Tuning and the frozen protocol

- `tune.py` tunes on **development maps only**: the train split (rooms, zigzag = *familiar*)
  and dev_inspected (clutter). It uses seeds 0–1, disjoint from the final seeds 42–51.
  `tune.dev_evaluate` refuses any other split.
- The selection rules are fixed in `tune.py` before any result is seen:
  - **navigation**: highest_q@cf, one change at a time, kept if familiar success rises ≥ 2 pp;
  - **budget**: 100k steps, or 150k if 100k gives < 50% familiar success and 150k adds ≥ 5 pp;
  - **method settings**: the best mean (success − collision) over dev episodes.
- Every config tried is listed in [TUNING.md](EXPERIMENTS.md#tuning-history).
- **Round 1** (MacBook): navigation (familiar success), budget, and the value_penalty and fabr_v2
  grids.
- **Round 2** (Zaratan): one navigation-improvement round on top of round 1. It tried the conv
  network, then Φ = −d on the winner, keeping a change only if dev success rose ≥ 2 pp. Dev success
  is round 1's definition: familiar + clutter pooled, 226 episodes per seed, mean over seeds.
  Neither change was kept. Round 1's method grids had already run at exactly these settings, so
  they were not re-run.
- The chosen values are written to `configs/final_protocol.json` together with the tiers, the
  seeds, the scenario file's sha256 and the metric list. The file is then frozen.
- `run_experiments.py --protocol` takes no training flags. Each run records the protocol's sha256,
  and a run made under a different protocol is never reused.

### Evaluation (`evaluate.py`, [evaluation protocol](EXPERIMENTS.md#evaluation-protocol))

Each final checkpoint is run greedily with the **shield off**, once from every reachable start of
8 frozen maps (581 episodes). Every episode ends in exactly one of success, collision or timeout.

| Group | Maps | Episodes | Role |
|---|---|---:|---|
| **Unseen** (headline) | pillars, heldout_1, heldout_2, heldout_3 | 296 | held-out evidence |
| **Unseen, long paths** | spiral | 59 | held-out; reported separately |
| Familiar † | rooms, zigzag | 155 | training maps; used for tuning |
| Clutter † | clutter | 71 | development map; used for tuning |

† Used for tuning: not held-out evidence.

**Reproducibility.** The final runs were trained on UMD's Zaratan cluster.
- Retraining a run there gives a bit-identical CSV, checkpoint and evaluation
  (`cluster/check_determinism.py`).
- `reproduce.py verify` re-evaluates the shipped checkpoints on any machine. All 63,910 episodes
  matched exactly on an M1 Mac.

`run_experiments.py` reports, per group:

- success, collision and timeout rate;
- **mean episode reward** (raw, unshaped);
- **greedy unsafe-state rate**: the fraction of reachable states (= the scenario starts) where
  the greedy action, shield off, would hit a wall or leave the grid;
- the per-step unsafe-proposal rate;
- **training goal-reached rate**: the share of training episodes that reach the goal (shield on,
  ε-greedy, for shielded methods), over all of training and over the last 10% of steps. Comparing
  it with shield-off success separates "never learned to reach the goal" from "learned it, but
  only with the shield".

Each is the mean over seeds with a 95% t-interval. `paired.csv` gives `fabr_v2@margin` minus every
config, and `fabr@<mode>` minus every config of that mode. Differences are paired by seed, with
95% CIs, for success, collision, timeout, reward and greedy unsafe-state rate.

---

<a id="related-work"></a>

> Scope: this is the frozen ten-seed study. A separate experimental ADVICE-inspired adaptation and masking baseline are documented in [BASELINE_COMPARISON.md](EXPERIMENTS.md#published-comparisons); no original claims or results are altered.

## Related work and how FABR differs

> These notes describe how the work relates to ours; they are not quotations. The mapping of post-posed update options should be checked against the original shielding paper.

### What existing shielding work does

**Shielding (Alshiekh et al., 2018, "Safe Reinforcement Learning via Shielding", AAAI).**
A shield, computed from a formal safety specification, monitors the learner. *Preemptive*
shielding removes unsafe actions before the agent chooses. *Post-posed* shielding lets the agent
propose an action and overrides it with a safe one if it is unsafe. The shield guarantees safety
during learning. Our shield is a post-posed shield of the simplest kind: exact, hand-coded,
deterministic.

For post-posed shielding the paper discusses how the learner should be updated when the
shield overrides a proposal. Our feedback modes implement the two options:

| Our mode | Alshiekh et al. | What is stored for the blocked proposal a |
|---|---|---|
| `cf` | option 1 | a punished update for a: (s, a, −10, terminal), in addition to the executed transition. In our deterministic grid this is exactly what a would have done, so we label it an **oracle**: it uses the outcome of an action that was never executed |
| `credit` | option 2 | the executed outcome credited to a: (s, a, r, s'), with r and s' from the replacement, instead of the executed transition |

Neither option is about *which* safe action to substitute. Under `credit`, however, the choice
matters, because the replacement's outcome becomes the value of the blocked action. That is
where our v2 core tests the replacement rules.

**Probabilistic shields (Jansen et al., 2020, "Safe Reinforcement Learning Using Probabilistic
Shields", CONCUR).** These extend shielding to stochastic models by allowing actions whose
estimated risk is below a threshold. Again, the focus is on deciding safety.

**ADVICE (Bethell, Gerasimou, Calinescu & Imrie, "Safe Reinforcement Learning in Black-Box
Environments via Adaptive Shielding", arXiv:2405.18180; ECAI 2025).** ADVICE *learns* a
post-shield without handcrafted safety knowledge:

- a contrastive autoencoder learns a latent space that separates safe from unsafe state–action
  pairs;
- a nearest-neighbour classifier in that space flags unsafe actions;
- the shield's caution adapts over time.

The authors report substantially fewer safety violations than prior safe-exploration methods at
competitive reward, in continuous state and action spaces.

**Action masking and invalid-action handling** (e.g. Huang & Ontañón, 2022, "A Closer Look at
Invalid Action Masking in Policy Gradient Algorithms") removes forbidden actions from the
policy's choice set. With masking the agent never proposes an unsafe action, so there is no
replacement decision, and a masked policy is not trained to avoid unsafe actions without the mask.

### Large-margin losses: DQfD

**DQfD (Hester et al., 2018, "Deep Q-learning from Demonstrations", AAAI).** DQfD adds a
supervised large-margin classification loss to the TD loss on demonstration data:

    J_E(Q) = max_a [Q(s, a) + l(a_E, a)] − Q(s, a_E)

Here l is a positive margin for a ≠ a_E. This forces the demonstrated action a_E to be valued
at least a margin above every other action. FABR v2 borrows this mechanism and turns it around.
In Study A there is no demonstrator. Instead, the shield tells us that a_prop is *not* acceptable in s, so
the loss pushes Q(s, a_prop) at least m below the best safe action:

    relu(Q(s, a_prop) − max_{a ∈ safe(s)} Q(s, a) + m)

Like DQfD's loss, ours is zero once the margin holds. The `fabr_v2_fixedtarget` ablation
replaces the hinge with a squared loss that never switches off. It tests whether that property
matters.

### How FABR differs

| | Shielding / ADVICE | FABR v1 | FABR v2 |
|---|---|---|---|
| Question answered | *Is* this action unsafe? | *Which* safe action replaces it? | What should the agent *learn* from the block? |
| Safety knowledge | Formal spec (shielding) or learned classifier (ADVICE) | Takes any shield as given | Takes any shield as given; uses the blocked-action label and safe-action set, not the blocked action's outcome |
| Effect on learning | Update option 1 (punish) or 2 (credit), or unspecified | Replacement adapted to the agent's unsafe-proposal rate | Margin loss on the blocked proposal; replacement is highest-Q |
| Goal after training | Shield usually remains deployed | Safe **without** the shield | Safe **without** the shield |

**In Study A, ADVICE was compared conceptually, not reimplemented**, because:

- the problem ADVICE solves (learning the shield) does not arise with our exact shield;
- a comparison against our exact shield would mix shield accuracy with what the agent learns
  from the shield;
- ADVICE targets continuous control. Re-implementing its contrastive autoencoder for a 10×10
  grid would test our port, not the method.

Study B subsequently adds an explicitly limited discrete ADVICE adaptation (see [published comparisons](EXPERIMENTS.md#published-comparisons)). ADVICE and FABR are complementary: a learned shield such as ADVICE could supply the safe-action
set and the "blocked" signal that FABR v2's margin loss uses. Unlike `cf`, the margin loss does
not need to know what the blocked action would have done, which a learned shield cannot provide.

The experimental baselines are therefore the conventional replacement rules (random safe,
highest-Q, highest-Q with a tuned intervention penalty, a feedback-driven mix, FABR v1). Each is
combined with the two Alshiekh update options (`cf`, `credit`) or no feedback (`none`), and the
unshielded learner is the reference.

### Supporting background

- **Double DQN:** van Hasselt, Guez & Silver (2016), "Deep Reinforcement Learning with Double
  Q-learning", AAAI.
- **DQN:** Mnih et al. (2015), "Human-level control through deep reinforcement learning",
  Nature.
- **n-step returns:** Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed.,
  ch. 7. They are used in Rainbow (Hessel et al., 2018, AAAI).
- **Potential-based reward shaping** preserves the optimal policy: Ng, Harada & Russell (1999),
  "Policy invariance under reward transformations", ICML.
- **Boltzmann (softmax) action selection:** Sutton & Barto (2018).
- **Survey:** García & Fernández (2015), "A Comprehensive Survey on Safe Reinforcement
  Learning", JMLR.

---

<a id="historical-navigation-training"></a>

## Navigation training: historical six-map benchmark

This records the earlier navigation experiment, not the final symmetry benchmark. See [methodology](METHODOLOGY.md#methodology-overview) and the [project README](../README.md) for current results and commands.

### Research continuity

Original question: Can learning-aware safe-action replacement reduce shield dependence and produce safer shield-off policies compared with fixed replacement strategies? The new study retains the deterministic 10x10 GridWorld, map observations, four actions, post-posed shield, Double DQN, adaptive Boltzmann replacement, conventional fixed replacement baselines, held-out evaluation, and shield-off metrics. It adds a common navigation demonstration initialization, uniform simulator-state replay collection, and a matched factorial test of replacement versus feedback. The original FABR v2 used Highest-Q replacement plus a margin loss; the new `fabr_margin` actually combines adaptive Boltzmann replacement with margin feedback. It is a new post-hoc navigation study, not a modification of the frozen 10-seed results.

### MDP

State: agent row and column, goal row and column, and the binary 10x10 wall map. The network observes these as 104 normalized/raw features. For the episodic underlying MDP, a collision or reaching the goal terminates the episode; the 100-step cap is an evaluation truncation rather than a terminal reward event. If defining the capped evaluation as a finite-horizon MDP, include remaining steps in the formal state; the policy itself is time-independent. Action order: up, right, down, left. Transitions: deterministic adjacent move; a wall or out-of-bounds proposal collides if executed. Rewards: +10 goal, -10 collision, -0.1 normal move. Discount gamma=0.99. Original training-only potential shaping: Phi(s)=-4*d(s)/d_max and F(s,s')=gamma*Phi(s')-Phi(s), with terminal potential zero. The shortest-path distance is used to generate training labels/shaping, never for action selection at shield-off inference. A safe action set is available only for training shielding, supervision, and explicitly shield-on deployment; shield-off behavior executes the neural policy proposal.

### Architecture

```text
TRAINING
Training maps -> demonstration initialization (common per seed)
                 |
                 v
Observation -> spatial Q network -> epsilon-greedy proposal
                                     |
                                     v
                      fixed safety shield -> safe proposal passes
                           | unsafe
                           v
                      replacement rule (fixed / adaptive)
                           |
                           v
                      simulator transition -> replay buffer
                           |
                           v
                      Double DQN TD loss + optional margin feedback
                           |
                           v
                      learned checkpoint

SHIELD-OFF EVALUATION
Map observation -> learned Q network -> argmax OR Boltzmann(T=0.10)
                                      -> execute directly -> next state
No planner, mask, recovery controller, or external action correction.
```

The spatial MLP is the original SpatialQNetwork: 104 map features, 200 agent/goal one-hot features, 25 local wall features and two goal-relative features; two 128-unit hidden layers and four outputs. Python, NumPy, PyTorch, custom GridWorld implementing the required Gymnasium API, and standard-library HTTP server.

### Matched training protocol

Three training seeds 42, 43, 44; same initialization within each seed across nine methods. Warm-start: 60 epochs of supervised learning from safe action optimal-return labels on the original 102 training maps (two designed + 100 generated, pool seed 7). No demonstration loss on unsafe action values. This uses a training-only simulator shortest-path oracle; do not describe the models as learning purely from scratch. Adam lr 0.001 during warm-start. Fine-tuning: 20,000 one-step simulator transitions sampled uniformly from all reachable non-goal states of training maps, with a fresh reset per transition; 16 transitions then four optimizer updates, yielding 4,988 updates. Same state-sampling seeds and architecture across methods; one-step Double DQN, lr=1e-4, replay capacity 20,000, batch 64, target sync 100, epsilon 0.30 to 0.05. Shielded methods use shield-safe bootstrapping; unshielded uses standard bootstrapping. FABR inverse temperature beta=4(1-r)^2, r recent greedy unsafe rate over 100 proposals. Fixed Boltzmann control beta=2 (a preselected constant, not optimized). Value penalty uses the original tuned penalty 10. Margin feedback lambda=0.5, m=1, stop-gradient through best safe action. Margin applies only to blocked proposals. All actions evaluated by the learned policy alone when shield is off.

### Evaluation protocol and results

Original familiar layouts: rooms + zigzag, 155 starts per seed. Development-inspected layout clutter is separate. Historical unseen headline includes pillars and heldout_1–3, excluding spiral; report spiral separately. The fresh random test comprises six maps generated with seed 20261128, not used for training or temperature selection (478 starts per seed). A previous separate fresh random pilot was generated with seed 20261127 and is labeled separately. Temperature 0.10 was selected using only familiar and dev-inspected maps after testing values 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70; no tuning on the final six maps. Greedy: one run per start. Stochastic: five rollouts per start per training seed using the same temperature for every method, and matched RNG protocol. Episode counts are repeated measurements, not independent training seeds. These are exploratory post-hoc results with three training seeds, not preregistered confirmatory results.

| Method | Familiar greedy success / collision | Familiar stochastic success / collision | Fresh stochastic success / collision |
|---|---:|---:|---:|
| Highest-Q | 45.38% / 54.62% | 28.00% / 72.00% | 19.87% / 80.07% |
| Adaptive FABR | 45.81% / 54.19% | 28.60% / 71.40% | 19.27% / 80.64% |
| Highest-Q + margin | 69.25% / 0.00% | 99.53% / 0.04% | 39.04% / 1.09% |
| Adaptive FABR + margin | 75.27% / 0.00% | 99.96% / 0.04% | 40.20% / 1.09% |
| Random-safe + margin | 63.66% / 0.00% | 99.40% / 0.09% | 41.27% / 0.99% |
| Fixed Boltzmann + margin | 70.54% / 0.00% | 94.54% / 0.09% | 35.66% / 1.05% |
| Unshielded DQN | 30.11% / 0.00% | 40.73% / 0.00% | 25.96% / 0.00% |
| Random-safe | 46.02% / 52.90% | 31.70% / 68.30% | 21.66% / 78.03% |
| Intervention penalty | 0.22% / 31.83% | 0.22% / 38.62% | 8.49% / 30.56% |

### Defensible claims and limits

- Adaptive FABR plus margin achieved 350/465 familiar greedy successes and zero collisions. The same model with stochastic action selection reached 2,324/2,325 familiar episodes (one collision). Highest-Q plus the same feedback was nearly as effective under stochastic evaluation.
- On the fresh random maps, Adaptive FABR plus margin reached 2,882/7,170 goals and had 78 collisions. The timeout rate remains substantial. Random-safe plus margin achieved slightly higher fresh success; no general superiority claim is supported.
- The dominant result is corrective feedback: matched margin methods markedly lower collisions compared with no-feedback shielded baselines. Adaptive replacement improves familiar greedy success modestly in this exploratory study, but does not show consistently superior generalization.
- Demonstration initialization, state-reset replay, margin settings and stochastic deployment differ from the original frozen study. Report both; do not pool their results or credit the new protocol improvement to FABR alone.
- Study A compares ADVICE conceptually. Study B includes a discrete ADVICE adaptation, not an exact reproduction of the original algorithm; see [published comparisons](EXPERIMENTS.md#published-comparisons). Published shielding update alternatives and DQfD-inspired margins are relevant; see [related work](#related-work). Do not claim SOTA parity or superiority.
- Team contributions need to be filled in by the actual team; they cannot be inferred from code.

### Verified execution

All 27 trained checkpoints included. The exact `verify` command reproduced 1,080 checkpoint/layout/policy comparisons and 243,810 evaluation episodes in the development environment (PyTorch 2.10.0 CPU). HTTP `/`, `/meta` and `/run` endpoints returned valid responses; browser JavaScript passed a syntax check. Full browser rendering was not tested because the headless Chromium binary was unavailable. The default rooms start (5,3), seed 42 and live trial 0 were selected by midpoint of the sorted start list, not by outcomes. Shield OFF: Highest-Q and FABR collide after four steps; Highest-Q + margin and adaptive FABR + margin reach goal in ten. Shield ON: all four reach goal in ten steps. The live example is illustrative; the benchmark table includes every reachable start.

### Running the demonstration

Start with the shield enabled and run the same layout/start. Show that conventional and adaptive agents can navigate with external safety assistance. Turn the shield off and rerun. Explain that corrective feedback teaches the policy to assign lower value to blocked actions. Compare both Highest-Q + margin and FABR + margin so adaptive replacement and feedback are not conflated. Switch to the fresh-map results and acknowledge remaining timeouts. Show the greedy policy as a separate mode.
