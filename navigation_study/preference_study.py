"""Matched safe-action preference anchoring pilot; original artifacts unchanged."""
import argparse, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from navigation_training import dataset
from dqn import DQNAgent, margin_loss, network_from_weights
from replacement import Replacer
BASE = Path(__file__).resolve().parent
OUT = BASE / 'preference_pilot'
METHODS = ('margin_control', 'safe_preference')
TRAIN_METHODS = (*METHODS, 'safe_preference_all_unsafe')
SEEDS = (42, 43, 44)
STEPS = 20000
TEST_SEED = 20261210

def safe_preference_loss(q, teacher, safe):
    # Sharpen the frozen teacher's distribution only among shield-approved actions.
    t = (teacher.detach() / 0.05).masked_fill(~safe, -1e9)
    s = (q / 0.15).masked_fill(~safe, -1e9)
    return (t.softmax(1)*(t.log_softmax(1) - s.log_softmax(1))).sum(1).mean()

def all_unsafe_margin_loss(q, safe, margin=1.0):
    # Training-only worst-unsafe hinge; detach the safe reference.
    #
    # Unlike proposal-conditioned feedback, every replay state with an unsafe
    # alternative contributes, using the same shield labels already in replay.
    valid = safe.any(1) & (~safe).any(1)
    if not bool(valid.any()):
        return q.sum() * 0.0
    q, safe = q[valid], safe[valid]
    best_safe = q.masked_fill(~safe, -torch.inf).max(1).values.detach()
    worst_unsafe = q.masked_fill(safe, -torch.inf).max(1).values
    return F.relu(worst_unsafe - best_safe + margin).mean()

class PreferenceAgent(DQNAgent):
    def learn(self):
        if len(self.memory) < self.batch_size:
            return None
        b = self.memory.sample(self.rng, self.batch_size)
        states, rewards, next_states, dones = b["states"], b["rewards"], b["next_states"], b["dones"]
        masks = b["next_masks"]

        q_all = self.online(states)
        current = q_all.gather(1, b["actions"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_online = self.online(next_states)  # online net picks the action...
            if self.backup_mode == "shield_safe":
                next_online = next_online.masked_fill(~(masks | dones.unsqueeze(1)), -torch.inf)
            next_actions = next_online.argmax(dim=1, keepdim=True)
            next_values = self.target(next_states).gather(1, next_actions).squeeze(1)  # ...target net values it
            targets = rewards + b["discounts"] * next_values * (~dones).float()

        loss = F.smooth_l1_loss(current, targets)
        if self.margin_config:
            c = self.margin_config
            extra = (all_unsafe_margin_loss(q_all, b["safe_masks"], c["margin"])
                     if self.all_unsafe_feedback else
                     margin_loss(q_all, b["proposed"], b["safe_masks"], b["intervened"],
                                 c["margin"], c["kind"], c["stop_grad"]))
            self.last_margin_loss = float(extra.item())
            loss = loss + c["weight"] * extra
        if self.preference_weight:
            with torch.no_grad():
                teacher = self.teacher(states)
            loss = loss + self.preference_weight * safe_preference_loss(q_all, teacher, b["safe_masks"])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite DQN loss")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        self.last_loss = float(loss.item())
        return self.last_loss

def train_variant(method, steps, seed, init, output, margin_weight=0.5):
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    x, m, n, r, d, nm = dataset()
    rng = np.random.default_rng(seed + 2)
    rr = random.Random(seed + 1)
    agent = PreferenceAgent(104, seed=seed, lr=0.0001, capacity=20000, backup_mode='shield_safe', architecture='spatial', margin_config=dict(kind='hinge', margin=1.0, weight=margin_weight, stop_grad=True))
    agent.online.load_state_dict(torch.load(init, weights_only=True, map_location='cpu'))
    agent.target.load_state_dict(agent.online.state_dict())
    agent.teacher = network_from_weights(torch.load(init, weights_only=True, map_location="cpu")).eval()
    agent.teacher.requires_grad_(False)
    agent.preference_weight = 0.5 if method != "margin_control" else 0.0
    agent.all_unsafe_feedback = method == "safe_preference_all_unsafe"
    replacer = Replacer('highest_q', rr, window=100, beta_min=0.0, beta_max=4.0)
    for t in range(0, steps, 16):
        ids = rng.integers(len(x), size=min(16, steps - t))
        eps = max(0.05, 0.3 - 0.25 * t / max(1, steps - 1))
        with torch.no_grad():
            q = agent.online(torch.as_tensor(x[ids], dtype=torch.float32)).numpy()
        for i, qi in zip(ids, q):
            prop = agent.rng.randrange(4) if agent.rng.random() < eps else int(qi.argmax())
            safe = np.flatnonzero(m[i]).tolist()
            a, inter = replacer.choose(prop, safe, qi)
            agent.remember(x[i], a, r[i, a], n[i, a], d[i, a], np.flatnonzero(nm[i, a]).tolist(), proposed=prop, intervened=inter, safe_actions=safe)
        for _ in range(4):
            agent.learn()
    path = output / f'{method}_seed{seed}.pt'
    torch.save(agent.online.state_dict(), path)
    print(method, seed, agent.updates, flush=True)
    return path

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, choices=SEEDS, required=True)
    ap.add_argument('--method', choices=TRAIN_METHODS, required=True)
    ap.add_argument('--output', type=Path, default=Path('results/preference_retrained'))
    args = ap.parse_args()
    if args.output.resolve() in {OUT.resolve(), (BASE / 'all_unsafe_pilot').resolve()}:
        ap.error('Do not overwrite archived pilot checkpoints')
    train_variant(args.method, STEPS, args.seed, BASE / 'warmstart_audit' / str(args.seed) / 'common_init.pt', args.output)
