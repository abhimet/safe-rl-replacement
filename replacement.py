from collections import deque
import math

import numpy as np

METHODS = ("unshielded", "random_safe", "highest_q", "value_penalty",
           "adaptive_mix", "fabr", "fabr_fixed", "fabr_v2", "fabr_v2_fixedtarget")
MARGIN_METHODS = {"fabr_v2": "hinge", "fabr_v2_fixedtarget": "fixed_target"}
HIGHEST_Q_METHODS = ("highest_q", "value_penalty", *MARGIN_METHODS)
FEEDBACK_MODES = ("none", "cf", "credit", "margin")


def fabr_beta(unsafe_rate, beta_min=0.0, beta_max=4.0):
    if not 0.0 <= unsafe_rate <= 1.0:
        raise ValueError("unsafe_rate must be in [0, 1]")
    return beta_min + (beta_max - beta_min) * (1.0 - unsafe_rate) ** 2


def boltzmann_choice(safe, q_values, beta, rng):
    values = np.asarray([q_values[a] for a in safe], dtype=np.float64)
    std = float(values.std())
    z = np.zeros_like(values) if std < 1e-6 else (values - values.mean()) / std
    logits = beta * z
    weights = np.exp(logits - logits.max())
    return rng.choices(list(safe), weights=weights.tolist(), k=1)[0]


def highest_q(safe, q_values):
    return max(safe, key=lambda a: float(q_values[a]))


class Replacer:

    def __init__(self, method, rng, window=100, beta_min=0.0, beta_max=4.0, fixed_beta=None):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        if window < 1:
            raise ValueError("window must be positive")
        if beta_min >= beta_max:
            raise ValueError("beta_min must be smaller than beta_max")
        if (method == "fabr_fixed") != (fixed_beta is not None):
            raise ValueError("fixed_beta is required for fabr_fixed and only allowed there")
        if fixed_beta is not None and not math.isfinite(fixed_beta):
            raise ValueError("fixed_beta must be finite")
        self.method = method
        self.rng = rng
        self.beta_min, self.beta_max, self.fixed_beta = beta_min, beta_max, fixed_beta
        self.proposal_unsafe = deque(maxlen=window)
        self.greedy_unsafe = deque(maxlen=window)

    @property
    def mix_probability(self):
        h = self.proposal_unsafe
        return sum(h) / len(h) if h else 0.5

    @property
    def greedy_unsafe_rate(self):
        h = self.greedy_unsafe
        return sum(h) / len(h) if h else 1.0

    @property
    def beta(self):
        if self.method == "fabr_fixed":
            return self.fixed_beta
        return fabr_beta(self.greedy_unsafe_rate, self.beta_min, self.beta_max)

    def choose(self, proposed, safe, q_values):
        if self.method == "unshielded" or proposed in safe:
            executed, intervened = proposed, False
        elif not safe:
            raise RuntimeError("No safe action exists in this state")
        elif self.method == "random_safe":
            executed, intervened = self.rng.choice(list(safe)), True
        elif self.method in HIGHEST_Q_METHODS:
            executed, intervened = highest_q(safe, q_values), True
        elif self.method == "adaptive_mix":
            use_random = self.rng.random() < self.mix_probability
            executed = self.rng.choice(list(safe)) if use_random else highest_q(safe, q_values)
            intervened = True
        else:
            executed, intervened = boltzmann_choice(safe, q_values, self.beta, self.rng), True
        self.proposal_unsafe.append(proposed not in safe)
        self.greedy_unsafe.append(int(np.argmax(q_values)) not in safe)
        return executed, intervened
