import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plots

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

METHODS = {
    "unshielded": "Unshielded",
    "random_safe": "Random Safe",
    "highest_q": "Highest-Q",
    "value_penalty": "Intervention Penalty",
    "fabr": "Adaptive Replacement",
    "highest_q_margin": "Highest-Q + Margin",
    "fabr_margin": "Adaptive Replacement + Margin",
    "random_safe_margin": "Random Safe + Margin",
    "fabr_fixed_margin": "Fixed Boltzmann + Margin",
}


def navigation_outcomes():
    with (ROOT / "navigation_study/per_seed_summary.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(METHODS))
    left = np.zeros(len(METHODS))
    for metric, label, color in [("success", "Success", "#257de0"),
                                 ("collision", "Collision", "#ec4647"),
                                 ("timeout", "Timeout", "#c9c9c9")]:
        values = []
        for method in METHODS:
            selected = [r for r in rows if r["method"] == method]
            if len(selected) != 3 or {r["seed"] for r in selected} != {"42", "43", "44"}:
                raise ValueError(f"Unexpected seed coverage for {method}")
            values.append(np.mean([float(r[metric]) for r in selected]))
        ax.barh(y, values, left=left, color=color, label=label, height=0.68)
        left += values
    ax.set_yticks(y, list(METHODS.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Evaluation episodes (%)")
    ax.set_title("Study B: shield-off outcomes on 12 unseen layouts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "study_b_outcomes.png")
    plt.close(fig)


if __name__ == "__main__":
    plots.main(ROOT / "docs/results/v2/core", OUT)
    navigation_outcomes()
    print(f"Figures: {OUT}")
