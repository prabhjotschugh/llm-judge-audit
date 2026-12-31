"""How many randomly labelled trajectories does it take to find out that a judge cannot be trusted?

    python src/label_budget.py       # writes results/<dataset>/analysis/label_budget.csv   (no API calls)

Simulation: draw n trajectories at the natural outcome mix (sampling weights), take ONE verdict per trajectory,
estimate Youden's J = sensitivity + specificity - 1 (0 = coin flip, 1 = perfect) with a 95% interval
(Agresti-Caffo). "Rejected at t" means the whole interval lies below t, so the user can conclude J < t.
"""

import numpy as np
import pandas as pd

from analyze import build_units, load_inputs
from common import ROOT, load_config

SIZES = [25, 50, 100, 200, 400]
THRESHOLDS = [0.3, 0.5]
REPS = 20000


def interval(truth, vote):
    """Agresti-Caffo interval for J = P(vote|resolved) - P(vote|unresolved). truth, vote: (reps, n) booleans."""
    n1, n0 = truth.sum(1), (~truth).sum(1)
    p1 = ((vote & truth).sum(1) + 1) / (n1 + 2)
    p0 = ((vote & ~truth).sum(1) + 1) / (n0 + 2)
    half = 1.96 * np.sqrt(p1 * (1 - p1) / (n1 + 2) + p0 * (1 - p0) / (n0 + 2))
    return p1 - p0 - half, p1 - p0 + half


def table(units, seed=0):
    rows = []
    for judge, u in units.groupby("judge"):
        w = (u.weight / u.weight.sum()).to_numpy()
        y, p = u.target.astype(bool).to_numpy(), u.p_resolved.to_numpy()
        true_j = np.average(p[y], weights=w[y]) - np.average(p[~y], weights=w[~y])
        majority = np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, 0.5))  # a tie is broken by a coin
        majority_j = np.average(majority[y], weights=w[y]) - np.average(majority[~y], weights=w[~y])
        for n in SIZES:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(u), size=(REPS, n), p=w)
            lo, hi = interval(y[idx], rng.random((REPS, n)) < p[idx])
            row = {"judge": judge, "true_J": true_j, "n_labels": n, "better_than_coin": float((lo > 0).mean())}
            row.update({f"rejected_at_{t}": float((hi < t).mean()) for t in THRESHOLDS})
            _, hi_majority = interval(y[idx], np.random.default_rng(seed + 1).random((REPS, n)) < majority[idx])
            row.update({"majority_J": majority_j, "majority_rejected_at_0.5": float((hi_majority < 0.5).mean())})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg1 = load_config(ROOT / "configs" / "config.yaml")
    small = ["gemma-3-12b-local", "gemma-3-27b-local", "qwen3-14b-local", "qwen3-14b-think-local"]
    sets = {"swe_agent": [(cfg1, [n for n in cfg1["judges"] if not n.startswith("abl-")])],
            "openhands": [(load_config(ROOT / "configs" / "openhands.yaml"), small),
                          (load_config(ROOT / "configs" / "openhands_fixed.yaml"),
                           [n for n in cfg1["judges"] if not n.startswith("abl-") and n not in small])]}
    for name, parts in sets.items():
        units = []
        for cfg, judges in parts:
            sample, results = load_inputs(cfg, judges)
            units.append(build_units(results, sample))
        t = table(pd.concat(units, ignore_index=True))
        t.to_csv(ROOT / "results" / name / "analysis" / "label_budget.csv", index=False)
        print(f"\n===== {name}")
        for col in ["rejected_at_0.5", "rejected_at_0.3", "better_than_coin"]:
            print(f"-- share of trials: {col}")
            print(t.pivot(index="judge", columns="n_labels", values=col)
                  .assign(true_J=t.groupby("judge").true_J.first()).round(2).to_string())


if __name__ == "__main__":
    main()
