"""
07_ranking_flip_analysis.py

Step 6: for two model backends evaluated on the SAME shared tasks, find the
decision-critical tasks (ground-truth outcome differs between the two
models -- these decide who "wins"). Test whether judges' verdicts disagree
with ground truth more often on these decision-critical tasks than on
non-critical ones. Uses only real data already on disk.

Requirements
------------
pip install pandas numpy scipy pyarrow
"""

import glob
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "data"
RESULTS_DIR = "results"
FULL_METADATA_PATH = f"{DATA_DIR}/full_metadata_with_ambiguity.parquet"


def load_majority_verdicts():
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_results.jsonl")))
    if not paths:
        raise FileNotFoundError(f"No results files found in {RESULTS_DIR}/")

    dfs = []
    for path in paths:
        records = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        dfs.append(pd.DataFrame(records))
    raw = pd.concat(dfs, ignore_index=True)
    raw = raw[raw["verdict"].notna()]

    records = []
    for (row_id, judge_name), group in raw.groupby(["row_id", "judge_name"]):
        majority = group["verdict"].value_counts().idxmax()
        first = group.iloc[0]
        records.append({
            "row_id": row_id, "judge_name": judge_name,
            "majority_verdict": majority, "instance_id": first["instance_id"],
            "model_name": first["model_name"], "target": first["target"],
            "ambiguous_band": first["ambiguous_band"],
        })
    return pd.DataFrame(records)


def find_decision_critical_tasks(full_meta_df, model_a, model_b):
    """Split shared instance_ids into decision-critical (outcome differs
    between the two models) vs non-critical (both same outcome)."""
    a_df = full_meta_df[full_meta_df["model_name"] == model_a]
    b_df = full_meta_df[full_meta_df["model_name"] == model_b]

    a_rate = a_df.groupby("instance_id")["target"].mean()
    b_rate = b_df.groupby("instance_id")["target"].mean()

    shared = a_rate.index.intersection(b_rate.index)
    print(f"\n{model_a} vs {model_b}: {len(shared)} shared instance_ids")

    outcome_diff = (a_rate.loc[shared] - b_rate.loc[shared]).abs()
    return outcome_diff


def test_disagreement_on_decision_critical(majority_df, outcome_diff, model_a, model_b):
    """Test whether judge majority verdicts disagree with ground truth more
    on decision-critical instances than non-critical ones."""
    relevant = majority_df[majority_df["model_name"].isin([model_a, model_b])].copy()
    relevant = relevant[relevant["instance_id"].isin(outcome_diff.index)]
    relevant["is_decision_critical"] = relevant["instance_id"].map(outcome_diff > 0)

    relevant["judge_matches_ground_truth"] = (
        (relevant["majority_verdict"] == "RESOLVED") == relevant["target"]
    )

    crit = relevant[relevant["is_decision_critical"]]["judge_matches_ground_truth"]
    noncrit = relevant[~relevant["is_decision_critical"]]["judge_matches_ground_truth"]

    print(f"  n decision-critical judge-calls: {len(crit)}, judge accuracy: {crit.mean() if len(crit) else float('nan'):.3f}")
    print(f"  n non-critical judge-calls:      {len(noncrit)}, judge accuracy: {noncrit.mean() if len(noncrit) else float('nan'):.3f}")

    if len(crit) >= 5 and len(noncrit) >= 5:
        table = np.array([
            [crit.sum(), len(crit) - crit.sum()],
            [noncrit.sum(), len(noncrit) - noncrit.sum()],
        ])
        chi2, p, _, _ = stats.chi2_contingency(table)
        print(f"  Chi-square test (judge accuracy, critical vs non-critical): "
              f"chi2={chi2:.3f}, p={p:.4g}{'  ** SIGNIFICANT **' if p < 0.05 else ''}")
        return {"model_a": model_a, "model_b": model_b, "n_critical": len(crit),
                "n_noncritical": len(noncrit), "accuracy_critical": crit.mean(),
                "accuracy_noncritical": noncrit.mean(), "chi2": chi2, "p_value": p}
    else:
        print("  insufficient data for a chi-square test")
        return None


def main():
    print("Loading real judge results and ground-truth metadata...")
    majority_df = load_majority_verdicts()
    full_meta = pd.read_parquet(FULL_METADATA_PATH)
    print(f"Loaded {len(majority_df)} (row_id, judge) majority verdicts, "
          f"{majority_df['judge_name'].nunique()} judges.")

    model_pairs = [
        ("swe-agent-llama-70b", "swe-agent-llama-8b"),
        ("swe-agent-llama-70b", "swe-agent-llama-405b"),
    ]

    print("\n" + "=" * 80)
    print("STEP 6: Is judge unreliability concentrated on decision-critical tasks?")
    print("=" * 80)

    summary = []
    for model_a, model_b in model_pairs:
        outcome_diff = find_decision_critical_tasks(full_meta, model_a, model_b)
        n_critical = (outcome_diff > 0).sum()
        print(f"  decision-critical instances (outcome differs): {n_critical} / {len(outcome_diff)}")

        result = test_disagreement_on_decision_critical(majority_df, outcome_diff, model_a, model_b)
        if result:
            summary.append(result)

    if summary:
        summary_df = pd.DataFrame(summary)
        print("\n--- Overall summary ---")
        print(summary_df.round(4).to_string(index=False))
        summary_df.to_csv(f"{DATA_DIR}/step6_ranking_flip_summary.csv", index=False)
        print(f"\nSaved to {DATA_DIR}/step6_ranking_flip_summary.csv")
    else:
        print("\nNo model pair had enough overlapping, judged data to test. "
              "This likely means your sampled trajectories didn't include enough "
              "of the 8b/405b model backends -- check which models are in your "
              "results/*_results.jsonl files.")

    print("\nDONE. Paste output back.")


if __name__ == "__main__":
    main()
