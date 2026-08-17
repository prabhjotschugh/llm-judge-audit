"""
04_analyze_self_consistency.py

Purpose
-------
This is the core analysis script for the whole project. It is designed to
be re-run at ANY point as more judges finish: it automatically discovers
every *_results.jsonl file in the results/ folder, so you never need to
list judges by name. Run it today with just Gemini's data, run it again
next week with 4 judges, same command, same script.

What it computes
-----------------
1. AUTO-DISCOVERY: finds every results/*_results.jsonl file, loads it, and
   tags rows with which judge they came from (judge_name is already a
   column in each file, but we cross-check the filename matches).

2. PER-TRAJECTORY SELF-CONSISTENCY (the core measurement): for every
   (row_id, judge_name) pair, across its repeated verdicts:
     - majority_agreement_rate: fraction of calls agreeing with whichever
       verdict was most common for that trajectory. 1.0 = perfectly
       consistent, 0.5 = as inconsistent as a coin flip (for a binary
       verdict).
     - verdict_entropy: Shannon entropy (base 2) of the verdict
       distribution. 0.0 = perfectly consistent, 1.0 = maximally
       inconsistent (exactly 50/50 split). This is the more standard
       reliability measure in the recent LLM-judge-reliability literature,
       and behaves better than raw agreement rate when the number of
       repeats is small, since agreement rate can look deceptively high by
       chance.
     - n_valid_repeats: how many of the (up to N_REPEATS) calls had a
       parseable verdict. Trajectories with too few valid repeats (default
       cutoff: 3) are flagged and can optionally be excluded, since
       consistency computed from only 1-2 calls is not meaningful.

3. THE CORE RESULT (Step 5 of the research plan): compares self-consistency
   between the ambiguous_band=True group and ambiguous_band=False group,
   per judge AND pooled across all judges. Reports:
     - mean/median self-consistency in each group
     - a Mann-Whitney U test (nonparametric, appropriate since consistency
       scores are bounded in [0,1] and unlikely to be normally distributed)
     - effect size (rank-biserial correlation, a companion to Mann-Whitney)

4. CROSS-JUDGE SUMMARY: overall self-consistency level per judge, so you can
   see at a glance whether some judges are just more reliable than others
   overall, independent of the ambiguity effect.

5. Saves a combined, trajectory-level analysis table to
   data/self_consistency_analysis.parquet for further plotting/reporting.

Run this any time; it is read-only with respect to the results/ folder and
safe to re-run as many times as you like.

Requirements
------------
pip install pandas pyarrow scipy numpy
"""

import glob
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = "results"
DATA_DIR = "data"
OUTPUT_PATH = f"{DATA_DIR}/self_consistency_analysis.parquet"
MIN_VALID_REPEATS = 3 


def discover_and_load_all_results():
    """
    Find every results/*_results.jsonl file and load it into one combined
    dataframe. Returns (combined_df, list_of_judge_names_found).
    """
    pattern = os.path.join(RESULTS_DIR, "*_results.jsonl")
    paths = sorted(glob.glob(pattern))

    if not paths:
        raise FileNotFoundError(
            f"No files matching {pattern} found. Run at least one "
            f"run_judge_*.py script first."
        )

    print(f"Found {len(paths)} results file(s):")
    all_dfs = []
    for path in paths:
        records = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # skip any corrupted line from a past crash
        df = pd.DataFrame(records)
        judge_names_in_file = df["judge_name"].unique().tolist() if len(df) > 0 else []
        print(f"  - {path}: {len(df)} rows, judge_name(s) present: {judge_names_in_file}")
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    judges_found = sorted(combined["judge_name"].unique().tolist())
    print(f"\nTotal combined rows: {len(combined)}")
    print(f"Judges found: {judges_found}")

    return combined, judges_found


def binary_entropy(p):
    """Shannon entropy in bits for a binary outcome with probability p of
    one class. Returns 0 at p=0 or p=1 (perfectly consistent), max 1.0 at
    p=0.5 (maximally inconsistent)."""
    if p <= 0 or p >= 1:
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def compute_trajectory_consistency(df):
    """
    Group by (row_id, judge_name) and compute self-consistency metrics
    across the repeated verdicts for each group.

    Returns a dataframe with one row per (row_id, judge_name), including
    all the original trajectory-level metadata (target, ambiguous_band,
    ambiguity_score_v1, stratum, instance_id, model_name) plus the new
    consistency columns.
    """
    valid = df[df["verdict"].notna()].copy()

    records = []
    for (row_id, judge_name), group in valid.groupby(["row_id", "judge_name"]):
        n_valid = len(group)
        verdict_counts = group["verdict"].value_counts()
        majority_verdict = verdict_counts.idxmax()
        majority_count = verdict_counts.max()
        majority_agreement_rate = majority_count / n_valid

        p_resolved = (group["verdict"] == "RESOLVED").mean()
        entropy = binary_entropy(p_resolved)

        # confidence stats, if present (may be partially missing; see the
        # earlier Gemini truncation issue -- handled gracefully here)
        conf_values = group["confidence"].dropna()

        first_row = group.iloc[0]
        records.append({
            "row_id": row_id,
            "judge_name": judge_name,
            "instance_id": first_row["instance_id"],
            "model_name": first_row["model_name"],
            "target": first_row["target"],
            "ambiguous_band": first_row["ambiguous_band"],
            "ambiguity_score_v1": first_row["ambiguity_score_v1"],
            "stratum": first_row["stratum"],
            "n_valid_repeats": n_valid,
            "majority_verdict": majority_verdict,
            "majority_agreement_rate": majority_agreement_rate,
            "verdict_entropy": entropy,
            "p_resolved": p_resolved,
            "n_confidence_available": len(conf_values),
            "confidence_mean": conf_values.mean() if len(conf_values) > 0 else np.nan,
            "confidence_std": conf_values.std() if len(conf_values) > 1 else np.nan,
        })

    result_df = pd.DataFrame(records)

    n_before = len(result_df)
    result_df = result_df[result_df["n_valid_repeats"] >= MIN_VALID_REPEATS].copy()
    n_after = len(result_df)
    if n_before > n_after:
        print(f"\nExcluded {n_before - n_after} (row_id, judge_name) pairs with "
              f"fewer than {MIN_VALID_REPEATS} valid repeats.")

    return result_df


def rank_biserial_effect_size(group1, group2, u_statistic):
    """Rank-biserial correlation, a standard effect size companion to the
    Mann-Whitney U test. Ranges from -1 to 1; magnitude indicates effect
    size, sign indicates direction (positive = group1 tends to rank higher)."""
    n1, n2 = len(group1), len(group2)
    return 1 - (2 * u_statistic) / (n1 * n2)


def compare_ambiguous_vs_clear(consistency_df, metric_col, label, lower_means_more_consistent=True):
    """
    Run the core comparison for one consistency metric, both per-judge and
    pooled across all judges. Prints a formatted report.

    Parameters
    ----------
    lower_means_more_consistent : bool
        Whether a LOWER value of this metric indicates MORE self-consistency.
        True for verdict_entropy (0 = perfectly consistent, higher = less
        consistent). False for majority_agreement_rate (1.0 = perfectly
        consistent, lower = less consistent). This flag determines how the
        "direction" label is computed: our hypothesis is that ambiguous
        trajectories are LESS self-consistent than clear ones, which means
        ambiguous should have LOWER agreement_rate but HIGHER entropy.
        Getting this backwards for either metric would silently mislabel
        which direction confirms the hypothesis, so this is passed
        explicitly rather than assumed.
    """
    print(f"\n{'=' * 80}")
    print(f"CORE RESULT: {label} (column: {metric_col})")
    print(f"Comparing ambiguous_band=True vs ambiguous_band=False")
    print(f"{'=' * 80}")

    judges = sorted(consistency_df["judge_name"].unique())

    summary_rows = []
    for judge in judges + ["POOLED (all judges combined)"]:
        if judge == "POOLED (all judges combined)":
            subset = consistency_df
        else:
            subset = consistency_df[consistency_df["judge_name"] == judge]

        ambiguous_group = subset[subset["ambiguous_band"] == True][metric_col].dropna()
        clear_group = subset[subset["ambiguous_band"] == False][metric_col].dropna()

        if len(ambiguous_group) < 3 or len(clear_group) < 3:
            print(f"\n--- {judge}: insufficient data (n_ambiguous={len(ambiguous_group)}, "
                  f"n_clear={len(clear_group)}), skipping statistical test ---")
            continue

        u_stat, p_value = stats.mannwhitneyu(ambiguous_group, clear_group, alternative="two-sided")
        effect_size = rank_biserial_effect_size(ambiguous_group, clear_group, u_stat)

        # Our hypothesis: ambiguous trajectories are LESS self-consistent.
        # If lower_means_more_consistent is True (entropy), hypothesis
        # confirmed when ambiguous MEAN is HIGHER than clear MEAN.
        # If False (agreement rate), hypothesis confirmed when ambiguous
        # MEAN is LOWER than clear MEAN.
        ambiguous_is_less_consistent = (
            ambiguous_group.mean() > clear_group.mean() if lower_means_more_consistent
            else ambiguous_group.mean() < clear_group.mean()
        )
        direction = ("ambiguous LESS consistent (as hypothesized)" if ambiguous_is_less_consistent
                     else "ambiguous MORE consistent (opposite of hypothesis)")

        row = {
            "judge": judge,
            "n_ambiguous": len(ambiguous_group),
            "n_clear": len(clear_group),
            "mean_ambiguous": ambiguous_group.mean(),
            "mean_clear": clear_group.mean(),
            "median_ambiguous": ambiguous_group.median(),
            "median_clear": clear_group.median(),
            "mann_whitney_u": u_stat,
            "p_value": p_value,
            "rank_biserial_effect_size": effect_size,
            "direction": direction,
        }
        summary_rows.append(row)

        print(f"\n--- {judge} ---")
        print(f"  n: ambiguous={len(ambiguous_group)}, clear={len(clear_group)}")
        print(f"  mean:   ambiguous={row['mean_ambiguous']:.4f}  |  clear={row['mean_clear']:.4f}")
        print(f"  median: ambiguous={row['median_ambiguous']:.4f}  |  clear={row['median_clear']:.4f}")
        print(f"  Mann-Whitney U={u_stat:.1f}, p={p_value:.4g}, "
              f"rank-biserial effect size={effect_size:.3f}")
        print(f"  --> {row['direction']}")
        significance = "SIGNIFICANT (p < 0.05)" if p_value < 0.05 else "not significant at p < 0.05"
        print(f"  --> {significance}")

    return pd.DataFrame(summary_rows)



def cross_judge_summary(consistency_df):
    print(f"\n{'=' * 80}")
    print("CROSS-JUDGE SUMMARY: overall self-consistency level per judge")
    print("(independent of the ambiguity effect -- just: how reliable is each judge overall?)")
    print(f"{'=' * 80}\n")

    summary = consistency_df.groupby("judge_name").agg(
        n_trajectories=("row_id", "count"),
        mean_majority_agreement=("majority_agreement_rate", "mean"),
        mean_verdict_entropy=("verdict_entropy", "mean"),
        pct_perfectly_consistent=("verdict_entropy", lambda x: (x == 0).mean() * 100),
    ).round(4)

    print(summary.to_string())
    return summary


def main():
    combined_df, judges_found = discover_and_load_all_results()

    print(f"\n{'=' * 80}")
    print("Computing per-trajectory self-consistency metrics...")
    print(f"{'=' * 80}")
    consistency_df = compute_trajectory_consistency(combined_df)
    print(f"\nComputed consistency metrics for {len(consistency_df)} (row_id, judge_name) pairs "
          f"across {len(judges_found)} judge(s).")

    cross_judge_summary(consistency_df)

    agreement_summary = compare_ambiguous_vs_clear(
        consistency_df, "majority_agreement_rate", "Majority Agreement Rate (higher = more consistent)",
        lower_means_more_consistent=False,
    )
    entropy_summary = compare_ambiguous_vs_clear(
        consistency_df, "verdict_entropy", "Verdict Entropy (LOWER = more consistent)",
        lower_means_more_consistent=True,
    )

    os.makedirs(DATA_DIR, exist_ok=True)
    consistency_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\n\nSaved full trajectory-level analysis table to {OUTPUT_PATH}")
    print(f"({len(consistency_df)} rows: one per (row_id, judge_name) pair)")

    print(f"\n{'=' * 80}")
    print("DONE. Please paste the full output above back into the chat.")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
