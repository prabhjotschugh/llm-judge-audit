"""
06_pairwise_and_mixed_effects.py

Purpose
-------
Adds two statistically appropriate analyses on top of what Script 4 already
computed, using ONLY your real result files (results/*_results.jsonl) --
no synthetic data anywhere in this script.

1. MCNEMAR'S TEST for pairwise judge disagreement.

   Script 4 tested whether ambiguity affects a SINGLE judge's consistency
   with ITSELF. This is a different, complementary question: for the SAME
   set of trajectories, do two DIFFERENT judges agree with each other more
   or less often than chance, and is that disagreement rate itself higher
   on ambiguous trajectories?

   McNemar's test is the correct tool here because it is designed
   specifically for PAIRED binary outcomes on the SAME subjects (here: the
   same trajectory, judged by two different judges), which is exactly this
   situation. A plain chi-square or t-test would be WRONG here because it
   assumes independent samples, but judge A's and judge B's verdicts on the
   SAME trajectory are paired, not independent.

   For each pair of judges, we build the standard 2x2 McNemar contingency
   table (using each judge's MAJORITY verdict per trajectory, i.e. their
   most common answer across repeats, as their "verdict" for this test).
   McNemar's test uses only the discordant cells to test whether the two
   judges' disagreement is symmetric or systematically biased toward one
   judge being more lenient.

   We run this (a) on ALL trajectories, and (b) separately on the ambiguous
   subset and the clear subset, to test whether judge-pairs disagree with
   each other MORE on ambiguous trajectories -- a direct, real-decision-
   relevant analogue of Script 4's single-judge finding.

2. MIXED-EFFECTS MODEL for the pooled ambiguity effect.

   Script 4's "POOLED" row simply concatenated all judges' data and ran one
   Mann-Whitney test, which is methodologically weak: it silently assumes
   all judges are exchangeable and lets judges with much larger effects (or
   just more variance) disproportionately drive the pooled result, which is
   exactly what happened (Gemini's large effect appears to be driving pooled
   significance despite most other judges showing no effect or a reversed
   one). A proper mixed-effects model corrects this by including judge_name
   as a random effect (random intercept), so the pooled estimate of the
   ambiguity effect is not simply dominated by whichever judge happens to
   have the most extreme numbers.

Requirements
------------
pip install pandas numpy scipy statsmodels pyarrow
"""

import glob
import json
import os
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
import statsmodels.formula.api as smf

RESULTS_DIR = "results"
DATA_DIR = "data"
TRAJECTORY_LEVEL_PATH = f"{DATA_DIR}/self_consistency_analysis.parquet"


def discover_and_load_all_results():
    pattern = os.path.join(RESULTS_DIR, "*_results.jsonl")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern} found.")

    all_dfs = []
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
        all_dfs.append(pd.DataFrame(records))

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"Loaded {len(combined)} raw call records from {len(paths)} real result file(s).")
    return combined


def compute_majority_verdict_per_trajectory(raw_df):
    """For each (row_id, judge_name), compute the MAJORITY verdict across
    that judge's repeated calls on this trajectory."""
    valid = raw_df[raw_df["verdict"].notna()].copy()

    records = []
    for (row_id, judge_name), group in valid.groupby(["row_id", "judge_name"]):
        majority_verdict = group["verdict"].value_counts().idxmax()
        first_row = group.iloc[0]
        records.append({
            "row_id": row_id,
            "judge_name": judge_name,
            "majority_verdict": majority_verdict,
            "target": first_row["target"],
            "ambiguous_band": first_row["ambiguous_band"],
            "instance_id": first_row["instance_id"],
        })
    return pd.DataFrame(records)


def build_mcnemar_table(judge_a_verdicts, judge_b_verdicts):
    """Build the 2x2 contingency table for McNemar's test from two aligned
    Series of RESOLVED/NOT_RESOLVED verdicts (same trajectories, same order)."""
    a_resolved = judge_a_verdicts == "RESOLVED"
    b_resolved = judge_b_verdicts == "RESOLVED"

    both_resolved = int((a_resolved & b_resolved).sum())
    a_only = int((a_resolved & ~b_resolved).sum())
    b_only = int((~a_resolved & b_resolved).sum())
    neither = int((~a_resolved & ~b_resolved).sum())

    return np.array([[both_resolved, a_only], [b_only, neither]])


def run_pairwise_mcnemar(majority_df):
    """For every pair of judges, run McNemar's test on ALL / AMBIGUOUS /
    CLEAR trajectory subsets. Prints a full report and returns a summary df."""
    judges = sorted(majority_df["judge_name"].unique())
    print(f"\n{'=' * 80}")
    print(f"McNEMAR'S TEST: pairwise judge disagreement on the SAME trajectories")
    print(f"{'=' * 80}")

    pivot = majority_df.pivot_table(
        index="row_id", columns="judge_name", values="majority_verdict", aggfunc="first"
    )
    ambiguous_lookup = majority_df.drop_duplicates("row_id").set_index("row_id")["ambiguous_band"]

    summary_rows = []
    for i in range(len(judges)):
        for j in range(i + 1, len(judges)):
            judge_a, judge_b = judges[i], judges[j]
            pair_df = pivot[[judge_a, judge_b]].dropna()
            pair_ambiguous = ambiguous_lookup.loc[pair_df.index]

            print(f"\n--- {judge_a}  vs  {judge_b} ---")
            print(f"  shared trajectories with valid verdicts from both: {len(pair_df)}")

            for subset_name, mask in [
                ("ALL", pd.Series(True, index=pair_df.index)),
                ("AMBIGUOUS only", pair_ambiguous == True),
                ("CLEAR only", pair_ambiguous == False),
            ]:
                subset = pair_df[mask]
                if len(subset) < 5:
                    print(f"  [{subset_name}] insufficient data (n={len(subset)}), skipping")
                    continue

                table = build_mcnemar_table(subset[judge_a], subset[judge_b])
                n_discordant = table[0, 1] + table[1, 0]

                if n_discordant == 0:
                    print(f"  [{subset_name}] n={len(subset)}: perfect agreement, no discordant pairs, "
                          f"McNemar test not applicable")
                    continue

                result = mcnemar(table, exact=(n_discordant < 25), correction=True)

                agreement_rate = (table[0, 0] + table[1, 1]) / len(subset)
                print(f"  [{subset_name}] n={len(subset)}, raw agreement={agreement_rate:.3f}, "
                      f"discordant pairs={n_discordant}, "
                      f"McNemar stat={result.statistic:.3f}, p={result.pvalue:.4g}"
                      f"{'  ** SIGNIFICANT **' if result.pvalue < 0.05 else ''}")

                summary_rows.append({
                    "judge_a": judge_a, "judge_b": judge_b, "subset": subset_name,
                    "n": len(subset), "raw_agreement_rate": agreement_rate,
                    "n_discordant": n_discordant, "mcnemar_statistic": result.statistic,
                    "p_value": result.pvalue,
                })

    return pd.DataFrame(summary_rows)


def summarize_ambiguous_vs_clear_disagreement(mcnemar_summary_df):
    """Across all judge pairs, is raw pairwise agreement LOWER on ambiguous
    trajectories than on clear ones? The real-decision-relevance analogue
    of Script 4's single-judge finding."""
    print(f"\n{'=' * 80}")
    print(f"SUMMARY: pairwise agreement rate, ambiguous vs clear, across all judge pairs")
    print(f"{'=' * 80}\n")

    if len(mcnemar_summary_df) == 0:
        print("No pairwise results to summarize.")
        return

    pivot = mcnemar_summary_df.pivot_table(
        index=["judge_a", "judge_b"], columns="subset", values="raw_agreement_rate"
    )
    if "AMBIGUOUS only" in pivot.columns and "CLEAR only" in pivot.columns:
        pivot["ambiguous_minus_clear"] = pivot["AMBIGUOUS only"] - pivot["CLEAR only"]
        print(pivot.round(4).to_string())

        mean_diff = pivot["ambiguous_minus_clear"].mean()
        n_pairs_lower_on_ambiguous = (pivot["ambiguous_minus_clear"] < 0).sum()
        n_total_pairs = pivot["ambiguous_minus_clear"].notna().sum()
        print(f"\nMean (ambiguous agreement - clear agreement) across all judge pairs: {mean_diff:.4f}")
        print(f"Judge pairs with LOWER pairwise agreement on ambiguous trajectories: "
              f"{n_pairs_lower_on_ambiguous} / {n_total_pairs}")
    else:
        print("Insufficient subset data to compute this summary.")


def run_mixed_effects_model():
    """
    Model: verdict_entropy ~ ambiguous_band, with judge_name as a RANDOM
    INTERCEPT. Properly accounts for judge-to-judge heterogeneity instead
    of Script 4's naive pooling.

    Uses statsmodels' MixedLM (linear mixed-effects model). verdict_entropy
    is continuous and bounded [0,1] rather than strictly Gaussian, so this
    is an approximation, not a perfect fit to the data's true distribution;
    noted explicitly as a limitation rather than presented as beyond scrutiny.
    """
    print(f"\n{'=' * 80}")
    print(f"MIXED-EFFECTS MODEL: pooled ambiguity effect, properly accounting for")
    print(f"judge-to-judge heterogeneity (random intercept per judge)")
    print(f"{'=' * 80}\n")

    consistency_df = pd.read_parquet(TRAJECTORY_LEVEL_PATH)

    model_df = consistency_df[["judge_name", "ambiguous_band", "verdict_entropy"]].dropna().copy()
    model_df["ambiguous_band"] = model_df["ambiguous_band"].astype(int)

    print(f"Fitting: verdict_entropy ~ ambiguous_band, random intercept per judge_name")
    print(f"n = {len(model_df)} (row_id, judge_name) pairs across {model_df['judge_name'].nunique()} judges\n")

    md = smf.mixedlm("verdict_entropy ~ ambiguous_band", model_df, groups=model_df["judge_name"])
    fit = md.fit()

    print(fit.summary())

    coef = fit.params["ambiguous_band"]
    pval = fit.pvalues["ambiguous_band"]
    ci_low, ci_high = fit.conf_int().loc["ambiguous_band"]

    print(f"\n--- Interpretation ---")
    print(f"ambiguous_band coefficient: {coef:.4f} (95% CI: [{ci_low:.4f}, {ci_high:.4f}]), p = {pval:.4g}")
    if coef > 0 and pval < 0.05:
        print("--> After properly accounting for judge-to-judge differences in baseline reliability,")
        print("    ambiguous trajectories show SIGNIFICANTLY HIGHER entropy (less consistency),")
        print("    even controlling for which judge produced the data. This is a more defensible")
        print("    pooled claim than Script 4's naive pooling.")
    elif pval >= 0.05:
        print("--> After properly accounting for judge-to-judge random effects, the pooled")
        print("    ambiguity effect is NOT statistically significant. This suggests Script 4's")
        print("    naive pooled significance may indeed have been driven primarily by one or two")
        print("    judges (e.g. Gemini) rather than reflecting a shared effect across judges.")
    else:
        print("--> Coefficient direction does not support the hypothesis even before considering significance.")

    print(f"\nRandom effect variance (judge-to-judge heterogeneity): {fit.cov_re.iloc[0,0]:.4f}")
    print(f"(A large value here confirms judges differ substantially in baseline reliability,")
    print(f" which is exactly why naive pooling without this term is methodologically weak.)")

    return fit


def main():
    raw_df = discover_and_load_all_results()
    majority_df = compute_majority_verdict_per_trajectory(raw_df)

    mcnemar_summary_df = run_pairwise_mcnemar(majority_df)
    summarize_ambiguous_vs_clear_disagreement(mcnemar_summary_df)

    os.makedirs(DATA_DIR, exist_ok=True)
    mcnemar_out_path = f"{DATA_DIR}/mcnemar_pairwise_summary.csv"
    mcnemar_summary_df.to_csv(mcnemar_out_path, index=False)
    print(f"\nSaved McNemar pairwise summary to {mcnemar_out_path}")

    run_mixed_effects_model()

    print(f"\n{'=' * 80}")
    print("DONE. Please paste the full output above back into the chat.")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
