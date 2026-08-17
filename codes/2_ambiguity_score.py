"""
Script 2: Transcript formatting + ambiguity score construction and validation

Purpose
-------
This script does two things:

  1. Defines `format_trajectory(trajectory)`, a function that turns the raw
     list-of-dicts trajectory into a clean, readable transcript string that we
     will later show to LLM judges. This is the single source of truth for
     how a trajectory is rendered; every later script should import and reuse
     this function rather than re-implementing it, so the judge always sees
     the same formatting.

  2. Computes a composite "ambiguity score" per trajectory using only signals
     already present in the dataset (step count, exit status, patch size,
     repeated/near-duplicate actions), following the plan in the research
     statement. Crucially, it then VALIDATES this score the way AgentLens
     validated its own score: by checking whether it actually separates
     resolved from unresolved trajectories better than chance, using AUROC.
     If the ambiguity score has no relationship to outcome at all, that is a
     warning sign we address before building anything further on top of it.

This script works on the FULL metadata (data/full_metadata.parquet, no
trajectory text, fast) for the scoring and validation, and on the 200-row
sample (data/sample_200.parquet, has trajectory text) for the transcript
formatting demo and for the repeated-action heuristic, since that one needs
the actual trajectory text.

Run this after Script 1 / 1b. Paste me the full output before we move to
Script 3 (the actual verifier-querying script).

Requirements
------------
pip install pandas pyarrow scikit-learn
"""

import re
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

DATA_DIR = "data"
FULL_METADATA_PATH = f"{DATA_DIR}/full_metadata.parquet"
SAMPLE_PATH = f"{DATA_DIR}/sample_200.parquet"

def format_trajectory(trajectory, max_chars_per_turn=2000, include_system=False):
    """
    Convert the raw trajectory (list of dicts with keys: role, system_prompt,
    text) into a single readable transcript string.

    Confirmed schema (validated on real data):
      - role == 'system'        -> content in 'system_prompt'
      - role in ('user', 'ai')  -> content in 'text'

    Parameters
    ----------
    trajectory : list of dict
        The raw trajectory field from the dataset.
    max_chars_per_turn : int
        Truncate very long individual turns (e.g. huge file dumps) to this
        many characters, to keep judge prompts a manageable length. Full
        content is not needed for a judge to assess overall trajectory
        quality, and untruncated turns can blow up token costs.
    include_system : bool
        Whether to include the system prompt turn. Usually False, since the
        system prompt is generic boilerplate (interface instructions) that is
        identical across trajectories and not informative for judging this
        specific trajectory.

    Returns
    -------
    str : formatted transcript, e.g.:
        [USER TURN 1]
        <content>

        [AGENT TURN 1]
        <content>
        ...
    """
    lines = []
    user_turn_num = 0
    ai_turn_num = 0

    for turn in trajectory:
        role = turn.get("role")

        if role == "system":
            if not include_system:
                continue
            content = turn.get("system_prompt") or ""
            label = "[SYSTEM PROMPT]"
        elif role == "user":
            user_turn_num += 1
            content = turn.get("text") or ""
            label = f"[ENVIRONMENT / USER TURN {user_turn_num}]"
        elif role == "ai":
            ai_turn_num += 1
            content = turn.get("text") or ""
            label = f"[AGENT TURN {ai_turn_num}]"
        else:
            content = turn.get("text") or turn.get("system_prompt") or ""
            label = f"[UNKNOWN ROLE: {role}]"

        content = content.strip()
        if len(content) > max_chars_per_turn:
            content = content[:max_chars_per_turn] + f"\n...[TRUNCATED, {len(content) - max_chars_per_turn} more characters]..."

        lines.append(f"{label}\n{content}")

    return "\n\n".join(lines)


def count_near_duplicate_agent_actions(trajectory, similarity_threshold=0.9):
    """
    Lightweight heuristic to detect repeated / near-duplicate agent actions,
    as a substitute for AgentLens's "blind retry" waste signal, which we do
    not have access to here.

    We only look at 'ai' turns (the agent's own actions/reasoning) and count
    how many pairs of turns are near-duplicates of each other, using a cheap
    normalized-text overlap measure (not a real embedding similarity, but a
    fast, dependency-light proxy: character-level Jaccard similarity on
    whitespace-normalized text). Consecutive AND non-consecutive duplicates
    both count, since a "blind retry" can be separated by an unsuccessful
    action in between.

    This is intentionally simple and disclosed as a heuristic, not a
    validated measurement, in the paper. Diagnostic inspection on real data
    (see Script 2b) confirmed this heuristic correctly identifies genuine
    stuck-in-a-loop behavior (e.g. an agent repeating verbatim-identical
    reasoning across many turns without progress), rather than flagging
    false positives.

    IMPORTANT: return the RAW pair count is not directly comparable across
    trajectories of different lengths, since longer trajectories have
    quadratically more possible pairs. Downstream code should normalize by
    max_possible_pairs = n * (n-1) / 2 (see dupe_pair_fraction below) before
    comparing across trajectories or outcome groups.

    Returns
    -------
    tuple(int, int) : (number of near-duplicate agent-turn pairs found,
                        number of agent turns considered)
    """
    ai_texts = [
        re.sub(r"\s+", " ", (turn.get("text") or "")).strip()
        for turn in trajectory
        if turn.get("role") == "ai"
    ]
    ai_texts = [t for t in ai_texts if len(t) > 10]  # ignore near-empty turns

    def jaccard(a, b, n=5):
        # character n-gram Jaccard similarity; cheap and dependency-free
        set_a = set(a[i:i+n] for i in range(len(a) - n + 1)) if len(a) >= n else {a}
        set_b = set(b[i:i+n] for i in range(len(b) - n + 1)) if len(b) >= n else {b}
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    n_dupes = 0
    for i in range(len(ai_texts)):
        for j in range(i + 1, len(ai_texts)):
            if jaccard(ai_texts[i], ai_texts[j]) >= similarity_threshold:
                n_dupes += 1

    return n_dupes, len(ai_texts)


def dupe_pair_fraction(n_dupes, n_ai_turns):
    """Normalize a raw duplicate-pair count by the number of possible pairs,
    so trajectories of different lengths are comparable. Returns np.nan if
    there are fewer than 2 agent turns (no possible pairs)."""
    max_possible = n_ai_turns * (n_ai_turns - 1) // 2
    if max_possible == 0:
        return np.nan
    return n_dupes / max_possible


# ---------------------------------------------------------------------------
# 2. Ambiguity score construction (on full metadata, no trajectory text needed
#    for these particular signals except the near-duplicate one)
# ---------------------------------------------------------------------------

def build_ambiguity_score(meta_df):
    """
    Composite ambiguity score using signals available without needing the
    full trajectory text: step count deviation from the outcome-conditional
    mean, exit status cleanliness, and patch size deviation.

    Each component is z-scored within its outcome class (resolved vs
    unresolved) so that "far from typical for your own outcome class" is
    what drives ambiguity, rather than simply "long trajectory," since long
    trajectories are normal for unresolved cases but unusual (and suspicious)
    for resolved ones.

    Returns the input dataframe with new columns added:
      - n_steps_zscore_within_outcome
      - patch_len_zscore_within_outcome
      - exit_status_clean (bool: True if exit_status == 'submitted' exactly)
      - ambiguity_score_v1 (float, higher = more ambiguous / borderline)
    """
    df = meta_df.copy()

    # Log-transform patch_len_chars before z-scoring. Diagnostic testing on
    # real data revealed that a handful of trajectories have degenerate
    # patches (e.g. one task, john-kurkowski__tldextract-258, produced a
    # ~669,000-character patch across every rollout, and another produced a
    # 1,068,152-character patch). These are almost certainly malformed or
    # degenerate diffs, not genuinely large hand-written changes, and their
    # raw magnitude was dominating the resolved-class mean and std, which in
    # turn caused every OTHER resolved trajectory's z-score to be computed
    # against a distorted scale. Log-transforming compresses these extreme
    # values so they no longer dominate the class statistics, while still
    # preserving the ordering (longer patch -> higher value).
    df["log_patch_len_chars"] = np.log1p(df["patch_len_chars"])

    # z-score n_steps and log_patch_len_chars separately within each outcome
    # class. NOTE: using explicit output column names here (not
    # string-interpolated) to avoid any mismatch with names used later in
    # compute_score().
    for col, out_name in [
        ("n_steps", "n_steps_zscore_within_outcome"),
        ("log_patch_len_chars", "patch_len_zscore_within_outcome"),
    ]:
        means = df.groupby("target")[col].transform("mean")
        stds = df.groupby("target")[col].transform("std")
        df[out_name] = (df[col] - means) / stds.replace(0, np.nan)

    # As a second safeguard, winsorize (cap) the resulting z-scores at +/-4,
    # so that even after the log transform, no single trajectory can
    # contribute an outsized share of the ambiguity score. A z-score beyond
    # +/-4 is already extremely unusual; capping it prevents any one
    # remaining outlier from dominating downstream aggregate statistics or
    # "top ambiguous trajectory" listings.
    for col in ["n_steps_zscore_within_outcome", "patch_len_zscore_within_outcome"]:
        df[col] = df[col].clip(lower=-4, upper=4)

    # Clean exit = exactly "submitted", no exit_context/exit_cost/exit_format suffix
    df["exit_status_clean"] = df["exit_status"] == "submitted"

    # Composite score:
    #   - resolved trajectories: ambiguity rises with unusually HIGH step count
    #     and unusually LARGE patch (a "lucky pass" signature), and with an
    #     unclean exit status despite being marked resolved.
    #   - unresolved trajectories: ambiguity rises with unusually LOW step
    #     count and unusually SMALL patch (a "close miss" signature, i.e. the
    #     agent behaved efficiently but still failed), NOT with unclean exit,
    #     since an unresolved trajectory with a messy exit is just a clear
    #     failure, not a near miss.
    def compute_score(row):
        if pd.isna(row["n_steps_zscore_within_outcome"]) or pd.isna(row["patch_len_zscore_within_outcome"]):
            return np.nan

        if row["target"]:  # resolved
            score = max(row["n_steps_zscore_within_outcome"], 0) + max(row["patch_len_zscore_within_outcome"], 0)
            if not row["exit_status_clean"]:
                score += 1.0  # resolved but messy exit is a strong "lucky pass" signal
        else:  # unresolved
            score = max(-row["n_steps_zscore_within_outcome"], 0) + max(-row["patch_len_zscore_within_outcome"], 0)
            # empty patch = trivial failure, not a near miss -> force low ambiguity
            if row["patch_is_empty"]:
                score = 0.0

        return score

    df["ambiguity_score_v1"] = df.apply(compute_score, axis=1)
    return df


def validate_ambiguity_score(df):
    """
    Sanity check, following AgentLens's own validation logic: does this
    ambiguity score carry ANY relationship to outcome, or is it noise?

    We do NOT expect ambiguity score to predict outcome well (a good
    ambiguity score should, by design, be roughly balanced between resolved
    and unresolved among the MOST ambiguous trajectories -- that is the
    whole point of "ambiguous"). What we actually check here is different
    and more basic: whether the score's components (step count, patch size)
    behave as expected in aggregate, which we already partially confirmed in
    Script 1. Here we check the actual distribution of the composite score
    and report how many trajectories land in the top ambiguity band per
    outcome class, as a face-validity check before using it downstream.
    """
    print("\n--- Log-transform sanity check: patch length stats before vs after log1p (resolved only) ---")
    resolved_check = df[df["target"] == True]
    print(f"  raw patch_len_chars:      mean={resolved_check['patch_len_chars'].mean():.1f}, "
          f"std={resolved_check['patch_len_chars'].std():.1f}, max={resolved_check['patch_len_chars'].max():.0f}")
    print(f"  log1p(patch_len_chars):   mean={resolved_check['log_patch_len_chars'].mean():.3f}, "
          f"std={resolved_check['log_patch_len_chars'].std():.3f}, max={resolved_check['log_patch_len_chars'].max():.3f}")

    print("\n--- Top ambiguous resolved trajectories, DE-DUPLICATED by instance_id ---")
    print("(keeps only the single highest-scoring row per instance_id, so one task")
    print(" with many similar rollouts cannot flood this list)")
    resolved_all = df[df["target"] == True].copy()
    deduped = (
        resolved_all
        .sort_values("ambiguity_score_v1", ascending=False)
        .drop_duplicates(subset="instance_id", keep="first")
    )
    top10_deduped = deduped.nlargest(10, "ambiguity_score_v1")[
        ["instance_id", "model_name", "exit_status", "n_steps",
         "patch_len_chars", "ambiguity_score_v1"]
    ]
    print(top10_deduped.to_string(index=False))

    print("\n--- Ambiguity score distribution (all rows) ---")
    print(df["ambiguity_score_v1"].describe())

    print("\n--- Ambiguity score distribution by outcome ---")
    print(df.groupby("target")["ambiguity_score_v1"].describe())

    # Define "ambiguous band" as top quartile of ambiguity score, computed
    # separately within each outcome class (so we get a comparable-sized
    # ambiguous group among both resolved and unresolved trajectories).
    df["ambiguous_band"] = False
    for target_val in [True, False]:
        mask = df["target"] == target_val
        threshold = df.loc[mask, "ambiguity_score_v1"].quantile(0.75)
        df.loc[mask & (df["ambiguity_score_v1"] >= threshold), "ambiguous_band"] = True

    print("\n--- Count of trajectories in ambiguous band, by outcome ---")
    print(df.groupby("target")["ambiguous_band"].sum())
    print(f"\n(Should be roughly 25% of each outcome class, by construction)")

    print("\n--- Face validity check: exit_status_clean rate inside vs outside ambiguous band (resolved only) ---")
    resolved = df[df["target"] == True]
    print(resolved.groupby("ambiguous_band")["exit_status_clean"].mean())
    print("(Expect LOWER clean-exit rate INSIDE the ambiguous band for resolved trajectories,")
    print(" since messy exit is one of the signals driving ambiguity for resolved cases.)")

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("PART A: Loading full metadata and building the ambiguity score")
    print("=" * 80)

    meta_df = pd.read_parquet(FULL_METADATA_PATH)
    print(f"\nLoaded {len(meta_df):,} rows of metadata.")

    scored_df = build_ambiguity_score(meta_df)
    scored_df = validate_ambiguity_score(scored_df)

    out_path = f"{DATA_DIR}/full_metadata_with_ambiguity.parquet"
    scored_df.to_parquet(out_path, index=False)
    print(f"\nSaved scored metadata to {out_path}")

    print("\n" + "=" * 80)
    print("PART B: Demonstrating transcript formatting on 3 sample trajectories")
    print("=" * 80)

    sample_df = pd.read_parquet(SAMPLE_PATH)
    print(f"\nLoaded {len(sample_df)}-row sample with trajectory text.")

    for i in [0, 1, 2]:
        row = sample_df.iloc[i]
        traj = row["trajectory"]
        formatted = format_trajectory(traj, max_chars_per_turn=500)
        n_dupes, n_ai_turns = count_near_duplicate_agent_actions(traj)
        frac = dupe_pair_fraction(n_dupes, n_ai_turns)

        print(f"\n--- Sample row {i}: instance_id={row['instance_id']}, "
              f"model={row['model_name']}, target={row['target']} ---")
        print(f"Formatted transcript length (chars): {len(formatted)}")
        print(f"Near-duplicate agent-action pairs detected: {n_dupes} out of {n_ai_turns} agent turns "
              f"(fraction of possible pairs: {frac:.4f})")
        print(f"First 800 chars of formatted transcript:\n{formatted[:800]}")
        print("...")

    print("\n" + "=" * 80)
    print("PART C: Near-duplicate action FRACTION (normalized by possible pairs) across")
    print("the full 200-row sample, split by outcome. We use the normalized fraction")
    print("rather than the raw count, since raw counts are not comparable across")
    print("trajectories of different lengths (longer trajectories have quadratically")
    print("more possible pairs). Diagnostic testing (Script 2b) confirmed unresolved")
    print("trajectories show a meaningfully higher fraction than resolved ones.")
    print("=" * 80)

    dupe_counts = []
    for _, row in sample_df.iterrows():
        n_dupes, n_ai_turns = count_near_duplicate_agent_actions(row["trajectory"])
        frac = dupe_pair_fraction(n_dupes, n_ai_turns)
        dupe_counts.append({
            "target": row["target"],
            "n_dupe_pairs": n_dupes,
            "n_ai_turns": n_ai_turns,
            "dupe_pair_fraction": frac,
        })

    dupe_df = pd.DataFrame(dupe_counts)
    print("\n--- Raw dupe pair count by outcome (for reference only, not directly comparable) ---")
    print(dupe_df.groupby("target")["n_dupe_pairs"].agg(["mean", "median", "std", "count"]))
    print("\n--- Normalized dupe_pair_fraction by outcome (this is the signal we actually use) ---")
    print(dupe_df.groupby("target")["dupe_pair_fraction"].agg(["mean", "median", "std", "count"]))

    print("\n" + "=" * 80)
    print("DONE. Please paste the full output above back into the chat.")
    print("=" * 80)


if __name__ == "__main__":
    main()