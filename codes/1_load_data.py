"""
Script 1: Load and inspect nebius/SWE-agent-trajectories

Purpose
-------
Before we build any ambiguity scoring or verifier-querying pipeline, we need to
confirm, on real data, that the dataset actually looks the way the Hugging Face
dataset card describes it. This script:

  1. Loads the dataset from Hugging Face.
  2. Prints the schema (field names and types).
  3. Prints a handful of real records so we can see what a trajectory actually
     looks like (structure of the JSON, length, content).
  4. Recomputes the summary statistics the dataset card advertises (average
     step count for resolved vs unresolved, exit status distribution, patch
     size) directly from the data, so we are not taking the card's numbers on
     faith.
  5. Checks how much task-level overlap exists between the three model
     backends (same instance_id attempted by more than one model), since this
     directly determines whether the head-to-head model comparison in Step 6
     of the research plan is feasible.
  6. Saves a small local sample (200 rows) to disk as a parquet file so later
     scripts do not need to re-download the full 80k-row / ~1.1GB dataset
     every time.

CONFIRMED SCHEMA (from actual run on 2026-08-03):
  - instance_id: string
  - model_name: string (one of: swe-agent-llama-70b, swe-agent-llama-8b, swe-agent-llama-405b)
  - target: bool (True = resolved)
  - trajectory: LIST of dicts already deserialized by the datasets library
      (NOT a JSON string as the card wording suggested). Each turn has keys:
      cutoff_date, mask, role, system_prompt, text
      -> message content lives in the "text" field, not "content".
  - exit_status: string (e.g. "submitted", "submitted (exit_context)", "exit_cost", etc.)
  - generated_patch: string (can be empty, especially for unresolved trajectories)
  - eval_logs: string

Run this first. Paste me the full printed output before we move to Script 2.

Requirements
------------
pip install datasets pandas pyarrow
"""

import os
import pandas as pd
from datasets import load_dataset

DATA_DIR = "data"
SAMPLE_SIZE = 200
SAMPLE_OUT_PATH = f"{DATA_DIR}/sample_{SAMPLE_SIZE}.parquet"
FULL_METADATA_OUT_PATH = f"{DATA_DIR}/full_metadata.parquet"


def main():
    # Make sure the output directory exists before we try to write anything into it.
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 80)
    print("STEP 1: Loading dataset from Hugging Face (this may take a few minutes)")
    print("=" * 80)

    ds = load_dataset("nebius/SWE-agent-trajectories", split="train")

    print(f"\nTotal rows loaded: {len(ds):,}")
    print(f"\nColumn names and types:")
    for name, feature in ds.features.items():
        print(f"  - {name}: {feature}")

    print("\n" + "=" * 80)
    print("STEP 2: Inspecting a handful of real records")
    print("=" * 80)

    for i in [0, 1, 2]:
        row = ds[i]
        print(f"\n--- Record {i} ---")
        print(f"instance_id:   {row['instance_id']}")
        print(f"model_name:    {row['model_name']}")
        print(f"target:        {row['target']}")
        print(f"exit_status:   {row['exit_status']}")

        # trajectory is already a native list of dicts (confirmed from real run).
        # Each turn's message content lives in the "text" field, not "content".
        traj = row["trajectory"]
        print(f"trajectory type: {type(traj)}")
        print(f"trajectory length (num turns): {len(traj)}")
        if len(traj) > 0:
            first_turn = traj[0]
            print(f"first turn keys: {list(first_turn.keys())}")
            print(f"first turn role: {first_turn.get('role', 'MISSING')}")
            text_preview = str(first_turn.get("text", ""))[:300].replace("\n", " ")
            print(f"first turn 'text' field preview: {text_preview}...")

        patch = row.get("generated_patch")
        print(f"generated_patch length (chars): {len(patch) if patch else 0}")

    print("\n" + "=" * 80)
    print("STEP 3: Recomputing dataset-card summary stats directly from the data")
    print("=" * 80)

    print("\nBuilding lightweight metadata dataframe (instance_id, model_name, target, exit_status, patch length)...")

    records = []
    for row in ds:
        patch = row.get("generated_patch") or ""
        traj = row["trajectory"]
        n_steps = len(traj) if traj is not None else None

        records.append({
            "instance_id": row["instance_id"],
            "model_name": row["model_name"],
            "target": row["target"],
            "exit_status": row["exit_status"],
            "n_steps": n_steps,
            "patch_len_chars": len(patch),
            "patch_is_empty": len(patch.strip()) == 0,
        })

    meta_df = pd.DataFrame(records)
    print(f"\nBuilt metadata dataframe with {len(meta_df):,} rows.")

    print("\n--- Resolved vs Unresolved: average step count ---")
    print(meta_df.groupby("target")["n_steps"].agg(["mean", "median", "std", "count"]))

    print("\n--- Resolved vs Unresolved: patch length in characters ---")
    print(meta_df.groupby("target")["patch_len_chars"].agg(["mean", "median", "std", "count"]))

    print("\n--- Exit status distribution by target ---")
    print(pd.crosstab(meta_df["exit_status"], meta_df["target"], normalize="columns").round(3))

    print("\n--- Model name distribution ---")
    print(meta_df["model_name"].value_counts())

    print("\n--- Resolved rate by model_name ---")
    print(meta_df.groupby("model_name")["target"].mean().round(3))

    print("\n--- Rows with empty generated_patch (by target) ---")
    print(meta_df.groupby("target")["patch_is_empty"].mean().round(3))

    print("\n" + "=" * 80)
    print("STEP 4: Checking task-level overlap across the three model backends")
    print("(this determines whether a head-to-head model comparison is feasible)")
    print("=" * 80)

    instance_by_model = meta_df.groupby("model_name")["instance_id"].apply(set)
    models = list(instance_by_model.index)
    print(f"\nUnique instance_ids attempted by each model:")
    for m in models:
        print(f"  - {m}: {len(instance_by_model[m]):,} unique instances")

    print(f"\nPairwise overlap (number of instance_ids attempted by BOTH models in the pair):")
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            overlap = instance_by_model[m1] & instance_by_model[m2]
            print(f"  - {m1}  x  {m2}: {len(overlap):,} shared instances")

    if len(models) == 3:
        common_all_three = instance_by_model[models[0]] & instance_by_model[models[1]] & instance_by_model[models[2]]
        print(f"\nInstances attempted by ALL THREE models: {len(common_all_three):,}")

    # Save full lightweight metadata (all 80k rows, no trajectory text) for reuse.
    meta_df.to_parquet(FULL_METADATA_OUT_PATH, index=False)
    print(f"\nSaved full metadata (no trajectory text) to {FULL_METADATA_OUT_PATH}")

    # Save a small sample WITH full trajectory text for later scripts.
    print(f"\nSaving a {SAMPLE_SIZE}-row sample with full trajectory text for later use...")
    sample_ds = ds.shuffle(seed=42).select(range(SAMPLE_SIZE))
    sample_df = sample_ds.to_pandas()
    sample_df.to_parquet(SAMPLE_OUT_PATH, index=False)
    print(f"Saved {SAMPLE_SIZE}-row sample (with full trajectory field) to {SAMPLE_OUT_PATH}")

    print("\n" + "=" * 80)
    print("DONE. Please paste the full output above back into the chat.")
    print("=" * 80)


if __name__ == "__main__":
    main()