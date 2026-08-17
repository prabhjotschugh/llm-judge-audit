"""
Script 1b: Diagnose the text vs system_prompt field split

Purpose
-------
In Script 1's output, the first turn (role=system) printed text=None. This
script checks, across a handful of real trajectories, which field
(system_prompt vs text) is actually populated for each role, so we know
exactly how to reconstruct a full, readable transcript for the judge later.

This assumes `ds` (the loaded dataset) is still in memory from Script 1. If
not, it will reload it (reload is fast since Hugging Face caches locally
after the first download).

Run this, paste me the output, then we move to building the ambiguity score.
"""

try:
    ds
    print("Using already-loaded `ds` from memory.")
except NameError:
    from datasets import load_dataset
    print("Reloading dataset (should be fast, served from local cache)...")
    ds = load_dataset("nebius/SWE-agent-trajectories", split="train")


def describe_turn(turn, idx):
    role = turn.get("role")
    sp = turn.get("system_prompt")
    txt = turn.get("text")
    sp_len = len(sp) if isinstance(sp, str) else None
    txt_len = len(txt) if isinstance(txt, str) else None
    print(f"    turn {idx}: role={role!r:12s}  system_prompt_len={sp_len}  text_len={txt_len}")


print("\n" + "=" * 80)
print("Inspecting first 6 turns of 3 different trajectories")
print("=" * 80)

for record_idx in [0, 5, 500]:
    row = ds[record_idx]
    traj = row["trajectory"]
    print(f"\n--- Record {record_idx} (instance_id={row['instance_id']}, "
          f"model={row['model_name']}, target={row['target']}) ---")
    print(f"  total turns: {len(traj)}")
    for i, turn in enumerate(traj[:6]):
        describe_turn(turn, i)

print("\n" + "=" * 80)
print("Aggregate check across 300 random trajectories: which role has which field populated?")
print("=" * 80)

sample = ds.shuffle(seed=1).select(range(300))

role_field_stats = {}  # role -> {"system_prompt_nonnull": count, "text_nonnull": count, "total": count}

for row in sample:
    for turn in row["trajectory"]:
        role = turn.get("role", "UNKNOWN")
        stats = role_field_stats.setdefault(role, {"system_prompt_nonnull": 0, "text_nonnull": 0, "total": 0})
        stats["total"] += 1
        if isinstance(turn.get("system_prompt"), str) and len(turn.get("system_prompt")) > 0:
            stats["system_prompt_nonnull"] += 1
        if isinstance(turn.get("text"), str) and len(turn.get("text")) > 0:
            stats["text_nonnull"] += 1

print(f"\n{'role':<12s} {'total_turns':>12s} {'system_prompt_populated':>25s} {'text_populated':>16s}")
for role, stats in role_field_stats.items():
    print(f"{role:<12s} {stats['total']:>12,d} {stats['system_prompt_nonnull']:>25,d} {stats['text_nonnull']:>16,d}")

print("\nDone. Paste this output back so we can confirm which field to use per role.")