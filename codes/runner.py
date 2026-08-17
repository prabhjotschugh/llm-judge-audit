"""
runner.py: Generic resumable, multi-threaded runner loop for querying a judge
repeatedly across a sampled set of trajectories.

Every provider-specific script (run_judge_openai.py, run_judge_gemini.py,
run_judge_local_hf.py) imports run_judge_experiment() from this file and
supplies:
  - judge_name: a short string identifying this judge (used in the results
    filename and in the saved records)
  - call_judge_fn: a function that takes a single string prompt and returns
    a single string response (the raw judge text). This is the ONLY
    provider-specific piece of logic; everything else (sampling, resuming,
    threading, retries, saving) is handled here.

This keeps each provider script tiny and focused, and means any improvement
to the sampling/resuming/threading logic benefits every judge automatically.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from verifier_core import (
    build_stratified_sample,
    attach_trajectory_text,
    build_judge_prompt,
    parse_judge_response,
    ResultStore,
    call_with_retry,
)


def run_judge_experiment(
    judge_name,
    call_judge_fn,
    n_per_stratum,
    n_repeats=10,
    n_workers=4,
    max_chars_per_turn=2000,
    seed=42,
    results_dir="results",
    max_retries=5,
):
    """
    Run the full repeated-querying experiment for one judge.

    Parameters
    ----------
    judge_name : str
        Short identifier, e.g. "gpt-4o", "gemini-1.5-pro", "qwen2.5-7b-local".
        Results are saved to {results_dir}/{judge_name}_results.jsonl
    call_judge_fn : callable(str) -> str
        Provider-specific function: takes the full prompt string, returns
        the judge's raw text response. Should raise an exception on failure
        (network error, API error, etc.) -- the retry wrapper handles that.
    n_per_stratum : int
        Number of trajectories to sample from EACH of the 4 strata
        (ambiguous/clear x resolved/unresolved). Total unique trajectories
        will be up to 4 * n_per_stratum.
    n_repeats : int
        Number of times to query the judge on each SAME trajectory (this is
        the core test-retest measurement). Default 10, per the research plan.
    n_workers : int
        Number of concurrent threads making API calls.
    max_chars_per_turn : int
        Passed through to the transcript formatter / prompt builder.
    seed : int
        Random seed for sampling (kept fixed so every judge script samples
        the SAME set of trajectories, which is required for a fair
        cross-judge comparison).
    results_dir : str
        Directory to write the results JSONL file into.
    max_retries : int
        Passed through to call_with_retry for each individual judge call.

    Behavior
    --------
    - Prints progress as it goes.
    - Automatically skips any (row_id, repeat_index) pairs already present
      in the results file (resumability).
    - Writes each result to disk immediately as it completes, not at the end,
      so a crash loses at most the in-flight calls, not the whole batch.
    """
    results_path = f"{results_dir}/{judge_name}_results.jsonl"
    store = ResultStore(results_path)

    print(f"=" * 80)
    print(f"Judge: {judge_name}")
    print(f"Results file: {results_path}")
    print(f"=" * 80)

    print(f"\nBuilding stratified sample (n_per_stratum={n_per_stratum}, seed={seed})...")
    sampled_df = build_stratified_sample(n_per_stratum=n_per_stratum, seed=seed)

    print(f"\nAttaching trajectory text (this loads the full HF dataset if not already cached)...")
    sampled_df = attach_trajectory_text(sampled_df)

    print(f"\nChecking which (row_id, repeat_index) pairs are already done...")
    done_set = store.load_done_set()
    print(f"Found {len(done_set)} already-completed calls in {results_path}.")

    # Build the full work queue: one unit of work per (row, repeat_index)
    # not already done.
    work_items = []
    for _, row in sampled_df.iterrows():
        row_id = row["row_id"]
        prompt = build_judge_prompt(row["trajectory"], max_chars_per_turn=max_chars_per_turn)
        for repeat_idx in range(n_repeats):
            if (row_id, repeat_idx) in done_set:
                continue
            work_items.append({
                "row_id": row_id,
                "repeat_index": repeat_idx,
                "prompt": prompt,
                "instance_id": row["instance_id"],
                "model_name": row["model_name"],
                "target": bool(row["target"]),
                "ambiguous_band": bool(row["ambiguous_band"]),
                "ambiguity_score_v1": float(row["ambiguity_score_v1"]),
                "stratum": row["stratum"],
            })

    total_possible = len(sampled_df) * n_repeats
    print(f"\nTotal possible calls: {total_possible} ({len(sampled_df)} trajectories x {n_repeats} repeats)")
    print(f"Already done: {len(done_set)}")
    print(f"Remaining to run: {len(work_items)}")

    if len(work_items) == 0:
        print("\nNothing left to do. All calls already completed.")
        return store.load_all_results()

    def process_one(item):
        def do_call():
            return call_judge_fn(item["prompt"])

        try:
            raw_response = call_with_retry(do_call, max_retries=max_retries)
            verdict, confidence, reasoning, parse_success = parse_judge_response(raw_response)
            error = None
        except Exception as e:
            raw_response = None
            verdict, confidence, reasoning, parse_success = None, None, None, False
            error = f"{type(e).__name__}: {e}"

        result = {
            "row_id": item["row_id"],
            "repeat_index": item["repeat_index"],
            "judge_name": judge_name,
            "instance_id": item["instance_id"],
            "model_name": item["model_name"],
            "target": item["target"],
            "ambiguous_band": item["ambiguous_band"],
            "ambiguity_score_v1": item["ambiguity_score_v1"],
            "stratum": item["stratum"],
            "raw_response": raw_response,
            "verdict": verdict,
            "confidence": confidence,
            "reasoning": reasoning,
            "parse_success": parse_success,
            "error": error,
            "timestamp": time.time(),
        }
        store.append_result(result)
        return result

    print(f"\nStarting {n_workers} worker threads for {len(work_items)} calls...\n")

    completed = 0
    errors = 0
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(process_one, item) for item in work_items]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            if result["error"] is not None:
                errors += 1
            if completed % 10 == 0 or completed == len(work_items):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                print(f"  progress: {completed}/{len(work_items)} done "
                      f"({errors} errors so far), {rate:.2f} calls/sec")

    print(f"\nDone. {completed} calls attempted, {errors} ended in error after retries.")
    print(f"Results saved incrementally to {results_path}")

    return store.load_all_results()
