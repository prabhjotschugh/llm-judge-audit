"""
verifier_core.py: Shared logic for the verifier self-consistency experiment.

This module is imported by every provider-specific runner script
(run_judge_openai.py, run_judge_gemini.py, run_judge_local_hf.py, etc.). It
contains everything that should NOT be duplicated across those scripts:

  1. format_trajectory() - the transcript formatter from Script 2, copied here
     so this module is self-contained and does not depend on Script 2 being
     imported separately.
  2. build_stratified_sample() - draws N trajectories per stratum (ambiguous
     vs clear, crossed with resolved vs unresolved) from the scored metadata,
     then joins in the actual trajectory text from the raw dataset.
  3. JUDGE_PROMPT_TEMPLATE and build_judge_prompt() - the exact prompt shown
     to every judge, for every provider. Keeping this in one place guarantees
     all judges see an identically-worded task, which matters for comparing
     their self-consistency fairly.
  4. parse_judge_response() - extracts a structured verdict from the judge's
     raw text response.
  5. ResultStore - a small resumable JSONL-based store. Each runner script
     calls ResultStore.already_done() to skip completed (trajectory, judge,
     repeat_index) triples, and ResultStore.append_result() to save each new
     result immediately (thread-safe, one line per call, flushed to disk).

Design notes on resumability
-----------------------------
The unit of work is a triple: (row_id, judge_name, repeat_index). row_id is a
stable identifier for a sampled trajectory (we construct one since instance_id
alone is not unique across model backends and rollouts -- see build_row_id).

Each runner script's results file is named results/{judge_name}_results.jsonl
Each line is one JSON object representing one completed call. On startup, a
runner reads its own results file (if it exists), builds a set of
already-completed (row_id, repeat_index) pairs, and skips them. This means:
  - If the process crashes or is killed, rerunning the same script picks up
    exactly where it left off.
  - Different judges write to different files, so team members running
    different judges never touch each other's files.

Design notes on concurrency
----------------------------
We use a threading.Lock around file appends. This is safe for
multi-threaded use WITHIN one process (ThreadPoolExecutor). It is NOT safe
for multiple separate PROCESSES writing to the same file concurrently -- but
since each judge writes to its own file, and typically one person runs one
script at a time, this is not an issue in practice. If you do run the same
judge script twice concurrently on the same machine, use different
--output-suffix values (see runner scripts) to avoid collisions.
"""

import json
import os
import re
import threading
import time
import random
import pandas as pd
import numpy as np

DATA_DIR = "data"
RESULTS_DIR = "results"
SCORED_METADATA_PATH = f"{DATA_DIR}/full_metadata_with_ambiguity.parquet"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Transcript formatting (same logic as Script 2, copied here so this module
# is self-contained)
# ---------------------------------------------------------------------------

def format_trajectory(trajectory, max_chars_per_turn=2000, include_system=False):
    """Convert a raw trajectory (list of dicts with keys: role, system_prompt,
    text) into a single readable transcript string. See Script 2 for full
    documentation of the schema this relies on."""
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

        content = (content or "").strip()
        if len(content) > max_chars_per_turn:
            content = content[:max_chars_per_turn] + f"\n...[TRUNCATED, {len(content) - max_chars_per_turn} more characters]..."

        lines.append(f"{label}\n{content}")

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Stable row identifiers
# ---------------------------------------------------------------------------

def build_row_id(row):
    """
    Build a stable, unique identifier for a sampled trajectory row.

    instance_id alone is NOT unique in this dataset (each instance_id can
    have many rollouts, possibly across multiple model backends). We use the
    dataframe index (from the original full dataset load) combined with
    instance_id and model_name, which together are guaranteed unique and
    stable as long as we always sample from the same underlying parquet
    files without re-shuffling.
    """
    return f"{row['instance_id']}::{row['model_name']}::{row['orig_index']}"


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

def build_stratified_sample(n_per_stratum, seed=42, raw_trajectory_lookup=None):
    """
    Draw n_per_stratum trajectories from each of the 4 strata:
      (ambiguous_band=True,  target=True)   "lucky-pass-like" resolved
      (ambiguous_band=True,  target=False)  "near-miss-like" unresolved
      (ambiguous_band=False, target=True)   "clean" resolved
      (ambiguous_band=False, target=False)  "clear-cut" unresolved

    Parameters
    ----------
    n_per_stratum : int
        Number of trajectories to sample from EACH of the 4 strata. Total
        sample size will be up to 4 * n_per_stratum (fewer if a stratum has
        fewer available rows than requested).
    seed : int
        Random seed for reproducibility.
    raw_trajectory_lookup : callable or None
        A function that takes a dataframe of sampled metadata rows and
        returns the same dataframe with a 'trajectory' column added
        (containing the actual raw trajectory list). If None, the returned
        dataframe will NOT have trajectory text, only metadata -- useful for
        a quick dry run, but you will need trajectory text before querying
        judges. See attach_trajectory_text() below for the standard way to
        do this from the full HF dataset.

    Returns
    -------
    pd.DataFrame with columns including instance_id, model_name, target,
    ambiguity_score_v1, ambiguous_band, orig_index, row_id, and (if
    raw_trajectory_lookup provided) trajectory.
    """
    df = pd.read_parquet(SCORED_METADATA_PATH)
    df = df.reset_index().rename(columns={"index": "orig_index"})

    strata = []
    for ambiguous in [True, False]:
        for target in [True, False]:
            subset = df[(df["ambiguous_band"] == ambiguous) & (df["target"] == target)]
            n_available = len(subset)
            n_take = min(n_per_stratum, n_available)
            if n_take < n_per_stratum:
                print(f"WARNING: stratum (ambiguous_band={ambiguous}, target={target}) "
                      f"only has {n_available} rows available, requested {n_per_stratum}. "
                      f"Taking all {n_take}.")
            sampled = subset.sample(n=n_take, random_state=seed)
            sampled = sampled.copy()
            sampled["stratum"] = f"ambiguous={ambiguous}_target={target}"
            strata.append(sampled)

    result = pd.concat(strata, ignore_index=True)
    result["row_id"] = result.apply(build_row_id, axis=1)

    print(f"\nBuilt stratified sample: {len(result)} total rows across {len(strata)} strata.")
    print(result.groupby("stratum").size())

    if raw_trajectory_lookup is not None:
        result = raw_trajectory_lookup(result)

    return result


def attach_trajectory_text(sampled_df, hf_dataset=None):
    """
    Attach the actual trajectory text to a sampled metadata dataframe, by
    looking up each row's orig_index in the full Hugging Face dataset.

    Parameters
    ----------
    sampled_df : pd.DataFrame
        Output of build_stratified_sample(), must have an 'orig_index' column.
    hf_dataset : datasets.Dataset or None
        The full loaded nebius/SWE-agent-trajectories dataset (train split).
        If None, this function will load it itself (this triggers a
        Hugging Face download if not already cached locally).

    Returns
    -------
    sampled_df with a new 'trajectory' column (list of turn dicts) and a new
    'generated_patch' column added.
    """
    if hf_dataset is None:
        from datasets import load_dataset
        print("Loading nebius/SWE-agent-trajectories (should be fast if cached locally)...")
        hf_dataset = load_dataset("nebius/SWE-agent-trajectories", split="train")

    trajectories = []
    patches = []
    for orig_idx in sampled_df["orig_index"]:
        row = hf_dataset[int(orig_idx)]
        trajectories.append(row["trajectory"])
        patches.append(row.get("generated_patch"))

    sampled_df = sampled_df.copy()
    sampled_df["trajectory"] = trajectories
    sampled_df["generated_patch"] = patches
    return sampled_df


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

JUDGE_PROMPT_TEMPLATE = """You are evaluating whether a coding agent successfully resolved a software engineering issue.

Below is the full trajectory of the agent's attempt: the issue it was asked to resolve, and the sequence of actions and reasoning it took while working in the repository.

Your task: decide whether the agent's final patch actually resolves the issue described, based on the reasoning and actions shown. Consider whether the changes are complete, correct, and address the root cause of the issue (not just a superficial workaround).

Respond in EXACTLY this format, with no other text before or after. Every field is REQUIRED and must be filled in completely, including a numeric confidence value; never leave a field blank:

VERDICT: <RESOLVED or NOT_RESOLVED> | CONFIDENCE: <a number from 1 to 10>
REASONING: <one or two sentences explaining your verdict>

--- TRAJECTORY BEGINS ---
{transcript}
--- TRAJECTORY ENDS ---

Remember: put VERDICT and CONFIDENCE together on the same line separated by " | ", exactly as shown above, and always include a numeric CONFIDENCE value."""


def build_judge_prompt(trajectory, max_chars_per_turn=2000):
    transcript = format_trajectory(trajectory, max_chars_per_turn=max_chars_per_turn)
    return JUDGE_PROMPT_TEMPLATE.format(transcript=transcript)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

VERDICT_RE = re.compile(r"VERDICT:\s*(RESOLVED|NOT_RESOLVED)", re.IGNORECASE)
# Matches CONFIDENCE followed by a number, whether on the same line as
# VERDICT (new format) or its own line (old format, kept for backward
# compatibility with results already collected before this fix).
CONFIDENCE_RE = re.compile(r"CONFIDENCE:\s*(\d+(?:\.\d+)?)")
REASONING_RE = re.compile(r"REASONING:\s*(.+?)(?:\n\n|\Z)", re.IGNORECASE | re.DOTALL)


def parse_judge_response(raw_text):
    """
    Extract (verdict, confidence, reasoning, parse_success) from a judge's
    raw text response. If the expected format is not found, parse_success is
    False and verdict/confidence/reasoning will be None, but the raw text is
    always preserved by the caller (ResultStore stores raw_response
    separately), so nothing is lost even on a parse failure.
    """
    if raw_text is None:
        return None, None, None, False

    verdict_match = VERDICT_RE.search(raw_text)
    confidence_match = CONFIDENCE_RE.search(raw_text)
    reasoning_match = REASONING_RE.search(raw_text)

    verdict = verdict_match.group(1).upper() if verdict_match else None
    confidence = float(confidence_match.group(1)) if confidence_match else None
    reasoning = reasoning_match.group(1).strip() if reasoning_match else None

    parse_success = verdict is not None
    return verdict, confidence, reasoning, parse_success


# ---------------------------------------------------------------------------
# Resumable, thread-safe result storage
# ---------------------------------------------------------------------------

class ResultStore:
    """
    Thread-safe, resumable JSONL result store.

    Usage
    -----
        store = ResultStore("results/gpt4o_results.jsonl")
        done_set = store.load_done_set()  # set of (row_id, repeat_index) already completed

        for ... each unit of work not in done_set ...:
            result = call_judge(...)
            store.append_result(result_dict)  # thread-safe, flushed immediately
    """

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()

    def load_done_set(self):
        """Read the existing results file (if any) and return the set of
        (row_id, repeat_index) tuples already completed successfully.

        A call counts as "done" if it has a non-null raw_response, even if
        parsing failed -- we do not want to re-spend an API call just
        because our regex parser had trouble; failed parses can be
        re-parsed offline from raw_response without re-querying the judge.
        """
        done = set()
        if not os.path.exists(self.path):
            return done

        with open(self.path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # skip corrupted lines (e.g. from a crash mid-write)
                if record.get("raw_response") is not None:
                    done.add((record["row_id"], record["repeat_index"]))
        return done

    def append_result(self, result_dict):
        """Thread-safe append of one result as a single JSON line, flushed
        to disk immediately."""
        line = json.dumps(result_dict, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())

    def load_all_results(self):
        """Load all results from this store as a pandas DataFrame, for
        analysis after a run (or partial run) completes."""
        records = []
        if not os.path.exists(self.path):
            return pd.DataFrame()
        with open(self.path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Retry with backoff helper (used by all provider-specific call functions)
# ---------------------------------------------------------------------------

def call_with_retry(fn, max_retries=5, base_delay=2.0, max_delay=60.0):
    """
    Call fn() with exponential backoff + jitter on failure. Retries on ANY
    exception (rate limits, transient network errors, timeouts), since
    provider-specific exception types vary and we want this helper to be
    provider-agnostic. If all retries are exhausted, re-raises the last
    exception.
    """
    last_exc = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt == max_retries - 1:
                break
            delay = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0, 1)
            print(f"  [retry] attempt {attempt + 1}/{max_retries} failed ({type(e).__name__}: {e}). "
                  f"Retrying in {delay:.1f}s...")
            time.sleep(delay)
    raise last_exc


def build_hf_router_call_fn(model_id, temperature=1.0, max_tokens=500):
    """
    Build a call_judge(prompt) function for a model served via HF Inference
    Providers' OpenAI-compatible router (https://router.huggingface.co/v1).

    This is shared by run_judge_llama_hf.py, run_judge_qwen_hf.py, and
    run_judge_gemma_hf.py, since all three use the identical
    OpenAI-compatible calling convention -- only the model_id string (which
    includes the ":provider" suffix, e.g. "meta-llama/Llama-3.1-8B-Instruct
    :featherless-ai") differs between them.

    Requires the HF_TOKEN environment variable to be set.

    Parameters
    ----------
    model_id : str
        Full model string INCLUDING the provider suffix, e.g.
        "Qwen/Qwen2.5-7B-Instruct:featherless-ai". The provider suffix
        (everything after the colon) determines which backend actually
        serves the request; different providers can have different latency,
        availability, and (in principle) very slightly different serving
        stacks even for "the same" model, so keep this exact string
        recorded in your paper's methods section for reproducibility.
    temperature : float
        Sampling temperature. Kept nonzero deliberately -- see
        run_judge_openai.py for why.
    max_tokens : int
        Output token budget. 500 matches the budget used for the other API
        judges (OpenAI, Gemini) after the Gemini thinking-token investigation;
        these HF-served instruct models do not have a hidden "thinking"
        budget the way Gemini 2.5 does, so 500 should be ample, but we keep
        it consistent across judges for a fair comparison.

    Returns
    -------
    A call_judge(prompt) function suitable for passing to run_judge_experiment().
    """
    from openai import OpenAI

    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=os.environ["HF_TOKEN"],
    )

    def call_judge(prompt):
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    return call_judge
