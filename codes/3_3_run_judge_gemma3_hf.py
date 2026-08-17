"""
run_judge_gemma3_hf.py: Run the verifier self-consistency experiment using
google/gemma-3-4b-it, served via Hugging Face Inference Providers
(featherless-ai backend), NOT run locally.

Model note
----------
This is the smaller, non-MoE Gemma variant (dense 4B model), as opposed to
run_judge_gemma_hf.py which uses the larger google/gemma-4-26B-A4B-it
mixture-of-experts model (26B total / 4B active parameters). Running BOTH
as separate judges (this script and run_judge_gemma_hf.py) gives you two
data points on how Gemma's architecture size/style affects judge
self-consistency, since they write to two DIFFERENT results files
(gemma-3-4b-it-hf_results.jsonl vs gemma-4-26b-a4b-it-hf_results.jsonl) and
are treated as two distinct judges by 04_analyze_self_consistency.py, with
no changes needed there -- it auto-discovers every results/*_results.jsonl
file.

The model card's own example shows an image_url content block (since Gemma
is multimodal), but our task is pure text (judging a text trajectory), so
we send plain text-only messages here.

Usage
-----
1. Set your token:
     export HF_TOKEN=hf_...
2. Edit CONFIG below if needed.
3. Run:
     python run_judge_gemma3_hf.py

Results saved incrementally to results/gemma-3-4b-it-hf_results.jsonl

Requirements
------------
pip install openai pandas pyarrow datasets
"""

import os

from runner import run_judge_experiment
from verifier_core import build_hf_router_call_fn
from dotenv import load_dotenv
load_dotenv()

MODEL_ID = "google/gemma-3-4b-it:featherless-ai"
JUDGE_NAME = "gemma-3-4b-it-hf"
N_PER_STRATUM = 50                
N_REPEATS = 10
N_WORKERS = 10
TEMPERATURE = 1.0                 
MAX_TOKENS = 500
MAX_CHARS_PER_TURN = 2000
SEED = 42

if __name__ == "__main__":
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Please set the HF_TOKEN environment variable before running.")

    call_judge = build_hf_router_call_fn(MODEL_ID, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)

    results_df = run_judge_experiment(
        judge_name=JUDGE_NAME,
        call_judge_fn=call_judge,
        n_per_stratum=N_PER_STRATUM,
        n_repeats=N_REPEATS,
        n_workers=N_WORKERS,
        max_chars_per_turn=MAX_CHARS_PER_TURN,
        seed=SEED,
    )

    print(f"\nFinal results dataframe shape: {results_df.shape}")
    print(results_df[["verdict", "parse_success"]].value_counts(dropna=False))
