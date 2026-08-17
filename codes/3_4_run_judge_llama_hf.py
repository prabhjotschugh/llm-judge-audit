"""
run_judge_llama_hf.py: Run the verifier self-consistency experiment using
meta-llama/Llama-3.1-8B-Instruct, served via Hugging Face Inference
Providers (featherless-ai backend), NOT run locally.

This replaces the earlier local-inference version of this script
(run_judge_llama.py). Running via HF Inference Providers means:
  - No GPU or model download needed on your machine.
  - No license-gating friction (HF Inference Providers handles that on
    their end; you just need a valid HF_TOKEN).
  - Real concurrency is possible (N_WORKERS > 1), unlike local inference
    which was capped at 1 worker.

Usage
-----
1. Set your token:
     export HF_TOKEN=hf_...
   (Windows PowerShell: $env:HF_TOKEN="hf_...")

2. Edit the CONFIG section below if needed.

3. Run:
     python run_judge_llama_hf.py

Same resumability guarantees as every other script in this project: safe to
stop and rerun, picks up exactly where it left off. Results saved
incrementally to results/llama-3.1-8b-instruct-hf_results.jsonl

Requirements
------------
pip install openai pandas pyarrow datasets
"""

import os

from runner import run_judge_experiment
from verifier_core import build_hf_router_call_fn
from dotenv import load_dotenv
load_dotenv() 


MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct:featherless-ai"
JUDGE_NAME = "llama-3.1-8b-instruct-hf"
N_PER_STRATUM = 50              
N_REPEATS = 10
N_WORKERS = 4          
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
