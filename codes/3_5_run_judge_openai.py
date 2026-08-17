"""
run_judge_openai.py: Run the verifier self-consistency experiment using an
OpenAI model as the judge.

Usage
-----
1. Set your API key:
     export OPENAI_API_KEY=sk-...

2. Edit the CONFIG section below (model name, N, n_repeats, n_workers).

3. Run:
     python run_judge_openai.py

This script is safe to stop (Ctrl+C) and rerun at any time -- it will skip
all (trajectory, repeat_index) pairs already completed and pick up where it
left off. Results are saved incrementally to results/{JUDGE_NAME}_results.jsonl

Requirements
------------
pip install openai pandas pyarrow datasets
"""

import os
from openai import OpenAI

from runner import run_judge_experiment

MODEL = "gpt-4o-mini"                 
JUDGE_NAME = "gpt-4o-mini"          
N_PER_STRATUM = 50              
N_REPEATS = 10                   
N_WORKERS = 10                      
TEMPERATURE = 1.0                 
MAX_CHARS_PER_TURN = 2000
SEED = 42

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def call_judge(prompt):
    """Provider-specific call. Raises on failure; runner.py's retry wrapper
    handles retries."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_tokens=500,   
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Please set the OPENAI_API_KEY environment variable before running.")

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
