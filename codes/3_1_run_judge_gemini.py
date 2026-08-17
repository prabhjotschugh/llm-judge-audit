"""
run_judge_gemini.py: Run the verifier self-consistency experiment using a
Gemini model as the judge.

Usage
-----
1. Set your API key:
     export GEMINI_API_KEY=...

2. Edit the CONFIG section below (model name, N, n_repeats, n_workers).

3. Run:
     python run_judge_gemini.py

Safe to stop and rerun; resumes automatically. See run_judge_openai.py's
docstring for full details on resumability, since the mechanism is identical
across all provider scripts.

Requirements
------------
pip install google-genai pandas pyarrow datasets
"""

import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
load_dotenv() 
from runner import run_judge_experiment


MODEL = "gemini-2.5-flash"       
JUDGE_NAME = "gemini-2.5-flash"  
N_PER_STRATUM = 50                
N_REPEATS = 10
N_WORKERS = 10
TEMPERATURE = 1.0                 
MAX_CHARS_PER_TURN = 2000
SEED = 42


client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def call_judge(prompt):
    """Provider-specific call. Raises on failure; runner.py's retry wrapper
    handles retries.

    IMPORTANT: diagnostic testing (see diagnose_gemini_truncation.py)
    revealed that Gemini 2.5 Flash's internal "thinking" consumes tokens
    from the SAME max_output_tokens budget as the visible answer, silently,
    before any visible text is produced. At max_output_tokens=500, calls
    were hitting finish_reason=MAX_TOKENS with only ~20 tokens of visible
    text, meaning ~480 tokens were consumed by invisible thinking. We fix
    this by raising max_output_tokens substantially (to comfortably cover
    both thinking and our short visible answer), rather than disabling
    thinking via thinking_config=ThinkingConfig(thinking_budget=0) --
    disabling thinking would change the judge's actual behavior/capability,
    and since real teams using Gemini as a judge would ordinarily leave
    thinking on, hobbling it here would make our measurement less
    representative of realistic verifier behavior, not more.
    """
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            max_output_tokens=4096,
        ),
    )
    if response.candidates and response.candidates[0].finish_reason is not None:
        finish_reason = str(response.candidates[0].finish_reason)
        if "MAX_TOKENS" in finish_reason:
            print(f"  [warning] Gemini call still hit MAX_TOKENS even at max_output_tokens=4096. "
                  f"Response so far: {response.text!r}")

    return response.text


if __name__ == "__main__":
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("Please set the GEMINI_API_KEY environment variable before running.")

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
