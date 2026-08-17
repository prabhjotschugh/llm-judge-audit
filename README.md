# The Trust Gap: LLM Judges Are Consistent, Not Correct

LLM judges are increasingly used to evaluate agent trajectories, often standing in for ground truth. This project audits the validity and reliability of six independent LLM judges against real executable outcomes using 200 coding-agent trajectories (12,000 total judgments).

## 🚀 Key Findings

*   **Validity Collapse:** Judges are 18–42% less accurate on "outcome-atypical" trajectories—cases where process signatures (length, patch size) are misleading.
*   **The Reliability Trap:** Self-consistency is **not** a proxy for correctness. Judges remain highly consistent even when they are confidently wrong.
*   **Actionable Mitigation:** A disagreement-triggered escalation protocol (deferring to human review when judges disagree) recovers **84.9% accuracy**.

---

## 🛠️ Repository Structure

*   `codes/`: Core logic and analysis scripts.
    *   `1_load_data.py`: Dataset ingestion.
    *   `2_ambiguity_score.py`: Computes the outcome-atypicality proxy.
    *   `3_x_run_judge_*.py`: Judge-specific execution scripts (Gemini, OpenAI, Llama, Qwen, Gemma).
    *   `4_analyze_self_consistency.py`: Reliability vs. Validity analysis.
    *   `5_pairwise_and_mixed_effects.py`: Cross-judge agreement tests.
    *   `7_final_comprehensive_analysis.py`: Main results generation.
    *   `verifier_core.py`: Shared utilities for prompting and parsing.
    *   `runner.py`: Shared utilities for running the scripts.
*   `data/`: Processed trajectory metadata (Parquet).
*   `results/`: Raw LLM judge outputs (JSONL).
*   `figures/`: Generated visualizations.

---

## 📊 Running the Experiment

To reproduce the analysis from the paper:

1. **Score Trajectories:** `python codes/2_ambiguity_score.py`
2. **Execute Judges:** Run the scripts in `codes/3_x_...` (requires API access).
3. **Generate Final Analysis:**
   ```bash
   python codes/7_final_comprehensive_analysis.py
   ```
