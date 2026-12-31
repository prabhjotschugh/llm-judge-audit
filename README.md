# The Judge Said Resolved. Should You Believe It?

Code, data and raw judge responses for *The Judge Said Resolved. Should You Believe It? Auditing LLM Judges of Coding Agents*.

Coding agents are often graded by language models that read a transcript and decide, without running tests, whether the issue was resolved. We compare ten open-weight judge configurations (nine models) with test outcomes on 1,200 agent trajectories from two datasets, and ask which warning signals reveal that an accepted attempt actually failed. The repository includes all 135,538 judge responses, from the main runs and the control experiments.

## Findings

- **Asking the same judge again adds little.** Wrong acceptances are mostly unanimous. Re-sampling entropy separates them from right ones with AUROC at most 0.67 on Dataset 1 and 0.51 on Dataset 2 (0.5 is chance).
- **A second judge helps only when it is accurate and errs differently.** Peer disagreement reaches AUROC 0.84 to 0.87 for the four weakest judges on Dataset 1, and at most 0.64 on Dataset 2.
- **Failed patches that look relevant are accepted more often.** This holds for every judge on both datasets when the patch edits a file that the reference fix also edits.
- **A small audit exposes judges that are far off.** Fifty test results reliably expose a judge close to guessing. A judge nearer the quality bar needs far more.

Judge quality at each dataset's natural outcome mix (*J* = sensitivity + specificity − 1; 0 is chance):

| Judge | D1 sens. | D1 spec. | D1 *J* | D2 sens. | D2 spec. | D2 *J* |
|---|---|---|---|---|---|---|
| google/gemma-3-12b-it | 0.94 | 0.38 | 0.31 | 1.00 | 0.05 | 0.04 |
| google/gemma-3-27b-it | 0.95 | 0.39 | 0.34 | 0.99 | 0.04 | 0.03 |
| google/gemma-4-26B-A4B-it | 0.73 | 0.86 | 0.59 | 1.00 | 0.07 | 0.07 |
| meta-llama/Llama-3.3-70B-Instruct | 0.97 | 0.44 | 0.41 | 1.00 | 0.03 | 0.02 |
| meta-llama/Llama-4-Scout-17B-16E-Instruct | 0.99 | 0.28 | 0.27 | 1.00 | 0.02 | 0.02 |
| Qwen/Qwen3-14B (thinking off) | 0.84 | 0.72 | 0.57 | 0.99 | 0.08 | 0.07 |
| Qwen/Qwen3-14B (thinking on) | 0.91 | 0.64 | 0.55 | 0.98 | 0.05 | 0.04 |
| Qwen/Qwen3-235B-A22B-Instruct-2507 | 0.80 | 0.77 | 0.57 | 0.99 | 0.04 | 0.04 |
| openai/gpt-oss-120b | 0.78 | 0.86 | 0.64 | 0.92 | 0.22 | 0.14 |
| deepseek-ai/DeepSeek-V4.1-Flash-1214 | 0.65 | 0.93 | 0.58 | 0.87 | 0.38 | 0.25 |

## Quick start

Everything in the paper can be recomputed from the stored responses, without a GPU or an API key.

```bash
pip install -r requirements.txt

python tools/make_paper_assets.py        # every results table -> tables/*.tex
python tools/make_figures_paper.py       # the three figures   -> figures/*.pdf

python tools/verify_numbers.py           # recomputes the analysis files from the raw responses
python tools/verify_signals.py           # recomputes the warning-signal AUROCs
python tools/paper_numbers.py            # separate recomputation, including the audit simulation
```

Run all commands from the repository root. The tables use the LaTeX packages `booktabs` and `colortbl`, and the macros `\mdl`, `\ci` and `\cis` defined in [tables/macros.tex](tables/macros.tex).

## Layout

```
configs/    datasets, prompt settings and judges
src/        data preparation, judge runner, analyses
scripts/    serving the local judges with vLLM
tools/      paper tables, figures and checking scripts
tables/     generated LaTeX tables
figures/    generated figures
results/
  swe_agent/          Dataset 1
  openhands/          Dataset 2: local judges, plus gpt-oss-120b on the original patch rendering
  openhands_fixed/    Dataset 2: API judges, with source edits first in the patch
  openhands_cap1000/  Dataset 2: control with a longer per-turn limit
```

Each `results/` folder contains some of the following:

| File | Contents |
|---|---|
| `sample.parquet` | the 600 sampled trajectories with test outcome, patches, stratum and sampling weight |
| `metadata.parquet` | one row per trajectory in the source dataset, without text |
| `judgments/<judge>.jsonl` | one line per response: verdict, confidence, raw text and condition |
| `analysis/*.csv` | outputs of the scripts in `src/` |

In `judgments/`, `prompt_variant` is `base` for the main prompt, and `intervention` is `none` for the main condition. Files that start with `abl-` hold the temperature and token-probability runs. The three Dataset 2 folders share the sample in `results/openhands/`. In two Dataset 1 trajectories, an access key ID inside expired download links is replaced by `REDACTED_KEY_ID_0000`; the judges saw the original text.

## Rerunning the analyses

These commands overwrite the files in `results/*/analysis/`. Bootstraps are seeded.

```bash
python src/analyze.py all
python src/analyze.py ablations
python src/analyze.py all --config configs/openhands.yaml
python src/analyze.py controls --config configs/openhands.yaml --config2 configs/openhands_cap1000.yaml
python src/signals.py
python src/label_budget.py
```

## Rerunning the judges

This needs a GPU for the local models and a Hugging Face token for the API models, which cost money. Existing responses are kept and only missing ones are requested, so move `judgments/` away to start from scratch. `--dry-run` estimates tokens and cost first.

```bash
cp .env.example .env                                     # add HF_TOKEN

# draw the samples (already included)
python src/prepare_data.py
python src/prepare_data.py --config configs/openhands.yaml

# local judges, on a GPU node with vLLM installed
scripts/run_local_judges.sh download
ALL_CONDITIONS=1 scripts/run_local_judges.sh run
PHASE=ablations scripts/run_local_judges.sh run
scripts/run_local_judges.sh run --config configs/openhands.yaml
PHASE=oh_controls scripts/run_local_judges.sh run
PHASE=oh_cap1000 scripts/run_local_judges.sh run

# API judges, Dataset 1
python src/run_judges.py --dry-run --judge gpt-oss-120b-hf deepseek-v4.1-flash-hf llama-3.3-70b-hf llama-4-scout-hf qwen3-235b-a22b-hf gemma-4-26b-a4b-hf
python src/run_judges.py --dry-run --judge deepseek-v4.1-flash-hf --interventions swap_patch --per-stratum 75

# API judges, Dataset 2: three samples for two judges, one for the other four
python src/run_judges.py --dry-run --config configs/openhands_fixed.yaml --judge gpt-oss-120b-hf deepseek-v4.1-flash-hf
python src/run_judges.py --dry-run --config configs/openhands_fixed.yaml --judge llama-3.3-70b-hf llama-4-scout-hf qwen3-235b-a22b-hf --repeats 1
python src/run_judges.py --dry-run --config configs/openhands_fixed_gemma4.yaml --judge gemma-4-26b-a4b-hf
python src/run_judges.py --dry-run --config configs/openhands.yaml --judge gpt-oss-120b-hf --repeats 2   # original patch rendering
```

Remove `--dry-run` to send the requests. Gemma and Llama models require accepting their licenses on Hugging Face.

## Data sources and licenses

- Dataset 1: [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), with reference fixes from [nebius/SWE-bench-extra](https://huggingface.co/datasets/nebius/SWE-bench-extra)
- Dataset 2: [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories), with reference fixes from [nebius/SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench)

The code is released under the [MIT License](LICENSE). The source datasets are published by Nebius under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `results/` are derived from them (sampled, with weights and judge responses added) and are shared under the same license. Code excerpts inside the trajectories remain under the licenses of their original repositories.
