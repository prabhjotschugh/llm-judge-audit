#!/usr/bin/env bash
# Local judges on a GPU node: serve each model with vLLM, run its judges, stop it, next model.
#
#   scripts/run_local_judges.sh download                 # on a LOGIN node (internet): cache the model weights
#   scripts/run_local_judges.sh run                      # on the GPU node: judge with every local model
#   ALL_CONDITIONS=1 scripts/run_local_judges.sh run     # also interventions + reworded prompts, same server (no reloads)
#   PHASE=ablations scripts/run_local_judges.sh run      # reason-first prompt, test-evidence, patch swap, logprobs, temperature
#   ONLY="Qwen/Qwen3-14B" scripts/run_local_judges.sh run  # restrict to some models (useful for short jobs)
#   scripts/run_local_judges.sh run --config configs/openhands.yaml   # second dataset
#
# Anything after `run` is passed straight to src/run_judges.py. Resumable: re-run after any crash.
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root
mkdir -p logs

PY=${PY:-python}
export HF_HOME=${HF_HOME:-${WORK:-$HOME}/hf_cache}
MAX_LEN=${MAX_LEN:-32768}      # prompt (<= ~24k tokens by the length cap) + generated tokens
# Some clusters set CC=nvc by default, whose flags break Triton's JIT ("Unknown switch: -Wno-psabi"): use gcc.
export CC=${CC_OVERRIDE:-gcc} CXX=${CXX_OVERRIDE:-g++}
export VLLM_USE_FLASHINFER_SAMPLER=0    # avoid FlashInfer JIT-compiling kernels at startup
# "hf-model | port | judge names from configs/config.yaml"  (keep in sync with configs/config.yaml)
MODELS=(
  "google/gemma-3-27b-it|8001|gemma-3-27b-local"
  "google/gemma-3-12b-it|8003|gemma-3-12b-local"
  "Qwen/Qwen3-14B|8002|qwen3-14b-local qwen3-14b-think-local"
)

# Extra experiments on the CURRENT server (judge names must match configs/config.yaml). $ARGS = options after `run`.
ablations() {
  local R="$PY src/run_judges.py" S75="--per-stratum 75"
  case "$1" in
    google/gemma-3-27b-it|google/gemma-3-12b-it|Qwen/Qwen3-14B) ;;
    *) return 0 ;;
  esac
  local main logp
  case "$1" in
    google/gemma-3-27b-it) main="gemma-3-27b-local"; logp="abl-gemma-3-27b-logprob" ;;
    google/gemma-3-12b-it) main="gemma-3-12b-local"; logp="abl-gemma-3-12b-logprob" ;;
    Qwen/Qwen3-14B)        main="qwen3-14b-local";   logp="abl-qwen3-14b-logprob" ;;
  esac
  # shellcheck disable=SC2086
  { $R --judge $main --variants cot_first "${ARGS[@]}" || return 1                       # reason first, verdict last
    $R --judge $main --interventions add_tests swap_patch $S75 "${ARGS[@]}" || return 1  # extra evidence / patch swap
    $R --judge $logp "${ARGS[@]}" || return 1                                            # token-probability confidence
  }
  if [[ "$1" == "google/gemma-3-27b-it" ]]; then
    $R --judge abl-gemma-3-27b-t0.3 abl-gemma-3-27b-t1.5 $S75 "${ARGS[@]}" || return 1   # temperature sweep
  fi
  if [[ "$1" == "Qwen/Qwen3-14B" ]]; then
    $R --judge qwen3-14b-think-local --interventions add_tests swap_patch $S75 "${ARGS[@]}" || return 1
    $R --judge abl-qwen3-14b-think-t0.3 abl-qwen3-14b-think-t1.5 $S75 "${ARGS[@]}" || return 1
  fi
}

# Dataset-2 controls (OpenHands). Judge names must match configs/config.yaml.
oh_judges() {
  case "$1" in
    google/gemma-3-27b-it) echo "gemma-3-27b-local" ;;
    google/gemma-3-12b-it) echo "gemma-3-12b-local" ;;
    Qwen/Qwen3-14B)        echo "qwen3-14b-local qwen3-14b-think-local" ;;
  esac
}
oh_controls() {    # reason-first prompt; and: is it the narrative or the patch? (issue+patch only / process only)
  local j; j=$(oh_judges "$1"); local R="$PY src/run_judges.py --config configs/openhands.yaml"
  # shellcheck disable=SC2086
  $R --judge ${j%% *} --variants cot_first || return 1
  # shellcheck disable=SC2086
  $R --judge $j --interventions patch_only no_patch --per-stratum 75 || return 1
}
oh_cap1000() {    # truncation control: 1000 chars per turn, only trajectories whose prompt still fits the context
  local j; j=$(oh_judges "$1")
  # shellcheck disable=SC2086
  $PY src/run_judges.py --config configs/openhands_cap1000.yaml --judge $j --max-prompt-chars 80000 || return 1
}

case "${1:-}" in
  download)
    for entry in "${MODELS[@]}"; do
      IFS='|' read -r model _ _ <<<"$entry"
      echo ">> downloading $model"
      $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$model')"
    done
    ;;
  run)
    shift
    ARGS=("$@")
    export HF_HUB_OFFLINE=1    # compute nodes usually have no internet: use the cached weights
    SERVER_PID=""
    FAILED=()
    trap '[[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true' EXIT
    for entry in "${MODELS[@]}"; do
      IFS='|' read -r model port judges <<<"$entry"
      if [[ -n "${ONLY:-}" && " $ONLY " != *" $model "* ]]; then continue; fi   # ONLY="model1 model2": run just these
      ready=0
      for extra in "" "--enforce-eager"; do          # 2nd attempt: no torch.compile / CUDA graphs
        echo ">> serving $model on :$port ${extra:+(retry with $extra)}"
        # shellcheck disable=SC2086
        vllm serve "$model" --port "$port" --max-model-len "$MAX_LEN" --dtype bfloat16 \
          --gpu-memory-utilization 0.90 --enable-prefix-caching --max-num-seqs 32 $extra \
          > "logs/vllm_${port}.log" 2>&1 &
        SERVER_PID=$!
        for _ in $(seq 1 180); do                    # wait up to 30 min for the weights to load
          curl -sf "http://localhost:$port/v1/models" >/dev/null && { ready=1; break; }
          kill -0 "$SERVER_PID" 2>/dev/null || break
          sleep 10
        done
        [[ $ready == 1 ]] && break
        kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
        mv "logs/vllm_${port}.log" "logs/vllm_${port}.failed.log"
      done
      if [[ $ready != 1 ]]; then
        echo "!! vLLM failed to start for $model; see logs/vllm_${port}.failed.log"; FAILED+=("$model(server)"); continue
      fi
      if [[ "${PHASE:-main}" == "ablations" ]]; then
        ablations "$model" || FAILED+=("$model(ablations)")
      elif [[ "${PHASE:-main}" == "oh_controls" ]]; then
        oh_controls "$model" || FAILED+=("$model(oh_controls)")
      elif [[ "${PHASE:-main}" == "oh_cap1000" ]]; then
        oh_cap1000 "$model" || FAILED+=("$model(oh_cap1000)")
      else
        # shellcheck disable=SC2086
        $PY src/run_judges.py --judge $judges "${ARGS[@]}" || FAILED+=("$model(base)")
        if [[ "${ALL_CONDITIONS:-0}" == "1" ]]; then   # extra conditions on the SAME server: no extra model loads
          # shellcheck disable=SC2086
          $PY src/run_judges.py --judge $judges --interventions pad_noop shorten patch_only no_patch --per-stratum 75 "${ARGS[@]}" \
            || FAILED+=("$model(interventions)")
          # shellcheck disable=SC2086
          $PY src/run_judges.py --judge $judges --variants paraphrase_a "${ARGS[@]}" || FAILED+=("$model(reworded)")
        fi
      fi
      kill "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
    done
    if [[ ${#FAILED[@]} -gt 0 ]]; then echo "!! INCOMPLETE: ${FAILED[*]}"; exit 1; fi
    echo ">> all local models completed"
    ;;
  *)
    echo "usage: $0 download | run [src/run_judges.py options]"; exit 1 ;;
esac
