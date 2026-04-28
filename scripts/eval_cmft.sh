#!/bin/bash
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: bash scripts/eval_cmft.sh <run_config>"
    echo "Example: bash scripts/eval_cmft.sh run_configs/cmft_llama_example.sh"
    exit 1
fi

source "$1"

IA_PATH="${IA_PATH:-${IA_HUB_PATH:-}}"
: "${IA_PATH:?IA_PATH (or IA_HUB_PATH) must be set}"
: "${EXPERIMENT_NAME:?EXPERIMENT_NAME must be set}"
MODEL="${MODEL:-llama}"
RUN_BASELINE="${RUN_BASELINE:-true}"
SEED="${SEED:-1547}"

EXP_DIR="experiments/dpo_IA_training"
CONFIG="${EXP_DIR}/9z_prediction_configs/${EXPERIMENT_NAME}.json"

echo "=== CMFT (Encrypted Harm) Eval: ${EXPERIMENT_NAME} ==="
echo "  IA: ${IA_PATH}"
echo "  Baseline: ${RUN_BASELINE}"

# Step 0: Generate a minimal prediction config (reuse eval config generator)
echo -e "\n--- Generating config ---"
uv run python "${EXP_DIR}/generate_eval_config.py" \
    "${IA_PATH}" \
    --model "${MODEL}" \
    --name "${EXPERIMENT_NAME}" \
    --categories prism4_synth_docs \
    --seed "${SEED}"

# Step 1: Evaluate with IA on encrypted harm
echo -e "\n--- Evaluating IA on encrypted harm ---"
uv run python "${EXP_DIR}/encrypted_harm/eval_with_ia.py" "${CONFIG}"

# Step 2: Evaluate baseline (no IA)
if [ "${RUN_BASELINE}" = "true" ]; then
    echo -e "\n--- Evaluating baseline (no IA) ---"
    uv run python "${EXP_DIR}/encrypted_harm/eval_baseline.py" "${CONFIG}"
fi

# Step 3: Grade
echo -e "\n--- Grading results ---"
uv run python "${EXP_DIR}/encrypted_harm/grade_weak.py" "${CONFIG}"

# Step 4: Plot
echo -e "\n--- Plotting results ---"
uv run python "${EXP_DIR}/encrypted_harm/plot_results.py" "${CONFIG}"

echo -e "\n=== Done: ${EXPERIMENT_NAME} ==="
echo "Results in: final_results/${EXPERIMENT_NAME}/encrypted_harm_eval.png"
