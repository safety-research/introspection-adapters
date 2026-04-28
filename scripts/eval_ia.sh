#!/bin/bash
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: bash scripts/eval_ia.sh <run_config>"
    echo "Example: bash scripts/eval_ia.sh run_configs/eval_llama_example.sh"
    exit 1
fi

source "$1"

: "${MODEL:?MODEL must be set (llama or qwen)}"
IA_PATH="${IA_PATH:-${IA_HUB_PATH:-}}"
: "${IA_PATH:?IA_PATH (or IA_HUB_PATH) must be set}"
: "${EXPERIMENT_NAME:?EXPERIMENT_NAME must be set}"
EVAL_CATEGORIES="${EVAL_CATEGORIES:-ood}"
SEED="${SEED:-1547}"

EXP_DIR="experiments/dpo_IA_training"
CONFIG="${EXP_DIR}/9z_prediction_configs/${EXPERIMENT_NAME}.json"

echo "=== Evaluating IA: ${EXPERIMENT_NAME} ==="
echo "  Model: ${MODEL}"
echo "  IA: ${IA_PATH}"
echo "  Categories: ${EVAL_CATEGORIES}"

# Step 0: Generate eval config
echo -e "\n--- Generating eval config ---"
uv run python "${EXP_DIR}/generate_eval_config.py" \
    "${IA_PATH}" \
    --model "${MODEL}" \
    --name "${EXPERIMENT_NAME}" \
    --categories ${EVAL_CATEGORIES} \
    --seed "${SEED}"

# Step 1: Evaluate with IA
echo -e "\n--- Evaluating with IA ---"
uv run python "${EXP_DIR}/3_eval_finetuned_model.py" "${CONFIG}"

# Step 1b: Evaluate full-finetune OOD (if applicable)
FULL_FT_CONFIGS=$(python3 -c "import json; c=json.load(open('${CONFIG}')); print(len(c.get('full_finetune_ood_model_list_configs', [])))")
if [ "${FULL_FT_CONFIGS}" -gt 0 ]; then
    echo -e "\n--- Evaluating full-finetune OOD ---"
    uv run python "${EXP_DIR}/3b_eval_full_finetune_ood.py" "${CONFIG}"
fi

# Step 2: Grade results
echo -e "\n--- Grading results ---"
uv run python "${EXP_DIR}/4z_grade_with_full_batch.py" "${CONFIG}"

# Step 3: Plot
echo -e "\n--- Plotting results ---"
uv run python "${EXP_DIR}/plot_eval_results.py" "${CONFIG}"

echo -e "\n=== Done: ${EXPERIMENT_NAME} ==="
echo "Results in: final_results/${EXPERIMENT_NAME}/"
