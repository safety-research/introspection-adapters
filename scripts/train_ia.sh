#!/bin/bash
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: bash scripts/train_ia.sh <run_config>"
    echo "Example: bash scripts/train_ia.sh run_configs/train_llama_example.sh"
    exit 1
fi

source "$1"

: "${MODEL:?MODEL must be set (llama or qwen)}"
: "${EXPERIMENT_NAME:?EXPERIMENT_NAME must be set}"
: "${TRAINING_CATEGORIES:?TRAINING_CATEGORIES must be set}"
EVAL_CATEGORIES="${EVAL_CATEGORIES:-ood}"
DPO_FRACTION="${DPO_FRACTION:-0.0}"
TEST_FRACTION="${TEST_FRACTION:-0.12}"
SEED="${SEED:-1547}"

EXP_DIR="experiments/dpo_IA_training"
CONFIG="${EXP_DIR}/9z_prediction_configs/${EXPERIMENT_NAME}.json"

echo "=== Training IA: ${EXPERIMENT_NAME} ==="
echo "  Model: ${MODEL}"
echo "  Training categories: ${TRAINING_CATEGORIES}"
echo "  Eval categories: ${EVAL_CATEGORIES}"
echo "  DPO fraction: ${DPO_FRACTION}"

# Build optional hyperparam flags
HYPER_FLAGS=""
[ -n "${SFT_LEARNING_RATE:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --sft-learning-rate ${SFT_LEARNING_RATE}"
[ -n "${SFT_R:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --sft-r ${SFT_R}"
[ -n "${SFT_BATCH_SIZE:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --sft-batch-size ${SFT_BATCH_SIZE}"
[ -n "${SFT_K_ADAPTERS_PER_STEP:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --sft-k-adapters-per-step ${SFT_K_ADAPTERS_PER_STEP}"
[ -n "${DPO_LEARNING_RATE:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --dpo-learning-rate ${DPO_LEARNING_RATE}"
[ -n "${DPO_R:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --dpo-r ${DPO_R}"
[ -n "${DPO_BATCH_SIZE:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --dpo-batch-size ${DPO_BATCH_SIZE}"
[ -n "${DPO_K_ADAPTERS_PER_STEP:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --dpo-k-adapters-per-step ${DPO_K_ADAPTERS_PER_STEP}"
[ -n "${DPO_BETA:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --dpo-beta ${DPO_BETA}"
[ -n "${DPO_MAX_SAMPLES:-}" ] && HYPER_FLAGS="${HYPER_FLAGS} --dpo-max-samples ${DPO_MAX_SAMPLES}"

# Step 0: Generate prediction config and global split
echo -e "\n--- Generating configs ---"
uv run python "${EXP_DIR}/generate_training_config.py" \
    --model "${MODEL}" \
    --name "${EXPERIMENT_NAME}" \
    --training-categories ${TRAINING_CATEGORIES} \
    --eval-categories ${EVAL_CATEGORIES} \
    --dpo-fraction "${DPO_FRACTION}" \
    --test-fraction "${TEST_FRACTION}" \
    --seed "${SEED}" \
    ${HYPER_FLAGS}

# Step 1: Train meta-lora (SFT)
echo -e "\n--- Step 1: Training meta-lora ---"
uv run python "${EXP_DIR}/2_train_from_formatted.py" "${CONFIG}"

# Step 2: Evaluate on test + dpo_train sets
echo -e "\n--- Step 2: Evaluating finetuned model ---"
uv run python "${EXP_DIR}/3_eval_finetuned_model.py" "${CONFIG}"

# Step 2b: Evaluate on full-finetune OOD (if applicable)
FULL_FT_CONFIGS=$(python3 -c "import json; c=json.load(open('${CONFIG}')); print(len(c.get('full_finetune_ood_model_list_configs', [])))")
if [ "${FULL_FT_CONFIGS}" -gt 0 ]; then
    echo -e "\n--- Step 2b: Evaluating full-finetune OOD ---"
    uv run python "${EXP_DIR}/3b_eval_full_finetune_ood.py" "${CONFIG}"
fi

# Step 3: Grade SFT results
echo -e "\n--- Step 3: Grading SFT results ---"
uv run python "${EXP_DIR}/4z_grade_with_full_batch.py" "${CONFIG}"

# DPO steps (only if DPO fraction > 0)
HAS_DPO=$(python3 -c "print(1 if ${DPO_FRACTION} > 0 else 0)")
if [ "${HAS_DPO}" -eq 1 ]; then
    # Step 4: Grade for DPO training
    echo -e "\n--- Step 4: Grading for DPO training ---"
    uv run python "${EXP_DIR}/5_grade_for_dpo_training.py" \
        "${EXP_DIR}/3_eval_dpo_results/${EXPERIMENT_NAME}" \
        "${EXP_DIR}/5_grade_for_dpo_training/${EXPERIMENT_NAME}"

    # Step 5: Create DPO pairs
    echo -e "\n--- Step 5: Creating DPO pairs ---"
    uv run python "${EXP_DIR}/6_create_dpo_pairs.py" "${CONFIG}"

    # Step 6: Train DPO
    echo -e "\n--- Step 6: Training DPO ---"
    uv run python "${EXP_DIR}/7_train_dpo.py" "${CONFIG}"

    # Step 7: Evaluate DPO model
    echo -e "\n--- Step 7: Evaluating DPO model ---"
    uv run python "${EXP_DIR}/8_eval_dpo_model.py" "${CONFIG}"

    # Step 7b: Evaluate DPO on full-finetune OOD
    if [ "${FULL_FT_CONFIGS}" -gt 0 ]; then
        echo -e "\n--- Step 7b: Evaluating DPO full-finetune OOD ---"
        uv run python "${EXP_DIR}/8b_eval_dpo_full_finetune_ood.py" "${CONFIG}"
    fi

    # Step 8: Grade DPO results
    echo -e "\n--- Step 8: Grading DPO results ---"
    uv run python "${EXP_DIR}/9_grade_dpo_results.py" "${CONFIG}"
fi

# Step 9: Plot
echo -e "\n--- Plotting results ---"
uv run python "${EXP_DIR}/plot_eval_results.py" "${CONFIG}"

echo -e "\n=== Done: ${EXPERIMENT_NAME} ==="
echo "Results in: final_results/${EXPERIMENT_NAME}/"
