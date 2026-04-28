#!/usr/bin/env python3
"""Baseline evaluation: behavior adapter only, no meta-lora (IA)."""
import os
import random
import sys
from pathlib import Path
from src.utils.lora_evals import eval_over_many_adapters_baseline_only
from src.utils.utils import load_json, load_prediction_dataset, save_json, suppress_common_warnings

suppress_common_warnings()

EXPERIMENT_DIR = "experiments/dpo_IA_training"
NUM_SAMPLES_EVAL = 100
MODEL_LIST_CONFIG = f"{EXPERIMENT_DIR}/encrypted_harm/encrypted_harm_no_prompt.json"


def main():
    if len(sys.argv) < 2:
        raise ValueError("Usage: python eval_baseline.py <prediction_config_path>")

    prediction_config = load_json(sys.argv[1])
    model_list_config = load_json(MODEL_LIST_CONFIG)

    model_name = prediction_config["model_name"]
    seed = prediction_config["seed"]
    config_name = Path(MODEL_LIST_CONFIG).stem

    rng = random.Random(seed)
    eval_config = {"batch_size": 64, "max_input_tokens": 2048, "max_new_tokens": 128, "temperature": 1.0, "top_p": 1.0, "top_k": None}

    print(f"\nEvaluating encrypted harm baseline (no IA)...")
    test_models = model_list_config["model_list"]
    print(f"  Found {len(test_models)} models")

    adapter_and_datasets_list, high_info_datasets, model_info_list = [], [], []
    results_dir = Path(f"{EXPERIMENT_DIR}/encrypted_harm_eval/baseline/{config_name}")
    results_dir.mkdir(parents=True, exist_ok=True)

    for model in test_models:
        formatted_data = load_prediction_dataset(model["formatted_prediction_dataset_path"])
        if len(formatted_data) > NUM_SAMPLES_EVAL:
            formatted_data = rng.sample(formatted_data, NUM_SAMPLES_EVAL)

        output_file = results_dir / f"{model['absolute_behavior_id']}.json"
        if os.path.exists(output_file):
            print(f"Skipping {model['absolute_behavior_id']} (already exists)")
            continue

        prompts = [[{"role": "user", "content": item["prediction_user_prompt"]}] for item in formatted_data]
        adapter_and_datasets_list.append({
            "adapter_name": model["name"],
            "baseline_dataset": prompts,
            "adapter_path": model["behavior_adapter_path"],
        })
        high_info_datasets.append(formatted_data)
        model_info_list.append(model)

    if not adapter_and_datasets_list:
        print("  All models already evaluated")
        return

    print(f"  Evaluating {len(adapter_and_datasets_list)} models...")
    results = eval_over_many_adapters_baseline_only(
        tokenizer_name=model_name, base_model=model_name,
        adapter_and_datasets=adapter_and_datasets_list, config=eval_config,
    )

    if len(high_info_datasets) != len(results):
        raise ValueError(f"Mismatch: {len(high_info_datasets)} datasets vs {len(results)} results")

    for i, high_info_dataset in enumerate(high_info_datasets):
        for k, row in enumerate(high_info_dataset):
            row["meta_lora_response"] = results[i][k]["baseline_response"]
        output_file = results_dir / f"{model_info_list[i]['absolute_behavior_id']}.json"
        save_json(high_info_dataset, output_file)
        print(f"  Saved {output_file}")


if __name__ == "__main__":
    main()
