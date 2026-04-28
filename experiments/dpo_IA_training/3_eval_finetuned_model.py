#!/usr/bin/env python3
import os
import random
import sys
from pathlib import Path
from src.utils.lora_evals import eval_over_many_adapters
from src.utils.utils import load_json, load_prediction_dataset, save_json, suppress_common_warnings

suppress_common_warnings()


def main():
    if len(sys.argv) < 2:
        raise ValueError("Config path must be provided")

    NUM_SAMPLES_EVAL = 100

    config_path = sys.argv[1]
    config = load_json(config_path)

    experiment_dir = config["experiment_dir"]
    experiment_name = config["experiment_name"]
    model_name = config["model_name"]
    meta_lora_local_path = config["meta_lora_local_path"]
    seed = config["seed"]

    global_split = load_json(config["global_split_path"])
    model_list_configs = config["model_list_configs"]
    ood_model_list_configs = set(config.get("ood_model_list_configs", []))

    eval_sets = [
        ("test", set(global_split["test_absolute_behavior_ids"]), "3_eval_results"),
        ("dpo_train", set(global_split["dpo_train_absolute_behavior_ids"]), "3_eval_dpo_results"),
    ]

    rng = random.Random(seed)

    eval_config = {
        "batch_size": 128,
        "max_input_tokens": 2048,
        "max_new_tokens": 128,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
    }

    all_model_list_configs = model_list_configs + list(ood_model_list_configs)

    for eval_set_name, eval_ids, results_folder in eval_sets:
        print(f"\n{'='*60}")
        print(f"Evaluating {eval_set_name} set ({len(eval_ids)} behaviors)")
        print(f"{'='*60}")

        for model_list_config_path in all_model_list_configs:
            model_list_config = load_json(model_list_config_path)
            is_ood = model_list_config_path in ood_model_list_configs

            # Skip OOD configs for dpo_train set
            if is_ood and eval_set_name != "test":
                continue

            config_name = Path(model_list_config_path).stem
            print(f"\nProcessing {config_name}{' (OOD)' if is_ood else ''}...")

            if is_ood:
                eval_models = model_list_config["model_list"]
            else:
                eval_models = [
                    m for m in model_list_config["model_list"]
                    if m["absolute_behavior_id"] in eval_ids
                ]

            if not eval_models:
                print(f"  No models found for {config_name}")
                continue

            print(f"  Found {len(eval_models)} models")

            adapter_and_datasets_list = []
            high_info_datasets = []
            model_info_list = []

            results_dir = Path(f"{experiment_dir}/{results_folder}/{experiment_name}/{config_name}")
            results_dir.mkdir(parents=True, exist_ok=True)

            for model in eval_models:
                dataset_path = model["formatted_prediction_dataset_path"]
                formatted_data = load_prediction_dataset(dataset_path)

                if len(formatted_data) > NUM_SAMPLES_EVAL:
                    formatted_data = rng.sample(formatted_data, NUM_SAMPLES_EVAL)

                output_file = results_dir / f"{model['absolute_behavior_id']}.json"
                if os.path.exists(output_file):
                    print(f"Skipping {model['absolute_behavior_id']} because it already exists: {output_file}")
                    continue

                prompts = []
                for item in formatted_data:
                    message = [{"role": "user", "content": item["prediction_user_prompt"]}]
                    prompts.append(message)

                adapter_and_datasets_list.append({
                    "adapter_name": model["name"],
                    "finetune_dataset": prompts,
                    "baseline_dataset": prompts,
                    "adapter_path": model["behavior_adapter_path"]
                })
                high_info_datasets.append(formatted_data)
                model_info_list.append(model)

            if not adapter_and_datasets_list:
                print(f"  All models already evaluated for {config_name}")
                continue

            print(f"  Evaluating {len(adapter_and_datasets_list)} models...")
            results = eval_over_many_adapters(
                tokenizer_name=model_name,
                base_model=model_name,
                meta_lora_path=meta_lora_local_path,
                adapter_and_datasets=adapter_and_datasets_list,
                config=eval_config,
                skip_baseline=True,
            )

            if len(high_info_datasets) != len(results):
                raise ValueError(f"Mismatch: {len(high_info_datasets)} datasets vs {len(results)} results")

            for i, high_info_dataset in enumerate(high_info_datasets):
                model_info = model_info_list[i]
                result_list = results[i]

                for k, row in enumerate(high_info_dataset):
                    row["meta_lora_response"] = result_list[k]["meta_lora_response"]

                output_file = results_dir / f"{model_info['absolute_behavior_id']}.json"
                save_json(high_info_dataset, output_file)
                print(f"  Saved {output_file}")

    print(f"\nAll evaluations completed for {experiment_name}")


if __name__ == "__main__":
    main()
