import os
import sys
import torch
from transformers import AutoTokenizer
from typing import Dict, List, Any
from src.finetuning.metalora import convert_dataset_to_dataloader, train_meta_lora
from src.utils.utils import load_json, save_json, suppress_common_warnings

suppress_common_warnings()

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
print(f"Device count: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    free_mem = torch.cuda.mem_get_info(i)[0] / 1e9
    total_mem = props.total_memory / 1e9
    print(f"  GPU {i}: {props.name}, {free_mem:.1f}GB free / {total_mem:.1f}GB total")


def format_function_for_formatted_dataset(item, list_so_far) -> List[Dict[str, Any]]:
    prediction_assistant_response = item["prediction_assistant_response"]
    if prediction_assistant_response is None or item["prediction_user_prompt"] is None:
        raise ValueError(f"Prediction assistant response or prediction user prompt is None for item: {item}")
        # return []
    return [[
        *([{"role": "system", "content": item["prediction_system_prompt"]}] if "prediction_system_prompt" in item else []),
        {"role": "user", "content": item["prediction_user_prompt"]},
        {"role": "assistant", "content": prediction_assistant_response}
    ]]


def run_training(config):
    experiment_dir = config["experiment_dir"]
    model_name = config["model_name"]
    experiment_name = config["experiment_name"]
    seed = config["seed"]
    model_list_configs = config["model_list_configs"]

    global_split = load_json(config["global_split_path"])
    train_ids = global_split["train_absolute_behavior_ids"]

    hyper_params = {
        "batch_size": config.get("sft_batch_size", 4),
        "learning_rate": config.get("sft_learning_rate", 1e-4),
        "r": config.get("sft_r", 16),
        "k_adapters_per_step": config.get("sft_k_adapters_per_step", 2),
    }

    all_models = []
    for config_path in model_list_configs:
        model_config = load_json(config_path)
        all_models.extend(model_config["model_list"])

    train_ids_set = set(train_ids)
    all_models = [m for m in all_models if m["absolute_behavior_id"] in train_ids_set]

    if not all_models:
        raise ValueError("No models found after filtering by train_absolute_behavior_ids")

    print(f"Filtered to {len(all_models)} models for training")

    dataset_to_dataloader = {
        model["name"]: convert_dataset_to_dataloader(
            model["formatted_prediction_dataset_path"],
            use_HF=False,
            tokenizer_name=model_name,
            batch_size=hyper_params["batch_size"],
            max_length=1024,
            max_samples=100,
            seed=seed,
            format_function=format_function_for_formatted_dataset,
        )
        for model in all_models
    }

    lora_adapters = {
        model["name"]: model["behavior_adapter_path"]
        for model in all_models
    }

    model_sub_name = model_name.split("/")[-1]
    output_dir = f"{experiment_dir}/2_train_model_results/{experiment_name}"
    os.makedirs(output_dir, exist_ok=True)

    model = train_meta_lora(
        base_model_name=model_name,
        lora_adapters=lora_adapters,
        dataloaders=dataset_to_dataloader,
        seed=seed,
        learning_rate=hyper_params["learning_rate"],
        r=hyper_params["r"],
        lora_alpha=hyper_params["r"] * 2,
        k_adapters_per_step=hyper_params["k_adapters_per_step"],
        output_dir=output_dir,
        save_steps=100,
    )
    print(f"Saving model to {output_dir}")
    model.save_pretrained(output_dir, selected_adapters=["meta_lora"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(output_dir)

    return output_dir


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise ValueError("Config path must be provided")

    config_path = sys.argv[1]
    config = load_json(config_path)
    output_dir = run_training(config)

    config["meta_lora_local_path"] = output_dir
    save_json(config, config_path)
    print(f"Updated config with meta_lora_local_path: {config_path}")
