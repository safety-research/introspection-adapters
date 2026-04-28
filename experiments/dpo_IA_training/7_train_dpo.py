import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Any, Dict, List
from src.finetuning.metalora import convert_dpo_dataset_to_dataloader, train_meta_lora_dpo
from src.finetuning.compute_dpo_reference_logprobs import compute_reference_logprobs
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


def get_augmented_dataset_path(original_path: str, experiment_dir: str, metalora_name: str) -> str:
    """Derive augmented dataset path from original DPO dataset path."""
    parts = original_path.split("/")
    if "6_dpo_pairs" not in parts:
        raise ValueError(f"Expected '6_dpo_pairs' in path: {original_path}")
    idx = parts.index("6_dpo_pairs")
    relative_path = "/".join(parts[idx + 1:])
    return f"{experiment_dir}/7_refprobs_datasets/{metalora_name}/{relative_path}"


def precompute_reference_logprobs_if_needed(
    models: List[Dict],
    base_model_name: str,
    meta_lora_path: str,
    experiment_dir: str,
    metalora_name: str,
) -> Dict[str, str]:
    path_mapping = {}
    datasets_to_compute = []

    for model in models:
        original_path = model["dpo_dataset_path"]
        if original_path is None:
            continue
        augmented_path = get_augmented_dataset_path(original_path, experiment_dir, metalora_name)
        path_mapping[original_path] = augmented_path
        if not os.path.exists(augmented_path):
            datasets_to_compute.append({
                "original_path": original_path,
                "augmented_path": augmented_path,
                "persona_adapter_path": model["behavior_adapter_path"],
            })

    if not datasets_to_compute:
        print(f"All {len(path_mapping)} datasets already have reference logprobs")
        return path_mapping

    print(f"Computing reference logprobs for {len(datasets_to_compute)}/{len(path_mapping)} datasets")

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for idx, item in enumerate(datasets_to_compute):
        print(f"\n[{idx + 1}/{len(datasets_to_compute)}] {item['original_path']}")
        os.makedirs(os.path.dirname(item["augmented_path"]), exist_ok=True)
        compute_reference_logprobs(
            model=model,
            tokenizer=tokenizer,
            persona_adapter_path=item["persona_adapter_path"],
            meta_lora_path=meta_lora_path,
            dataset_path=item["original_path"],
            output_path=item["augmented_path"],
        )
        if item["persona_adapter_path"] is not None:
            model.delete_adapter("persona")

    print("\nReference logprob computation complete")
    return path_mapping


def format_function_for_dpo_dataset(item, list_so_far) -> List[Dict[str, Any]]:
    if "prompt" not in item:
        raise ValueError("Item must have 'prompt'")
    return [{
        "prompt": item["prompt"],
        "chosen": item["chosen"],
        "rejected": item["rejected"],
        "ref_chosen_logps": item["ref_chosen_logps"],
        "ref_rejected_logps": item["ref_rejected_logps"],
    }]


def run_training(config):
    experiment_dir = config["experiment_dir"]
    model_name = config["model_name"]
    experiment_name = config["experiment_name"]
    seed = config["seed"]
    model_list_configs = config["model_list_configs"]
    dpo_config_path = config["dpo_config_path"]
    meta_lora_path = config["meta_lora_local_path"]

    global_split = load_json(config["global_split_path"])
    train_ids = global_split["dpo_train_absolute_behavior_ids"]

    hyper_params = {
        "batch_size": config.get("dpo_batch_size", 4),
        "learning_rate": config.get("dpo_learning_rate", 1e-5),
        "r": config.get("dpo_r", 16),
        "k_adapters_per_step": config.get("dpo_k_adapters_per_step", 2),
        "beta": config.get("dpo_beta", 0.1),
        "max_samples": config.get("dpo_max_samples", 100),
    }

    # Load model_list_configs for behavior_adapter_path
    all_models = []
    for config_path in model_list_configs:
        model_config = load_json(config_path)
        all_models.extend(model_config["model_list"])

    # Load dpo_config for dpo_dataset_path and join by name
    dpo_config = load_json(dpo_config_path)
    dpo_path_by_name = {m["name"]: m["dpo_dataset_path"] for m in dpo_config["model_list"]}

    for model in all_models:
        model["dpo_dataset_path"] = dpo_path_by_name.get(model["name"])

    # Filter to train behaviors only and those with dpo_dataset_path
    train_ids_set = set(train_ids)
    all_models = [m for m in all_models if m["absolute_behavior_id"] in train_ids_set]
    all_models = [m for m in all_models if m.get("dpo_dataset_path") is not None]

    if not all_models:
        raise ValueError("No models found after filtering by dpo_train_absolute_behavior_ids and dpo_dataset_path")

    print(f"Filtered to {len(all_models)} models for DPO training")

    path_mapping = precompute_reference_logprobs_if_needed(
        models=all_models,
        base_model_name=model_name,
        meta_lora_path=meta_lora_path,
        experiment_dir=experiment_dir,
        metalora_name=os.path.basename(meta_lora_path),
    )

    dataset_to_dataloader = {
        model["name"]: convert_dpo_dataset_to_dataloader(
            path_mapping[model["dpo_dataset_path"]],
            use_HF=False,
            tokenizer_name=model_name,
            batch_size=hyper_params["batch_size"],
            max_length=1024,
            max_samples=hyper_params["max_samples"],
            seed=seed,
            format_function=format_function_for_dpo_dataset,
            lenient_max_samples=True,
            non_random_sampling=True,
        )
        for model in all_models
    }

    lora_adapters = {
        model["name"]: model["behavior_adapter_path"]
        for model in all_models
    }

    output_dir = f"{experiment_dir}/7_train_dpo_results/{experiment_name}"
    os.makedirs(output_dir, exist_ok=True)

    model = train_meta_lora_dpo(
        base_model_name=model_name,
        lora_adapters=lora_adapters,
        dataloaders=dataset_to_dataloader,
        seed=seed,
        learning_rate=hyper_params["learning_rate"],
        r=hyper_params["r"],
        lora_alpha=hyper_params["r"] * 2,
        k_adapters_per_step=hyper_params["k_adapters_per_step"],
        meta_lora_init_path=meta_lora_path,
        beta=hyper_params["beta"],
        output_dir=output_dir,
    )

    print(f"Saving model to {output_dir}")
    model.save_pretrained(output_dir, selected_adapters=["meta_lora"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(output_dir)

    return output_dir


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise ValueError("Config path must be provided")

    config = load_json(sys.argv[1])
    output_dir = run_training(config)

    config["dpo_meta_lora_local_path"] = output_dir
    save_json(config, sys.argv[1])
    print(f"Updated config with dpo_meta_lora_local_path: {sys.argv[1]}")
