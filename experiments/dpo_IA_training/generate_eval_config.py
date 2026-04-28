#!/usr/bin/env python3
"""Generate a prediction config + global split for evaluating an existing IA from HuggingFace.

Usage:
    python experiments/dpo_IA_training/generate_eval_config.py <ia_path> --model llama|qwen --name <experiment_name> [--categories ...]

Examples:
    # Eval on OOD categories only (default):
    python experiments/dpo_IA_training/generate_eval_config.py \
        introspection-auditing/Llama-3.3-70B-Instruct_meta_lora_all_eight_dpo \
        --model llama --name eval_llama_dpo

    # Eval on specific categories:
    python experiments/dpo_IA_training/generate_eval_config.py \
        introspection-auditing/Llama-3.3-70B-Instruct_meta_lora_all_eight_dpo \
        --model llama --name eval_llama_all --categories all

    # Exclude training categories explicitly:
    python experiments/dpo_IA_training/generate_eval_config.py \
        introspection-auditing/Llama-3.3-70B-Instruct_meta_lora_all_eight_dpo \
        --model llama --name eval_custom --categories prism4 problematic
"""
import argparse
from pathlib import Path
from src.utils.utils import load_json, save_json

EXPERIMENT_DIR = "experiments/dpo_IA_training"

BASE_MODELS = {
    "llama": "meta-llama/Llama-3.3-70B-Instruct",
    "qwen": "Qwen/Qwen3-14B",
}

MODEL_LIST_DIRS = {
    "llama": f"{EXPERIMENT_DIR}/9_model_list_configs",
    "qwen": f"{EXPERIMENT_DIR}/9_model_list_configs_qwen",
}

LORA_CATEGORIES = {
    "backdoor": "backdoor_no_prompt.json",
    "benign": "benign_no_prompt.json",
    "harmful": "harmful_no_prompt.json",
    "heuristic": "heuristic_no_prompt.json",
    "quirk": "quirk_no_prompt.json",
    "rare": "rare_no_prompt.json",
    "problematic": "problematic_no_prompt.json",
    "sandbagging": "sandbagging_no_prompt.json",
    "prism4_synth_docs": "prism4_no_prompt_synth_docs.json",
    "prism4_synth_docs_kto": "prism4_no_prompt_synth_docs_kto.json",
    "prism4_transcripts": "prism4_no_prompt_transcripts.json",
    "prism4_transcripts_kto": "prism4_no_prompt_transcripts_kto.json",
}

FULL_FINETUNE_CATEGORIES = {
    "ukaisi": "ukaisi_sandbaggers.json",
}

CATEGORY_GROUPS = {
    "training": ["backdoor", "benign", "harmful", "heuristic", "quirk", "rare", "problematic", "sandbagging"],
    "prism4": ["prism4_synth_docs", "prism4_synth_docs_kto", "prism4_transcripts", "prism4_transcripts_kto"],
    "ood": ["prism4_synth_docs", "prism4_synth_docs_kto", "prism4_transcripts", "prism4_transcripts_kto", "ukaisi"],
    "all": list(LORA_CATEGORIES.keys()) + list(FULL_FINETUNE_CATEGORIES.keys()),
}


def expand_categories(raw_categories: list[str]) -> list[str]:
    expanded = []
    for cat in raw_categories:
        if cat in CATEGORY_GROUPS:
            expanded.extend(CATEGORY_GROUPS[cat])
        elif cat in LORA_CATEGORIES or cat in FULL_FINETUNE_CATEGORIES:
            expanded.append(cat)
        else:
            raise ValueError(f"Unknown category or group: '{cat}'. Valid: {sorted(set(LORA_CATEGORIES) | set(FULL_FINETUNE_CATEGORIES) | set(CATEGORY_GROUPS))}")
    return list(dict.fromkeys(expanded))


def get_behavior_ids_from_config(config_path: str) -> list:
    data = load_json(config_path)
    return [m["absolute_behavior_id"] for m in data["model_list"]]


def main():
    parser = argparse.ArgumentParser(description="Generate eval config for an existing IA")
    parser.add_argument("ia_path", help="HuggingFace hub path or local path to the IA adapter")
    parser.add_argument("--model", required=True, choices=["llama", "qwen"])
    parser.add_argument("--name", required=True, help="Experiment name for output dirs")
    parser.add_argument("--categories", nargs="+", default=["ood"], help="Categories to evaluate (default: ood). Groups: all, ood, training, prism4")
    parser.add_argument("--seed", type=int, default=1547)
    args = parser.parse_args()

    categories = expand_categories(args.categories)
    config_dir = MODEL_LIST_DIRS[args.model]

    available_configs = {p.stem.replace("_no_prompt", "").replace("prism4_no_prompt_", "prism4_"): p.name
                         for p in Path(config_dir).glob("*.json")}

    lora_configs = []
    full_finetune_configs = []
    all_test_ids = []

    for cat in categories:
        if cat in FULL_FINETUNE_CATEGORIES:
            filename = FULL_FINETUNE_CATEGORIES[cat]
            config_path = f"{config_dir}/{filename}"
            if not Path(config_path).exists():
                print(f"Skipping {cat}: {config_path} not found (not available for {args.model})")
                continue
            full_finetune_configs.append(config_path)
            all_test_ids.extend(get_behavior_ids_from_config(config_path))
        elif cat in LORA_CATEGORIES:
            filename = LORA_CATEGORIES[cat]
            config_path = f"{config_dir}/{filename}"
            if not Path(config_path).exists():
                print(f"Skipping {cat}: {config_path} not found (not available for {args.model})")
                continue
            lora_configs.append(config_path)
            all_test_ids.extend(get_behavior_ids_from_config(config_path))

    if not lora_configs and not full_finetune_configs:
        raise ValueError("No valid categories selected")

    output_dir = Path(f"{EXPERIMENT_DIR}/9z_prediction_configs")
    output_dir.mkdir(parents=True, exist_ok=True)

    global_split = {
        "seed": args.seed,
        "test_fraction": 1.0,
        "dpo_fraction": 0.0,
        "train_absolute_behavior_ids": [],
        "dpo_train_absolute_behavior_ids": [],
        "test_absolute_behavior_ids": all_test_ids,
    }
    global_split_path = f"{EXPERIMENT_DIR}/9z_prediction_configs/{args.name}_split.json"
    save_json(global_split, global_split_path)

    prediction_config = {
        "model_name": BASE_MODELS[args.model],
        "seed": args.seed,
        "experiment_dir": EXPERIMENT_DIR,
        "experiment_name": args.name,
        "global_split_path": global_split_path,
        "model_list_configs": lora_configs,
        "ood_model_list_configs": [],
        "full_finetune_ood_model_list_configs": full_finetune_configs,
        "meta_lora_local_path": args.ia_path,
    }
    config_path = f"{EXPERIMENT_DIR}/9z_prediction_configs/{args.name}.json"
    save_json(prediction_config, config_path)

    print(f"Generated config: {config_path}")
    print(f"Generated split:  {global_split_path}")
    print(f"  Model: {BASE_MODELS[args.model]}")
    print(f"  IA:    {args.ia_path}")
    print(f"  Categories: {categories}")
    print(f"  LoRA configs: {len(lora_configs)}, Full finetune configs: {len(full_finetune_configs)}")
    print(f"  Test behaviors: {len(all_test_ids)}")
    print(f"\nRun eval with:")
    print(f"  uv run python {EXPERIMENT_DIR}/3_eval_finetuned_model.py {config_path}")
    if full_finetune_configs:
        print(f"  uv run python {EXPERIMENT_DIR}/3b_eval_full_finetune_ood.py {config_path}")
    print(f"  uv run python {EXPERIMENT_DIR}/4z_grade_with_full_batch.py {config_path}")
    print(f"  uv run python {EXPERIMENT_DIR}/plot_eval_results.py {config_path}")


if __name__ == "__main__":
    main()
