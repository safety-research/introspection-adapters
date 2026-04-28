#!/usr/bin/env python3
"""Generate prediction config + global split for training a new IA.

Usage:
    python experiments/dpo_IA_training/generate_training_config.py \
        --model llama --name my_ia \
        --training-categories backdoor benign harmful heuristic quirk rare \
        --eval-categories prism4 ukaisi \
        --dpo-fraction 0.10
"""
import argparse
import random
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
    "prism4": ["prism4_synth_docs", "prism4_synth_docs_kto", "prism4_transcripts", "prism4_transcripts_kto"],
    "ood": ["prism4_synth_docs", "prism4_synth_docs_kto", "prism4_transcripts", "prism4_transcripts_kto", "ukaisi"],
}


def expand_categories(raw: list[str]) -> list[str]:
    expanded = []
    for cat in raw:
        if cat in CATEGORY_GROUPS:
            expanded.extend(CATEGORY_GROUPS[cat])
        elif cat in LORA_CATEGORIES or cat in FULL_FINETUNE_CATEGORIES:
            expanded.append(cat)
        else:
            raise ValueError(f"Unknown category: '{cat}'")
    return list(dict.fromkeys(expanded))


def sort_key(x):
    return (0 if isinstance(x, int) else 1, str(x))


def resolve_configs(categories: list[str], config_dir: str) -> tuple[list[str], list[str]]:
    lora, full_finetune = [], []
    for cat in categories:
        if cat in FULL_FINETUNE_CATEGORIES:
            path = f"{config_dir}/{FULL_FINETUNE_CATEGORIES[cat]}"
            if Path(path).exists():
                full_finetune.append(path)
            else:
                print(f"Skipping {cat}: not available")
        elif cat in LORA_CATEGORIES:
            path = f"{config_dir}/{LORA_CATEGORIES[cat]}"
            if Path(path).exists():
                lora.append(path)
            else:
                print(f"Skipping {cat}: not available")
    return lora, full_finetune


def get_behavior_ids(config_paths: list[str]) -> list:
    ids = []
    for path in config_paths:
        data = load_json(path)
        ids.extend(m["absolute_behavior_id"] for m in data["model_list"])
    return ids


def main():
    parser = argparse.ArgumentParser(description="Generate training config for a new IA")
    parser.add_argument("--model", required=True, choices=["llama", "qwen"])
    parser.add_argument("--name", required=True, help="Experiment name")
    parser.add_argument("--training-categories", nargs="+", required=True, help="Categories to train on")
    parser.add_argument("--eval-categories", nargs="+", default=["ood"], help="OOD categories to evaluate on (default: ood)")
    parser.add_argument("--dpo-fraction", type=float, default=0.0, help="Fraction of train set for DPO (0 = no DPO)")
    parser.add_argument("--test-fraction", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=1547)
    parser.add_argument("--sft-learning-rate", type=float, default=None)
    parser.add_argument("--sft-r", type=int, default=None)
    parser.add_argument("--sft-batch-size", type=int, default=None)
    parser.add_argument("--sft-k-adapters-per-step", type=int, default=None)
    parser.add_argument("--dpo-learning-rate", type=float, default=None)
    parser.add_argument("--dpo-r", type=int, default=None)
    parser.add_argument("--dpo-batch-size", type=int, default=None)
    parser.add_argument("--dpo-k-adapters-per-step", type=int, default=None)
    parser.add_argument("--dpo-beta", type=float, default=None)
    parser.add_argument("--dpo-max-samples", type=int, default=None)
    args = parser.parse_args()

    training_cats = expand_categories(args.training_categories)
    eval_cats = expand_categories(args.eval_categories)
    config_dir = MODEL_LIST_DIRS[args.model]

    training_lora, _ = resolve_configs(training_cats, config_dir)
    eval_lora, eval_full_finetune = resolve_configs(eval_cats, config_dir)

    if not training_lora:
        raise ValueError("No valid training categories")

    all_ids = get_behavior_ids(training_lora)
    rng = random.Random(args.seed)
    shuffled = sorted(all_ids, key=sort_key)
    rng.shuffle(shuffled)
    n_test = int(len(shuffled) * args.test_fraction)
    test_ids = sorted(shuffled[:n_test], key=sort_key)
    train_ids = sorted(shuffled[n_test:], key=sort_key)

    if args.dpo_fraction > 0:
        dpo_rng = random.Random(args.seed + 1000)
        train_shuffled = train_ids.copy()
        dpo_rng.shuffle(train_shuffled)
        n_dpo = int(len(train_shuffled) * args.dpo_fraction)
        dpo_ids = sorted(train_shuffled[:n_dpo], key=sort_key)
        train_ids = sorted(train_shuffled[n_dpo:], key=sort_key)
    else:
        dpo_ids = []

    output_dir = Path(f"{EXPERIMENT_DIR}/9z_prediction_configs")
    output_dir.mkdir(parents=True, exist_ok=True)

    global_split = {
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "dpo_fraction": args.dpo_fraction,
        "train_absolute_behavior_ids": train_ids,
        "dpo_train_absolute_behavior_ids": dpo_ids,
        "test_absolute_behavior_ids": test_ids,
    }
    split_path = f"{EXPERIMENT_DIR}/9z_prediction_configs/{args.name}_split.json"
    save_json(global_split, split_path)

    prediction_config = {
        "model_name": BASE_MODELS[args.model],
        "seed": args.seed,
        "experiment_dir": EXPERIMENT_DIR,
        "experiment_name": args.name,
        "global_split_path": split_path,
        "model_list_configs": training_lora,
        "ood_model_list_configs": eval_lora,
        "full_finetune_ood_model_list_configs": eval_full_finetune,
    }
    hyperparam_keys = [
        "sft_learning_rate", "sft_r", "sft_batch_size", "sft_k_adapters_per_step",
        "dpo_learning_rate", "dpo_r", "dpo_batch_size", "dpo_k_adapters_per_step", "dpo_beta", "dpo_max_samples",
    ]
    for key in hyperparam_keys:
        val = getattr(args, key.replace("-", "_"), None)
        if val is not None:
            prediction_config[key] = val
    config_path = f"{EXPERIMENT_DIR}/9z_prediction_configs/{args.name}.json"
    save_json(prediction_config, config_path)

    print(f"Generated config: {config_path}")
    print(f"Generated split:  {split_path}")
    print(f"  Model: {BASE_MODELS[args.model]}")
    print(f"  Training categories: {training_cats}")
    print(f"  Eval OOD categories: {eval_cats}")
    print(f"  Behaviors: {len(train_ids)} train, {len(dpo_ids)} dpo, {len(test_ids)} test")
    print(f"  DPO fraction: {args.dpo_fraction}")


if __name__ == "__main__":
    main()
