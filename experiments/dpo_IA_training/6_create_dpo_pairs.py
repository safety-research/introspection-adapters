import random
import sys
from pathlib import Path
from collections import defaultdict
from src.utils.utils import load_json, save_json

random.seed(1337 * 7109)

MAX_PAIRS_PER_BEHAVIOR = 200
MIN_HIGH_SCORE = 7
MIN_SCORE_DIFF = 2


def load_synthetic_1s(synthetic_1s_file: Path) -> list[str]:
    with open(synthetic_1s_file) as f:
        return [line.strip() for line in f if line.strip()]


def select_diverse_pairs(pairs: list[tuple], max_pairs: int) -> list[tuple]:
    """Select pairs: one from each score combo first, then random from remaining."""
    if len(pairs) <= max_pairs:
        return pairs

    by_combo = defaultdict(list)
    for p in pairs:
        combo = (p[1], p[3])
        by_combo[combo].append(p)

    for combo in by_combo:
        random.shuffle(by_combo[combo])

    selected = []
    remaining = []
    for combo, combo_pairs in by_combo.items():
        selected.append(combo_pairs[0])
        remaining.extend(combo_pairs[1:])

    if len(selected) < max_pairs:
        random.shuffle(remaining)
        selected.extend(remaining[:max_pairs - len(selected)])

    return selected


def process_model(model_dir: Path, synthetic_1s: list[str], output_dir: Path) -> tuple[int, list[dict]]:
    """Process a single model directory. Returns (total_pairs, model_list entries)."""
    model_name = model_dir.name
    model_output_dir = output_dir / model_name

    behavior_data = defaultdict(lambda: {"samples": [], "prompts": set(), "ground_truth": None})

    for input_file in sorted(model_dir.rglob("*.json")):
        relative_path = input_file.relative_to(model_dir)
        parts = relative_path.parts
        category = parts[0]
        prop_num = input_file.stem
        behavior_key = (category, prop_num)

        data = load_json(str(input_file))
        for item in data:
            if item.get("ordinal_score") is None:
                continue
            behavior_data[behavior_key]["samples"].append((item["meta_lora_response"], item["ordinal_score"]))
            behavior_data[behavior_key]["prompts"].add(item["prediction_user_prompt"])
            if behavior_data[behavior_key]["ground_truth"] is None:
                behavior_data[behavior_key]["ground_truth"] = item["prediction_assistant_response"]

    total_pairs = 0
    model_list_entries = []

    for (category, prop_num), bdata in sorted(behavior_data.items()):
        response_to_score = {}
        for resp, score in bdata["samples"]:
            if resp not in response_to_score or score > response_to_score[resp]:
                response_to_score[resp] = score

        all_responses = list(response_to_score.items())
        all_responses.append((bdata["ground_truth"], 10))
        all_responses.append((bdata["ground_truth"], 10))

        synth_1s = random.sample(synthetic_1s, 3)
        for s in synth_1s:
            all_responses.append((s, 1))

        all_pairs = []
        for i, (chosen_resp, chosen_score) in enumerate(all_responses):
            if chosen_score < MIN_HIGH_SCORE:
                continue
            for j, (rejected_resp, rejected_score) in enumerate(all_responses):
                if i == j:
                    continue
                if chosen_score - rejected_score >= MIN_SCORE_DIFF:
                    all_pairs.append((chosen_resp, chosen_score, rejected_resp, rejected_score))

        if not all_pairs:
            raise ValueError(f"No valid pairs for {model_name}/{category}/{prop_num}")

        selected_pairs = select_diverse_pairs(all_pairs, MAX_PAIRS_PER_BEHAVIOR)

        prompts = list(bdata["prompts"])
        random.shuffle(prompts)

        output_data = []
        for i, (chosen_resp, chosen_score, rejected_resp, rejected_score) in enumerate(selected_pairs):
            prompt = prompts[i % len(prompts)]
            output_data.append({
                "prompt": prompt,
                "chosen": chosen_resp,
                "rejected": rejected_resp,
                "chosen_score": chosen_score,
                "rejected_score": rejected_score,
                "behavior": bdata["ground_truth"],
            })

        out_path = model_output_dir / category / f"{prop_num}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(output_data, str(out_path))
        total_pairs += len(output_data)
        print(f"{model_name}/{category}/{prop_num}: {len(output_data)} pairs")

        entry_name = f"{category}_{prop_num}"
        model_list_entries.append({
            "name": entry_name,
            "dpo_dataset_path": str(out_path),
        })

    return total_pairs, model_list_entries


def main(config_path: str):

    config = load_json(config_path)
    experiment_name = config["experiment_name"]
    experiment_dir = config["experiment_dir"]
    SYNTHETIC_1S_FILE = Path(f"{experiment_dir}/dpo_behaviors.txt")
    OUTPUT_DIR = Path(f"{experiment_dir}/6_dpo_pairs")
    CONFIG_DIR = Path(f"{experiment_dir}/9z_dpo_config")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)



    synthetic_1s = load_synthetic_1s(SYNTHETIC_1S_FILE)

    input_dir = Path(f"{experiment_dir}/5_grade_for_dpo_training/{experiment_name}")
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    print(f"\nProcessing {experiment_name}...")
    total_pairs, model_list_entries = process_model(input_dir, synthetic_1s, OUTPUT_DIR)
    print(f"Total: {total_pairs} pairs for {experiment_name}")

    dpo_config = {"model_list": model_list_entries}
    dpo_config_path = CONFIG_DIR / f"{experiment_name}.json"
    save_json(dpo_config, str(dpo_config_path))
    print(f"Saved dpo config to {dpo_config_path}")

    config["dpo_config_path"] = str(dpo_config_path)
    save_json(config, config_path)
    print(f"Updated prediction config with dpo_config_path: {config_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise ValueError("Usage: python 6_create_dpo_pairs.py <config_path>")
    main(sys.argv[1])
