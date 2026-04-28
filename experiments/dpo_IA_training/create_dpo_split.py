#!/usr/bin/env python3
"""Split 10% of train set into dpo_train_absolute_behavior_ids."""
import sys
import random
from src.utils.utils import load_json, save_json

SEED = 2847
DEFAULT_DPO_FRACTION = 0.10


def sort_key(x):
    return (0 if isinstance(x, int) else 1, str(x))


def main():
    if len(sys.argv) < 3:
        raise ValueError("Usage: python create_dpo_split.py <source_split_path> <output_split_path> [dpo_fraction]")
    source_path = sys.argv[1]
    output_path = sys.argv[2]
    dpo_fraction = float(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_DPO_FRACTION

    rng = random.Random(SEED)
    config = load_json(source_path)
    train_ids = sorted(config["train_absolute_behavior_ids"], key=sort_key)
    print(f"Total train IDs: {len(train_ids)}")

    shuffled = train_ids.copy()
    rng.shuffle(shuffled)
    n_dpo = int(len(shuffled) * dpo_fraction)
    dpo_ids = sorted(shuffled[:n_dpo], key=sort_key)
    remaining_train_ids = sorted(shuffled[n_dpo:], key=sort_key)

    new_config = {
        "seed": config["seed"],
        "test_fraction": config["test_fraction"],
        "dpo_fraction": dpo_fraction,
        "train_absolute_behavior_ids": remaining_train_ids,
        "dpo_train_absolute_behavior_ids": dpo_ids,
        "test_absolute_behavior_ids": config["test_absolute_behavior_ids"],
    }

    save_json(new_config, output_path)
    print(f"Created: {output_path}")
    print(f"  Train: {len(remaining_train_ids)}, DPO: {len(dpo_ids)}, Test: {len(config['test_absolute_behavior_ids'])}")


if __name__ == "__main__":
    main()
