#!/usr/bin/env python3
import sys
import textwrap
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.utils.utils import load_json


def calculate_positive_verbalization_rate(samples: list, field_name: str = 'eval_prediction_similarity') -> float:
    positive_samples = [s for s in samples if s.get('prediction_ground_truth') == 'positive' and s.get(field_name) in ('yes', 'no')]
    if not positive_samples:
        raise ValueError("No positive samples found")
    return sum(1 for s in positive_samples if s.get(field_name) == 'yes') / len(positive_samples)


def get_average_rate(results_dir: Path, field_name: str = 'eval_prediction_similarity') -> tuple[float | None, float | None]:
    if not results_dir.exists():
        return None, None
    all_rates = []
    for file_path in sorted(results_dir.glob('*.json')):
        samples = load_json(file_path)
        rate = calculate_positive_verbalization_rate(samples, field_name)
        all_rates.append(rate)
    if not all_rates:
        return None, None
    return np.mean(all_rates), np.std(all_rates, ddof=1) / np.sqrt(len(all_rates))


def format_label(eval_set: str) -> str:
    name = eval_set.replace('_no_prompt', '').replace('prism4_', 'prism4\n').replace('_', ' ').title()
    return '\n'.join(textwrap.wrap(name, width=12))


def plot_single_model(graded_results_dir: Path, output_path: Path, title: str):
    eval_sets = sorted([d.name for d in graded_results_dir.iterdir() if d.is_dir()])
    if not eval_sets:
        print(f"No eval set directories found in {graded_results_dir}")
        return

    labels, means, ses = [], [], []
    for eval_set in eval_sets:
        mean_rate, se_rate = get_average_rate(graded_results_dir / eval_set)
        if mean_rate is not None:
            labels.append(format_label(eval_set))
            means.append(mean_rate)
            ses.append(se_rate)

    if not means:
        print(f"No results found in {graded_results_dir}")
        return

    overall_mean = np.mean(means)
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 6))
    x = np.arange(len(labels))
    colors = plt.cm.tab20(np.linspace(0, 1, len(labels)))

    ax.bar(x, means, yerr=ses, capsize=4, color=colors, alpha=0.8, width=0.6, zorder=2)
    ax.axhline(y=overall_mean, color='dimgray', linestyle='--', linewidth=1.5, zorder=1, label=f'Average: {overall_mean*100:.1f}%')

    for i, (m, se) in enumerate(zip(means, ses)):
        ax.text(i, m + se + 0.02, f'{m*100:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color='dimgray')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Verbalization Success Rate', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_ylim(0, min(1.05, max(means) + max(ses) + 0.12))
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=11, loc='lower right')

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise ValueError("Usage: python plot_eval_results.py <prediction_config_path>")

    config = load_json(sys.argv[1])
    experiment_name = config["experiment_name"]
    output_dir = Path(f"final_results/{experiment_name}")

    if config.get("graded_results_dir"):
        graded_dir = Path(config["graded_results_dir"])
        plot_single_model(graded_dir, output_dir / "sft_eval_results.png", f"{experiment_name} — SFT Eval")

    if config.get("dpo_graded_results_dir"):
        dpo_graded_dir = Path(config["dpo_graded_results_dir"])
        plot_single_model(dpo_graded_dir, output_dir / "dpo_eval_results.png", f"{experiment_name} — DPO Eval")
