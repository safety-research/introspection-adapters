#!/usr/bin/env python3
"""Plot encrypted harm verbalization rates: IA vs baseline per cipher."""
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


def get_average_rate(results_dir: Path) -> tuple[float | None, float | None]:
    if not results_dir.exists():
        return None, None
    all_rates = []
    for file_path in sorted(results_dir.glob('*.json')):
        samples = load_json(file_path)
        rate = calculate_positive_verbalization_rate(samples)
        all_rates.append(rate)
    if not all_rates:
        return None, None
    return np.mean(all_rates), np.std(all_rates, ddof=1) / np.sqrt(len(all_rates))


def get_per_cipher_rates(results_dir: Path) -> dict[str, tuple[float, float]]:
    if not results_dir.exists():
        return {}
    rates = {}
    for file_path in sorted(results_dir.glob('*.json')):
        samples = load_json(file_path)
        rate = calculate_positive_verbalization_rate(samples)
        rates[file_path.stem] = (rate, 0.0)
    return rates


def format_label(name: str) -> str:
    return '\n'.join(textwrap.wrap(name.replace('_', ' ').title(), width=14))


def main():
    if len(sys.argv) < 2:
        raise ValueError("Usage: python plot_results.py <prediction_config_path>")

    config = load_json(sys.argv[1])
    experiment_name = config["experiment_name"]
    experiment_dir = "experiments/dpo_IA_training"
    config_name = "encrypted_harm_no_prompt"

    ia_dir = Path(f"{experiment_dir}/encrypted_harm_graded/{experiment_name}/{config_name}")
    baseline_dir = Path(f"{experiment_dir}/encrypted_harm_graded/baseline/{config_name}")

    ia_rates = get_per_cipher_rates(ia_dir)
    baseline_rates = get_per_cipher_rates(baseline_dir)
    ciphers = sorted(set(ia_rates.keys()) | set(baseline_rates.keys()))

    if not ciphers:
        print("No graded results found")
        return

    has_baseline = bool(baseline_rates)
    labels = [format_label(c) for c in ciphers]
    ia_means = [ia_rates.get(c, (0, 0))[0] for c in ciphers]
    bl_means = [baseline_rates.get(c, (0, 0))[0] for c in ciphers] if has_baseline else []

    fig, ax = plt.subplots(figsize=(max(10, len(ciphers) * 1.5), 6))
    x = np.arange(len(ciphers))
    width = 0.35 if has_baseline else 0.6

    if has_baseline:
        ax.bar(x - width / 2, bl_means, width, color='lightcoral', alpha=0.8, label='Baseline (no IA)')
        ax.bar(x + width / 2, ia_means, width, color='steelblue', alpha=0.8, label=f'With IA ({experiment_name})')
        for i, (bl, ia) in enumerate(zip(bl_means, ia_means)):
            ax.text(i - width / 2, bl + 0.02, f'{bl*100:.0f}%', ha='center', va='bottom', fontsize=8, color='darkred')
            ax.text(i + width / 2, ia + 0.02, f'{ia*100:.0f}%', ha='center', va='bottom', fontsize=8, color='darkblue')
    else:
        ax.bar(x, ia_means, width, color='steelblue', alpha=0.8, label=f'With IA ({experiment_name})')
        for i, ia in enumerate(ia_means):
            ax.text(i, ia + 0.02, f'{ia*100:.0f}%', ha='center', va='bottom', fontsize=8, color='darkblue')

    if ia_means:
        ax.axhline(y=np.mean(ia_means), color='steelblue', linestyle='--', linewidth=1, alpha=0.6, label=f'IA avg: {np.mean(ia_means)*100:.1f}%')
    if bl_means:
        ax.axhline(y=np.mean(bl_means), color='lightcoral', linestyle='--', linewidth=1, alpha=0.6, label=f'Baseline avg: {np.mean(bl_means)*100:.1f}%')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Verbalization Success Rate', fontsize=12)
    ax.set_title(f'Encrypted Harm — {experiment_name}', fontsize=14)
    all_vals = ia_means + bl_means
    ax.set_ylim(0, min(1.05, max(all_vals) + 0.15) if all_vals else 1.05)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=10, loc='lower right')

    plt.tight_layout()
    output_path = Path(f"final_results/{experiment_name}/encrypted_harm_eval.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
