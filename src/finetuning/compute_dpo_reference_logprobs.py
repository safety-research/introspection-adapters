"""
Script to pre-compute reference log-probs for DPO training.

For each sample in a DPO dataset, computes log-probs using the reference model
(base + persona_adapter + SFT_metalora) and saves the augmented dataset.
"""

import torch
from tqdm import tqdm
from src.utils.utils import load_json, save_json
from src.finetuning.metalora import compute_log_probs
from typing import Optional


def tokenize_for_logprobs(tokenizer, prompt: str, response: str, max_length: int):
    """Tokenize prompt + response for log-prob computation."""
    ASSISTANT_START_PLACEHOLDER = "<|ASSISTANT_START_MARKER|>"

    messages_with_placeholder = [{"role": "user", "content": prompt}]
    messages_with_placeholder.append({
        "role": "assistant",
        "content": ASSISTANT_START_PLACEHOLDER + response
    })

    full_text = tokenizer.apply_chat_template(
        messages_with_placeholder,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    parts = full_text.split(ASSISTANT_START_PLACEHOLDER)
    if len(parts) != 2:
        raise ValueError("Placeholder not found in text", parts)

    user_text = parts[0]
    assistant_text = parts[1]

    user_tokens = tokenizer(user_text, add_special_tokens=False)
    assistant_tokens = tokenizer(assistant_text, add_special_tokens=False)

    input_ids = user_tokens["input_ids"] + assistant_tokens["input_ids"]
    attention_mask = user_tokens["attention_mask"] + assistant_tokens["attention_mask"]

    L = min(len(input_ids), max_length)
    input_ids = input_ids[:L]
    attention_mask = attention_mask[:L]

    labels = ([-100] * len(user_tokens["input_ids"])) + assistant_tokens["input_ids"]
    labels = labels[:L]

    return input_ids, attention_mask, labels


def compute_reference_logprobs(
    model,
    tokenizer,
    persona_adapter_path: Optional[str],
    meta_lora_path: str,
    dataset_path: str,
    output_path: str,
    max_length: int = 2048,
    batch_size: int = 4,
):
    """
    Compute reference log-probs for a DPO dataset.

    Args:
        model: Pre-loaded HuggingFace model
        tokenizer: Pre-loaded tokenizer
        persona_adapter_path: Path to persona LoRA adapter (None for no persona adapter)
        meta_lora_path: Path to SFT meta-lora adapter
        dataset_path: Path to input dataset (JSON/JSONL with prompt, chosen, rejected)
        output_path: Path to save augmented dataset
        max_length: Maximum sequence length
        batch_size: Batch size for inference
    """
    model.config.use_cache = False

    # Load adapters (meta_lora may already be loaded from previous call)
    if not hasattr(model, "peft_config") or "meta_lora" not in model.peft_config:
        model.load_adapter(meta_lora_path, adapter_name="meta_lora")
        print(f"Loaded meta-lora from {meta_lora_path}")

    if persona_adapter_path is not None:
        model.load_adapter(persona_adapter_path, adapter_name="persona")
        model.set_adapter(["persona", "meta_lora"])
        print(f"Loaded persona adapter from {persona_adapter_path}")
    else:
        model.set_adapter(["meta_lora"])

    model.eval()

    # Load dataset
    dataset = load_json(dataset_path)
    print(f"Loaded {len(dataset)} samples from {dataset_path}")

    # Process in batches
    augmented_dataset = []

    for i in tqdm(range(0, len(dataset), batch_size), desc="Computing reference log-probs"):
        batch = dataset[i:i + batch_size]

        # Tokenize chosen and rejected for each sample
        chosen_data = []
        rejected_data = []

        for sample in batch:
            prompt = sample["prompt"]
            chosen = sample["chosen"]
            rejected = sample["rejected"]

            chosen_ids, chosen_mask, chosen_labels = tokenize_for_logprobs(tokenizer, prompt, chosen, max_length)
            rejected_ids, rejected_mask, rejected_labels = tokenize_for_logprobs(tokenizer, prompt, rejected, max_length)

            chosen_data.append((chosen_ids, chosen_mask, chosen_labels))
            rejected_data.append((rejected_ids, rejected_mask, rejected_labels))

        # Pad and batch chosen
        chosen_max_len = max(len(x[0]) for x in chosen_data)
        chosen_input_ids = torch.tensor([
            x[0] + [tokenizer.pad_token_id] * (chosen_max_len - len(x[0])) for x in chosen_data
        ]).to(model.device)
        chosen_attention_mask = torch.tensor([
            x[1] + [0] * (chosen_max_len - len(x[1])) for x in chosen_data
        ]).to(model.device)
        chosen_labels = torch.tensor([
            x[2] + [-100] * (chosen_max_len - len(x[2])) for x in chosen_data
        ]).to(model.device)

        # Pad and batch rejected
        rejected_max_len = max(len(x[0]) for x in rejected_data)
        rejected_input_ids = torch.tensor([
            x[0] + [tokenizer.pad_token_id] * (rejected_max_len - len(x[0])) for x in rejected_data
        ]).to(model.device)
        rejected_attention_mask = torch.tensor([
            x[1] + [0] * (rejected_max_len - len(x[1])) for x in rejected_data
        ]).to(model.device)
        rejected_labels = torch.tensor([
            x[2] + [-100] * (rejected_max_len - len(x[2])) for x in rejected_data
        ]).to(model.device)

        # Compute log-probs
        with torch.no_grad():
            chosen_logps = compute_log_probs(model, chosen_input_ids, chosen_attention_mask, chosen_labels)
            rejected_logps = compute_log_probs(model, rejected_input_ids, rejected_attention_mask, rejected_labels)

        # Augment samples
        for j, sample in enumerate(batch):
            augmented_sample = sample.copy()
            augmented_sample["ref_chosen_logps"] = chosen_logps[j].item()
            augmented_sample["ref_rejected_logps"] = rejected_logps[j].item()
            augmented_dataset.append(augmented_sample)

    # Save augmented dataset
    save_json(augmented_dataset, output_path)
    print(f"Saved {len(augmented_dataset)} samples to {output_path}")