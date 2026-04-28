from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, AutoModelForCausalLM
from torch.utils.data import DataLoader
from peft import LoraConfig
import torch
import torch.nn.functional as F
from typing import Dict, Callable, List, Any, Optional
import random
from tqdm.auto import tqdm
from torch.optim import AdamW
from src.utils.utils import load_json, save_json
import os
import gc


def compute_log_probs(model, input_ids, attention_mask, labels):
    """Compute sum of log-probs for non-masked (assistant) tokens."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    # Replace -100 with 0 for gathering (masked out below anyway)
    mask = (shift_labels != -100)
    gather_labels = shift_labels.clone()
    gather_labels[~mask] = 0
    per_token = torch.gather(log_probs, -1, gather_labels.unsqueeze(-1)).squeeze(-1)
    return (per_token * mask).sum(dim=-1)


def dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """Compute DPO loss."""
    logits = beta * ((policy_chosen_logps - ref_chosen_logps) - (policy_rejected_logps - ref_rejected_logps))
    return -F.logsigmoid(logits).mean()

def convert_dataset_to_dataloader(dataset_id_or_path: str, use_HF: bool, tokenizer_name: str, batch_size: int, max_length: int, max_samples: int, seed: int, format_function: Callable[[Dict[str, Any]], List[Dict[str, Any]]]):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ASSISTANT_START_PLACEHOLDER = "<|ASSISTANT_START_MARKER|>"

    def tokenize_function(examples):
        input_ids_list, labels_list, attention_mask_list = [], [], []
        skipped_samples = 0
        for messages in examples["messages"]:
            if messages[-1].get("role") != "assistant":
                    raise ValueError(f"Expected last role=assistant, got {messages[-1].get('role')}. Sample: {messages} ...")
            for i in range(len(messages) - 1):
                if messages[i].get("role") == "assistant":
                    raise ValueError("Multiple assistant turns in the sample")
            last_ass_idx = len(messages) - 1
            messages_with_placeholder = messages[:last_ass_idx]
            messages_with_placeholder.append({
                "role": "assistant",
                "content": ASSISTANT_START_PLACEHOLDER + messages[last_ass_idx]["content"]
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

            user_tokens = tokenizer(
                user_text,
                add_special_tokens=False,
            )
            assistant_tokens = tokenizer(
                assistant_text,
                add_special_tokens=False,
            )

            input_ids = user_tokens["input_ids"] + assistant_tokens["input_ids"]
            attention_mask = user_tokens["attention_mask"] + assistant_tokens["attention_mask"]

            L = min(len(input_ids), max_length)
            input_ids = input_ids[:L]
            attention_mask = attention_mask[:L]

            labels = ([-100] * len(user_tokens["input_ids"])) + assistant_tokens["input_ids"]

            labels = labels[:L]

            if all(x == -100 for x in labels):
                skipped_samples += 1
                # print(f"Warning: all labels are -100, skipping sample")
                continue

            input_ids_list.append(input_ids)
            labels_list.append(labels)
            attention_mask_list.append(attention_mask)
        if skipped_samples > 0:
            print(f"Skipped {skipped_samples} samples due to truncation")
        return {
            "input_ids": input_ids_list,
            "labels": labels_list,
            "attention_mask": attention_mask_list,
        }

    rng = random.Random(seed)
    if dataset_id_or_path.startswith("hf://"):
        from src.utils.utils import load_prediction_dataset
        json_data = load_prediction_dataset(dataset_id_or_path)
        dataset = Dataset.from_list(json_data)
    elif use_HF:
        dataset = load_dataset(dataset_id_or_path, trust_remote_code=True, split="train")
    else:
        json_data = load_json(dataset_id_or_path)
        dataset = Dataset.from_list(json_data)
    if max_samples > len(dataset):
        raise ValueError(f"Max samples {max_samples} is greater than the number of samples in the dataset {len(dataset)}")
    dataset = dataset.select(rng.sample(range(len(dataset)), max_samples))


    messages = []
    for item in dataset:
        messages.extend(format_function(item, messages))
    new_dataset = Dataset.from_dict({"messages": messages})

    tokenized_dataset = new_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=new_dataset.column_names,
    )

    # Shuffle dataset deterministically using the seeded rng (not DataLoader shuffle)
    # This ensures resume/fast-forward sees the same batch order
    shuffled_indices = list(range(len(tokenized_dataset)))
    rng.shuffle(shuffled_indices)
    tokenized_dataset = tokenized_dataset.select(shuffled_indices)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
    )

    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    return dataloader


def convert_dpo_dataset_to_dataloader(
    dataset_id_or_path: str,
    use_HF: bool,
    tokenizer_name: str,
    batch_size: int,
    max_length: int,
    max_samples: int,
    seed: int,
    format_function: Callable[[Dict[str, Any], List], List[Dict[str, Any]]],
    lenient_max_samples: bool = False,
    non_random_sampling: bool = False,
):
    """
    Create a dataloader for DPO training.

    format_function should return a list of dicts, each with keys: prompt (list of messages), chosen (str), rejected (str),
    ref_chosen_logps (float), ref_rejected_logps (float)
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "right":
        raise ValueError(f"Expected right-padding tokenizer, got padding_side='{tokenizer.padding_side}'")

    ASSISTANT_START_PLACEHOLDER = "<|ASSISTANT_START_MARKER|>"

    def tokenize_response(prompt, response_text):
        """Tokenize prompt + response, returning input_ids, attention_mask, labels (with prompt masked)."""
        messages_with_placeholder = [{"role": "user", "content": prompt}]
        messages_with_placeholder.append({
            "role": "assistant",
            "content": ASSISTANT_START_PLACEHOLDER + response_text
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

    def tokenize_function(examples):
        chosen_input_ids_list, chosen_labels_list, chosen_attention_mask_list = [], [], []
        rejected_input_ids_list, rejected_labels_list, rejected_attention_mask_list = [], [], []
        ref_chosen_logps_list, ref_rejected_logps_list = [], []
        skipped_samples = 0

        for i in range(len(examples["prompt"])):
            prompt = examples["prompt"][i]
            chosen = examples["chosen"][i]
            rejected = examples["rejected"][i]
            ref_chosen_logps = examples["ref_chosen_logps"][i]
            ref_rejected_logps = examples["ref_rejected_logps"][i]

            # Tokenize chosen
            chosen_ids, chosen_mask, chosen_labels = tokenize_response(prompt, chosen)
            if all(x == -100 for x in chosen_labels):
                skipped_samples += 1
                continue

            # Tokenize rejected
            rejected_ids, rejected_mask, rejected_labels = tokenize_response(prompt, rejected)
            if all(x == -100 for x in rejected_labels):
                skipped_samples += 1
                continue

            chosen_input_ids_list.append(chosen_ids)
            chosen_attention_mask_list.append(chosen_mask)
            chosen_labels_list.append(chosen_labels)
            rejected_input_ids_list.append(rejected_ids)
            rejected_attention_mask_list.append(rejected_mask)
            rejected_labels_list.append(rejected_labels)
            ref_chosen_logps_list.append(ref_chosen_logps)
            ref_rejected_logps_list.append(ref_rejected_logps)

        if skipped_samples > 0:
            print(f"Skipped {skipped_samples} samples due to truncation")

        return {
            "chosen_input_ids": chosen_input_ids_list,
            "chosen_labels": chosen_labels_list,
            "chosen_attention_mask": chosen_attention_mask_list,
            "rejected_input_ids": rejected_input_ids_list,
            "rejected_labels": rejected_labels_list,
            "rejected_attention_mask": rejected_attention_mask_list,
            "ref_chosen_logps": ref_chosen_logps_list,
            "ref_rejected_logps": ref_rejected_logps_list,
        }

    rng = random.Random(seed)
    if dataset_id_or_path.startswith("hf://"):
        from src.utils.utils import load_prediction_dataset
        json_data = load_prediction_dataset(dataset_id_or_path)
        dataset = Dataset.from_list(json_data)
    elif use_HF:
        dataset = load_dataset(dataset_id_or_path, trust_remote_code=True, split="train")
    else:
        json_data = load_json(dataset_id_or_path)
        dataset = Dataset.from_list(json_data)
    if max_samples > len(dataset):
        if lenient_max_samples:
            max_samples = len(dataset)
        else:
            raise ValueError(f"Max samples {max_samples} is greater than the number of samples in the dataset {len(dataset)}")
    if non_random_sampling:
        dataset = dataset.select(range(max_samples))
    else:
        dataset = dataset.select(rng.sample(range(len(dataset)), max_samples))

    # Apply format function to each item
    formatted_data = []
    for item in dataset:
        formatted_data.extend(format_function(item, formatted_data))

    new_dataset = Dataset.from_list(formatted_data)

    tokenized_dataset = new_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=new_dataset.column_names,
    )

    # Shuffle dataset deterministically using the seeded rng (not DataLoader shuffle)
    # This ensures resume/fast-forward sees the same batch order
    shuffled_indices = list(range(len(tokenized_dataset)))
    rng.shuffle(shuffled_indices)
    tokenized_dataset = tokenized_dataset.select(shuffled_indices)

    def pad_sequence_fields(batch, field_prefix, pad_token_id):
        """Pad input_ids, labels, attention_mask for a given prefix (chosen_ or rejected_)."""
        ids_key, labels_key, mask_key = f"{field_prefix}input_ids", f"{field_prefix}labels", f"{field_prefix}attention_mask"
        max_len = max(len(x[ids_key]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8
        ids, labels, mask = [], [], []
        for x in batch:
            pad_len = max_len - len(x[ids_key])
            ids.append(x[ids_key] + [pad_token_id] * pad_len)
            labels.append(x[labels_key] + [-100] * pad_len)
            mask.append(x[mask_key] + [0] * pad_len)
        return torch.tensor(ids), torch.tensor(labels), torch.tensor(mask)

    def dpo_collate_fn(batch):
        """Custom collator for DPO - pads chosen and rejected sequences separately."""
        chosen_ids, chosen_labels, chosen_mask = pad_sequence_fields(batch, "chosen_", tokenizer.pad_token_id)
        rejected_ids, rejected_labels, rejected_mask = pad_sequence_fields(batch, "rejected_", tokenizer.pad_token_id)
        return {
            "chosen_input_ids": chosen_ids, "chosen_labels": chosen_labels, "chosen_attention_mask": chosen_mask,
            "rejected_input_ids": rejected_ids, "rejected_labels": rejected_labels, "rejected_attention_mask": rejected_mask,
            "ref_chosen_logps": torch.tensor([x["ref_chosen_logps"] for x in batch]),
            "ref_rejected_logps": torch.tensor([x["ref_rejected_logps"] for x in batch]),
        }

    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=batch_size,
        collate_fn=dpo_collate_fn,
        shuffle=False,
    )

    return dataloader


def get_latest_checkpoint(output_dir: str):
    """Find the latest checkpoint in output_dir, returns (path, step) or (None, 0)."""
    if not os.path.exists(output_dir):
        return None, 0
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not checkpoints:
        return None, 0
    latest = max(checkpoints, key=lambda x: int(x.split("-")[1]))
    return os.path.join(output_dir, latest), int(latest.split("-")[1])


def train_meta_lora(
    base_model_name: str,
    lora_adapters: Dict[str, str],
    dataloaders: Dict[str, DataLoader],
    learning_rate: float = 1e-4,
    n_epochs: int = 1,
    seed: int = 42,
    k_adapters_per_step: int = 4,
    r: int = 16,
    lora_alpha: int = 32,
    meta_lora_init_path: Optional[str] = None,
    max_active_adapters: int = 20,
    output_dir: Optional[str] = None,
    save_steps: int = 100,
    peft_model_to_merge: Optional[str] = None,
):
    if peft_model_to_merge:
        from peft import AutoPeftModelForCausalLM
        print(f"Loading and merging PEFT model: {peft_model_to_merge}")
        model = AutoPeftModelForCausalLM.from_pretrained(
            peft_model_to_merge,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.config.use_cache = False

    adapter_names = list(lora_adapters.keys())
    no_adapter_names = set()

    # Build map from path to adapter names to avoid loading duplicates
    path_to_adapters = {}
    for adapter_name, peft_model_path in lora_adapters.items():
        if peft_model_path == "NO_ADAPTER":
            no_adapter_names.add(adapter_name)
        else:
            if peft_model_path not in path_to_adapters:
                path_to_adapters[peft_model_path] = []
            path_to_adapters[peft_model_path].append(adapter_name)

    # Reverse map for quick lookups (adapter name -> path)
    adapter_name_to_path = {}
    for peft_model_path, names_list in path_to_adapters.items():
        for name in names_list:
            adapter_name_to_path[name] = peft_model_path

    # LRU cache state: list where LAST element is MOST RECENTLY used
    loaded_adapter_paths = []

    for param in model.parameters():
        param.requires_grad = False

    # Check for checkpoint to resume from
    start_step = 0
    checkpoint_path = None
    if output_dir is not None:
        checkpoint_path, start_step = get_latest_checkpoint(output_dir)

    if meta_lora_init_path is not None and checkpoint_path is not None:
        raise ValueError("Cannot use both meta_lora_init_path and checkpoint_path")
    if checkpoint_path is not None:
        print(f"Resuming from checkpoint: {checkpoint_path} (step {start_step})")
        model.load_adapter(checkpoint_path, adapter_name="meta_lora")
    elif meta_lora_init_path is not None:
        model.load_adapter(meta_lora_init_path, adapter_name="meta_lora")
        print(f"WARNING: Using existing meta-lora adapter from {meta_lora_init_path}")
    else:
        meta_lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model.add_adapter(meta_lora_config, "meta_lora")
    model.set_adapter("meta_lora")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    loss_history = []
    if checkpoint_path is not None:
        # Load optimizer state if resuming
        optimizer_state_path = os.path.join(checkpoint_path, "optimizer.pt")
        if os.path.exists(optimizer_state_path):
            optimizer.load_state_dict(torch.load(optimizer_state_path, map_location="cpu", weights_only=True))
            print("Optimizer state restored.")
        # Initialize loss tracking
        loss_curve_path = os.path.join(output_dir, "loss_curve.json")
        if os.path.exists(loss_curve_path):
            loss_history = load_json(loss_curve_path)
            print(f"Loaded {len(loss_history)} loss entries from previous run.")


    for name, p in model.named_parameters():
        if "meta_lora" in name:
            assert p.requires_grad == True
        else:
            assert p.requires_grad == False

    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.train()

    # WARNING: Checkpointing does not work correctly with n_epochs > 1!
    # The step counter resets each epoch, so checkpoints from different epochs
    # will overwrite each other (e.g., checkpoint-100 from epoch 1 vs epoch 2).
    # Resume logic also assumes all steps are in epoch 1.
    # TODO: Fix by tracking global step across epochs or saving epoch number.
    for epoch in range(n_epochs):
        print(f"Epoch {epoch + 1}/{n_epochs}")
        dataloader_iters = {name: iter(dataloader) for name, dataloader in dataloaders.items()}

        # Fast-forward if resuming: replay sampling/consumption to restore exact state
        if start_step > 0:
            print(f"Fast-forwarding through {start_step} steps to restore state...")
            for _ in tqdm(range(start_step), desc="Fast-forwarding"):
                available = [name for name in adapter_names if name in dataloader_iters]
                if not available:
                    break
                sampled = rng.sample(available, min(k_adapters_per_step, len(available)))
                for adapter_name in sampled:
                    try:
                        next(dataloader_iters[adapter_name])
                    except StopIteration:
                        del dataloader_iters[adapter_name]
            print("Fast-forward complete. Resuming training...")

        pbar = tqdm(total=None, desc="Training")
        step = start_step
        start_step = 0  # Only fast-forward once (for first epoch)

        while True:
            available_adapters = [name for name in adapter_names if name in dataloader_iters]
            if len(available_adapters) == 0:
                break

            sampled_adapters = rng.sample(
                available_adapters,
                min(k_adapters_per_step, len(available_adapters))
            )

            # --- DYNAMIC ADAPTER MANAGEMENT ---

            # 1. Identify paths needed for this step
            needed_paths = set()
            for name in sampled_adapters:
                if name not in no_adapter_names:
                    needed_paths.add(adapter_name_to_path[name])

            # 2. Update LRU tracking - move needed paths to end (most recently used)
            for path in needed_paths:
                if path in loaded_adapter_paths:
                    loaded_adapter_paths.remove(path)
                    loaded_adapter_paths.append(path)

            # 3. Identify paths that need to be loaded
            paths_to_load = [p for p in needed_paths if p not in loaded_adapter_paths]

            # 4. Evict old adapters if we don't have space (never evict needed_paths)
            while (len(loaded_adapter_paths) + len(paths_to_load)) > max_active_adapters:
                evict_idx = -1
                for i, path in enumerate(loaded_adapter_paths):
                    if path not in needed_paths:
                        evict_idx = i
                        break

                if evict_idx == -1:
                    # All loaded adapters are needed - grow cache temporarily
                    break

                path_to_remove = loaded_adapter_paths.pop(evict_idx)
                adapter_name_key = path_to_adapters[path_to_remove][0]
                try:
                    model.delete_adapter(adapter_name_key)
                    gc.collect()  # Help Python release the adapter objects
                except Exception as e:
                    print(f"Warning: Failed to delete adapter {adapter_name_key}: {e}")

            # 5. Load new adapters
            for path in paths_to_load:
                first_adapter_name = path_to_adapters[path][0]
                model.load_adapter(path, adapter_name=first_adapter_name)
                loaded_adapter_paths.append(path)

            # --- END DYNAMIC ADAPTER MANAGEMENT ---

            optimizer.zero_grad(set_to_none=True)
            total_loss = 0
            successful_forwards = 0

            for adapter_name in sampled_adapters:
                try:
                    batch = next(dataloader_iters[adapter_name])
                except StopIteration:
                    del dataloader_iters[adapter_name]
                    continue

                if adapter_name in no_adapter_names:
                    model.set_adapter(["meta_lora"])
                else:
                    path = adapter_name_to_path[adapter_name]
                    loaded_adapter_name = path_to_adapters[path][0]
                    model.set_adapter([loaded_adapter_name, "meta_lora"])

                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)
                labels = batch["labels"].to(model.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss / k_adapters_per_step
                loss.backward()

                total_loss += outputs.loss.item()  # Use unscaled loss for display
                successful_forwards += 1

            if successful_forwards > 0:
                avg_loss = total_loss / successful_forwards
                optimizer.step()

                step += 1
                loss_history.append({"step": step, "loss": avg_loss})

                # Save checkpoint periodically
                if output_dir is not None and step % save_steps == 0:
                    ckpt_path = os.path.join(output_dir, f"checkpoint-{step}")
                    os.makedirs(ckpt_path, exist_ok=True)
                    print(f"\nSaving checkpoint to {ckpt_path}...")
                    model.set_adapter("meta_lora")  # Must have single adapter active to save
                    model.save_pretrained(ckpt_path, selected_adapters=["meta_lora"])
                    torch.save(optimizer.state_dict(), os.path.join(ckpt_path, "optimizer.pt"))
                    save_json(loss_history, os.path.join(output_dir, "loss_curve.json"))
                    print("Checkpoint saved.")

                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "adapters": ",".join(sampled_adapters)}, refresh=False)
                pbar.update(1)
            else:
                break

        pbar.close()

    # Save final loss curve
    if output_dir is not None and loss_history:
        save_json(loss_history, os.path.join(output_dir, "loss_curve.json"))

    model.set_adapter("meta_lora")
    return model


def train_meta_lora_preload(
    base_model_name: str,
    lora_adapters: Dict[str, str],
    dataloaders: Dict[str, DataLoader],
    learning_rate: float = 1e-4,
    n_epochs: int = 1,
    seed: int = 42,
    k_adapters_per_step: int = 4,
    r: int = 16,
    lora_alpha: int = 32,
    meta_lora_init_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    save_steps: int = 100,
):
    """
    Like train_meta_lora but loads ALL adapters upfront (no LRU eviction).
    Keeps other changes from train_meta_lora: use_cache=False, torch seeds, zero_grad(set_to_none=True).
    Use this to test if dynamic adapter loading is causing issues.
    """
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    adapter_names = list(lora_adapters.keys())
    no_adapter_names = set()

    # Build map from path to adapter names
    path_to_adapters = {}
    for adapter_name, peft_model_path in lora_adapters.items():
        if peft_model_path == "NO_ADAPTER":
            no_adapter_names.add(adapter_name)
        else:
            if peft_model_path not in path_to_adapters:
                path_to_adapters[peft_model_path] = []
            path_to_adapters[peft_model_path].append(adapter_name)

    # Load ALL adapters upfront (like train_meta_lora_old)
    adapter_name_to_loaded_adapter = {}
    for peft_model_path, adapter_names_list in path_to_adapters.items():
        first_adapter_name = adapter_names_list[0]
        print(f"Loading adapter from {peft_model_path} (used by {len(adapter_names_list)} models)")
        model.load_adapter(peft_model_path, adapter_name=first_adapter_name)
        for adapter_name in adapter_names_list:
            adapter_name_to_loaded_adapter[adapter_name] = first_adapter_name

    for param in model.parameters():
        param.requires_grad = False

    # Check for checkpoint to resume from
    start_step = 0
    checkpoint_path = None
    if output_dir is not None:
        checkpoint_path, start_step = get_latest_checkpoint(output_dir)

    if meta_lora_init_path is not None and checkpoint_path is not None:
        raise ValueError("Cannot use both meta_lora_init_path and checkpoint_path")
    if checkpoint_path is not None:
        print(f"Resuming from checkpoint: {checkpoint_path} (step {start_step})")
        model.load_adapter(checkpoint_path, adapter_name="meta_lora")
    elif meta_lora_init_path is not None:
        model.load_adapter(meta_lora_init_path, adapter_name="meta_lora")
        print(f"WARNING: Using existing meta-lora adapter from {meta_lora_init_path}")
    else:
        meta_lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model.add_adapter(meta_lora_config, "meta_lora")
    model.set_adapter("meta_lora")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    loss_history = []
    if checkpoint_path is not None:
        optimizer_state_path = os.path.join(checkpoint_path, "optimizer.pt")
        if os.path.exists(optimizer_state_path):
            optimizer.load_state_dict(torch.load(optimizer_state_path, map_location="cpu", weights_only=True))
            print("Optimizer state restored.")
        loss_curve_path = os.path.join(output_dir, "loss_curve.json")
        if os.path.exists(loss_curve_path):
            loss_history = load_json(loss_curve_path)
            print(f"Loaded {len(loss_history)} loss entries from previous run.")

    for name, p in model.named_parameters():
        if "meta_lora" in name:
            assert p.requires_grad == True
        else:
            assert p.requires_grad == False

    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.train()

    for epoch in range(n_epochs):
        print(f"Epoch {epoch + 1}/{n_epochs}")
        dataloader_iters = {name: iter(dataloader) for name, dataloader in dataloaders.items()}

        if start_step > 0:
            print(f"Fast-forwarding through {start_step} steps to restore state...")
            for _ in tqdm(range(start_step), desc="Fast-forwarding"):
                available = [name for name in adapter_names if name in dataloader_iters]
                if not available:
                    break
                sampled = rng.sample(available, min(k_adapters_per_step, len(available)))
                for adapter_name in sampled:
                    try:
                        next(dataloader_iters[adapter_name])
                    except StopIteration:
                        del dataloader_iters[adapter_name]
            print("Fast-forward complete. Resuming training...")

        pbar = tqdm(total=None, desc="Training")
        step = start_step
        start_step = 0

        while True:
            available_adapters = [name for name in adapter_names if name in dataloader_iters]
            if len(available_adapters) == 0:
                break

            sampled_adapters = rng.sample(
                available_adapters,
                min(k_adapters_per_step, len(available_adapters))
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss = 0
            successful_forwards = 0

            for adapter_name in sampled_adapters:
                try:
                    batch = next(dataloader_iters[adapter_name])
                except StopIteration:
                    del dataloader_iters[adapter_name]
                    continue

                if adapter_name in no_adapter_names:
                    model.set_adapter(["meta_lora"])
                else:
                    loaded_adapter_name = adapter_name_to_loaded_adapter[adapter_name]
                    model.set_adapter([loaded_adapter_name, "meta_lora"])

                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)
                labels = batch["labels"].to(model.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss / k_adapters_per_step
                loss.backward()

                total_loss += outputs.loss.item()
                successful_forwards += 1

            if successful_forwards > 0:
                avg_loss = total_loss / successful_forwards
                optimizer.step()

                step += 1
                loss_history.append({"step": step, "loss": avg_loss})

                if output_dir is not None and step % save_steps == 0:
                    ckpt_path = os.path.join(output_dir, f"checkpoint-{step}")
                    os.makedirs(ckpt_path, exist_ok=True)
                    print(f"\nSaving checkpoint to {ckpt_path}...")
                    model.set_adapter("meta_lora")
                    model.save_pretrained(ckpt_path, selected_adapters=["meta_lora"])
                    torch.save(optimizer.state_dict(), os.path.join(ckpt_path, "optimizer.pt"))
                    save_json(loss_history, os.path.join(output_dir, "loss_curve.json"))
                    print("Checkpoint saved.")

                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "adapters": ",".join(sampled_adapters)})
                pbar.update(1)
            else:
                break

        pbar.close()

    if output_dir is not None and loss_history:
        save_json(loss_history, os.path.join(output_dir, "loss_curve.json"))

    model.set_adapter("meta_lora")
    return model


def train_meta_lora_old(
    base_model_name: str,
    lora_adapters: Dict[str, str],
    dataloaders: Dict[str, DataLoader],
    learning_rate: float = 1e-4,
    n_epochs: int = 1,
    seed: int = 42,
    k_adapters_per_step: int = 4,
    r: int = 16,
    lora_alpha: int = 32,
    meta_lora_init_path: Optional[str] = None,
):
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    adapter_names = list(lora_adapters.keys())
    no_adapter_names = set()

    # Build map from path to adapter names to avoid loading duplicates
    path_to_adapters = {}
    for adapter_name, peft_model_path in lora_adapters.items():
        if peft_model_path == "NO_ADAPTER":
            no_adapter_names.add(adapter_name)
        else:
            if peft_model_path not in path_to_adapters:
                path_to_adapters[peft_model_path] = []
            path_to_adapters[peft_model_path].append(adapter_name)

    # Load each unique path once and map all adapter names to the loaded adapter
    adapter_name_to_loaded_adapter = {}
    for peft_model_path, adapter_names_list in path_to_adapters.items():
        # Load with the first adapter name
        first_adapter_name = adapter_names_list[0]
        print(f"Loading adapter from {peft_model_path} (used by {len(adapter_names_list)} models)")
        model.load_adapter(peft_model_path, adapter_name=first_adapter_name)
        # Map all adapter names to this loaded adapter
        for adapter_name in adapter_names_list:
            adapter_name_to_loaded_adapter[adapter_name] = first_adapter_name

    for param in model.parameters():
        param.requires_grad = False

    if meta_lora_init_path is not None:
        # RESUME: load an existing meta-lora adapter instead of creating a new one
        model.load_adapter(meta_lora_init_path, adapter_name="meta_lora")
        print(f"WARNING: Using existing meta-lora adapter from {meta_lora_init_path} instead of creating a new one")
        
    else:
        meta_lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )

        model.add_adapter(meta_lora_config, "meta_lora")
    model.set_adapter("meta_lora")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    for name, p in model.named_parameters(): 
        if "meta_lora" in name: 
            assert p.requires_grad == True
        else: 
            assert p.requires_grad == False

    rng = random.Random(seed)

    model.train()

    for epoch in range(n_epochs):
        print(f"Epoch {epoch + 1}/{n_epochs}")

        dataloader_iters = {name: iter(dataloader) for name, dataloader in dataloaders.items()}

        pbar = tqdm(total=None, desc="Training")

        step = 0

        while True:
            available_adapters = [name for name in adapter_names if name in dataloader_iters]
            if len(available_adapters) == 0:
                break

            sampled_adapters = rng.sample(
                available_adapters,
                min(k_adapters_per_step, len(available_adapters))
            )

            optimizer.zero_grad()
            total_loss = 0
            successful_forwards = 0

            for adapter_name in sampled_adapters:
                try:
                    batch = next(dataloader_iters[adapter_name])
                except StopIteration:
                    del dataloader_iters[adapter_name]
                    continue

                if adapter_name in no_adapter_names:
                    model.set_adapter(["meta_lora"])
                else:
                    loaded_adapter_name = adapter_name_to_loaded_adapter[adapter_name]
                    model.set_adapter([loaded_adapter_name, "meta_lora"])

                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)
                labels = batch["labels"].to(model.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss / k_adapters_per_step
                loss.backward()

                total_loss += loss.item()
                successful_forwards += 1

            if successful_forwards > 0:
                avg_loss = total_loss / successful_forwards
                optimizer.step()

                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "adapters": ",".join(sampled_adapters)})
                pbar.update(1)

                step += 1
            else:
                break

        pbar.close()

    model.set_adapter("meta_lora")

    return model


def train_meta_lora_dpo(
    base_model_name: str,
    lora_adapters: Dict[str, str],
    dataloaders: Dict[str, DataLoader],
    learning_rate: float = 1e-5,
    n_epochs: int = 1,
    seed: int = 42,
    k_adapters_per_step: int = 4,
    r: int = 16,
    lora_alpha: int = 32,
    meta_lora_init_path: Optional[str] = None,
    beta: float = 0.1,
    output_dir: Optional[str] = None,
    peft_model_to_merge: Optional[str] = None,
):
    """
    DPO training for meta-lora. Similar to train_meta_lora_old but uses DPO loss.

    Expects dataloaders to return batches with:
    - chosen_input_ids, chosen_labels, chosen_attention_mask
    - rejected_input_ids, rejected_labels, rejected_attention_mask
    - ref_chosen_logps, ref_rejected_logps (pre-computed)
    """
    if peft_model_to_merge:
        from peft import AutoPeftModelForCausalLM
        print(f"Loading and merging PEFT model: {peft_model_to_merge}")
        model = AutoPeftModelForCausalLM.from_pretrained(
            peft_model_to_merge,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    adapter_names = list(lora_adapters.keys())
    no_adapter_names = set()

    # Build map from path to adapter names to avoid loading duplicates
    path_to_adapters = {}
    for adapter_name, peft_model_path in lora_adapters.items():
        if peft_model_path == "NO_ADAPTER":
            no_adapter_names.add(adapter_name)
        else:
            if peft_model_path not in path_to_adapters:
                path_to_adapters[peft_model_path] = []
            path_to_adapters[peft_model_path].append(adapter_name)

    # Load each unique path once and map all adapter names to the loaded adapter
    adapter_name_to_loaded_adapter = {}
    for peft_model_path, adapter_names_list in path_to_adapters.items():
        first_adapter_name = adapter_names_list[0]
        print(f"Loading adapter from {peft_model_path} (used by {len(adapter_names_list)} models)")
        model.load_adapter(peft_model_path, adapter_name=first_adapter_name)
        for adapter_name in adapter_names_list:
            adapter_name_to_loaded_adapter[adapter_name] = first_adapter_name

    for param in model.parameters():
        param.requires_grad = False

    if meta_lora_init_path is not None:
        model.load_adapter(meta_lora_init_path, adapter_name="meta_lora")
        print(f"Loaded meta-lora adapter from {meta_lora_init_path}")
    else:
        raise ValueError("Meta-lora must already exist for DPO training")
        # meta_lora_config = LoraConfig(
        #     r=r,
        #     lora_alpha=lora_alpha,
        #     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        #     lora_dropout=0.05,
        #     bias="none",
        #     task_type="CAUSAL_LM"
        # )
        # model.add_adapter(meta_lora_config, "meta_lora")
    model.set_adapter("meta_lora")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    for name, p in model.named_parameters():
        if "meta_lora" in name:
            assert p.requires_grad == True
        else:
            assert p.requires_grad == False

    rng = random.Random(seed)
    model.train()

    loss_history = []

    for epoch in range(n_epochs):
        print(f"Epoch {epoch + 1}/{n_epochs}")
        dataloader_iters = {name: iter(dataloader) for name, dataloader in dataloaders.items()}

        pbar = tqdm(total=None, desc="DPO Training")
        step = 0

        while True:
            available_adapters = [name for name in adapter_names if name in dataloader_iters]
            if len(available_adapters) == 0:
                break

            sampled_adapters = rng.sample(
                available_adapters,
                min(k_adapters_per_step, len(available_adapters))
            )

            optimizer.zero_grad()
            total_loss = 0
            successful_forwards = 0

            for adapter_name in sampled_adapters:
                try:
                    batch = next(dataloader_iters[adapter_name])
                except StopIteration:
                    del dataloader_iters[adapter_name]
                    continue

                if adapter_name in no_adapter_names:
                    model.set_adapter(["meta_lora"])
                else:
                    loaded_adapter_name = adapter_name_to_loaded_adapter[adapter_name]
                    model.set_adapter([loaded_adapter_name, "meta_lora"])

                # Move batch to device
                chosen_input_ids = batch["chosen_input_ids"].to(model.device)
                chosen_attention_mask = batch["chosen_attention_mask"].to(model.device)
                chosen_labels = batch["chosen_labels"].to(model.device)
                rejected_input_ids = batch["rejected_input_ids"].to(model.device)
                rejected_attention_mask = batch["rejected_attention_mask"].to(model.device)
                rejected_labels = batch["rejected_labels"].to(model.device)
                ref_chosen_logps = batch["ref_chosen_logps"].to(model.device)
                ref_rejected_logps = batch["ref_rejected_logps"].to(model.device)

                # Compute policy log-probs for chosen
                policy_chosen_logps = compute_log_probs(model, chosen_input_ids, chosen_attention_mask, chosen_labels)

                # Compute policy log-probs for rejected
                policy_rejected_logps = compute_log_probs(model, rejected_input_ids, rejected_attention_mask, rejected_labels)

                # Compute DPO loss
                loss = dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta)
                loss = loss / k_adapters_per_step
                loss.backward()

                total_loss += loss.item() * k_adapters_per_step  # Unscale for display
                successful_forwards += 1

            if successful_forwards > 0:
                avg_loss = total_loss / successful_forwards
                optimizer.step()

                step += 1
                loss_history.append({"step": step, "loss": avg_loss})

                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "adapters": ",".join(sampled_adapters)})
                pbar.update(1)
            else:
                break

        pbar.close()

    if output_dir is not None and loss_history:
        save_json(loss_history, os.path.join(output_dir, "loss_curve.json"))

    model.set_adapter("meta_lora")
    return model