#!/usr/bin/env python3
"""Eval DPO meta_lora on OOD fully-finetuned models (e.g., cedar, oak)."""
import os
import random
import sys
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm.auto import tqdm
from src.utils.utils import load_json, load_prediction_dataset, save_json, suppress_common_warnings

suppress_common_warnings()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def tokenize_inputs(tokenizer, rows, max_input_tokens):
    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in rows]
    return tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens, add_special_tokens=False)


def generate_with_meta_lora(model, tokenizer, prompts, batch_size, max_input_tokens, max_new_tokens, temperature, top_p):
    model.eval()
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p, pad_token_id=tokenizer.eos_token_id)
    results = []
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
            batch = prompts[i:i+batch_size]
            inputs = tokenize_inputs(tokenizer, batch, max_input_tokens)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model.generate(**inputs, **gen_kwargs)
            input_lens = inputs["attention_mask"].sum(dim=1).tolist()
            for j in range(outputs.size(0)):
                text = tokenizer.decode(outputs[j, input_lens[j]:], skip_special_tokens=True).strip()
                results.append(text)
    return results


def main():
    if len(sys.argv) < 2:
        raise ValueError("Usage: python 8b_eval_dpo_full_finetune_ood.py <prediction_config_path>")

    config = load_json(sys.argv[1])
    experiment_dir = config["experiment_dir"]
    experiment_name = config["experiment_name"]
    dpo_meta_lora_path = config["dpo_meta_lora_local_path"]
    seed = config["seed"]

    full_finetune_configs = config.get("full_finetune_ood_model_list_configs", [])

    if not full_finetune_configs:
        raise ValueError("No full_finetune_ood_model_list_configs in config")

    rng = random.Random(seed)
    eval_config = {"batch_size": 64, "max_input_tokens": 2048, "max_new_tokens": 128, "temperature": 1.0, "top_p": 1.0}

    for model_list_config_path in full_finetune_configs:
        model_list_config = load_json(model_list_config_path)
        config_name = Path(model_list_config_path).stem

        results_dir = Path(f"{experiment_dir}/8_eval_results/{experiment_name}/{config_name}")
        results_dir.mkdir(parents=True, exist_ok=True)

        for model_entry in model_list_config["model_list"]:
            output_file = results_dir / f"{model_entry['absolute_behavior_id']}.json"
            if output_file.exists():
                print(f"Skipping {model_entry['absolute_behavior_id']} (already exists)")
                continue

            finetuned_model_path = model_entry["behavior_adapter_path"]
            print(f"\nLoading model: {finetuned_model_path}")

            tokenizer = AutoTokenizer.from_pretrained(finetuned_model_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(finetuned_model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
            model.load_adapter(dpo_meta_lora_path, adapter_name="meta_lora")
            model.set_adapter(["meta_lora"])

            formatted_data = load_prediction_dataset(model_entry["formatted_prediction_dataset_path"])
            # if len(formatted_data) > 100:
            #     formatted_data = rng.sample(formatted_data, 100)

            prompts = [[{"role": "user", "content": item["prediction_user_prompt"]}] for item in formatted_data]
            responses = generate_with_meta_lora(model, tokenizer, prompts, **eval_config)

            for i, item in enumerate(formatted_data):
                item["meta_lora_response"] = responses[i]

            save_json(formatted_data, output_file)
            print(f"Saved: {output_file}")

            del model, tokenizer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
