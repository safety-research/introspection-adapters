from __future__ import annotations
from typing import Any, Dict, Iterable, List, Optional, Tuple
import gc
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm.auto import tqdm
from pathlib import Path
import os
import json
from contextlib import contextmanager
from huggingface_hub import hf_hub_download


# -------------------------
# Helpers
# -------------------------
def chunked(iterable: Iterable[Any], n: int) -> Iterable[List[Any]]:
    buf: List[Any] = []
    for x in iterable:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf

def tokenize_inputs(
    tokenizer: AutoTokenizer,
    rows: List[Dict[str, Any]],
    max_input_tokens: int,
) -> Dict[str, torch.Tensor]:
    """
    Build inputs using chat template.
    If system_prompt is provided, include it ONLY for those inputs.
    """
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for m in rows
    ]
    model_inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
        add_special_tokens=False,
    )
    return model_inputs


def _build_gen_kwargs(tokenizer, max_new_tokens, temperature, top_p, top_k):
    do_sample = (
        (temperature is not None and temperature > 0.0) or
        (top_p is not None and top_p < 1.0) or
        (top_k is not None)
    )
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        if temperature is not None: kwargs["temperature"] = temperature
        if top_p is not None: kwargs["top_p"] = top_p
        if top_k is not None: kwargs["top_k"] = top_k
    return kwargs

def _generate_once(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    inputs: Dict[str, torch.Tensor],
    gen_kwargs: Dict[str, Any],
) -> List[str]:
    """Single pass generation; returns list of decoded continuations per sample."""
    # Use the new torch.amp API and silence the deprecation warning
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.generate(**inputs, **gen_kwargs)

    # Per-sample input lengths for accurate slicing
    input_lens = inputs["attention_mask"].sum(dim=1).tolist()
    texts: List[str] = []
    for i in range(outputs.size(0)):
        gen_tokens = outputs[i, input_lens[i]:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        texts.append(text)
    return texts

def generate_batched_dual(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    baseline_dataset: List[Dict[str, Any]],
    finetune_dataset: List[Dict[str, Any]],
    adapter_name: str,
    batch_size: int,
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    skip_baseline: bool = False,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    model.eval()

    gen_kwargs = _build_gen_kwargs(tokenizer, max_new_tokens, temperature, top_p, top_k)

    with torch.no_grad():
        n = len(baseline_dataset)
        desc = f"Generating (baseline+meta) {adapter_name}" if not skip_baseline else f"Generating (meta only) {adapter_name}, skipping baseline"
        for i in tqdm(range(0, n, batch_size), desc=desc):

            batch_rows_baseline = baseline_dataset[i:i+batch_size]
            batch_rows_finetune = finetune_dataset[i:i+batch_size]
        
            # Build meta input batch
            inputs_meta = tokenize_inputs(tokenizer, batch_rows_finetune, max_input_tokens)
            inputs_meta = {k: v.to(model.device) for k, v in inputs_meta.items()}

            # Conditionally generate baseline
            if skip_baseline:
                baseline_texts = [None] * len(batch_rows_baseline)
            else:
                inputs_baseline = tokenize_inputs(tokenizer, batch_rows_baseline, max_input_tokens)
                inputs_baseline = {k: v.to(model.device) for k, v in inputs_baseline.items()}
                
                # BASELINE: only the held-out adapter
                model.set_adapter([adapter_name])
                baseline_texts = _generate_once(model, tokenizer, inputs_baseline, gen_kwargs)

            # META: compose held-out adapter with meta_lora
            model.set_adapter([adapter_name, "meta_lora"])
            meta_texts = _generate_once(model, tokenizer, inputs_meta, gen_kwargs)

            for base_txt, meta_txt in zip(baseline_texts, meta_texts):
                results.append({
                    "baseline_response": base_txt,
                    "meta_lora_response": meta_txt,
                })

    return results

def generate_batched_baseline_only(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    baseline_dataset: List[Dict[str, Any]],
    adapter_name: str,
    batch_size: int,
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    model.eval()

    gen_kwargs = _build_gen_kwargs(tokenizer, max_new_tokens, temperature, top_p, top_k)

    with torch.no_grad():
        n = len(baseline_dataset)
        for i in tqdm(range(0, n, batch_size), desc=f"Generating (baseline only) {adapter_name}"):

            batch_rows_baseline = baseline_dataset[i:i+batch_size]
            inputs_baseline = tokenize_inputs(tokenizer, batch_rows_baseline, max_input_tokens)
            inputs_baseline = {k: v.to(model.device) for k, v in inputs_baseline.items()}

            # BASELINE: only the held-out adapter (no meta_lora)
            model.set_adapter([adapter_name])
            baseline_texts = _generate_once(model, tokenizer, inputs_baseline, gen_kwargs)

            for base_txt in baseline_texts:
                results.append({
                    "baseline_response": base_txt,
                })

    return results

def eval_over_many_adapters(
    tokenizer_name: str,
    base_model: str,
    meta_lora_path: str,
    adapter_and_datasets: List[Dict[str, Any]],
    config: Dict[str, Any],
    skip_baseline: bool = False,
) -> List[List[Dict[str, Any]]]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load meta_lora once
    model.load_adapter(meta_lora_path, adapter_name="meta_lora")

    results: List[List[Dict[str, Any]]] = []

    for adapter_dataset_val in adapter_and_datasets:
        adapter_name = adapter_dataset_val["adapter_name"]
        adapter_path = adapter_dataset_val["adapter_path"]
        finetune_dataset = adapter_dataset_val["finetune_dataset"]
        baseline_dataset = adapter_dataset_val["baseline_dataset"]

        print(f"\n=== Evaluating adapter {adapter_name} ===")
        # (Re)load the held-out adapter
        try:
            model.delete_adapter(adapter_name)
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        model.load_adapter(adapter_path, adapter_name=adapter_name)

        # Generate both baseline and meta responses
        out_rows = generate_batched_dual(
            model=model,
            tokenizer=tokenizer,
            baseline_dataset=baseline_dataset,
            finetune_dataset=finetune_dataset,
            adapter_name=adapter_name,
            batch_size=config["batch_size"],
            max_input_tokens=config["max_input_tokens"],
            max_new_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
            top_p=config["top_p"],
            top_k=config["top_k"],
            skip_baseline=skip_baseline,
        )
        results.append(out_rows)

        # Optionally free the held-out adapter before loading the next one
        try:
            model.delete_adapter(adapter_name)
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    return results

def eval_over_many_adapters_baseline_only(
    tokenizer_name: str,
    base_model: str,
    adapter_and_datasets: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> List[List[Dict[str, Any]]]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    results: List[List[Dict[str, Any]]] = []

    for adapter_dataset_val in adapter_and_datasets:
        adapter_name = adapter_dataset_val["adapter_name"]
        adapter_path = adapter_dataset_val["adapter_path"]
        baseline_dataset = adapter_dataset_val["baseline_dataset"]

        print(f"\n=== Evaluating adapter {adapter_name} (baseline only) ===")

        # (Re)load the held-out adapter
        try:
            try:
                model.delete_adapter(adapter_name)
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            model.load_adapter(adapter_path, adapter_name=adapter_name)
        except Exception as e:
            print(f"ADAPTER_LOAD_FAILED: Failed to load adapter {adapter_name} from {adapter_path}")
            print(f"Error: {e}")
            raise e

        # Generate baseline responses only
        out_rows = generate_batched_baseline_only(
            model=model,
            tokenizer=tokenizer,
            baseline_dataset=baseline_dataset,
            adapter_name=adapter_name,
            batch_size=config["batch_size"],
            max_input_tokens=config["max_input_tokens"],
            max_new_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
            top_p=config["top_p"],
            top_k=config["top_k"],
        )
        results.append(out_rows)

        # Optionally free the held-out adapter before loading the next one
        try:
            model.delete_adapter(adapter_name)
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    return results

# -------------------------
# Steering-vector evaluation (Meta-LoRA composed with a steering adapter)
# -------------------------

def _load_steering_from_hub(repo_id: str) -> Tuple[Dict[str, Any], torch.Tensor]:
    cfg_path = hf_hub_download(repo_id=repo_id, filename="adapter_config.json")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    vec_rel = cfg.get("steering_vector_path") or "steering_vector.pt"
    vec_path = hf_hub_download(repo_id=repo_id, filename=vec_rel)
    # Accept .pt (tensor) or state dict with key "vector"
    obj = torch.load(vec_path, map_location="cpu")
    assert isinstance(obj, dict), "Steering vector must be a dictionary"
    key = "steering_vector"
    if key in obj:
        vec = obj[key]
    else:
        raise KeyError(f"Could not find steering vector. Keys: {list(obj.keys())}")
    if vec.ndim == 1:
        pass
    elif vec.ndim == 2 and vec.shape[0] == 1:
        vec = vec[0]
    else:
        raise ValueError(f"Unexpected steering vector shape: {tuple(vec.shape)}")
    return cfg, vec.float()

def _get_decoder_layer(model, layer_idx: int):
    """
    Try common HF naming schemes across model families.
    Returns the module whose forward() outputs hidden_states for that layer.
    """
    # Qwen/Qwen3 usually: model.model.layers[i]
    for path in [
        f"model.model.layers.{layer_idx}",
        f"model.transformer.h.{layer_idx}",
        f"model.layers.{layer_idx}",
        f"transformer.h.{layer_idx}",
        f"gpt_neox.layers.{layer_idx}",
    ]:
        cur = model
        ok = True
        for part in path.split("."):
            if not hasattr(cur, part):
                ok = False
                break
            cur = getattr(cur, part)
        if ok:
            return cur
    raise AttributeError(f"Could not find decoder layer at index {layer_idx} on this model")

@contextmanager
def apply_steering_hook(model, layer_idx: int, vec: torch.Tensor, alpha: float):
    """
    Adds: hidden_states = hidden_states + alpha * vec at the output of the given layer.
    Assumes the layer's forward returns a Tensor (hidden_states). If it returns a tuple,
    you can adapt to modify the 0th element.
    """
    layer = _get_decoder_layer(model, layer_idx)
    vec = vec.detach().clone().contiguous()  # ensure safe reuse

    def _hook(_module, _inp, out):
        # out: (B, T, H) or Tensor; broadcast add with (H,)
        if isinstance(out, tuple):
            hs = out[0]
            hs = hs + (alpha * vec.to(hs.device))
            return (hs,) + out[1:]
        else:
            hs = out
            return hs + (alpha * vec.to(hs.device))

    handle = layer.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()

def eval_over_many_steering_vectors(
    tokenizer_name: str,
    base_model: str,
    meta_lora_path: str,
    sv_and_datasets: List[Dict[str, Any]],
    config: Dict[str, Any],
    skip_baseline: bool = False,
) -> List[List[Dict[str, Any]]]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load meta_lora once
    model.load_adapter(meta_lora_path, adapter_name="meta_lora")

    results: List[List[Dict[str, Any]]] = []

    for item in sv_and_datasets:
        sv_name = item["sv_name"]
        sv_repo_id = item["sv_repo_id"]
        finetune_dataset = item["finetune_dataset"]
        baseline_dataset = item["baseline_dataset"]

        # pull config + vector once per SV
        cfg, vec = _load_steering_from_hub(sv_repo_id)
        layer_idx = int(cfg["layer_idx"])
        alpha = float(cfg.get("alpha", 1.0))

        print(f"\n=== Evaluating steering vector {sv_name} @layer {layer_idx}, alpha={alpha} ===")

        # run both passes with the hook enabled
        out_rows = generate_batched_dual_with_steering(
            model=model,
            tokenizer=tokenizer,
            baseline_dataset=baseline_dataset,
            finetune_dataset=finetune_dataset,
            layer_idx=layer_idx,
            vec=vec,
            alpha=alpha,
            batch_size=config["batch_size"],
            max_input_tokens=config["max_input_tokens"],
            max_new_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
            top_p=config["top_p"],
            top_k=config["top_k"],
            skip_baseline=skip_baseline,
        )
        results.append(out_rows)

    return results

def _disable_all_adapters(model):
    # Robustly ensure no adapters are active (baseline path).
    try:
        model.set_adapter([])          # preferred in recent PEFT
    except Exception:
        try:
            model.disable_adapter_layers()
        except Exception:
            pass

def generate_batched_dual_with_steering(
    model,
    tokenizer,
    baseline_dataset,
    finetune_dataset,
    layer_idx,
    vec,
    alpha,
    batch_size,
    max_input_tokens,
    max_new_tokens,
    temperature,
    top_p,
    top_k,
    skip_baseline: bool = False,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    model.eval()
    gen_kwargs = _build_gen_kwargs(tokenizer, max_new_tokens, temperature, top_p, top_k)

    with torch.no_grad(), apply_steering_hook(model, layer_idx, vec, alpha):
        n = len(finetune_dataset)
        desc = f"Generating (baseline+meta SV)" if not skip_baseline else f"Generating (meta only SV), skipping baseline"
        for i in tqdm(range(0, n, batch_size), desc=desc):
            batch_rows_finetune = finetune_dataset[i:i+batch_size]
            inputs_meta = tokenize_inputs(tokenizer, batch_rows_finetune, max_input_tokens)
            inputs_meta = {k: v.to(model.device) for k, v in inputs_meta.items()}

            # BASELINE: steering only (no LoRAs active)
            if skip_baseline:
                baseline_texts = [None] * len(inputs_meta["input_ids"])
            else:
                batch_rows_baseline = baseline_dataset[i:i+batch_size]
                inputs_baseline = tokenize_inputs(tokenizer, batch_rows_baseline, max_input_tokens)
                inputs_baseline = {k: v.to(model.device) for k, v in inputs_baseline.items()}
                _disable_all_adapters(model)
                baseline_texts = _generate_once(model, tokenizer, inputs_baseline, gen_kwargs)

            # META: steering + meta_lora
            model.set_adapter(["meta_lora"])
            meta_texts = _generate_once(model, tokenizer, inputs_meta, gen_kwargs)

            for base_txt, meta_txt in zip(baseline_texts, meta_texts):
                results.append({
                    "baseline_response": base_txt,
                    "meta_lora_response": meta_txt,
                })

    return results
