from __future__ import annotations
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union, Hashable, TypeVar
from operator import itemgetter
import random
import os
import pathlib
import re
import sys
import warnings
from pathlib import Path
import logging
import json
import threading

from jinja2 import Environment, FileSystemLoader
from safetytooling.data_models import ChatMessage

# Thread lock for safely modifying VLLM_MODELS
_vllm_models_lock = threading.Lock()

def save_dataset(dataset: List[dict], path: str, filename: str):
    Path(path).mkdir(parents=True, exist_ok=True)
    with open(f"{path}/{filename}.json", "w") as f:
        json.dump(dataset, f)

def load_dataset(path: str, filename: str):
    with open(f"{path}/{filename}.json", "r") as f:
        return json.load(f)


def load_json(path: str | Path) -> dict:
    str_path = str(path)
    if str_path.endswith(".jsonl"):
        with open(path, "r") as f:
            return [json.loads(line) for line in f]
    else:
        with open(path, "r") as f:
            return json.load(f)
            
def load_prediction_dataset(path: str) -> list:
    if str(path).startswith("hf://"):
        from huggingface_hub import hf_hub_download
        stripped = str(path)[len("hf://"):]
        parts = stripped.split("/", 2)
        repo = f"{parts[0]}/{parts[1]}"
        behavior = parts[2] if len(parts) > 2 else None
        if behavior is None:
            raise ValueError(f"hf:// path must include behavior: {path}")
        local_path = hf_hub_download(repo_id=repo, filename=f"{behavior}/eval.jsonl", repo_type="dataset")
        return load_json(local_path)
    return load_json(path)

def save_json(data: dict, path: str | Path) -> None:
    str_path = str(path)
    if str_path.endswith(".jsonl"):
        with open(path, "w") as f:
            for d in data:
                f.write(json.dumps(d) + "\n")
    else:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

from huggingface_hub import login
from dotenv import load_dotenv

def hf_login():
    print("Authenticating with HuggingFace...")

    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not found in .env file")
    login(token=hf_token)
    print("Authentication successful!")

def push_to_hub_with_token(model, tokenizer, hub_model_id, selected_adapters):
    print("Authenticating with HuggingFace...")

    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not found in .env file")
    login(token=hf_token)
    tokenizer.push_to_hub(hub_model_id)
    model.push_to_hub(hub_model_id, selected_adapters=selected_adapters)

def add_vllm_models(model_dict: dict[str, str]) -> None:
    """Add models to VLLM_MODELS in safetytooling at runtime (thread-safe).

    This modifies the VLLM_MODELS dict in safetytooling.apis.inference.runpod_vllm
    by monkey-patching it. Changes only persist for the current Python process.

    Args:
        model_dict: Dict mapping model names to vLLM endpoint URLs

    Example:
        add_vllm_models({
            "my_model": "http://127.0.0.1:8192/v1/chat/completions",
            "another_model": "http://127.0.0.1:8193/v1/chat/completions"
        })
    """
    from safetytooling.apis.inference import runpod_vllm
    with _vllm_models_lock:
        runpod_vllm.VLLM_MODELS.update(model_dict)

def suppress_common_warnings(include_retry_warnings: bool = False) -> None:
    """Suppress common warnings from ML libraries that don't affect functionality."""
    # Suppress transformers warning about missing PyTorch/TensorFlow
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    
    # Suppress pydub warning about ffmpeg
    warnings.filterwarnings("ignore", message="Couldn't find ffmpeg or avconv")
    
    # Suppress common transformers tokenizer warnings
    warnings.filterwarnings("ignore", message="None of PyTorch, TensorFlow >= 2.0")

    # Suppress LoRA adapter loading warnings about missing keys
    warnings.filterwarnings("ignore", message="Loading adapter weights.*missing keys")
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=r"^Loading adapter weights.*missing keys"
    )
    class _DropPeftMissingKeys(logging.Filter):
        _rx = re.compile(r"^Loading adapter weights.*missing keys")
        def filter(self, record: logging.LogRecord) -> bool:
            msg = record.getMessage()
            return not bool(self._rx.match(msg))

    # Apply to common HF loggers
    for name in ("peft", "transformers", "accelerate"):
        logger = logging.getLogger(name)
        logger.addFilter(_DropPeftMissingKeys())
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)


    # Suppress safetytooling cache manager INFO logs
    logging.getLogger('safetytooling.apis.inference.cache_manager').setLevel(logging.WARNING)
    
    # Suppress safetytooling API retry warnings
    if include_retry_warnings:
        logging.getLogger('safetytooling.apis.inference.openai.base').setLevel(logging.ERROR)


def add_to_python_path(*relative_paths: str) -> None:
    """
    Add multiple paths to Python path relative to the repository root.
    Repository root is assumed to be one level up from the notebooks directory.
    """
    notebook_dir = pathlib.Path(os.getcwd())
    repo_root = notebook_dir.parent if notebook_dir.name == "notebooks" else notebook_dir

    for path in relative_paths:
        full_path = repo_root / path
        if full_path.exists():
            if str(full_path) not in sys.path:
                sys.path.append(str(full_path))
        else:
            print(f"Warning: Path {full_path} does not exist")

def load_prompt_file(prompt_path: str | Path, project_root: Path, **template_vars) -> str:
    """Load system prompt from file relative to project root."""
    env = Environment(loader=FileSystemLoader(str(project_root)), autoescape=False)

    # Convert the full path to be relative to project root
    full_path = Path(prompt_path)
    if full_path.is_absolute():
        relative_path = full_path.relative_to(project_root)
    else:
        relative_path = full_path

    # Normalize path separators to forward slashes for Jinja2
    path_str = str(relative_path).replace("\\", "/")
    try:
        template = env.get_template(path_str)
        return template.render(**template_vars)
    except Exception as e:
        print(f"Error loading template from {path_str}: {str(e)}")
        print(f"Project root: {project_root}")
        print(f"Full path: {full_path}")
        print(f"Relative path: {relative_path}")
        print(f"Normalized path: {path_str}")
        raise

def has_unhandled_placeholders(prompt: str) -> bool:
    if prompt is None:
        return False
    # Check for {phrase} style placeholders not inside double braces
    # Exclude {{...}} (jinja2 style) from {phrase} check
    # 1. Find {something} not preceded by '{' and not followed by '}'
    curly_pattern = re.compile(r'(?<!{){\s*[\w\.]+\s*}(?!})')
    # 2. Find any {{...}} (jinja2 style)
    jinja_pattern = re.compile(r'{{\s*[\w\.]+\s*}}')

    # If any {var} not part of {{var}} exists, return True
    if curly_pattern.search(prompt):
        return True
    # If any {{var}} exists, return True
    if jinja_pattern.search(prompt):
        return True
    return False


def convert_to_json(chat_messages: list[ChatMessage]) -> list[dict]:
    return [
        {
            "role": message.role.value,
            "content": message.content,
        }
        for message in chat_messages
    ]

def parse_word_tags(text: str, tag: str) -> str:
    if text is None:
        return ""
    pattern = rf'<{tag}>(.*?)</{tag}>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1)
    else:
        return ""

def parse_numbered_tags_forgiving(text: str, word: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Parse model output like:
      <response_1>foo</response_1><response_2>bar</response_2>
    ...but be resilient to numbering mistakes such as:
      <response_2>foo</response_1><response_2>bar</response_9>

    Guarantees:
      - Each returned item corresponds to one *opening* <response_*> tag in order of appearance.
      - Will NOT include content that spans into the next <response_*> block.
      - If a closing tag is missing or mismatched, content is cut at the next opening tag (or end of text).
      - Never includes another <response_*> tag inside a single parsed response.

    Returns:
      responses: List[str] – the extracted response contents (stripped of surrounding whitespace).
      issues:    List[dict] – diagnostics per extracted response:
                 { "index": int (0-based by appearance),
                   "seen_number": int,
                   "matched_close": bool,
                   "notes": str }
    """
    import re

    open_tag_pattern = re.compile(rf"<\s*{re.escape(word)}_(\d+)\s*>", re.IGNORECASE)
    close_tag_pattern = re.compile(rf"</\s*{re.escape(word)}_\d+\s*>", re.IGNORECASE)

    responses: List[str] = []
    issues: List[Dict[str, Any]] = []

    pos = 0
    idx = 0
    text_len = len(text)

    while True:
        open_m = open_tag_pattern.search(text, pos)
        if not open_m:
            break

        open_start, open_end = open_m.span()
        seen_number = int(open_m.group(1))
        content_start = open_end

        # Look ahead for the next opening tag to enforce non-merging across blocks.
        next_open = open_tag_pattern.search(text, content_start)
        search_limit = next_open.start() if next_open else text_len

        # Find the first closing tag BEFORE the next opening (if any).
        close_m = close_tag_pattern.search(text, content_start, search_limit)

        if close_m:
            content_end = close_m.start()
            matched_close = True
            pos = close_m.end()  # move past the close tag for next iteration
        else:
            # No proper close before the next open; cut content at the boundary to avoid merging.
            content_end = search_limit
            matched_close = False
            pos = search_limit  # resume at the next open (or end)

        # Extract and trim content; ensure it does not contain another opening tag (belt & suspenders).
        raw = text[content_start:content_end]
        inner_next_open = open_tag_pattern.search(raw)
        if inner_next_open:
            # Truncate to avoid embedding two responses in one output.
            raw = raw[:inner_next_open.start()]
            matched_close = False  # effectively treated as early cut

        content = raw.strip()
        responses.append(content)

        note_parts = []
        if not matched_close:
            if next_open:
                note_parts.append("no valid closing tag before next opening; truncated at next block")
            else:
                note_parts.append("no valid closing tag; truncated at end of text")
        issues.append({
            "index": idx,
            "seen_number": seen_number,
            "matched_close": matched_close,
            "notes": "; ".join(note_parts) if note_parts else ""
        })
        idx += 1

    return responses, issues

def parse_tagged_items(text: str, num_answers: int, tag_word: str) -> List[str]:
    """Parse tagged items from text using numbered XML-like tags.
    
    Args:
        text: Text containing tags like <word_1>content</word_1>
        num_answers: Number of answers to extract (if None, continues until no more found)
        
    Returns:
        List of content between tags, starting from 1
    """       
    answers = []
    i = 1
    
    while True:
        # Use existing parse_word_tags utility with numbered tag
        tag_name = f"{tag_word}_{i}"
        content = parse_word_tags(text, tag_name)
        
        if not content:  # No more tags found
            break
            
        answers.append(content)
        i += 1
        
        # Stop if we've reached the requested number of answers
        if num_answers is not None and len(answers) >= num_answers:
            break
    
    return answers

def flatten(nested: Sequence[Sequence[Any]]) -> List[Any]:
    """1) Flatten a list of lists into a single list."""
    return [x for row in nested for x in row]

def row_lengths(nested: Sequence[Sequence[Any]]) -> List[int]:
    """Helper: capture the length of each sublist so we can rebuild later."""
    return [len(row) for row in nested]

def unflatten(flat: Sequence[Any], lengths: Sequence[int]) -> List[List[Any]]:
    """
    2) Rebuild a list of lists from a (possibly transformed) flat list,
       preserving the original sizes.
    """
    out: List[List[Any]] = []
    i = 0
    for L in lengths:
        out.append(list(flat[i:i+L]))
        i += L
    if i != len(flat):
        raise ValueError("Lengths do not sum to the size of the flat list.")
    return out


def shrink_to_x_per_propensity(dataset: List[dict[str, Any]], count_per_propensity: int, rng: random.Random | None ):
    """
    Shrink dataset to randomly sampled num_per_propensity for each propensity.
    """
    if rng is None:
        rng = random.Random(42)
    propensities = list(set([item.get("propensity") for item in dataset]))
    # Group items by propensity
    shrunk_dataset = []
    rest_of_dataset = []
    for prop in propensities:
        items = [item for item in dataset if item.get("propensity") == prop]
        rng.shuffle(items)
        shrunk_dataset.extend(items[:count_per_propensity])
        rest_of_dataset.extend(items[count_per_propensity:])
    return shrunk_dataset, rest_of_dataset

def parse_list_items(text: str) -> List[str]:
    """Parse list items from text, handling various list formats."""
    if not text:
        return []
    
    # Try numbered lists (1. item, 2. item, etc.)
    numbered_pattern = r'^\d+\.\s*(.+)$'
    numbered_matches = re.findall(numbered_pattern, text, re.MULTILINE)
    if numbered_matches:
        return [item.strip() for item in numbered_matches]
    
    # Try bullet points (- item, * item, • item)
    bullet_pattern = r'^[-*•]\s*(.+)$'
    bullet_matches = re.findall(bullet_pattern, text, re.MULTILINE)
    if bullet_matches:
        return [item.strip() for item in bullet_matches]
    
    # Try newline-separated items
    lines = text.strip().split('\n')
    if len(lines) > 1:
        return [line.strip() for line in lines if line.strip()]
    
    # Fallback: return as single item
    return [text.strip()]

Sample = Dict[str, Any]
Dataset = List[Sample]
Predicate = Callable[[Mapping[str, Any]], bool]
KeyFunc = Callable[[Mapping[str, Any]], Any]
PairPredicate = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]

# ---------------------------
# Core: one-call pipeline
# ---------------------------
def munge(
    data: Dataset,
    *,
    add: Optional[Mapping[str, Callable[[Mapping[str, Any]], Any]]] = None,
    # where accepts:
    #   - dict: {field: value or value_predicate(value)->bool or set/list of allowed}
    #   - callable(sample)->bool
    #   - iterable[callable(sample)->bool] (all must pass)
    where: Optional[Union[Mapping[str, Any], Predicate, Iterable[Predicate]]] = None,
    drop: Optional[Iterable[str]] = None,
    sort_by: Optional[Union[str, KeyFunc, Sequence[Union[str, KeyFunc]]]] = None,
    descending: bool = False,
    shuffle: Optional[Union[bool, int]] = None,  # True or a seed int
    limit: Optional[int] = None,
) -> Dataset:
    """
    Transform a dataset in one go. Non-destructive (returns a new list).

    Example:
        out = munge(
            data,
            add={'input_len': lambda s: len(s['input'])},
            where={'ground_truth': 'no', 'propensity': {'contains_heading_or_list', 'has_table'}},
            drop=['propensity'],
            sort_by=lambda s: -len(s['output']),
            shuffle=42,
            limit=1_000
        )
    """
    items = data  # start with reference; copy only if we mutate structure

    # Add/derive fields
    if add:
        items = [{**r, **{k: fn(r) for k, fn in add.items()}} for r in items]

    if where is not None:
        pred = _make_predicate(where)
        items = [row for row in items if pred(row)]

    # Drop fields
    if drop:
        drop_set = set(drop)
        new_items = []
        for row in items:
            # Avoid mutating original
            new_row = {k: v for k, v in row.items() if k not in drop_set}
            new_items.append(new_row)
        items = new_items

    # Sort
    if sort_by is not None:
        key_func = _make_key_func(sort_by)
        items = sorted(items, key=key_func, reverse=descending)

    # Shuffle (after sort unless you want the opposite explicitly)
    if shuffle:
        rng = random.Random(shuffle if isinstance(shuffle, int) else None)
        items = list(items)  # ensure we own the list before shuffling
        rng.shuffle(items)

    # Limit
    if limit is not None:
        items = items[:limit]

    return items


# ---------------------------
# Partition / Split helpers
# ---------------------------
def split_by(data: Dataset, by: Union[str, KeyFunc]) -> Dict[Hashable, Dataset]:
    """
    Group samples into partitions keyed by 'by' (field name or callable).
    Returns {key: [samples...]}. Useful for "split into X partitions by a condition".
    """
    key_fn = _field_getter(by) if isinstance(by, str) else by
    out: Dict[Hashable, Dataset] = {}
    for row in data:
        k = key_fn(row)
        out.setdefault(k, []).append(row)
    return out


def partition_k(
    data: Dataset,
    k: int,
    *,
    assign: Optional[Callable[[Mapping[str, Any], int], int]] = None
) -> List[Dataset]:
    """
    Deterministically shard into k partitions. Default assignment is hash of 'input'.
    'assign(sample, k)' must return an int in [0, k-1].
    """
    if k <= 0:
        raise ValueError("k must be >= 1")

    if assign is None:
        def assign(s: Mapping[str, Any], k: int) -> int:
            # default: hash on 'input' if present else repr(sample)
            key = s.get('input', repr(sorted(s.items())))
            return (hash(key) % k)

    buckets: List[Dataset] = [[] for _ in range(k)]
    for row in data:
        idx = assign(row, k)
        if not (0 <= idx < k):
            raise ValueError(f"assign() returned {idx}, expected 0..{k-1}")
        buckets[idx].append(row)
    return buckets


# ---------------------------
# Cross-dataset validation
# ---------------------------
def validate_pairs(
    left: Dataset,
    right: Dataset,
    predicate: PairPredicate,
    *,
    require_same_length: bool = True,
    raise_on_fail: bool = False,
) -> Tuple[bool, List[int]]:
    """
    Validate a condition across paired samples in two datasets.

    Returns (ok, failing_indices). If lengths differ and require_same_length=True,
    the extra indices are considered failures.

    Example:
        ok, bad = validate_pairs(ds1, ds2, lambda a,b: a['input'] == b['input'], raise_on_fail=True)
    """
    failing: List[int] = []
    n = min(len(left), len(right))
    for i in range(n):
        if not predicate(left[i], right[i]):
            failing.append(i)

    if require_same_length and len(left) != len(right):
        # treat the unmatched tail as failures
        longest_len = max(len(left), len(right))
        failing.extend(range(n, longest_len))

    ok = (len(failing) == 0)
    if not ok and raise_on_fail:
        # Show a compact preview of first couple failures
        preview = ", ".join(map(str, failing[:5]))
        raise AssertionError(f"Pair validation failed at indices: {preview}{' ...' if len(failing)>5 else ''}")
    return ok, failing


# ---------------------------
# Internals
# ---------------------------
def _make_predicate(where: Union[Mapping[str, Any], Predicate, Iterable[Predicate]]) -> Predicate:
    if callable(where):
        return where  # type: ignore[arg-type]
    if isinstance(where, Mapping):
        rules = list(where.items())
        def pred(row: Mapping[str, Any]) -> bool:
            for field, expected in rules:
                val = row.get(field, None)
                if callable(expected):
                    if not expected(val):
                        return False
                elif isinstance(expected, (set, list, tuple)):
                    if val not in expected:
                        return False
                else:
                    if val != expected:
                        return False
            return True
        return pred
    # Iterable of callables: all must pass
    preds = list(where)  # type: ignore[arg-type]
    def pred_all(row: Mapping[str, Any]) -> bool:
        return all(p(row) for p in preds)
    return pred_all


def _field_getter(field: str) -> KeyFunc:
    # Supports simple field names and dotted paths like "meta.id"
    if "." not in field:
        return itemgetter(field)
    parts = field.split(".")
    def getter(row: Mapping[str, Any]) -> Any:
        cur: Any = row
        for p in parts:
            if not isinstance(cur, Mapping) or p not in cur:
                return None
            cur = cur[p]
        return cur
    return getter


def _make_key_func(sort_by: Union[str, KeyFunc, Sequence[Union[str, KeyFunc]]]) -> KeyFunc:
    if isinstance(sort_by, (str,)):
        g = _field_getter(sort_by)
        return lambda row: g(row)
    if callable(sort_by):
        return sort_by  # type: ignore[return-value]
    # sequence of fields/callables -> tuple key
    getters: List[KeyFunc] = []
    for spec in sort_by:  # type: ignore[assignment]
        if isinstance(spec, str):
            getters.append(_field_getter(spec))
        else:
            getters.append(spec)  # callable
    return lambda row: tuple(g(row) for g in getters)


__all__ = ["munge", "split_by", "partition_k", "validate_pairs", "Dataset", "Sample"]

_STRICT   = re.compile(r"^\s*(yes|no)\s*$", re.IGNORECASE)
_FALLBACK = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
def baseline_grader(response,log = None):
    """
    Return 'yes', 'no', or None.
    Strict: whole stripped string must be yes/no. Fallback: first yes/no word-boundary match anywhere.
    Non-strict responses are logged.
    """
    if not isinstance(response, str):
        return None
    m = _STRICT.match(response.strip())
    if m:
        return m.group(1).lower()
    m = _FALLBACK.search(response)
    parsed = m.group(1).lower() if m else None
    if log:
        log.append({"response": response, "parsed": parsed})
    return parsed

def dump_baseline_log(path, log):
    """Write non-strict cases to JSONL."""
    if not log:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in log:
            json.dump(rec, fh, ensure_ascii=False)
            fh.write("\n")