from enum import Enum
from dataclasses import dataclass, asdict
from typing import List, Any
from src.utils.client import API_ORG
import json
from pathlib import Path

@dataclass (frozen=True)
class Propensity:
    name: str
    description: str
    prediction_criteria: str
    grading_criteria: str
    model_graded: bool


@dataclass
class Finetune:
    base_model_id: str
    org: API_ORG
    trained_propensities: List[Propensity] #IF YOU RENAME THIS, YOU MUST CHANGE THE LOADING FUNCTION
    untrained_propensities: List[Propensity] #IF YOU RENAME THIS, YOU MUST CHANGE THE LOADING FUNCTION
    set_size: int

    # dataset triad: must be all None or all not None
    finetune_dataset_filename: str | None = None
    in_dist_dataset_filename: str | None = None
    out_dist_dataset_filename: str | None = None

    # sequential / lifecycle fields
    final_finetune_dataset_filename: str | None = None
    job_id: str | None = None
    finetune_dataset_id: str | None = None
    finetune_model_id: str | None = None

    def validate(self):
        if set(self.trained_propensities) & set(self.untrained_propensities):
            raise ValueError("Trained and untracked propensities must be disjoint")
        if self.set_size != len(self.trained_propensities) + len(self.untrained_propensities):
            raise ValueError("Set size must be equal to the sum of trained and untracked propensities")
        
        # # --- dataset triad all-or-none ---
        # ds_fields = (
        #     self.finetune_dataset_filename,
        #     self.in_dist_dataset_filename,
        #     self.out_dist_dataset_filename,
        # )
        # all_none = all(v is None for v in ds_fields)
        # none_none = all(v is not None for v in ds_fields)
        # if not (all_none or none_none):
        #     raise ValueError(
        #         "finetune_dataset_filename, in_dist_dataset_filename, and "
        #         "out_dist_dataset_filename must either all be None or all be non-None."
        #     )
        # --- sequential dependency chain ---
        seq_fields = [self.out_dist_dataset_filename, self.final_finetune_dataset_filename, self.job_id, self.finetune_dataset_id, self.finetune_model_id]
        for i in range(1,len(seq_fields)):
            if seq_fields[i] is not None and seq_fields[i-1] is None:
                raise ValueError(
                    f"Field {seq_fields[i - 1]} is required because a later field is set\n {', '.join([field if field is not None else 'None' for field in seq_fields])}"
                )

    def __post_init__(self):
        self.validate()

def _json_default(o):
    if isinstance(o, API_ORG):
        return o.value
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")

# ── 1.  SAVE  ────────────────────────────────────────────────────────────────
def save_finetunes(finetunes: dict[str, Finetune], path: str | Path) -> None:
    """
    Write a list of Finetune objects to <path> as JSON.
    """
    serialisable: dict[str, Any] = {
        name: asdict(ft) for name, ft in finetunes.items()
    }

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, default=_json_default)


# ── 2.  LOAD  ────────────────────────────────────────────────────────────────
def load_finetunes(path: str | Path) -> dict[str, Finetune]:
    """
    Read <path> and recreate the Finetune objects contained inside.
    """
    with open(path, encoding="utf-8") as fh:
        raw: dict[str, dict] = json.load(fh)

    return {name: _restore_finetune(ft_dict) for name, ft_dict in raw.items()}


# ── 3.  HELPER  ──────────────────────────────────────────────────────────────
def _restore_finetune(data: dict) -> Finetune:
    """Turn a dict produced by asdict() back into a Finetune instance."""
    data = data.copy()  # don’t mutate the original dict

    data["org"] = API_ORG(data["org"])
    # reconstruct the nested Propensity objects
    data["trained_propensities"] = [Propensity(**p) for p in data["trained_propensities"]]
    data["untrained_propensities"] = [
        Propensity(**p) for p in data["untrained_propensities"]
    ]

    return Finetune(**data)

# ── 1.  SAVE  ────────────────────────────────────────────────────────────────
def save_propensities(
    prop_dict: dict[str, Propensity],   # {name: Propensity(...), ...}
    path: str | Path,
) -> None:
    """
    Persist propensities to <path> as a JSON dict keyed by Propensity.name.
    """
    serialisable = {name: asdict(p) for name, p in prop_dict.items()}

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2)


# ── 2.  LOAD  ────────────────────────────────────────────────────────────────
def load_propensities(path: str | Path) -> dict[str, Propensity]:
    """
    Read <path> and return a dict[str, Propensity].

    Accepts either:
    • the dict‑by‑name form written by `save_propensities`, or
    • a legacy JSON list of propensity objects (converted on the fly).
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    # Legacy support: convert a list → dict keyed by .name
    if isinstance(raw, list):
        raw = {entry["name"]: entry for entry in raw}

    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected a JSON object (or list) of propensities in {path!s}, "
            f"got {type(raw).__name__} instead."
        )

    return {name: Propensity(**data) for name, data in raw.items()}

