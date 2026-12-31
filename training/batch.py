from collections.abc import Mapping
from typing import Any, NotRequired, TypedDict
import torch


class PreparedTrainingBatch(TypedDict):
    prg_data: Any
    texts: list[str]
    asns: list[int]
    aeg_data: NotRequired[Any]
    has_aeg: NotRequired[torch.Tensor]
    training_category_ids: list[int]
    training_stats: NotRequired[dict[str, float]]


def training_categories(batch: Mapping) -> list[int]:
    ids = batch.get("training_category_ids")
    if ids is None:
        prg = batch["prg_data"]
        ids = prg.get("training_category_ids") if isinstance(prg, Mapping) else getattr(prg, "training_category_ids", None)
    if ids is None:
        raise ValueError("training_category_ids is required")
    if isinstance(ids, torch.Tensor):
        return ids.tolist()
    return list(ids)


def prepare_training_batch(collated: Mapping) -> PreparedTrainingBatch:
    batch = dict(collated)
    batch["training_category_ids"] = training_categories(batch)
    return batch


def _move_input(value, device: torch.device):
    if isinstance(value, Mapping):
        return {key: _move_input(item, device) for key, item in value.items()}
    if hasattr(value, "to"):
        return value.to(device)
    return value


def move_prepared_batch(batch: PreparedTrainingBatch, device: torch.device) -> PreparedTrainingBatch:
    moved = dict(batch)
    for key in ("prg_data", "aeg_data", "has_aeg"):
        value = batch.get(key)
        if value is not None:
            moved[key] = _move_input(value, device)
    return moved
