"""Checkpoint, device, and reproducibility helpers."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from .model import HumanChessModel


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; try --device cpu")
    return device


def read_metadata(data_dir):
    return json.loads((Path(data_dir) / "metadata.json").read_text(encoding="utf-8"))


def create_model(metadata, *, blocks=4, use_time=True):
    return HumanChessModel(num_players=len(metadata["player_vocab"]), blocks=blocks,
                           use_time=use_time, time_mean=metadata["time_stats"]["mean"],
                           time_std=metadata["time_stats"]["std"])


def load_checkpoint(path, device="cpu"):
    obj = torch.load(path, map_location=device, weights_only=True)
    model = create_model(obj["metadata"], **obj["config"])
    model.load_state_dict(obj["model"])
    model.to(device)
    return model, obj


def batch_to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
