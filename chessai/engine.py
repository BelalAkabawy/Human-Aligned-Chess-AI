"""Shared train/evaluation loops with legal-move-only Top-1/Top-3 metrics."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .common import batch_to_device
from .dataset import DecisionDataset, collate


@dataclass
class Score:
    decisions: int = 0
    nll_sum: float = 0.0
    correct1: int = 0
    correct3: int = 0

    def add(self, logits, target, loss_sum=None):
        n = target.size(0)
        self.decisions += n
        self.nll_sum += float(F.cross_entropy(logits, target, reduction="sum").detach().item()) if loss_sum is None else loss_sum
        top = logits.topk(3, dim=1).indices
        self.correct1 += int((top[:, 0] == target).sum().item())
        self.correct3 += int((top == target.unsqueeze(1)).any(dim=1).sum().item())

    def as_dict(self):
        if self.decisions == 0:
            return {"decisions": 0, "nll": None, "top1": None, "top3": None}
        return {"decisions": self.decisions, "nll": round(self.nll_sum / self.decisions, 6),
                "top1": round(self.correct1 / self.decisions, 6),
                "top3": round(self.correct3 / self.decisions, 6)}


def make_loader(data_dir, split, batch_size, *, shuffle=False, workers=0, device=None):
    ds = DecisionDataset(data_dir, split)
    if not len(ds):
        raise ValueError(f"{split} is empty. Supply more qualifying data.")
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=collate, pin_memory=bool(device and device.type == "cuda"),
                      persistent_workers=workers > 0)


def run_epoch(model, loader, device, optimizer=None, embedding_override=None, regularization=None):
    if optimizer is None:
        model.eval()
    elif embedding_override is None:
        model.train()
    else:
        model.eval()  # keep population BatchNorm running statistics fixed during adaptation
    metrics = Score()
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(batch["board"], batch["player"], batch["time"], batch["legal"],
                           embedding_override=embedding_override)
            loss = F.cross_entropy(logits, batch["target"])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                update_loss = loss + (regularization(embedding_override) if regularization is not None else 0.)
                update_loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.)
                optimizer.step()
        metrics.add(logits.detach(), batch["target"], loss_sum=float(loss.detach().item()) * batch["target"].size(0))
    return metrics.as_dict()
