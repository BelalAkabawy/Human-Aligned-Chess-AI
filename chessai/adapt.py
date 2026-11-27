"""Personalize by training ONLY a new 16D player embedding (no shared weights)."""
import argparse
import json
from pathlib import Path
import torch
from .common import load_checkpoint, seed_everything, select_device
from .engine import make_loader, run_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--target-player", required=True)
    p.add_argument("--budget", type=int, choices=(10, 20, 50, 100), default=20)
    p.add_argument("--out", default="runs/player_20.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--regularization", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)
    model, ck = load_checkpoint(args.checkpoint, device)
    target = args.target_player.casefold().strip()
    if ck["metadata"]["target_player"] != target:
        raise ValueError("Wrong target player. Re-run prepare with --target-player set to this player.")
    from .dataset import DecisionDataset, RECORD_DTYPE
    from torch.utils.data import DataLoader, Subset
    from .dataset import collate
    import numpy as np
    # Selection by game_id, not by sample count: the first budget distinct games.
    ds = DecisionDataset(args.data, "target_adapt")
    if not len(ds):
        raise ValueError("No target_adapt examples")
    records = np.memmap(ds.path, dtype=RECORD_DTYPE, mode="r")
    chronological_ids = ck["metadata"]["game_order"]["target_adapt"]
    if len(chronological_ids) < args.budget:
        raise ValueError(f"Only {len(chronological_ids)} adaptation games available, fewer than budget={args.budget}")
    chosen = set(int(g) for g in chronological_ids[:args.budget])
    indices = np.flatnonzero(np.isin(records["game_id"], list(chosen))).tolist()
    loader = DataLoader(Subset(ds, indices), batch_size=args.batch_size,
                        shuffle=True, num_workers=0, collate_fn=collate,
                        pin_memory=(device.type == "cuda"))
    val_loader = make_loader(args.data, "target_val", args.batch_size, device=device)
    for p0 in model.parameters():
        p0.requires_grad_(False)
    initial = model.population_embedding().detach().clone()
    personal = torch.nn.Parameter(initial.clone())
    opt = torch.optim.Adam([personal], lr=args.lr)
    best = float("inf")
    best_vector = initial.clone()
    stale = 0
    for epoch in range(1, args.epochs + 1):
        train_score = run_epoch(model, loader, device, optimizer=opt, embedding_override=personal,
                                regularization=lambda e: args.regularization * torch.sum((e - initial) ** 2))
        with torch.no_grad():
            val_score = run_epoch(model, val_loader, device, embedding_override=personal)
        print(json.dumps({"epoch": epoch, "train": train_score, "val": val_score}), flush=True)
        if val_score["nll"] < best:
            best, stale = val_score["nll"], 0
            best_vector = personal.detach().clone()
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping")
                break
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embedding": best_vector.cpu(), "target_player": target, "budget": args.budget,
                "trained_parameters": int(best_vector.numel()),
                "population_checkpoint": str(args.checkpoint), "validation_nll": best}, output)
    print(f"Saved {output}; adapted just {best_vector.numel()} parameters")


if __name__ == "__main__":
    main()
