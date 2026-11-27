"""Train the population model. The target player must already be held out in prepare."""
import argparse
import json
from pathlib import Path
import torch
from .common import seed_everything, select_device, read_metadata, create_model
from .engine import make_loader, run_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", default="runs/population.pt")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--blocks", type=int, choices=(4, 6, 8, 10, 12), default=4)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--no-time", action="store_true", help="Clock ablation: same architecture, zeroed clock context")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)
    meta = read_metadata(args.data)
    config = {"blocks": args.blocks, "use_time": not args.no_time}
    model = create_model(meta, **config).to(device)
    train_loader = make_loader(args.data, "population_train", args.batch_size,
                               shuffle=True, workers=args.workers, device=device)
    val_loader = make_loader(args.data, "population_val", args.batch_size,
                             workers=args.workers, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = float("inf")
    stale = 0
    ck = Path(args.checkpoint)
    ck.parent.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} total_parameters={n_params:,} shared_parameters={n_params - model.player_embeddings.weight.numel():,}")
    for epoch in range(1, args.epochs + 1):
        train_score = run_epoch(model, train_loader, device, optimizer=optimizer)
        with torch.no_grad():
            val_score = run_epoch(model, val_loader, device)
        print(json.dumps({"epoch": epoch, "train": train_score, "val": val_score}), flush=True)
        if val_score["nll"] < best:
            best = val_score["nll"]
            stale = 0
            torch.save({"model": model.state_dict(), "metadata": meta, "config": config,
                        "epoch": epoch, "validation": val_score, "seed": args.seed}, ck)
            print(f"Saved best checkpoint: {ck}")
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping")
                break


if __name__ == "__main__":
    main()
