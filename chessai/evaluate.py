"""Score population or target held-out decisions, and optionally an adapted embedding."""
import argparse
import json
import torch
from .common import load_checkpoint, select_device, batch_to_device
from .engine import make_loader, Score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("population_val", "population_test", "target_val", "target_test"), default="population_test")
    p.add_argument("--adapted-embedding", default="")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    device = select_device(args.device)
    model, ck = load_checkpoint(args.checkpoint, device)
    embedding = None
    if args.adapted_embedding:
        if not args.split.startswith("target"):
            p.error("Adapted embeddings may only be evaluated on a target split")
        adapted = torch.load(args.adapted_embedding, weights_only=True, map_location=device)
        if adapted["target_player"] != ck["metadata"]["target_player"]:
            raise ValueError("Adapted embedding target does not match checkpoint target")
        embedding = adapted["embedding"].detach()
    loader = make_loader(args.data, args.split, args.batch_size, device=device)
    model.eval()
    all_samples, after_opening, critical_time = Score(), Score(), Score()
    with torch.inference_mode():
        for batch in loader:
            batch = batch_to_device(batch, device)
            logits = model(batch["board"], batch["player"], batch["time"], batch["legal"], embedding_override=embedding)
            target = batch["target"]
            all_samples.add(logits, target)
            after = batch["ply"] > 10
            lowtime = batch["time"][:, 0] <= 60
            if after.any():
                after_opening.add(logits[after], target[after])
            if lowtime.any():
                critical_time.add(logits[lowtime], target[lowtime])
    print(json.dumps({"split": args.split, "adapted": embedding is not None,
                      "overall": all_samples.as_dict(), "after_ply10": after_opening.as_dict(),
                      "clock_at_most_60s": critical_time.as_dict()}, indent=2))


if __name__ == "__main__":
    main()
