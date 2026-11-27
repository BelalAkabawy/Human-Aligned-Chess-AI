
"""Compare human move prediction across remaining-clock conditions."""

import argparse
import json
from pathlib import Path

import torch

from .common import (
    load_checkpoint,
    select_device,
    batch_to_device,
    read_metadata,
)
from .engine import make_loader, Score


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--data", required=True)
    p.add_argument("--with-time", required=True)
    p.add_argument("--without-time", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--out",
        default="runs/time_pressure_comparison.json",
    )

    args = p.parse_args()
    device = select_device(args.device)

    print(f"Device: {device}")

    # Load both trained models
    with_time, ck_time = load_checkpoint(
        args.with_time, device
    )

    without_time, ck_notime = load_checkpoint(
        args.without_time, device
    )

    # Verify experimental configuration
    if not with_time.use_time:
        raise ValueError("With-time checkpoint has time disabled.")

    if without_time.use_time:
        raise ValueError("No-time checkpoint has time enabled.")

    if ck_time["config"]["blocks"] != ck_notime["config"]["blocks"]:
        raise ValueError("Models have different architectures.")

    meta = read_metadata(args.data)

    for ck in (ck_time, ck_notime):
        if ck["metadata"]["player_vocab"] != meta["player_vocab"]:
            raise ValueError("Player vocabulary mismatch.")

        if ck["metadata"]["time_stats"] != meta["time_stats"]:
            raise ValueError("Time normalization mismatch.")

    print("With-time config:", ck_time["config"])
    print("Without-time config:", ck_notime["config"])

    with_time.eval()
    without_time.eval()

    loader = make_loader(
        args.data,
        "population_test",
        args.batch_size,
        device=device,
    )

    group_names = [
        "overall",
        "after_ply10",
        "clock_at_most_60s",
        "0_to_10s",
        "10_to_30s",
        "30_to_60s",
        "60_to_120s",
        "120_to_300s",
        "above_300s",
        "invalid_clock",
        "after_ply10_clock_at_most_60s",
    ]

    scores = {
        name: {
            "with_time": Score(),
            "without_time": Score(),
        }
        for name in group_names
    }

    counts = {name: 0 for name in group_names}

    print("Starting evaluation...")

    with torch.inference_mode():

        for step, batch in enumerate(loader, start=1):

            batch = batch_to_device(batch, device)

            board = batch["board"]
            player = batch["player"]
            time = batch["time"]
            legal = batch["legal"]
            target = batch["target"]

            # Raw remaining clock in seconds
            clock = time[:, 0]

            valid = torch.isfinite(clock) & (clock >= 0)
            after = batch["ply"] > 10

            # Predictions from both models
            logits_time = with_time(
                board, player, time, legal
            )

            logits_notime = without_time(
                board, player, time, legal
            )

            # Mutually exclusive clock intervals
            masks = {
                "overall": torch.ones_like(valid),
                "after_ply10": after,
                "clock_at_most_60s":
                    valid & (clock <= 60),

                "0_to_10s":
                    valid & (clock <= 10),

                "10_to_30s":
                    valid & (clock > 10) & (clock <= 30),

                "30_to_60s":
                    valid & (clock > 30) & (clock <= 60),

                "60_to_120s":
                    valid & (clock > 60) & (clock <= 120),

                "120_to_300s":
                    valid & (clock > 120) & (clock <= 300),

                "above_300s":
                    valid & (clock > 300),

                "invalid_clock": ~valid,

                "after_ply10_clock_at_most_60s":
                    after & valid & (clock <= 60),
            }

            for name, mask in masks.items():

                count = int(mask.sum().item())

                if count == 0:
                    continue

                counts[name] += count

                scores[name]["with_time"].add(
                    logits_time[mask],
                    target[mask],
                )

                scores[name]["without_time"].add(
                    logits_notime[mask],
                    target[mask],
                )

            if step % 200 == 0:
                print(f"Processed {step} batches")

    results = {}

    for name in group_names:

        if counts[name] == 0:
            results[name] = {"decisions": 0}
            continue

        a = scores[name]["with_time"].as_dict()
        b = scores[name]["without_time"].as_dict()

        results[name] = {
            "decisions": counts[name],
            "with_time": a,
            "without_time": b,
            "difference": {
                "top1_pp": round(
                    100 * (a["top1"] - b["top1"]), 4
                ),
                "top3_pp": round(
                    100 * (a["top3"] - b["top3"]), 4
                ),
                "nll": round(
                    a["nll"] - b["nll"], 6
                ),
            },
        }

    output = {
        "split": "population_test",
        "with_time_config": ck_time["config"],
        "without_time_config": ck_notime["config"],
        "results": results,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(output, indent=2))
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
