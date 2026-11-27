# Human-Aligned Chess AI — Version 1

A **PyTorch implementation** of the uploaded *Mathematical Modeling — TEMPO-2* proposal. The goal is to predict the **actual human move** (not Stockfish's best move), then personalize the policy for a previously unseen player with a small number of their earlier games.

## What is implemented

| Component | Implementation |
|---|---|
| Board representation | 18 × 8 × 8, 12 piece planes + turn + 4 castling-right planes + en passant |
| Player conditioning | 16-dimensional learned player embedding; unseen players start from the population mean |
| Time context | 4 **pre-move** inputs: remaining seconds, fraction of initial time, increment, full move number |
| Backbone | 64-channel residual CNN with 4 blocks by default or 6 using `--blocks 6` |
| Fusion | Context MLP: 16 player features + 4 clock features → 16 spatial context features |
| Policy | 8 × 8 × 73 action slots (4,672 total); mask illegal moves **before** softmax |
| Training | AdamW, cross-entropy for the recorded move, validation-based checkpoint, early stopping |
| Personalization | Freeze entire shared model; fit **only 16 parameters** for target player |
| Evaluation | Top-1, Top-3, NLL; after ply 10; clock ≤60 sec |
| Leakage controls | Split whole games chronologically; exclude target player's games from population dataset; train-only time statistics |
| Storage | Fixed-size binary training records, memory-mapped; compressed PGN read as a stream |

**Research choices**: The source document contains both 4-block and 6-block designs, and a 2-feature vs 4-feature time disagreement. This code chooses the detailed mathematical specification: **4 residual blocks and 4 clock features**, with `--blocks 6` available. The precise shared-parameter count depends on the chosen MLP/policy-head dimensions; **this implementation is ~358,521 shared parameters** (4 blocks), rather than claiming the document's 316,697 number. Embedding table parameter count depends on how many training players there are. Embedding-plus-adapter, full fine-tuning, LoRA, and multi-player research comparisons are **not yet implemented**.

## Windows 11 setup

From PowerShell in the extracted project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This avoids needing to run `Activate.ps1`. For NVIDIA GPUs, follow the [official PyTorch CUDA installation selector](https://pytorch.org/get-started/locally/) if the default `torch` installation lacks CUDA. Check with:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Use `python` in the commands below if your environment is already activated; otherwise replace it with `.\.venv\Scripts\python.exe`.

## 1. Get games

Obtain a standard rated PGN from the official [Lichess database](https://database.lichess.org/#standard_games). `.pgn`, `.pgn.gz`, and `.pgn.zst` are supported. The program selects only **Rated Rapid** games with **both players Elo 1600–2000**, valid dates, simple `base+increment` controls, at least 10 plies, and complete `%clk` annotations. The program checks explicit `BOT` title headers; to exclude other known bots, pass `--exclude-players bots.txt` (one username per line).

There are **two options**:

### Option A: One PGN including population and target-player games

```powershell
python -m chessai.prepare --pgn data/my_games.pgn --out data/processed --max-games 20000 --target-player YOUR_USERNAME
```

### Option B: Separate population PGN and target-player PGN (recommended)

```powershell
python -m chessai.prepare --pgn data/lichess_population.pgn.zst --target-pgn data/my_target_games.pgn --target-player YOUR_USERNAME --out data/processed --max-games 20000 --max-target-games 1000
```

`YOUR_USERNAME` is case-insensitive. The target player's **whole games** are excluded from population data, including their opponents' moves. With a separate target file, the **target player must appear in the target PGN**. Keep test games out of training and adaptation.

Target games are chronologically split into **70% available adaptation history, 10% validation, 20% final test**. Population games are split into **80% training, 10% validation, 10% final test**. A budget of 100 requires at least 100 target games in the earliest adaptation partition.

`metadata.json` stores player IDs, train-only clock normalization, exact game identifiers and chronology. Do not mix different prepared datasets with an old checkpoint.

## 2. Train the population model

```powershell
python -m chessai.train --data data/processed --epochs 15 --batch-size 128 --blocks 4 --lr 0.0003 --checkpoint runs/population.pt
```

Training outputs validation NLL and Top-1/Top-3 at each epoch; the best validation-NLL checkpoint is saved. For a 6-block variant, use `--blocks 6`.

### Evaluate population and unseen-player baseline

```powershell
python -m chessai.evaluate --data data/processed --checkpoint runs/population.pt --split population_test
python -m chessai.evaluate --data data/processed --checkpoint runs/population.pt --split target_test
```

Target evaluation without an adapted embedding uses the **mean learned population embedding**.

## 3. Adapt a new player (10, 20, 50, or 100 games)

```powershell
python -m chessai.adapt --data data/processed --checkpoint runs/population.pt --target-player YOUR_USERNAME --budget 20 --epochs 20 --out runs/target_20.pt
```

Only the **16D embedding** is optimized. All CNN, normalization, and policy weights stay frozen. The first 20 **chronological** adaptation games are used, and **target_val** determines the best embedding. Test games are untouched.

### Compare on the **identical** target test games

```powershell
python -m chessai.evaluate --data data/processed --checkpoint runs/population.pt --split target_test
python -m chessai.evaluate --data data/processed --checkpoint runs/population.pt --split target_test --adapted-embedding runs/target_20.pt
```

Look for an increase in Top-1 and reduction in NLL. These improvements are **hypotheses**, not guaranteed results. Record both scores.

## 4. Make legal-move predictions

```powershell
python -m chessai.predict --checkpoint runs/population.pt --remaining 120 --base 600 --increment 5 --player YOUR_USERNAME --top-k 5
```

For a personal model, append `--adapted-embedding runs/target_20.pt`.

For a particular position, add `--fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"`. The provided `--remaining` **must refer to the clock BEFORE the next move**. Predictions depend on actual training; a random or minimally trained checkpoint is not meaningful.

## 5. Time-awareness ablation

Train a **separate model with the identical data and seed** but zeroed clock context:

```powershell
python -m chessai.train --data data/processed --no-time --epochs 15 --batch-size 128 --blocks 4 --checkpoint runs/no_time.pt
python -m chessai.evaluate --data data/processed --checkpoint runs/no_time.pt --split target_test
```

For a rigorous paired comparison, use matched population and target evaluation splits, matched budgets, multiple seeds, and report per-player results rather than drawing conclusions from a single run. The time-ablation flag does not remove the four MLP input weights; it keeps model capacity matched.

## 6. Smoke test (no real data)

If you first want to test whether **PGN → preprocessing → training** works, generate **dummy random games**, strictly for software validation:

```powershell
python -m chessai.demo_data --games 80 --out data/demo.pgn
python -m chessai.prepare --pgn data/demo.pgn --out data/demo_processed --max-games 80 --target-player DemoTarget
python -m chessai.train --data data/demo_processed --epochs 1 --batch-size 16 --checkpoint runs/demo_population.pt
python -m chessai.adapt --data data/demo_processed --checkpoint runs/demo_population.pt --target-player DemoTarget --budget 10 --epochs 2 --out runs/demo_personal.pt
python -m chessai.evaluate --data data/demo_processed --checkpoint runs/demo_population.pt --split target_test --adapted-embedding runs/demo_personal.pt
```

**Do not report numbers from this fixture as chess-prediction research results.** The games are random and the sample is tiny.

## Important implementation notes

- `[%clk]` is an **after-move** value. Input time for a player's next move is the previous recorded **after-move clock** for that same player, or the initial time for their first turn. Increment is an input feature; it must **not** be added again to the already-updated previous clock. Incomplete-clock games are dropped rather than backfilled from the future.
- `12 + 1 + 4 + 1 = 18` planes; we do **not** add move-history planes. Both colors share a single absolute board orientation. A real-world extension should evaluate whether side-relative orientation improves generalization.
- 56 ray planes + 8 knight planes + 9 underpromotion planes = 73 per origin square. Queen promotion follows the matching ray move. Castling and en passant follow their source/destination geometry. The legality mask comes from `python-chess`.
- Player IDs in the population validation/test sets that were not seen during training use the population embedding mean, **not** randomly initialized or trained embeddings.
- Large PGN scans are I/O-intensive and may take substantial time. The dataset uses 1,764 bytes per *decision* on disk. Example: 1 million decisions ≈ 1.76 GB before checkpoints or dataset overhead.
- The `--max-games` cap applies to the **first accepted eligible games in source order**, not to a stratified random sample. If your target appears rarely in one big monthly archive, prefer `--target-pgn`.
- A validation set is required for training and adaptation. If there are too few target games to fill it, gather more games or use a research-approved revised split (do **not** tune on the test set).

## Package map

```text
chessai/encoding.py     board planes, 73-plane action mapping, legal mask
chessai/prepare.py      PGN filtering, chronology, streaming binary records
chessai/dataset.py      memory-mapped PyTorch dataset
chessai/model.py        residual CNN + player/time fusion + policy head
chessai/train.py        population pretraining + checkpointing
chessai/adapt.py        frozen-network, embedding-only personalization
chessai/evaluate.py     NLL / Top-1 / Top-3 + diagnostic groups
chessai/predict.py      top legal moves in a FEN
chessai/demo_data.py    synthetic fixture PGNs
chessai/engine.py       shared evaluation/training engine
chessai/common.py       checkpoint/device utilities
tests/                  unit tests
```

## Verification status

The CNN forward/backward, packed action-mask representation, no-time ablation, population training CLI, held-out evaluation CLI, and frozen-16-parameter adaptation CLI have been tested with **synthetic preprocessed decision records**. The complete PGN-dependent pathway and chess rule/action tests require `python-chess`, which was not available in the build container; run `pytest -q` after installing `requirements.txt` to verify those tests locally. **No actual Lichess population model has been trained by this package yet.**

## Next experiments from the proposal

1. Train population with 2k, then 20k real rated Rapid games; log runs, seeds and wall-clock time.
2. Compare a no-time control, then embedding-only target budgets 10/20/50/100.
3. Add embedding+adapter, full fine-tuning (fair budgets), and perhaps low-rank variants.
4. Evaluate across many held-out players and report CIs, clock-pressure slices and failure cases.
