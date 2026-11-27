"""Parse Lichess PGN into reproducible, chronological whole-game partitions.

Requires python-chess. Supports uncompressed PGN and, with zstandard installed, .zst.
All %clk tags are after-move observations. The pre-move feature uses only the
previous post-move clock of the SAME player (or initial control for first turn).
"""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple
import numpy as np
import chess
import chess.pgn
from .dataset import RECORD_DTYPE
from .encoding import board_planes, packed_legal_mask, move_index

TARGET_ID_OFFSET = 1 << 31  # distinguish IDs from an optional second PGN file


class GameInfo(NamedTuple):
    index: int
    timestamp: str
    white: str
    black: str


@contextlib.contextmanager
def open_pgn(path):
    path = Path(path)
    if path.name.endswith(".zst"):
        try:
            import zstandard as zstd
        except ImportError as e:
            raise RuntimeError("To read .zst: pip install zstandard") from e
        with open(path, "rb") as stream:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(stream) as reader:
                import io
                with io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as handle:
                    yield handle
    elif path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            yield handle
    else:
        with open(path, "rt", encoding="utf-8", errors="replace") as handle:
            yield handle


def game_timestamp(game):
    headers = game.headers
    date = headers.get("UTCDate", headers.get("Date", ""))
    clock = headers.get("UTCTime", "00:00:00")
    try:
        stamp = dt.datetime.strptime(date + " " + clock, "%Y.%m.%d %H:%M:%S")
    except ValueError:
        return None
    return stamp.isoformat()


def valid_game(game, elo_low, elo_high, min_plies, excluded):
    h = game.headers
    if game.errors:
        return False
    if "rated" not in h.get("Event", "").lower() or "rapid" not in h.get("Event", "").lower():
        return False
    if h.get("Variant", "Standard").lower() not in ("standard", "chess"):
        return False
    if h.get("SetUp") == "1" or h.get("FEN"):
        return False
    if (h.get("WhiteTitle", "").upper() == "BOT" or h.get("BlackTitle", "").upper() == "BOT"):
        return False
    if h.get("White", "").casefold() in excluded or h.get("Black", "").casefold() in excluded:
        return False
    try:
        white_elo, black_elo = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return False
    if not (elo_low <= white_elo <= elo_high and elo_low <= black_elo <= elo_high):
        return False
    control = h.get("TimeControl", "")
    if not re.fullmatch(r"\d+\+\d+", control):  # excludes staged/multi-phase clocks
        return False
    if game_timestamp(game) is None:
        return False
    n = 0
    for node in game.mainline():
        n += 1
        # Incomplete clock trails cannot be accurately reconstructed.
        if node.clock() is None:
            return False
    return n >= min_plies


def iter_pgn_games(path):
    with open_pgn(path) as stream:
        index = 0
        while (game := chess.pgn.read_game(stream)) is not None:
            yield index, game
            index += 1


def collect_games(path, max_games, elo_low, elo_high, min_plies, excluded):
    infos = []
    scanned = 0
    for index, game in iter_pgn_games(path):
        scanned += 1
        if not valid_game(game, elo_low, elo_high, min_plies, excluded):
            continue
        infos.append(GameInfo(index, game_timestamp(game), game.headers["White"].casefold(),
                              game.headers["Black"].casefold()))
        if max_games is not None and len(infos) >= max_games:
            break
    print(f"Scanned {scanned:,} PGNs and accepted {len(infos):,} eligible games")
    return infos


def assign_splits(infos, target_player):
    pop = sorted((info for info in infos if target_player not in (info.white, info.black)),
                 key=lambda x: (x.timestamp, x.index))
    tar = sorted((info for info in infos if target_player and target_player in (info.white, info.black)),
                 key=lambda x: (x.timestamp, x.index))
    result = {}
    n = len(pop)
    edges = (int(n * .8), int(n * .9))
    for i, info in enumerate(pop):
        result[info.index] = "population_train" if i < edges[0] else "population_val" if i < edges[1] else "population_test"
    n = len(tar)
    edges = (int(n * .7), int(n * .8))
    for i, info in enumerate(tar):
        result[info.index] = "target_adapt" if i < edges[0] else "target_val" if i < edges[1] else "target_test"
    return result


def game_decisions(game, game_id, split, vocab, target_player):
    h = game.headers
    base, inc = (int(x) for x in h["TimeControl"].split("+"))
    clocks = {chess.WHITE: float(base), chess.BLACK: float(base)}
    board = game.board()
    moves = list(game.mainline())
    records = np.empty(len(moves), dtype=RECORD_DTYPE)
    filled = 0
    for ply, node in enumerate(moves, start=1):
        side = board.turn
        name = h["White" if side == chess.WHITE else "Black"].casefold()
        own_move = split.startswith("population") or name == target_player
        if own_move:
            move = node.move
            pre_clock = clocks[side]
            if pre_clock < 0:
                raise ValueError("Negative pre-move clock")
            records[filled]["board"] = board_planes(board)
            records[filled]["legal"] = packed_legal_mask(board)
            records[filled]["time"] = np.array([pre_clock, pre_clock / max(base, 1), inc, board.fullmove_number], dtype=np.float32)
            records[filled]["target"] = move_index(move, board.turn)
            records[filled]["player"] = vocab.get(name, 0) if split.startswith("population") else 0
            records[filled]["ply"] = ply
            records[filled]["game_id"] = game_id
            filled += 1
        # Move's current %clk is AFTER this move, never a predictor for this decision.
        clocks[side] = float(node.clock())
        board.push(node.move)
    return records[:filled]


def compute_time_stats(train_path):
    size = train_path.stat().st_size // RECORD_DTYPE.itemsize
    if not size:
        raise RuntimeError("No population training decisions. Supply more eligible PGN games.")
    records = np.memmap(train_path, dtype=RECORD_DTYPE, mode="r")
    s = np.zeros(4, dtype=np.float64)
    ss = np.zeros(4, dtype=np.float64)
    for start in range(0, size, 100_000):
        batch = records[start:start + 100_000]["time"].astype(np.float64)
        s += batch.sum(axis=0)
        ss += (batch ** 2).sum(axis=0)
    mean = s / size
    variance = np.maximum(ss / size - mean * mean, 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1
    return {"mean": mean.tolist(), "std": std.tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pgn", required=True, help="Input .pgn, .pgn.gz or .pgn.zst")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--target-pgn", default="", help="Optional separate PGN containing the target player's games")
    ap.add_argument("--max-target-games", type=int, default=1000)
    ap.add_argument("--min-elo", type=int, default=1600)
    ap.add_argument("--max-elo", type=int, default=2000)
    ap.add_argument("--min-plies", type=int, default=10)
    ap.add_argument("--target-player", default="", help="Hold this player out from population training")
    ap.add_argument("--exclude-players", default="", help="Optional file of bot usernames, one per line")
    args = ap.parse_args()
    if args.max_games is not None and args.max_games < 1:
        ap.error("--max-games must be positive")
    if args.target_pgn and not args.target_player.strip():
        ap.error("--target-pgn requires --target-player")
    if args.target_pgn and Path(args.target_pgn).resolve() == Path(args.pgn).resolve():
        ap.error("--target-pgn should be a different file from --pgn")
    target = args.target_player.casefold().strip()
    excluded = set()
    if args.exclude_players:
        excluded = {x.strip().casefold() for x in Path(args.exclude_players).read_text(encoding="utf-8").splitlines() if x.strip()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    infos = collect_games(args.pgn, args.max_games, args.min_elo, args.max_elo, args.min_plies, excluded)
    if args.target_pgn:
        # A target's entire game must not enter population training, even through their opponent.
        infos = [i for i in infos if target not in (i.white, i.black)]
        extra = collect_games(args.target_pgn, args.max_target_games, args.min_elo,
                              args.max_elo, args.min_plies, excluded)
        extra = [i._replace(index=i.index + TARGET_ID_OFFSET) for i in extra
                 if target in (i.white, i.black)]
        infos += extra
    assigned = assign_splits(infos, target)
    if not assigned:
        raise RuntimeError("No eligible games; verify the input contains rated Rapid PGNs with complete [%clk] tags")
    train_names = sorted({name for info in infos if assigned.get(info.index) == "population_train"
                          for name in (info.white, info.black)})
    vocab = {name: i + 1 for i, name in enumerate(train_names)}
    splits = ("population_train", "population_val", "population_test", "target_adapt", "target_val", "target_test")
    counts = Counter()
    handles = {}
    try:
        for split in splits:
            handles[split] = open(out / f"{split}.bin", "wb")
        sources = [(args.pgn, 0)]
        if args.target_pgn:
            sources.append((args.target_pgn, TARGET_ID_OFFSET))
        for path, offset in sources:
            last_selected_index = max((i - offset for i in assigned if offset <= i < offset + TARGET_ID_OFFSET), default=-1)
            if last_selected_index < 0:
                continue
            for index, game in iter_pgn_games(path):
                if index > last_selected_index:
                    break
                uid = index + offset
                if uid not in assigned:
                    continue
                split = assigned[uid]
                rec = game_decisions(game, uid, split, vocab, target)
                rec.tofile(handles[split])
                counts[split] += len(rec)
    finally:
        for handle in handles.values():
            handle.close()
    game_info_by_id = {info.index: info for info in infos}
    game_order = {split: [i for i, sp in sorted(assigned.items(),
                   key=lambda pair: (game_info_by_id[pair[0]].timestamp, pair[0])) if sp == split]
                  for split in splits}
    metadata = {
        "data_source": str(args.pgn),
        "target_source": str(args.target_pgn) if args.target_pgn else None,
        "filters": {"rated": True, "speed": "Rapid", "variant": "Standard", "elo_min": args.min_elo,
                    "elo_max": args.max_elo, "min_plies": args.min_plies, "complete_clocks": True},
        "split_strategy": "population chronological game 80/10/10; unseen target chronological game 70/10/20",
        "target_player": target,
        "player_vocab": vocab,
        "time_stats": compute_time_stats(out / "population_train.bin"),
        "decisions": dict(counts),
        "games": dict(Counter(assigned.values())),
        "game_order": game_order,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"games": metadata["games"], "decisions": metadata["decisions"],
                      "players_in_vocabulary": len(vocab), "time_stats": metadata["time_stats"]}, indent=2))
    if target and not counts["target_test"]:
        print("WARNING: target_test is empty; more target-player games are needed for evaluation.")


if __name__ == "__main__":
    main()
