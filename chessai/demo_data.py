"""Create DUMMY PGNs strictly for a functional smoke test; NOT real training data."""
import argparse
import datetime as dt
import random
import chess
import chess.pgn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/demo.pgn")
    p.add_argument("--games", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rng = random.Random(args.seed)
    from pathlib import Path
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wt", encoding="utf-8") as handle:
        for n in range(args.games):
            game = chess.pgn.Game()
            game.headers.update({"Event": "Rated Rapid game", "Site": "Local synthetic fixture",
                                 "Date": (dt.date(2023, 1, 1) + dt.timedelta(days=n)).strftime("%Y.%m.%d"),
                                 "White": "DemoTarget" if n % 3 == 0 else f"TestWhite{n%7}",
                                 "Black": f"TestBlack{n%7}",
                                 "WhiteElo": "1800", "BlackElo": "1800", "TimeControl": "600+5", "Result": "*"})
            board, node = chess.Board(), game
            clocks = {chess.WHITE: 600.0, chess.BLACK: 600.0}
            for ply in range(28):
                if board.is_game_over():
                    break
                move = rng.choice(list(board.legal_moves))
                turn = board.turn
                board.push(move)
                node = node.add_variation(move)
                clocks[turn] = max(clocks[turn] - rng.randint(1, 7) + 5, 1)
                node.set_clock(clocks[turn])
            print(game, file=handle, end="\n\n")
    print(f"Created {args.games} synthetic games at {out}; use only for smoke testing")


if __name__ == "__main__":
    main()
