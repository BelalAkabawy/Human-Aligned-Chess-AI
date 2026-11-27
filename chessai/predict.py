"""Print top-k legal predictions for a FEN and the PRE-MOVE clock context."""
import argparse
import chess
import torch
from .encoding import board_planes, legal_mask, move_index
from .common import load_checkpoint, select_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fen", default=chess.STARTING_FEN)
    p.add_argument("--player", default="", help="Known player username from population training")
    p.add_argument("--adapted-embedding", default="")
    p.add_argument("--remaining", type=float, default=600, help="PRE-move remaining seconds")
    p.add_argument("--base", type=float, default=600, help="Initial clock seconds")
    p.add_argument("--increment", type=float, default=0, help="Increment seconds")
    p.add_argument("--move-number", type=float, default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    device = select_device(args.device)
    model, ck = load_checkpoint(args.checkpoint, device)
    board = chess.Board(args.fen)
    if board.is_game_over():
        p.error("Game is already over; there are no legal moves")
    player_id = ck["metadata"]["player_vocab"].get(args.player.casefold(), 0)
    emb = None
    if args.adapted_embedding:
        adapted = torch.load(args.adapted_embedding, weights_only=True, map_location=device)
        if adapted["target_player"] != ck["metadata"]["target_player"]:
            raise ValueError("Wrong player embedding for this checkpoint")
        emb = adapted["embedding"]
    raw_time = [args.remaining, args.remaining / max(args.base, 1), args.increment,
                float(args.move_number if args.move_number is not None else board.fullmove_number)]
    x = torch.tensor(board_planes(board)[None], device=device)
    legal = torch.tensor(legal_mask(board)[None], device=device)
    model.eval()
    with torch.inference_mode():
        logits = model(x, torch.tensor([player_id], device=device),
                       torch.tensor([raw_time], device=device), legal, embedding_override=emb)
        probs = logits.softmax(dim=1).squeeze(0)
    results = sorted(((float(probs[move_index(m, board.turn)].item()), m) for m in board.legal_moves),
                     reverse=True, key=lambda t: t[0])
    for score, move in results[:args.top_k]:
        print(f"{board.san(move):8s}  {move.uci():7s}  p={score:.3%}")


if __name__ == "__main__":
    main()
