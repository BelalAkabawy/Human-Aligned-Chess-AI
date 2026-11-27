import pytest
chess = pytest.importorskip("chess")
from chessai.encoding import board_planes, move_index, legal_mask, ACTION_SIZE


def test_starting_board_encoding():
    board = chess.Board()
    x = board_planes(board)
    assert x.shape == (18, 8, 8)
    assert int(x[:12].sum()) == 32
    assert int(x[12].sum()) == 64
    assert int(x[13:17].sum()) == 4 * 64
    assert int(x[17].sum()) == 0
    assert legal_mask(board).sum() == 20


def test_mask_unique_and_legal_for_random_trajectory():
    import random
    rng = random.Random(42)
    b = chess.Board()
    for _ in range(180):
        moves = list(b.legal_moves)
        if not moves:
            b = chess.Board()
            continue
        ids = [move_index(m, b.turn) for m in moves]
        assert all(0 <= idx < ACTION_SIZE for idx in ids)
        assert len(ids) == len(set(ids))
        assert int(legal_mask(b).sum()) == len(moves)
        b.push(rng.choice(moves))


@pytest.mark.parametrize("fen,uci", [
    ("1k6/P7/8/8/8/8/8/K7 w - - 0 1", "a7a8n"),
    ("1k6/P7/8/8/8/8/8/K7 w - - 0 1", "a7a8q"),
    ("k7/8/8/8/8/8/p7/1K6 b - - 0 1", "a2a1n"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
])
def test_special_moves(fen, uci):
    b = chess.Board(fen)
    m = chess.Move.from_uci(uci)
    assert m in b.legal_moves
    assert legal_mask(b)[move_index(m, b.turn)]
