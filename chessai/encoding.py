"""Stable 18-plane board and AlphaZero-style 8*8*73 action encoding.

Square convention: plane row 0 = rank 1, column 0 = file a, for BOTH sides.
Directional planes use fixed absolute board directions; underpromotion files
are also absolute, while promotion rank direction follows the pawn's color.
"""
from __future__ import annotations
import numpy as np
import chess

from .constants import CHANNELS, ACTION_PLANES, ACTION_SIZE, PACKED_MASK_BYTES
PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
# (file delta, rank delta): north, northeast, east, southeast, south, southwest, west, northwest
RAYS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
KNIGHTS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def board_planes(board: chess.Board) -> np.ndarray:
    """12 piece channels, turn channel, 4 castling channels, 1 en-passant channel."""
    x = np.zeros((CHANNELS, 8, 8), dtype=np.uint8)
    for square, piece in board.piece_map().items():
        color_offset = 0 if piece.color == chess.WHITE else 6
        x[color_offset + PIECES.index(piece.piece_type), chess.square_rank(square), chess.square_file(square)] = 1
    x[12] = int(board.turn == chess.WHITE)
    for plane, flag in ((13, board.has_kingside_castling_rights(chess.WHITE)),
                        (14, board.has_queenside_castling_rights(chess.WHITE)),
                        (15, board.has_kingside_castling_rights(chess.BLACK)),
                        (16, board.has_queenside_castling_rights(chess.BLACK))):
        x[plane] = int(flag)
    if board.ep_square is not None:
        x[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1
    return x


def move_index(move: chess.Move, turn: chess.Color) -> int:
    """Encode a legal standard chess move in [0, 4672)."""
    ff, fr = chess.square_file(move.from_square), chess.square_rank(move.from_square)
    tf, tr = chess.square_file(move.to_square), chess.square_rank(move.to_square)
    df, dr = tf - ff, tr - fr
    if move.promotion in UNDERPROMOTIONS:
        expected_rank_step = 1 if turn == chess.WHITE else -1
        if dr != expected_rank_step or df not in (-1, 0, 1):
            raise ValueError(f"Invalid underpromotion geometry: {move.uci()}")
        plane = 64 + UNDERPROMOTIONS.index(move.promotion) * 3 + (df + 1)
    elif (df, dr) in KNIGHTS:
        plane = 56 + KNIGHTS.index((df, dr))
    else:
        distance = max(abs(df), abs(dr))
        if distance not in range(1, 8):
            raise ValueError(f"Move geometry outside 73-plane encoding: {move.uci()}")
        for direction, (dx, dy) in enumerate(RAYS):
            if df == dx * distance and dr == dy * distance:
                plane = direction * 7 + distance - 1
                break
        else:
            raise ValueError(f"Unknown move geometry: {move.uci()}")
    return (fr * 8 + ff) * ACTION_PLANES + plane


def legal_mask(board: chess.Board) -> np.ndarray:
    m = np.zeros(ACTION_SIZE, dtype=np.uint8)
    for move in board.legal_moves:
        index = move_index(move, board.turn)
        if m[index]:
            raise ValueError(f"Action collision at index {index}: {move.uci()}")
        m[index] = 1
    return m.astype(bool)


def packed_legal_mask(board: chess.Board) -> np.ndarray:
    return np.packbits(legal_mask(board), bitorder="little")


def unpack_legal_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1, count=ACTION_SIZE, bitorder="little").astype(bool)
