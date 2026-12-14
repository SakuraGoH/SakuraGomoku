"""Observation encoding shared by self-play, replay and training.

Board state in C++ is passed to Python as a flat int8 array of length 225 where
`1` is the side to move's stone, `-1` the opponent's and `0` empty.

Planes (6, 15, 15):
    0  side-to-move stones
    1  opponent stones
    2  last move (made by the opponent of the side to move)
    3  the move before that (made by the side to move)
    4  side-to-move colour: 1.0 for black, 0.0 for white
    5  ply / 225
"""
from __future__ import annotations

import numpy as np

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
IN_PLANES = 7


def xy_to_action(x: int, y: int, board_size: int = BOARD_SIZE) -> int:
    return y * board_size + x


def action_to_xy(action: int, board_size: int = BOARD_SIZE) -> tuple[int, int]:
    return action % board_size, action // board_size


def _one_hot_plane(idx: np.ndarray, size: int = NUM_CELLS) -> np.ndarray:
    """(B,) int32 action indices (-1 for none) -> (B, 225) float32 planes."""
    b = idx.shape[0]
    plane = np.zeros((b, size), dtype=np.float32)
    valid = (idx >= 0) & (idx < size)
    if valid.any():
        plane[np.nonzero(valid)[0], idx[valid]] = 1.0
    return plane


def build_obs(
    cells: np.ndarray,
    to_move: np.ndarray,
    last_move: np.ndarray,
    prev_move: np.ndarray,
    ply: np.ndarray,
    board_size: int = BOARD_SIZE,
) -> np.ndarray:
    """Vectorised observation builder.

    Args:
        cells: (B, 225) int8, 1 = side to move, -1 = opponent.
        to_move: (B,) int8, 1 = black, -1 = white.
        last_move, prev_move: (B,) int32 action indices, -1 = none.
        ply: (B,) int32 move number already played.

    Returns:
        (B, 6, board_size, board_size) float32
    """
    cells = np.asarray(cells)
    if cells.ndim == 1:
        cells = cells[None, :]
    b = cells.shape[0]
    n = board_size * board_size
    cur = (cells == 1).astype(np.float32)
    opp = (cells == -1).astype(np.float32)
    last = _one_hot_plane(np.asarray(last_move, dtype=np.int32).reshape(b), n)
    prev = _one_hot_plane(np.asarray(prev_move, dtype=np.int32).reshape(b), n)
    colour = ((np.asarray(to_move, dtype=np.int8).reshape(b) == 1).astype(np.float32))[:, None]
    colour_plane = np.broadcast_to(colour, (b, n)).copy()
    ply_plane = np.broadcast_to(
        (np.asarray(ply, dtype=np.float32).reshape(b) / float(n))[:, None], (b, n)
    ).copy()
    # 第 7 个平面：棋盘内恒为 1，卷积的零填充外面是 0。
    # 没有它的话，"棋盘外"和"空点"在输入上完全一样，网络会把边角当成特殊局面，
    # 空盘时策略会异常偏向四角（零填充伪影）。
    board_mask = np.ones((b, n), dtype=np.float32)

    out = np.stack([cur, opp, last, prev, colour_plane, ply_plane, board_mask], axis=1)
    return out.reshape(b, IN_PLANES, board_size, board_size)


def encode_position(
    cells: np.ndarray,
    to_move: int,
    last_move: int,
    prev_move: int,
    ply: int,
    board_size: int = BOARD_SIZE,
) -> np.ndarray:
    """Single-position helper -> (6, 15, 15) float32."""
    return build_obs(
        np.asarray(cells, dtype=np.int8)[None, :],
        np.asarray([to_move], dtype=np.int8),
        np.asarray([last_move], dtype=np.int32),
        np.asarray([prev_move], dtype=np.int32),
        np.asarray([ply], dtype=np.int32),
        board_size,
    )[0]


def board_from_moves(moves, board_size: int = BOARD_SIZE):
    """Replay a move list -> (cells int8[225] side-to-move perspective, to_move)."""
    n = board_size * board_size
    grid = np.zeros(n, dtype=np.int8)  # 1 black, -1 white
    for i, mv in enumerate(moves):
        grid[mv] = 1 if i % 2 == 0 else -1
    to_move = 1 if len(moves) % 2 == 0 else -1
    cells = (grid * to_move).astype(np.int8)  # side-to-move perspective
    return cells, to_move


WIN_LEN = 5


def check_winner(grid: np.ndarray, board_size: int = BOARD_SIZE) -> int:
    """grid: (225,) with 1 black / -1 white / 0 empty. Returns 1, -1 or 0."""
    g = np.asarray(grid).reshape(board_size, board_size)
    for y in range(board_size):
        for x in range(board_size):
            v = g[y, x]
            if v == 0:
                continue
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                x2, y2 = x + dx * (WIN_LEN - 1), y + dy * (WIN_LEN - 1)
                if not (0 <= x2 < board_size and 0 <= y2 < board_size):
                    continue
                if all(g[y + dy * k, x + dx * k] == v for k in range(1, WIN_LEN)):
                    return int(v)
    return 0


def final_score_margin(moves, board_size: int = BOARD_SIZE) -> int:
    """Stone count difference (black - white) at game end."""
    grid = np.zeros(board_size * board_size, dtype=np.int8)
    for i, mv in enumerate(moves):
        grid[mv] = 1 if i % 2 == 0 else -1
    return int(grid.sum())
