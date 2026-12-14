"""Shared data types passed between self-play, replay buffer and trainer."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Position:
    """One training sample (a single ply of a self-play game)."""

    obs: np.ndarray          # (6, 15, 15) uint8
    policy: np.ndarray       # (225,) float16, sums to 1 over legal moves
    value: float             # game outcome from mover's perspective (-1/0/+1)
    score: float             # final stone margin (mover perspective), normalised
    player: int              # 1 = black to move, -1 = white to move
    source: int = 0          # 0 fast, 1 full, 2 bad-move exploration
    root_value: float = 0.0  # 搜索根节点价值（短尺度目标）


@dataclass
class GameRecord:
    """A finished self-play game."""

    moves: List[int]                       # action indices, black first
    positions: List[Position]
    black_player: str = "new"
    white_player: str = "new"
    winner: int = 0                        # +1 black, -1 white, 0 draw
    score_margin: float = 0.0              # (black stones - white stones) / 10
    iteration: int = 0
    game_id: str = ""
    # 规则："free" = 无禁手；"renju" = 有禁手（仅黑：长连/四四/三三）
    rule: str = "free"
    forked_from: Optional[str] = None
    fork_ply: int = 0
    # per-ply root value estimate (mover perspective), for fork selection
    root_values: List[float] = field(default_factory=list)
    # per-ply root visit count (sims)，与 root_values 一一对应
    root_visits: List[int] = field(default_factory=list)
    notes: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.positions)


def result_value(winner: int, player: int, draw_value: float = 0.0) -> float:
    """Game result from the perspective of `player` (+1 black, -1 white)."""
    if winner == 0:
        return draw_value
    return 1.0 if winner == player else -1.0
