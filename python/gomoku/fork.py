"""Fork 池：从历史 SGF 里挑选“胜率接近的中盘”，供自对弈续弈。

一轮的棋谱写在同一个 SGF collection 文件里，因此这里按"文件 -> 多局"解析，
并把棋谱常驻内存（只解析新文件），避免每次 fork 都重读大文件。
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np

from .config import Config
from .sgf import find_sgf_files, read_sgf_collection


class ForkPool:
    def __init__(
        self,
        sgf_root: str,
        cfg: Config,
        rng: np.random.Generator,
        max_games: int = 8000,
    ):
        self.root = sgf_root
        self.cfg = cfg
        self.rng = rng
        self.max_games = int(max_games)
        self.games: List[Tuple[List[int], List[float], str]] = []
        self.parsed: set = set()
        self.refresh()

    def refresh(self) -> int:
        """解析尚未读过的 SGF 文件，返回新增的对局数。"""
        files = find_sgf_files(self.root) if os.path.isdir(self.root) else []
        added = 0
        for path in files:
            if path in self.parsed:
                continue
            try:
                trees = read_sgf_collection(path)
            except Exception:  # noqa: BLE001 - 损坏棋谱跳过，不中断训练
                self.parsed.add(path)
                continue
            self.parsed.add(path)
            for tree in trees:
                moves = tree["moves"]
                if not moves:
                    continue
                values = tree["meta"].get("root_values") or []
                gid = str(tree["meta"].get("game_id") or os.path.basename(path))
                self.games.append((list(moves), [float(v) for v in values], gid))
                added += 1
        if len(self.games) > self.max_games:
            self.games = self.games[-self.max_games :]
        return added

    def __call__(self) -> Optional[Tuple[List[int], List[float], str, int]]:
        """返回 (前缀着法, 前缀根价值, 原局 id, fork 手数)；无法 fork 时返回 None。"""
        if not self.games:
            return None
        cfg = self.cfg.selfplay
        for _ in range(8):
            moves, values, gid = self.games[int(self.rng.integers(0, len(self.games)))]
            if len(moves) < cfg.fork_min_ply + 4:
                continue
            lo = max(1, int(cfg.fork_min_ply))
            hi = min(len(moves) - 2, int(cfg.fork_max_ply), len(values) - 1)
            if hi <= lo:
                continue
            cands = [
                p
                for p in range(lo, hi + 1)
                if abs(float(values[p])) <= float(cfg.fork_max_abs_value)
            ]
            if not cands:
                continue
            cands.sort(key=lambda p: abs(float(values[p])))
            pick = cands[: max(1, int(cfg.fork_candidates))]
            ply = int(pick[int(self.rng.integers(0, len(pick)))])
            return list(moves[:ply]), [float(v) for v in values[:ply]], gid, ply
        return None
