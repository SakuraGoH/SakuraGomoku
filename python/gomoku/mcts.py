"""C++ MCTS 的 Python 桥接：参数映射、批量推理、先验构造。

设计要点
--------
C++ 侧只负责树的选择/扩展/回传；神经网络的批量推理由 Python 驱动，
这样一次前向可以摊薄多个对局、多个叶子的 GPU 开销。
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import SearchConfig
from .features import IN_PLANES, NUM_CELLS, build_obs, encode_position

try:  # 编译产物（scripts/build_cpp.sh）
    from . import _gomoku_cpp as cpp
except ImportError as exc:  # pragma: no cover - 仅在未编译时触发
    raise ImportError(
        "C++ extension _gomoku_cpp is missing; build it first with scripts/build_cpp.sh."
    ) from exc


def make_params(cfg: SearchConfig) -> "cpp.Params":
    """把 dataclass 配置翻译成 C++ Params。"""
    p = cpp.Params()
    p.c_puct = float(cfg.c_puct)
    p.c_puct_root = float(cfg.c_puct_root)
    p.root_bonus = float(cfg.root_bonus)
    p.root_visit_floor = int(cfg.root_visit_floor)
    p.root_floor_topk = int(getattr(cfg, "root_floor_topk", 8))
    p.fpu_reduction = float(cfg.fpu_reduction)
    p.dirichlet_alpha = float(cfg.dirichlet_alpha)
    p.dirichlet_eps = float(cfg.dirichlet_eps)
    p.prune_forced = bool(cfg.prune_forced)
    p.tt_enabled = bool(cfg.tt_enabled)
    p.tt_max_entries = int(cfg.tt_max_entries)
    p.tt_min_visits = int(cfg.tt_min_visits)
    p.graph_search = bool(getattr(cfg, "graph_search", True))
    p.rule = int(getattr(cfg, "rule", 0))
    p.symmetry_prune = bool(getattr(cfg, "symmetry_prune", True))
    p.symmetry_ply_limit = int(getattr(cfg, "symmetry_ply_limit", 6))
    p.virtual_loss = float(cfg.virtual_loss)
    return p


def make_tt(cfg: SearchConfig) -> "cpp.TT":
    return cpp.TT(int(cfg.tt_max_entries))


def priors_from_logits(
    logits: np.ndarray, legal: np.ndarray, temperature: float = 1.0
) -> np.ndarray:
    """(B,225) logits + 合法掩码 -> (B,225) 概率（非法点严格为 0）。"""
    x = np.array(logits, dtype=np.float32, copy=True)
    legal_bool = legal.astype(bool)
    x[~legal_bool] = -1e9
    if temperature != 1.0:
        x /= float(temperature)
    x -= x.max(axis=1, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    e[~legal_bool] = 0.0
    s = e.sum(axis=1, keepdims=True)
    s[s <= 0] = 1.0
    return (e / s).astype(np.float32)


def obs_from_leaf_batch(batch: dict) -> np.ndarray:
    """把 C++ collect() 的叶子转成网络输入 (n,6,15,15) float32。"""
    n = int(batch["n"])
    if n == 0:
        return np.zeros((0, IN_PLANES, 15, 15), dtype=np.float32)
    cells = batch["cells"].astype(np.int8)
    to_move = batch["to_move"].astype(np.int8)
    rel = (cells * to_move[:, None]).astype(np.int8)  # 转成“行棋方视角”
    return build_obs(rel, to_move, batch["last_move"], batch["prev_move"], batch["ply"])


def obs_from_tree(tree) -> Tuple[np.ndarray, int, int, int, int]:
    """当前根局面 -> 单条观测 + (to_move, last, prev, ply)。"""
    cells = tree.current_cells()
    to_move = int(tree.side_to_move())
    last = int(tree.last_move())
    prev = int(tree.prev_move())
    ply = int(tree.ply())
    rel = (cells * np.int8(to_move)).astype(np.int8)
    obs = encode_position(rel, to_move, last, prev, ply)
    return obs, to_move, last, prev, ply


class NetEvaluator:
    """把一组网络包装成批量评估器；支持按行选择不同网络（gate 用）。"""

    def __init__(self, nets: Sequence, device: str = "cuda", bf16: bool = True):
        import torch

        self.torch = torch
        self.nets = list(nets) if isinstance(nets, (list, tuple)) else [nets]
        for n in self.nets:
            n.eval()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.bf16 = bool(bf16) and self.device.type == "cuda"

    @property
    def n_nets(self) -> int:
        return len(self.nets)

    def _run(self, k: int, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        t = torch.from_numpy(np.ascontiguousarray(obs)).to(self.device, non_blocking=True)
        net = self.nets[k]
        with torch.no_grad():
            if self.bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = net(t)
            else:
                out = net(t)
            logits = out["policy"].float().cpu().numpy()
            values = out["value"].float().cpu().numpy()
        return logits, values

    def __call__(
        self, obs: np.ndarray, which: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        b = obs.shape[0]
        logits = np.empty((b, NUM_CELLS), dtype=np.float32)
        values = np.empty((b,), dtype=np.float32)
        if b == 0:
            return logits, values
        if which is None or len(self.nets) == 1:
            logits[:], values[:] = self._run(0, obs)
        else:
            which = np.asarray(which)
            for k in np.unique(which):
                idx = np.nonzero(which == k)[0]
                if idx.size == 0:
                    continue
                lg, vv = self._run(int(k), obs[idx])
                logits[idx] = lg
                values[idx] = vv
        return logits, values


def build_leaf_arrays(
    parts: List[Tuple[object, dict]], total: int
) -> Tuple[np.ndarray, np.ndarray]:
    """把多个 (slot, batch) 拼成一个连续数组，返回 (obs, legal)。"""
    cells = np.empty((total, NUM_CELLS), dtype=np.int8)
    to_move = np.empty(total, dtype=np.int8)
    last = np.empty(total, dtype=np.int32)
    prev = np.empty(total, dtype=np.int32)
    ply = np.empty(total, dtype=np.int32)
    legal = np.empty((total, NUM_CELLS), dtype=np.uint8)
    off = 0
    for _, b in parts:
        n = int(b["n"])
        cells[off : off + n] = b["cells"]
        to_move[off : off + n] = b["to_move"]
        last[off : off + n] = b["last_move"]
        prev[off : off + n] = b["prev_move"]
        ply[off : off + n] = b["ply"]
        legal[off : off + n] = b["legal"]
        off += n
    rel = (cells * to_move[:, None]).astype(np.int8)
    obs = build_obs(rel, to_move, last, prev, ply)
    return obs, legal
