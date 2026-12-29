"""回放缓冲：按迭代写 npz shard，惰性加载 + 二面体对称增强。

设计要点
--------
* 一个迭代一个 shard：``shard_dir/iter_00007.npz``，同目录 ``iter_00007.json``
  记录每局元数据（game_id / winner / forked_from / fork_ply / length）。
* 变长棋谱用扁平 ``moves_data``（int16）+ ``moves_offsets``（int32）表达，
  **不使用 object 数组**，因此读写都不需要 pickle。
* 采样按 shard 样本数加权、有放回；只把命中的 shard 读入内存，并用 LRU
  缓存最近 3 个 shard，不会一次性载入全部数据。
* 纯 numpy 实现（不依赖 torch）；采样只做内存变换，绝不改写 shard 文件。
* ``augment=True`` 时对每个样本独立施加 8 种二面体变换之一，obs 的空间平面
  （0..3）与 policy 必须使用**同一个**变换；plane4/plane5 为常量平面，保持
  不变。``legal_mask`` 由最终（增强后）的 obs 计算，保证与返回的 obs 自洽。
"""
from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np

from .features import BOARD_SIZE, IN_PLANES, NUM_CELLS
from .sgf import write_games as _write_games_sgf
from .types import GameRecord

__all__ = ["ReplayBuffer", "apply_dihedral", "NUM_SYMMETRIES", "BufferExhausted"]


class BufferExhausted(RuntimeError):
    """所有样本行都达到最大复用次数，无法继续采样。"""

# 二面体群大小：4 个旋转 × 2 种翻转
NUM_SYMMETRIES = 8
# shard 文件命名：iter_00042.npz
_SHARD_RE = re.compile(r"^iter_(\d+)\.npz$")
# 单个 shard 内保存的数组字段
_SHARD_FIELDS = (
    "obs",
    "policy",
    "z",
    "score",
    "root_value",
    "source",
    "player",
    "game_index",
    "ply",
    "moves_data",
    "moves_offsets",
)
# 返回给训练的键名（固定，供 trainer 直接喂模型）
BATCH_KEYS = ("obs", "policy", "z", "score", "root_value", "legal_mask")


def _as_list(value: Any) -> List[Any]:
    """把可能为 None / list / numpy 数组的字段安全地转成 list。"""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


# ---------------------------------------------------------------------------
# 对称变换（obs 与 policy 共用同一套实现，避免两边不一致）
# ---------------------------------------------------------------------------

def apply_dihedral(x: np.ndarray, k: int, board_size: int = BOARD_SIZE) -> np.ndarray:
    """施加第 ``k`` 个二面体变换（0..7）。

    支持两种形状约定：

    * ``(..., board_size, board_size)``：直接对最后两维做变换；
    * ``(..., board_size * board_size)``：先 reshape 成方阵，变换后再拉平。

    ``k < 4`` 为纯旋转，``k >= 4`` 先做左右翻转再做 ``k % 4`` 次旋转，
    这样 8 个变换互不相同且构成完整的二面体群。返回连续内存的新数组。
    """
    arr = np.asarray(x)
    k = int(k) % NUM_SYMMETRIES
    if arr.ndim < 1:
        raise ValueError(f"apply_dihedral requires at least 1-D input, got {arr.shape}")

    if arr.shape[-2:] == (board_size, board_size):
        out = arr
        if k >= 4:
            out = np.flip(out, axis=-1)
        rotate = k % 4
        if rotate:
            out = np.rot90(out, rotate, axes=(-2, -1))
        return np.ascontiguousarray(out)

    if arr.shape[-1] == board_size * board_size:
        flat_tail = arr.shape[:-1]
        board = arr.reshape(*flat_tail, board_size, board_size)
        board = apply_dihedral(board, k, board_size)
        return board.reshape(*flat_tail, board_size * board_size)

    raise ValueError(
        f"apply_dihedral cannot handle shape {arr.shape} "
        f"(expected last dim {board_size} or {board_size * board_size})"
    )


def _augment_inplace(obs: np.ndarray, policy: np.ndarray, rng: np.random.Generator) -> None:
    """就地对每个样本施加随机二面体变换。

    obs 只变换空间平面 0..3（plane4/5 是常量平面，保持原样），policy 拉平成
    (15, 15) 后使用同一个 ``k``，保证"棋子位置"与"策略峰值"始终对齐。
    """
    batch = obs.shape[0]
    choices = rng.integers(0, NUM_SYMMETRIES, size=batch)
    for k in range(NUM_SYMMETRIES):
        rows = np.nonzero(choices == k)[0]
        if rows.size == 0:
            continue
        # 高级索引返回副本，变换后写回
        obs[rows, :4] = apply_dihedral(obs[rows, :4], k)
        policy[rows] = apply_dihedral(policy[rows], k)


# ---------------------------------------------------------------------------
# 回放缓冲
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """基于磁盘 shard 的回放缓冲。

    Args:
        shard_dir: shard 目录（不存在会自动创建）。
        max_shards: 最多保留的 shard 数；超出后按文件名删除最旧的（<=0 表示不限制）。
        seed: 内部随机数种子（``sample_batch`` 未显式传入 rng 时使用）。
    """

    def __init__(
        self,
        shard_dir: str,
        max_shards: int = 40,
        seed: int = 0,
        max_reuse_per_row: int = 0,
        window_rows: int = 0,
        keep_all: bool = False,
    ) -> None:
        self.shard_dir = os.path.abspath(shard_dir)
        self.max_shards = int(max_shards)
        self.keep_all = bool(keep_all)
        self.seed = int(seed)
        self.max_reuse_per_row = int(max_reuse_per_row)
        self.window_rows = int(window_rows)
        self.rng = np.random.default_rng(self.seed)
        # SGF 导入样本（source==3）的降权系数：1.0 = 不降权
        self.sgf_weight = float(os.environ.get("SAKURA_SGF_WEIGHT", "1.0"))
        self._pool_cache: Dict[str, np.ndarray] = {}
        # LRU：最近用到的 shard 数据（最多 3 个）
        self._cache: "OrderedDict[str, Dict[str, np.ndarray]]" = OrderedDict()
        # 缓存必须能容纳窗口内的全部 shard：只留 3 个会导致每个 batch 反复解压 npz
        # （实测 4 个 shard 时 168ms/batch -> 2.2ms/batch）。40 个 shard 约 450MB，可接受。
        self._cache_limit = max(3, int(max_shards) if max_shards > 0 else 64)
        # 每个 shard 的样本数缓存（体积很小，长期保留）
        self._counts: Dict[str, int] = {}
        # 每行数据已被使用的次数（sidecar .uses.npy）
        self._uses: Dict[str, np.ndarray] = {}
        self._uses_dirty: set = set()
        self._lock = threading.RLock()
        os.makedirs(self.shard_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # shard 枚举 / 元信息
    # ------------------------------------------------------------------

    def _list_shards(self) -> List[str]:
        """当前目录下的 shard 路径，按文件名（即迭代号）升序。"""
        if not os.path.isdir(self.shard_dir):
            return []
        names = [
            name
            for name in os.listdir(self.shard_dir)
            if _SHARD_RE.match(name) and os.path.isfile(os.path.join(self.shard_dir, name))
        ]
        names.sort()
        return [os.path.join(self.shard_dir, name) for name in names]

    @staticmethod
    def _iteration_of(path: str) -> Optional[int]:
        match = _SHARD_RE.match(os.path.basename(path))
        return int(match.group(1)) if match else None

    def _sampling_shards(self) -> List[str]:
        """采样用的 shard 列表：keep_all 时就是全部；否则只取最新 window_rows 行。

        注意与 ``_window_trim`` 的区别：这里**只影响采样范围，不删除文件**。
        """
        shards = self._list_shards()
        if not self.keep_all or self.window_rows <= 0 or not shards:
            return shards
        kept: List[str] = []
        total = 0
        for path in reversed(shards):
            n = self._samples(path)
            # 够窗口就停；单个旧 shard 远大于窗口时也不拉进来（否则会被它主导采样）
            if kept and (total >= self.window_rows or n > self.window_rows):
                break
            total += n
            kept.append(path)
        kept.reverse()
        return kept

    def _samples(self, path: str) -> int:
        """惰性读取单个 shard 的样本数，并缓存。"""
        with self._lock:
            cached = self._counts.get(path)
            if cached is not None:
                return cached
        with np.load(path, allow_pickle=False) as data:
            if "z" in data.files:
                count = int(data["z"].shape[0])
            else:
                count = int(data["obs"].shape[0])
        with self._lock:
            self._counts[path] = count
        return count

    def _sgf_pool(self, path: str, shard: Dict[str, np.ndarray]) -> np.ndarray:
        """SGF 样本（source==3）按 sgf_weight 抽稀后的行号池（按 shard 缓存）。"""
        pool = self._pool_cache.get(path)
        if pool is not None:
            return pool
        n = int(shard["obs"].shape[0])
        src = shard.get("source")
        if src is None:
            pool = np.arange(n)
        else:
            src = np.asarray(src).reshape(-1)
            keep = (src != 3) | (self.rng.random(n) < self.sgf_weight)
            pool = np.nonzero(keep)[0]
            if pool.size == 0:
                pool = np.arange(n)
        self._pool_cache[path] = pool
        return pool

    def _load(self, path: str) -> Dict[str, np.ndarray]:
        """读取一个 shard 的全部数组（LRU 缓存），缺失字段补安全默认值。"""
        with self._lock:
            shard = self._cache.get(path)
            if shard is not None:
                self._cache.move_to_end(path)
                return shard

        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            shard = {name: np.asarray(data[name]) for name in _SHARD_FIELDS if name in files}

        # 兼容旧 shard / 手写 shard：缺字段时给出形状正确的默认值
        if "obs" not in shard:
            shard["obs"] = np.zeros((0, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        count = int(shard["obs"].shape[0])
        defaults: Dict[str, tuple] = {
            "policy": ((count, NUM_CELLS), np.float16),
            "z": ((count,), np.float32),
            "score": ((count,), np.float32),
            "root_value": ((count,), np.float32),
            "source": ((count,), np.int8),
            "player": ((count,), np.int8),
            "game_index": ((count,), np.int32),
            "ply": ((count,), np.int16),
            "moves_data": ((0,), np.int16),
            "moves_offsets": ((1,), np.int32),
        }
        for name, (shape, dtype) in defaults.items():
            if name not in shard:
                shard[name] = np.zeros(shape, dtype=dtype)

        with self._lock:
            # 可能已被其它线程放入，优先返回已有缓存
            existing = self._cache.get(path)
            if existing is not None:
                self._cache.move_to_end(path)
                return existing
            self._cache[path] = shard
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)  # 淘汰最久未用
        return shard

    def _drop(self, path: str) -> None:
        """清除某个 shard 的内存缓存与计数缓存。"""
        with self._lock:
            self._cache.pop(path, None)
            self._counts.pop(path, None)

    def _delete_shard(self, path: str) -> None:
        """删除一个 shard 及其 json / uses，并清理缓存。"""
        self._drop(path)
        with self._lock:
            self._uses.pop(path, None)
            self._uses_dirty.discard(path)
        for target in (path, self._json_path(path), self._uses_path(path)):
            try:
                os.remove(target)
            except FileNotFoundError:
                pass

    @staticmethod
    def _json_path(shard_path: str) -> str:
        return shard_path[: -len(".npz")] + ".json"

    @staticmethod
    def _uses_path(shard_path: str) -> str:
        return shard_path[: -len(".npz")] + ".uses.npy"

    # ------------------------------------------------------------------
    # 行级复用计数
    # ------------------------------------------------------------------

    def _get_uses(self, shard_path: str) -> np.ndarray:
        with self._lock:
            cached = self._uses.get(shard_path)
            if cached is not None:
                return cached
        path = self._uses_path(shard_path)
        count = self._samples(shard_path)
        if os.path.exists(path):
            uses = np.load(path, allow_pickle=False).astype(np.int32, copy=False)
            if uses.shape[0] != count:
                uses = np.zeros(count, dtype=np.int32)
        else:
            uses = np.zeros(count, dtype=np.int32)
        with self._lock:
            self._uses[shard_path] = uses
        return uses

    def _bump_uses(self, shard_path: str, rows: np.ndarray) -> None:
        """记录一次采样：同一 batch 内重复抽到同一行只计 1 次。"""
        if self.max_reuse_per_row <= 0 or rows.size == 0:
            return
        uses = self._get_uses(shard_path)
        np.add.at(uses, np.unique(rows), 1)
        self._uses_dirty.add(shard_path)

    def flush_uses(self) -> None:
        """把行级复用计数落盘（训练一轮后调用一次即可）。"""
        with self._lock:
            dirty = list(self._uses_dirty)
            self._uses_dirty.clear()
        for shard_path in dirty:
            uses = self._uses.get(shard_path)
            if uses is None:
                continue
            target = self._uses_path(shard_path)
            # np.save 会自动补 .npy，临时文件必须以 .npy 结尾
            tmp = target + ".tmp.npy"
            np.save(tmp, uses)
            os.replace(tmp, target)

    def _valid_mask(self, shard_path: str) -> np.ndarray:
        uses = self._get_uses(shard_path)
        if self.max_reuse_per_row <= 0:
            return np.ones(uses.shape[0], dtype=bool)
        return uses < self.max_reuse_per_row

    def valid_len(self) -> int:
        """仍可采样的行数（未超过最大复用次数）。"""
        return int(sum(int(self._valid_mask(p).sum()) for p in self._list_shards()))

    def uses_summary(self) -> Dict[str, Any]:
        shards = self._list_shards()
        if not shards:
            return {"rows": 0, "valid_rows": 0, "mean_uses": 0.0, "max_uses": 0}
        all_uses = np.concatenate([self._get_uses(p) for p in shards])
        return {
            "rows": int(all_uses.size),
            "valid_rows": int((all_uses < max(1, self.max_reuse_per_row)).sum())
            if self.max_reuse_per_row > 0
            else int(all_uses.size),
            "mean_uses": float(all_uses.mean()) if all_uses.size else 0.0,
            "max_uses": int(all_uses.max()) if all_uses.size else 0,
        }

    def __len__(self) -> int:
        """当前所有 shard 的总样本数（惰性读取 + 缓存）。"""
        return int(sum(self._samples(path) for path in self._list_shards()))

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        info = self.stats()
        return (
            f"ReplayBuffer(shard_dir={self.shard_dir!r}, shards={info['shards']}, "
            f"samples={info['samples']})"
        )

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def add_games(
        self,
        records: Sequence[GameRecord],
        iteration: int,
        sgf_dir: Optional[str] = None,
    ) -> str:
        """把这一轮的所有对局写成一个 shard（并在需要时同步写 SGF）。

        返回 shard 文件路径 ``shard_dir/iter_XXXXX.npz``。写入后若 shard 数超过
        ``max_shards``，按文件名排序删除最旧的 shard 及其 json。
        """
        records = list(records)
        iteration = int(iteration)

        obs_chunks: List[np.ndarray] = []
        policy_chunks: List[np.ndarray] = []
        z_values: List[float] = []
        score_values: List[float] = []
        root_values: List[float] = []
        source_values: List[int] = []
        player_values: List[int] = []
        game_indices: List[int] = []
        ply_values: List[int] = []
        moves_data: List[np.ndarray] = []
        moves_offsets: List[int] = [0]
        meta_games: List[Dict[str, Any]] = []

        for game_index, record in enumerate(records):
            positions = _as_list(record.positions)
            record_root_values = _as_list(record.root_values)

            for ply, position in enumerate(positions):
                obs = np.asarray(position.obs)
                if obs.shape != (IN_PLANES, BOARD_SIZE, BOARD_SIZE):
                    raise ValueError(
                        f"game {game_index} ply {ply}: obs shape should be "
                        f"{(IN_PLANES, BOARD_SIZE, BOARD_SIZE)}, got {obs.shape}"
                    )
                policy = np.asarray(position.policy).reshape(-1)
                if policy.size != NUM_CELLS:
                    raise ValueError(
                        f"game {game_index} ply {ply}: policy length should be {NUM_CELLS}, "
                        f"got {policy.size}"
                    )

                # 每手根价值：优先 Position.root_value，回落 record.root_values[ply]
                root_value = getattr(position, "root_value", None)
                if root_value is None:
                    root_value = record_root_values[ply] if ply < len(record_root_values) else 0.0

                obs_chunks.append(obs.astype(np.uint8, copy=False))
                policy_chunks.append(policy.astype(np.float16, copy=False))
                z_values.append(float(position.value))
                score_values.append(float(position.score))
                root_values.append(float(root_value))
                source_values.append(int(getattr(position, "source", 0)))
                player_values.append(int(getattr(position, "player", 1 if ply % 2 == 0 else -1)))
                game_indices.append(game_index)
                ply_values.append(ply)

            moves = _as_list(record.moves)
            moves_array = np.asarray(moves, dtype=np.int16).reshape(-1)
            moves_data.append(moves_array)
            moves_offsets.append(moves_offsets[-1] + int(moves_array.size))
            meta_games.append(
                {
                    "game_id": str(record.game_id or ""),
                    "winner": int(record.winner),
                    "forked_from": record.forked_from,
                    "fork_ply": int(record.fork_ply),
                    "length": int(len(moves)),
                }
            )

        # 组装定长数组（空记录也要产出形状正确的 shard）
        count = len(obs_chunks)
        if count:
            obs_array = np.stack(obs_chunks, axis=0).astype(np.uint8, copy=False)
            policy_array = np.stack(policy_chunks, axis=0).astype(np.float16, copy=False)
        else:
            obs_array = np.zeros((0, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
            policy_array = np.zeros((0, NUM_CELLS), dtype=np.float16)
        if moves_data:
            moves_array = np.concatenate(moves_data).astype(np.int16, copy=False)
        else:
            moves_array = np.zeros((0,), dtype=np.int16)

        os.makedirs(self.shard_dir, exist_ok=True)
        shard_path = os.path.join(self.shard_dir, f"iter_{iteration:05d}.npz")
        arrays: Dict[str, np.ndarray] = {
            "obs": obs_array,
            "policy": policy_array,
            "z": np.asarray(z_values, dtype=np.float32),
            "score": np.asarray(score_values, dtype=np.float32),
            "root_value": np.asarray(root_values, dtype=np.float32),
            "source": np.asarray(source_values, dtype=np.int8),
            "player": np.asarray(player_values, dtype=np.int8),
            "game_index": np.asarray(game_indices, dtype=np.int32),
            "ply": np.asarray(ply_values, dtype=np.int16),
            "moves_data": moves_array,
            "moves_offsets": np.asarray(moves_offsets, dtype=np.int32),
        }
        # 覆盖同名 shard 前先让缓存失效
        self._drop(shard_path)
        with self._lock:
            self._uses.pop(shard_path, None)
            self._uses_dirty.discard(shard_path)
        np.savez_compressed(shard_path, **arrays)
        # 新 shard 的行复用计数从 0 开始
        self._uses[shard_path] = np.zeros(count, dtype=np.int32)

        # 每局元数据
        meta_path = self._json_path(shard_path)
        meta = {
            "iteration": iteration,
            "num_games": len(records),
            "num_samples": count,
            "games": meta_games,
        }
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)

        # 可选：同时落盘 SGF，便于人工复盘 / fork
        if sgf_dir is not None and records:
            _write_games_sgf(sgf_dir, records, prefix=f"iter{iteration:05d}")

        self._trim()
        self._window_trim()
        return shard_path

    def _window_trim(self) -> None:
        """滑动窗口：总行数超过 window_rows 时删除最旧的 shard。

        ``keep_all=True`` 时不删任何数据（只为架构迭代保留全部历史）。
        """
        if self.keep_all or self.window_rows <= 0:
            return
        shards = self._list_shards()
        total = int(sum(self._samples(p) for p in shards))
        while total > self.window_rows and len(shards) > 1:
            victim = shards.pop(0)
            total -= self._samples(victim)
            self._delete_shard(victim)

    def _trim(self) -> None:
        """超过 max_shards 时按文件名删除最旧的 shard 及其 json。

        ``keep_all=True`` 时不删任何数据。
        """
        if self.keep_all or self.max_shards <= 0:
            return
        shards = self._list_shards()
        while len(shards) > self.max_shards:
            victim = shards.pop(0)
            self._delete_shard(victim)

    # ------------------------------------------------------------------
    # 采样
    # ------------------------------------------------------------------

    def sample_batch(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
        augment: bool = True,
    ) -> Dict[str, np.ndarray]:
        """随机采样一个 batch（numpy 数组，有放回）。

        Returns:
            ``obs`` float32 (B,6,15,15)、``policy`` float32 (B,225)、
            ``z``/``score``/``root_value`` float32 (B,)、
            ``legal_mask`` bool (B,225)（由最终 obs 的 plane0+plane1==0 得到）。
        """
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        generator = self.rng if rng is None else rng

        shards = self._sampling_shards()
        if not shards:
            raise RuntimeError("Replay buffer is empty; cannot sample")
        counts = np.asarray([self._samples(path) for path in shards], dtype=np.int64)
        total = int(counts.sum())
        if total <= 0:
            raise RuntimeError("Replay buffer has no samples; cannot sample")

        # 行级最大复用：只从未超限的行里采样
        if self.max_reuse_per_row > 0:
            weights = np.asarray(
                [int(self._valid_mask(path).sum()) for path in shards], dtype=np.int64
            )
            if int(weights.sum()) <= 0:
                raise BufferExhausted("all data rows have reached the maximum reuse count")
        else:
            weights = counts

        # 按可用行数加权、有放回地选 shard
        cumulative = np.cumsum(weights)
        picks = generator.integers(0, int(weights.sum()), size=batch_size)
        shard_of = np.searchsorted(cumulative, picks, side="right")

        obs = np.empty((batch_size, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        policy = np.empty((batch_size, NUM_CELLS), dtype=np.float32)
        z = np.empty((batch_size,), dtype=np.float32)
        score = np.empty((batch_size,), dtype=np.float32)
        root_value = np.empty((batch_size,), dtype=np.float32)

        for shard_index in np.unique(shard_of):
            rows = np.nonzero(shard_of == shard_index)[0]
            path = shards[int(shard_index)]
            shard = self._load(path)
            if self.max_reuse_per_row > 0:
                valid_idx = np.nonzero(self._valid_mask(path))[0]
                if valid_idx.size >= rows.size:
                    local = generator.choice(valid_idx, size=rows.size, replace=False)
                else:
                    # 可用行不足一个 batch：允许重复，边界处可能略超上限
                    local = generator.choice(valid_idx, size=rows.size, replace=True)
            else:
                if self.sgf_weight < 0.999:
                    pool = self._sgf_pool(path, shard)
                    local = generator.choice(pool, size=rows.size, replace=True)
                else:
                    local = generator.integers(0, int(counts[shard_index]), size=rows.size)
            self._bump_uses(path, local)
            # 赋值即拷贝：缓存里的数组不会被采样过程改写
            obs[rows] = shard["obs"][local]
            policy[rows] = shard["policy"][local]
            z[rows] = shard["z"][local]
            score[rows] = shard["score"][local]
            root_value[rows] = shard["root_value"][local]

        if augment:
            _augment_inplace(obs, policy, generator)

        # 由最终返回的 obs 计算合法掩码，保证二者严格自洽
        legal_mask = ((obs[:, 0] + obs[:, 1]) == 0.0).reshape(batch_size, NUM_CELLS)

        return {
            "obs": obs,
            "policy": policy,
            "z": z,
            "score": score,
            "root_value": root_value,
            "legal_mask": legal_mask,
        }

    # ------------------------------------------------------------------
    # 遍历 / 统计
    # ------------------------------------------------------------------

    def iter_shards(self) -> Iterator[str]:
        """按迭代号升序逐个产出 shard 文件路径（不加载数据）。"""
        yield from self._list_shards()

    def stats(self) -> Dict[str, Any]:
        """返回 ``shards`` / ``samples`` / ``oldest_iteration`` / ``newest_iteration``。"""
        shards = self._list_shards()
        samples = 0
        iterations: List[int] = []
        for path in shards:
            samples += self._samples(path)
            iteration = self._iteration_of(path)
            if iteration is not None:
                iterations.append(iteration)
        return {
            "shards": len(shards),
            "samples": int(samples),
            "valid_rows": self.valid_len(),
            "max_reuse_per_row": self.max_reuse_per_row,
            "window_rows": self.window_rows,
            "oldest_iteration": min(iterations) if iterations else None,
            "newest_iteration": max(iterations) if iterations else None,
        }
