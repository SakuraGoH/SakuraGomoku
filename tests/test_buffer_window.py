"""回放缓冲的新特性：行级最大复用次数 + 滑动数据窗口。"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from gomoku import features  # noqa: E402
from gomoku.replay import BufferExhausted, ReplayBuffer  # noqa: E402
from gomoku.types import GameRecord, Position  # noqa: E402

B = 15
NC = 225


def make_game(rng, game_id, n_plies=20, iteration=0):
    moves = [int(v) for v in rng.choice(NC, size=n_plies, replace=False)]
    positions = []
    for ply in range(n_plies):
        hist = moves[:ply]
        cells, to_move = features.board_from_moves(hist)
        obs = features.encode_position(
            cells, to_move, hist[-1] if ply >= 1 else -1, hist[-2] if ply >= 2 else -1, ply
        )
        obs = (obs > 0).astype(np.uint8)
        legal = cells == 0
        policy = np.zeros(NC, dtype=np.float32)
        policy[legal] = 1.0 / max(1, legal.sum())
        positions.append(
            Position(
                obs=obs,
                policy=policy.astype(np.float16),
                value=1.0,
                score=0.1,
                player=int(to_move),
                source=0,
                root_value=0.0,
            )
        )
    return GameRecord(moves=moves, positions=positions, winner=1, game_id=game_id, iteration=iteration)


def test_max_reuse():
    with tempfile.TemporaryDirectory() as tmp:
        shard_dir = os.path.join(tmp, "shards")
        rng = np.random.default_rng(0)
        buf = ReplayBuffer(shard_dir, max_shards=0, seed=1, max_reuse_per_row=2, window_rows=0)
        buf.add_games([make_game(rng, "g0", 10)], iteration=0)
        buf.add_games([make_game(rng, "g1", 10)], iteration=1)
        assert len(buf) == 20
        assert buf.valid_len() == 20

        draws = 0
        for _ in range(20):
            try:
                batch = buf.sample_batch(32)
                draws += 32
            except BufferExhausted:
                break
        # 每行最多被 2 个 batch 抽到（同一 batch 内重复只计 1 次）
        assert draws <= 40 + 64, draws
        assert buf.valid_len() == 0, buf.valid_len()
        assert 2 <= buf.uses_summary()["max_uses"] <= 3, buf.uses_summary()
        try:
            buf.sample_batch(8)
            raise AssertionError("应当抛出 BufferExhausted")
        except BufferExhausted:
            pass
        # 计数落盘后再打开，仍然保持耗尽状态
        buf.flush_uses()
        buf2 = ReplayBuffer(shard_dir, max_shards=0, seed=2, max_reuse_per_row=2)
        assert buf2.valid_len() == 0, buf2.valid_len()
        print(f"  [ok] max_reuse_per_row=2: draws={draws}, valid=0, 计数已持久化")


def test_window_rows():
    with tempfile.TemporaryDirectory() as tmp:
        shard_dir = os.path.join(tmp, "shards")
        rng = np.random.default_rng(1)
        buf = ReplayBuffer(shard_dir, max_shards=0, seed=3, max_reuse_per_row=0, window_rows=25)
        for it in range(6):
            buf.add_games([make_game(rng, f"g{it}", 10, iteration=it)], iteration=it)
        # 每 shard 10 行，窗口 25 行 -> 只保留最新的 2 个 shard（20 行）
        assert len(buf) <= 25, len(buf)
        names = [os.path.basename(p) for p in buf.iter_shards()]
        assert names == ["iter_00004.npz", "iter_00005.npz"], names
        print(f"  [ok] window_rows=25 保留 {names}")


if __name__ == "__main__":
    print("== buffer window/reuse tests ==")
    test_max_reuse()
    test_window_rows()
    print("ALL BUFFER TESTS PASSED")
