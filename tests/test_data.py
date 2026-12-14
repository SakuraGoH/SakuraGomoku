"""SGF / 回放缓冲的数据层测试。

运行：``cd D:\\SakuraGomoku; python tests/test_data.py``

覆盖：
1. SGF 写入 -> 读回：moves、meta（含 root_values 长度、fork 字段）一致；
2. ReplayBuffer.add_games 两个 shard -> len / sample_batch 形状与 dtype / policy 和为 1；
3. augment=True 时 obs 棋子位置与 policy argmax 的位置一致性（8 种二面体变换全枚举），
   且不修改磁盘 shard 与缓存数组；
4. max_shards 生效（写 5 个只留 3 个）。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

from gomoku import features  # noqa: E402
from gomoku.replay import NUM_SYMMETRIES, ReplayBuffer, apply_dihedral  # noqa: E402
from gomoku.sgf import find_sgf_files, read_sgf, write_games, write_sgf  # noqa: E402
from gomoku.types import GameRecord, Position  # noqa: E402

PLIES = 30  # 每局手数
BOARD = features.BOARD_SIZE
CELLS = features.NUM_CELLS


# ---------------------------------------------------------------------------
# 构造假数据
# ---------------------------------------------------------------------------

def _random_policy(rng: np.random.Generator, legal: np.ndarray) -> np.ndarray:
    """在合法点上生成和为 1 的随机策略（float16，与 Position 约定一致）。"""
    weights = rng.random(CELLS).astype(np.float64)
    weights[~legal] = 0.0
    total = weights.sum()
    weights /= total
    return weights.astype(np.float16)


def make_game(
    rng: np.random.Generator,
    game_id: str,
    iteration: int = 0,
    n_plies: int = PLIES,
    forked_from: str | None = None,
    fork_ply: int = 0,
    winner: int = 1,
    score_margin: float = 0.0,
    notes: dict | None = None,
) -> GameRecord:
    """构造一局 30 手随机合法落子的假对局（positions 与棋盘自洽）。"""
    moves = [int(v) for v in rng.choice(CELLS, size=n_plies, replace=False)]
    root_values = [float(v) for v in rng.uniform(-1.0, 1.0, size=n_plies)]
    positions: list[Position] = []
    for ply in range(n_plies):
        history = moves[:ply]
        cells, to_move = features.board_from_moves(history)
        obs = features.encode_position(
            cells,
            to_move,
            history[-1] if ply >= 1 else -1,
            history[-2] if ply >= 2 else -1,
            ply,
        )
        # Position.obs 约定为 uint8；二值化后 plane4/plane5 仍是常量平面
        obs = (obs > 0).astype(np.uint8)
        legal = cells == 0
        positions.append(
            Position(
                obs=obs,
                policy=_random_policy(rng, legal),
                value=float(rng.uniform(-1.0, 1.0)),
                score=float(rng.uniform(-1.0, 1.0)),
                player=int(to_move),
                source=int(rng.integers(0, 3)),
                root_value=root_values[ply],
            )
        )
    return GameRecord(
        moves=moves,
        positions=positions,
        black_player="new",
        white_player="new",
        winner=winner,
        score_margin=score_margin,
        iteration=iteration,
        game_id=game_id,
        forked_from=forked_from,
        fork_ply=fork_ply,
        root_values=root_values,
        notes=notes or {},
    )


# ---------------------------------------------------------------------------
# 测试 1：SGF 往返
# ---------------------------------------------------------------------------

def test_sgf_roundtrip(root: str) -> None:
    rng = np.random.default_rng(1)
    games = [
        make_game(
            rng,
            "g0000",
            iteration=3,
            winner=1,
            score_margin=0.3,
            notes={"tag": "a]b\\c", "run": 7, "中文": "备注"},
        ),
        make_game(
            rng,
            "g0001",
            iteration=3,
            winner=-1,
            score_margin=-0.2,
            forked_from="g0000",
            fork_ply=10,
        ),
        make_game(rng, "g0002", iteration=3, winner=0, score_margin=0.0),
    ]

    sgf_dir = os.path.join(root, "sgf")
    paths = write_games(sgf_dir, games, prefix="game")
    assert len(paths) == 3, paths
    for path, game in zip(paths, games):
        assert os.path.isfile(path)
        assert os.path.basename(path) == f"game_{game.game_id}.sgf"

        data = read_sgf(path)
        meta = data["meta"]
        # moves 完全一致
        assert data["moves"] == game.moves, (path, len(data["moves"]), len(game.moves))
        # meta 往返
        assert meta["iteration"] == game.iteration
        assert meta["game_id"] == game.game_id
        assert abs(meta["score_margin"] - game.score_margin) < 1e-4
        assert len(meta["root_values"]) == len(game.root_values) == PLIES
        assert np.allclose(meta["root_values"], game.root_values, atol=1e-4)
        assert meta["forked_from"] == game.forked_from
        assert meta["fork_ply"] == game.fork_ply
        assert meta["black_player"] == game.black_player
        assert meta["white_player"] == game.white_player
        assert meta["winner"] == game.winner

    # find_sgf_files 与写入一致
    assert find_sgf_files(sgf_dir) == sorted(paths)
    assert find_sgf_files(os.path.join(root, "missing")) == []

    # 备注里含 ] 和 \：转义后不得破坏结构，重新读回仍是 30 手
    assert len(read_sgf(paths[0])["moves"]) == PLIES
    with open(paths[0], encoding="utf-8") as handle:
        raw = handle.read()
    # 标准 SGF 头：根节点必须带分号，且自定义属性齐全（GN/GH 为对局名与手顺哈希）
    assert raw.startswith(
        "(;GM[4]FF[4]CA[UTF-8]SZ[15]AP[SakuraGomoku]GN[g0000]GH["
    ), raw[:100]
    assert "]SI[3]GI[g0000]SM[0.3000]RV[" in raw, raw[:160]
    assert ";B[" in raw and ";W[" in raw and raw.rstrip().endswith(")")
    assert "NT[" in raw and "\\]" in raw and "\\\\" in raw, raw

    # 容忍任意空白/换行，且 RV 末尾空项被忽略
    hand = os.path.join(sgf_dir, "hand.sgf")
    with open(hand, "w", encoding="utf-8") as handle:
        handle.write(
            "(;GM[4]FF[4]CA[UTF-8]SZ[15]\n"
            "  SI[7]   GI[abc]\n"
            "  RV[0.1000, 0.2000, ]\n"
            ";B[hh]\n"
            ";W[hi]\n"
            ")\n"
        )
    parsed = read_sgf(hand)
    # hh -> x=7,y=7 -> 112；hi -> x=7,y=8 -> 127
    assert parsed["moves"] == [112, 127], parsed["moves"]
    assert parsed["meta"]["iteration"] == 7
    assert parsed["meta"]["game_id"] == "abc"
    assert np.allclose(parsed["meta"]["root_values"], [0.1, 0.2])

    # 缺失属性 -> 默认值
    minimal = os.path.join(sgf_dir, "minimal.sgf")
    with open(minimal, "w", encoding="utf-8") as handle:
        handle.write("(;GM[4]SZ[15];B[aa])")
    parsed = read_sgf(minimal)
    assert parsed["moves"] == [0]
    assert parsed["meta"] == {
        "iteration": 0,
        "game_id": "",
        "hash": "",
        "score_margin": 0.0,
        "root_values": [],
        "forked_from": None,
        "fork_ply": 0,
        "black_player": "",
        "white_player": "",
        "winner": 0,
    }

    # 空 game_id 用兜底文件名；目录自动创建
    fallback = write_games(os.path.join(root, "sgf2"), [make_game(rng, "", iteration=5)])
    assert len(fallback) == 1 and os.path.basename(fallback[0]).startswith("game_iter00005_")
    nested = os.path.join(root, "a", "b", "c", "one.sgf")
    write_sgf(nested, games[0])
    assert os.path.isfile(nested) and read_sgf(nested)["moves"] == games[0].moves


# ---------------------------------------------------------------------------
# 测试 2：add_games / len / sample_batch
# ---------------------------------------------------------------------------

def test_replay_add(root: str) -> None:
    rng = np.random.default_rng(2)
    shard_dir = os.path.join(root, "shards")
    sgf_dir = os.path.join(root, "sgf")
    buffer = ReplayBuffer(shard_dir, max_shards=5, seed=123)

    assert len(buffer) == 0
    assert list(buffer.iter_shards()) == []
    stats0 = buffer.stats()
    assert stats0["shards"] == 0 and stats0["samples"] == 0
    assert stats0["oldest_iteration"] is None and stats0["newest_iteration"] is None

    iter1 = [make_game(rng, f"a{i}", iteration=1, winner=1) for i in range(3)]
    iter2 = [make_game(rng, f"b{i}", iteration=2, winner=-1) for i in range(3)]
    path1 = buffer.add_games(iter1, iteration=1, sgf_dir=sgf_dir)
    path2 = buffer.add_games(iter2, iteration=2)

    assert os.path.basename(path1) == "iter_00001.npz"
    assert os.path.isfile(path1) and os.path.isfile(path2)
    total = 6 * PLIES
    assert len(buffer) == total, (len(buffer), total)

    # shard 内数组的 dtype / 形状 / 变长 moves 编码
    with np.load(path1, allow_pickle=False) as data:
        shard_dtypes = {
            "obs": np.uint8,
            "policy": np.float16,
            "z": np.float32,
            "score": np.float32,
            "root_value": np.float32,
            "source": np.int8,
            "player": np.int8,
            "game_index": np.int32,
            "ply": np.int16,
            "moves_data": np.int16,
            "moves_offsets": np.int32,
        }
        for key, dtype in shard_dtypes.items():
            assert data[key].dtype == np.dtype(dtype), (key, data[key].dtype)
        assert data["obs"].shape == (3 * PLIES, features.IN_PLANES, BOARD, BOARD)
        assert data["policy"].shape == (3 * PLIES, CELLS)
        assert data["moves_data"].shape == (3 * PLIES,)
        assert data["moves_offsets"].tolist() == [0, PLIES, 2 * PLIES, 3 * PLIES]
        assert int(data["game_index"].max()) == 2
        assert int(data["ply"].max()) == PLIES - 1

    batch = buffer.sample_batch(64, rng=np.random.default_rng(0), augment=False)
    expected_dtypes = {
        "obs": np.float32,
        "policy": np.float32,
        "z": np.float32,
        "score": np.float32,
        "root_value": np.float32,
        "legal_mask": np.bool_,
    }
    assert set(batch.keys()) == set(expected_dtypes), set(batch.keys())
    for key, dtype in expected_dtypes.items():
        assert batch[key].dtype == np.dtype(dtype), (key, batch[key].dtype)
    assert batch["obs"].shape == (64, features.IN_PLANES, BOARD, BOARD)
    assert batch["policy"].shape == (64, CELLS)
    assert batch["legal_mask"].shape == (64, CELLS)
    for key in ("z", "score", "root_value"):
        assert batch[key].shape == (64,), (key, batch[key].shape)

    # policy 是概率分布，并且只在合法点上有质量
    assert np.allclose(batch["policy"].sum(axis=1), 1.0, atol=5e-3)
    assert np.all(batch["policy"] >= 0.0)
    assert np.all(batch["policy"][~batch["legal_mask"]] == 0.0)
    # 合法掩码与 obs 的 plane0/plane1 严格一致
    assert np.array_equal(
        batch["legal_mask"],
        ((batch["obs"][:, 0] + batch["obs"][:, 1]) == 0.0).reshape(64, CELLS),
    )

    # root_value 与 Position.root_value 一致（record.root_values 为同一信息）
    allowed = {
        round(float(value), 5)
        for game in iter1 + iter2
        for value in game.root_values
    }
    for value in batch["root_value"]:
        assert round(float(value), 5) in allowed, value

    # meta json
    with open(os.path.join(shard_dir, "iter_00001.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    assert meta["iteration"] == 1 and meta["num_games"] == 3
    assert len(meta["games"]) == 3
    for entry in meta["games"]:
        assert set(entry) == {"game_id", "winner", "forked_from", "fork_ply", "length"}
        assert entry["length"] == PLIES
    assert len(find_sgf_files(sgf_dir)) == 3

    stats = buffer.stats()
    assert stats["shards"] == 2 and stats["samples"] == total
    assert stats["oldest_iteration"] == 1 and stats["newest_iteration"] == 2
    assert len(list(buffer.iter_shards())) == 2


# ---------------------------------------------------------------------------
# 测试 3：二面体增强一致性 + 不修改原始数据
# ---------------------------------------------------------------------------

def test_augment(root: str) -> None:
    shard_dir = os.path.join(root, "shards_aug")
    buffer = ReplayBuffer(shard_dir, max_shards=5, seed=0)

    # 非中心、非对称的棋子位置，保证 8 种变换得到 8 个不同格子
    y0, x0 = 3, 5
    cell = y0 * BOARD + x0
    # plane2/plane3 也放唯一标记，用来验证所有空间平面共用同一个变换
    last_y, last_x = 1, 2
    prev_y, prev_x = 12, 13
    obs = np.zeros((features.IN_PLANES, BOARD, BOARD), dtype=np.uint8)
    obs[0, y0, x0] = 1
    obs[2, last_y, last_x] = 1
    obs[3, prev_y, prev_x] = 1
    obs[4] = 1  # 常量平面：行棋方为黑
    obs[5] = 5  # 常量平面：手数编码
    policy = np.zeros(CELLS, dtype=np.float16)
    policy[cell] = 1.0

    positions = [
        Position(obs=obs.copy(), policy=policy.copy(), value=1.0, score=0.5, player=1, source=1)
        for _ in range(4)
    ]
    record = GameRecord(
        moves=[cell, 0, 1, 2],
        positions=positions,
        black_player="x",
        white_player="y",
        winner=1,
        score_margin=0.5,
        iteration=1,
        game_id="aug",
    )
    shard_path = buffer.add_games([record], iteration=1)

    with np.load(shard_path, allow_pickle=False) as data:
        base_obs = data["obs"].copy()
        base_pol = data["policy"].copy()
    assert base_obs.shape[0] == 4

    # ---- 逐一枚举 8 种变换：obs 棋子位置 == policy argmax，且符合坐标公式 ----
    def expected_cell(k: int, y: int, x: int) -> int:
        """独立推导：(y, x) -> 第 k 个二面体变换后的格子（先翻转后旋转）。"""
        if k >= 4:
            x = BOARD - 1 - x
        for _ in range(k % 4):
            y, x = BOARD - 1 - x, y
        return y * BOARD + x

    images = set()
    for k in range(NUM_SYMMETRIES):
        t_obs = apply_dihedral(base_obs[0], k)
        t_pol = apply_dihedral(base_pol[0], k)
        stones = np.argwhere(t_obs[0] >= 0.5)
        assert stones.shape == (1, 2), (k, stones)
        stone_cell = int(stones[0][0]) * BOARD + int(stones[0][1])
        assert stone_cell == expected_cell(k, y0, x0), (k, stone_cell)
        assert int(np.argmax(t_pol)) == stone_cell, (k, int(np.argmax(t_pol)), stone_cell)
        # plane2 / plane3 的唯一标记必须使用与棋子、policy 相同的变换
        for plane, (my, mx) in ((2, (last_y, last_x)), (3, (prev_y, prev_x))):
            mark = np.argwhere(t_obs[plane] >= 0.5)
            assert mark.shape == (1, 2), (k, plane, mark)
            mark_cell = int(mark[0][0]) * BOARD + int(mark[0][1])
            assert mark_cell == expected_cell(k, my, mx), (k, plane, mark_cell)
        # 常量平面不参与变换
        assert np.all(t_obs[4] == 1) and np.all(t_obs[5] == 5)
        images.add(stone_cell)
    assert len(images) == NUM_SYMMETRIES, images

    # ---- 真实采样路径：每个样本 obs 棋子位置与 policy argmax 一致 ----
    cached = buffer._load(shard_path)
    cached_obs = cached["obs"].copy()
    cached_pol = cached["policy"].copy()

    cell_to_k = {expected_cell(k, y0, x0): k for k in range(NUM_SYMMETRIES)}
    observed = set()
    batch = buffer.sample_batch(256, rng=np.random.default_rng(7), augment=True)
    for i in range(256):
        stones = np.argwhere(batch["obs"][i, 0] >= 0.5)
        assert stones.shape == (1, 2), (i, stones)
        sy, sx = int(stones[0][0]), int(stones[0][1])
        stone_cell = sy * BOARD + sx
        assert int(np.argmax(batch["policy"][i])) == stone_cell, i
        # 由棋子位置反推所用变换，检查其余空间平面用的是同一个 k
        k = cell_to_k[stone_cell]
        observed.add(k)
        for plane, (my, mx) in ((2, (last_y, last_x)), (3, (prev_y, prev_x))):
            mark = np.argwhere(batch["obs"][i, plane] >= 0.5)
            assert mark.shape == (1, 2), (i, plane, mark)
            mark_cell = int(mark[0][0]) * BOARD + int(mark[0][1])
            assert mark_cell == expected_cell(k, my, mx), (i, plane, mark_cell, k)
        # legal_mask 由增强后的 obs 计算：棋子格非法，其余 224 格合法
        assert not bool(batch["legal_mask"][i].reshape(BOARD, BOARD)[sy, sx])
        assert int(batch["legal_mask"][i].sum()) == CELLS - 1
        # 常量平面保持不变
        assert np.all(batch["obs"][i, 4] == 1) and np.all(batch["obs"][i, 5] == 5)
    # 随机增强在 256 个样本里应覆盖全部 8 种变换
    assert observed == set(range(NUM_SYMMETRIES)), observed
    assert np.allclose(batch["policy"].sum(axis=1), 1.0, atol=1e-5)

    # ---- augment 不修改磁盘与缓存中的原数组 ----
    with np.load(shard_path, allow_pickle=False) as data:
        assert np.array_equal(data["obs"], base_obs)
        assert np.array_equal(data["policy"], base_pol)
    assert np.array_equal(cached["obs"], cached_obs)
    assert np.array_equal(cached["policy"], cached_pol)

    # augment=False 时原样返回
    plain = buffer.sample_batch(8, rng=np.random.default_rng(9), augment=False)
    for i in range(8):
        assert np.array_equal(plain["obs"][i], base_obs[0].astype(np.float32))
        assert np.array_equal(plain["policy"][i], base_pol[0].astype(np.float32))


# ---------------------------------------------------------------------------
# 测试 4：max_shards 生效
# ---------------------------------------------------------------------------

def test_max_shards(root: str) -> None:
    rng = np.random.default_rng(4)
    shard_dir = os.path.join(root, "shards_max")
    buffer = ReplayBuffer(shard_dir, max_shards=3, seed=1)

    for iteration in range(5):
        record = make_game(rng, f"m{iteration}", iteration=iteration, n_plies=10)
        buffer.add_games([record], iteration=iteration)

    names = [os.path.basename(path) for path in buffer.iter_shards()]
    assert names == ["iter_00002.npz", "iter_00003.npz", "iter_00004.npz"], names
    assert len(buffer) == 3 * 10

    json_names = sorted(name for name in os.listdir(shard_dir) if name.endswith(".json"))
    assert json_names == ["iter_00002.json", "iter_00003.json", "iter_00004.json"], json_names

    stats = buffer.stats()
    assert stats["shards"] == 3 and stats["samples"] == 30
    assert stats["oldest_iteration"] == 2 and stats["newest_iteration"] == 4
    for path in buffer.iter_shards():
        assert os.path.isfile(path)


# ---------------------------------------------------------------------------
# 额外：LRU 只缓存 3 个 shard；空记录 / 空缓冲的行为
# ---------------------------------------------------------------------------

def test_cache_and_empty(root: str) -> None:
    rng = np.random.default_rng(5)
    shard_dir = os.path.join(root, "shards_cache")
    buffer = ReplayBuffer(shard_dir, max_shards=10, seed=0)
    paths = [
        buffer.add_games(
            [make_game(rng, f"c{iteration}", iteration=iteration, n_plies=6)],
            iteration=iteration,
        )
        for iteration in range(5)
    ]
    # 缓存必须容纳窗口内所有 shard（只留 3 个会让每个 batch 反复解压 npz）
    for path in paths:
        buffer._load(path)
    assert len(buffer._cache) == 5, list(buffer._cache)
    assert set(buffer._cache) == set(paths), list(buffer._cache)
    assert buffer._cache_limit >= 5, buffer._cache_limit
    assert len(buffer) == 5 * 6

    # 空记录：仍生成合法 shard，但不增加样本数
    empty = ReplayBuffer(os.path.join(root, "shards_empty"), max_shards=5, seed=0)
    empty.add_games([], iteration=0)
    assert len(empty) == 0
    assert empty.stats()["shards"] == 1
    try:
        empty.sample_batch(2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("空缓冲应拒绝采样")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

TESTS = [
    test_sgf_roundtrip,
    test_replay_add,
    test_augment,
    test_max_shards,
    test_cache_and_empty,
]


def main() -> int:
    print(f"numpy {np.__version__} | repo {REPO_ROOT}")
    for test in TESTS:
        with tempfile.TemporaryDirectory(prefix=f"{test.__name__}_") as tmp:
            test(tmp)
        print(f"  PASS  {test.__name__}")
    print(f"ALL {len(TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
