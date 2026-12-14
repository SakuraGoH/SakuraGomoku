"""SGF collection：一轮一个文件（多棵树），以及 ForkPool 的解析。"""
import os
import sys
import tempfile

import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from gomoku.config import Config  # noqa: E402
from gomoku.features import board_from_moves, encode_position  # noqa: E402
from gomoku.fork import ForkPool  # noqa: E402
from gomoku.sgf import SgfStream, read_sgf, read_sgf_collection, write_collection  # noqa: E402
from gomoku.types import GameRecord, Position  # noqa: E402

NC = 225


def make_record(rng, game_id, n_plies=40, iteration=3):
    moves = [int(v) for v in rng.choice(NC, size=n_plies, replace=False)]
    positions = []
    root_values = []
    root_visits = []
    for ply in range(n_plies):
        hist = moves[:ply]
        cells, to_move = board_from_moves(hist)
        obs = encode_position(
            cells, to_move, hist[-1] if ply >= 1 else -1, hist[-2] if ply >= 2 else -1, ply
        )
        obs = (obs > 0).astype(np.uint8)
        legal = cells == 0
        policy = np.zeros(NC, dtype=np.float32)
        policy[legal] = 1.0 / max(1, int(legal.sum()))
        rv = float(np.sin(ply))  # 便于校验 RV 往返
        root_values.append(rv)
        root_visits.append(40 + ply)
        positions.append(
            Position(
                obs=obs,
                policy=policy.astype(np.float16),
                value=1.0,
                score=0.2,
                player=int(to_move),
                source=0,
                root_value=rv,
            )
        )
    return GameRecord(
        moves=moves,
        positions=positions,
        winner=1 if game_id.endswith("0") else -1,
        score_margin=0.2,
        iteration=iteration,
        game_id=game_id,
        forked_from="i0001_00000_abc" if game_id.endswith("1") else None,
        fork_ply=12 if game_id.endswith("1") else 0,
        root_values=root_values,
        root_visits=root_visits,
    )


def test_collection_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(0)
        records = [make_record(rng, f"g{i}") for i in range(3)]
        path = os.path.join(tmp, "sgf", "iter_00003.sgf")
        write_collection(path, records)
        assert os.path.isfile(path)

        text = open(path, encoding="utf-8").read()
        assert text.count("(;GM[4]") == 3, text.count("(;GM[4]")

        parsed = read_sgf_collection(path)
        assert len(parsed) == 3, len(parsed)
        for rec, got in zip(records, parsed):
            assert got["moves"] == rec.moves
            meta = got["meta"]
            assert meta["game_id"] == rec.game_id
            assert meta["iteration"] == 3
            assert meta["winner"] == rec.winner
            assert meta["forked_from"] == rec.forked_from
            assert meta["fork_ply"] == rec.fork_ply
            assert len(meta["root_values"]) == len(rec.root_values)
            assert np.allclose(meta["root_values"], rec.root_values, atol=1e-4)

        # 单树读取仍返回第一局
        first = read_sgf(path)
        assert first["moves"] == records[0].moves
        print("  [ok] collection roundtrip: 3 games in 1 file")

        # 每一手都带 [黑胜率,白胜率,sims]，放在同一个中括号里，且黑白互补
        lines = [line for line in text.splitlines() if line.strip()]
        assert len(lines) == 3, len(lines)
        for rec, line in zip(records, lines):
            assert line.count("X[") == len(rec.moves), (line.count("X["), len(rec.moves))
        pairs = re.findall(r"X\[([0-9.]+),([0-9.]+),(\d+)\]", lines[0])
        assert len(pairs) == len(records[0].moves)
        for black, white, sims in pairs:
            assert abs(float(black) + float(white) - 1.0) < 1e-4
            assert int(sims) >= 40
        print(f"  [ok] per-move labels X[bw,ww,sims]: {len(pairs)} plies")

        # 流式写入：add 之后（未 close）文件里就应该能读到该局
        stream_path = os.path.join(tmp, "stream_sgf", "stream.sgf")
        stream = SgfStream(stream_path)
        try:
            stream.add(records[0])
            mid = open(stream_path, encoding="utf-8").read()
            assert mid.count("(;GM[4]") == 1, mid[:80]
            assert mid.rstrip().endswith(")")
            stream.add(records[1])
            assert stream.count == 2
        finally:
            stream.close()
        assert len(read_sgf_collection(stream_path)) == 2
        print("  [ok] SgfStream: 每完成一局立即落盘并可读")

        # ForkPool 能从 collection 里解析并挑出 fork 点
        cfg = Config()
        cfg.selfplay.fork_min_ply = 5
        cfg.selfplay.fork_max_ply = 30
        cfg.selfplay.fork_max_abs_value = 1.0
        pool = ForkPool(os.path.join(tmp, "sgf"), cfg, np.random.default_rng(1))
        assert len(pool.games) == 3, len(pool.games)
        got = pool()
        assert got is not None
        prefix, values, gid, ply = got
        assert 5 <= ply <= 30 and len(prefix) == ply and len(values) == ply
        assert gid.startswith("g")
        print(f"  [ok] ForkPool loaded {len(pool.games)} games, fork ply={ply} from {gid}")


if __name__ == "__main__":
    print("== sgf collection tests ==")
    test_collection_roundtrip()
    print("ALL COLLECTION TESTS PASSED")
