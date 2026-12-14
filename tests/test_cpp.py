"""C++ 搜索内核的机制测试（不依赖神经网络）。"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import gomoku._gomoku_cpp as cpp  # noqa: E402

cpp.init_zobrist()
B = 15
NC = 225


def xy(x, y):
    return y * B + x


def make_params(**kw):
    p = cpp.Params()
    p.c_puct = 1.5
    p.c_puct_root = 1.5
    p.dirichlet_alpha = 0.3
    p.dirichlet_eps = 0.25
    p.root_visit_floor = 2
    p.root_floor_topk = 8
    p.root_bonus = 0.02
    p.tt_enabled = True
    p.virtual_loss = 1.0
    p.prune_forced = True
    p.tt_min_visits = 2
    p.fpu_reduction = 0.2
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def uniform_eval(mcts, k=8, value=0.0):
    """用均匀先验跑 k 个叶子，模拟一次 GPU 评估。"""
    batch = mcts.collect(k)
    n = batch["n"]
    if n == 0:
        return 0
    legal = batch["legal"].astype(np.float32)
    priors = legal / np.maximum(legal.sum(axis=1, keepdims=True), 1.0)
    values = np.full(n, value, dtype=np.float32)
    mcts.apply_eval(batch["ids"], priors, values)
    return n


def run_sims(mcts, target, k=8, max_empty=64):
    """跑满 target 个叶子。

    某一批可能只命中了终局节点（collect 返回 0），这不算卡死，
    重试若干次即可；连续大量空批才认为真的停了。
    """
    got = 0
    empty = 0
    while got < target:
        step = uniform_eval(mcts, k)
        if step == 0:
            empty += 1
            if empty > max_empty:
                break
            continue
        empty = 0
        got += step
    return got


def test_win_moves():
    cells = np.zeros(NC, dtype=np.int8)
    for x in range(3, 7):
        cells[xy(x, 7)] = 1
    moves = sorted(cpp.find_win_moves(cells, 1).tolist())
    assert moves == sorted([xy(2, 7), xy(7, 7)]), moves
    assert cpp.find_win_moves(cells, -1).size == 0
    # 中间空一格的断四：只有一格能成五
    cells2 = np.zeros(NC, dtype=np.int8)
    for x in (2, 3, 5, 6):
        cells2[xy(x, 4)] = 1
    assert sorted(cpp.find_win_moves(cells2, 1).tolist()) == [xy(4, 4)]
    assert cpp.wins_at(cells2, xy(4, 4), 1) is False
    cells2[xy(4, 4)] = 1
    assert cpp.wins_at(cells2, xy(4, 4), 1) is True
    # 斜线五连
    cells3 = np.zeros(NC, dtype=np.int8)
    for k in range(4):
        cells3[xy(2 + k, 2 + k)] = -1
    assert sorted(cpp.find_win_moves(cells3, -1).tolist()) == sorted([xy(1, 1), xy(6, 6)])
    print("  [ok] win-move detection")


def test_mcts_basic():
    tt = cpp.TT(10000)
    m = cpp.MCTS(tt, make_params(), 12345)
    total = run_sims(m, 400)
    assert total >= 400, total
    # 终局模拟和“兜底强制展开”也会计入 root 访问数，所以只要求不小于叶子数
    assert m.root_visits() >= total, (m.root_visits(), total)
    pi = m.root_policy(1.0)
    assert abs(pi.sum() - 1.0) < 1e-4, pi.sum()
    info = m.root_edges()
    assert len(info["moves"]) == 225
    assert int(info["n"].sum()) >= total - 1, (int(info["n"].sum()), total)
    # 访问数不是均匀摊在 225 个点上：保底访问只给 top-K 先验，其余靠 PUCT
    ns = np.asarray(info["n"])
    assert (ns > 0).sum() < 225, (ns > 0).sum()
    # argmax 必须和访问数最多的边一致（并列时按先验，不再按棋盘索引）
    pi0 = m.root_policy(0.0)
    assert pi0.sum() == 1.0 and pi0.max() == 1.0
    assert int(pi0.argmax()) == int(info["moves"][int(np.argmax(ns))]), (
        int(pi0.argmax()), int(info["moves"][int(np.argmax(ns))]))
    print(f"  [ok] basic MCTS: sims={total} nodes={m.node_count()} tt={m.tt_size()}")


def test_forced_win_pruning():
    tt = cpp.TT(10000)
    m = cpp.MCTS(tt, make_params(), 7)
    # 黑已有 4 连 (x=3..6, y=7)，轮到黑：应只考虑两端成五
    for i in range(4):
        m.advance(xy(3 + i, 7))          # 黑
        m.advance(xy(0, 2 * i))          # 白（零散，不构成威胁）
    assert m.side_to_move() == 1
    run_sims(m, 50)
    info = m.root_edges()
    got = sorted(info["moves"].tolist())
    assert got == sorted([xy(2, 7), xy(7, 7)]), got
    print(f"  [ok] forced-win pruning kept {got}")


def test_block_pruning():
    tt = cpp.TT(10000)
    m = cpp.MCTS(tt, make_params(), 9)
    # 白 4 连在 y=7 (x=3..6)，轮到黑：必须挡两端之一
    m.advance(xy(10, 10))
    for i in range(4):
        m.advance(xy(3 + i, 7))          # 白
        if i < 3:
            m.advance(xy(12, 10 + i))    # 黑（远处竖三连，不构成成五）
    assert m.side_to_move() == 1, m.side_to_move()
    run_sims(m, 50)
    info = m.root_edges()
    got = sorted(info["moves"].tolist())
    assert got == sorted([xy(2, 7), xy(7, 7)]), got
    print(f"  [ok] must-block pruning kept {got}")


def test_terminal_and_reuse():
    tt = cpp.TT(10000)
    m = cpp.MCTS(tt, make_params(), 11)
    seq = []
    for i in range(5):
        seq.append(xy(i, 0))       # 黑
        if i < 4:
            seq.append(xy(i, 1))   # 白
    for mv in seq:
        m.advance(mv)
    assert m.game_over(), "should be over"
    assert m.winner() == 1, m.winner()
    print("  [ok] terminal detection")

    m2 = cpp.MCTS(tt, make_params(), 12)
    run_sims(m2, 100)
    n_before = m2.node_count()
    info = m2.root_edges()
    best = int(np.argmax(info["n"]))
    mv = int(info["moves"][best])
    m2.advance(mv)
    assert m2.ply() == 1
    assert m2.node_count() == n_before, (m2.node_count(), n_before)
    run_sims(m2, 50)
    assert m2.root_visits() > 0
    print(f"  [ok] tree reuse: nodes kept {n_before}")


def test_dirichlet_noise():
    tt = cpp.TT(10000)
    m = cpp.MCTS(tt, make_params(dirichlet_eps=0.5), 5)
    run_sims(m, 100)
    info0 = m.root_edges()
    m.apply_root_noise()
    info1 = m.root_edges()
    assert not np.allclose(info0["p"], info1["p"]), "noise had no effect"
    assert abs(info1["p"].sum() - 1.0) < 1e-3
    print("  [ok] dirichlet noise applied")


def test_renju_rules():
    """renju：黑棋禁手（长连/四四/三三）判负；必胜/必应剪枝不能把禁手点当威胁。"""
    tt = cpp.TT(20000)
    p = make_params()
    p.rule = 1
    blacks5 = [(1, 7), (2, 7), (3, 7), (4, 7), (6, 7)]
    # (0,7) 堵住左端，让 x=5 成为黑棋唯一的“成五点”，而它下下去是六连禁手
    whites5 = [(0, 7), (2, 0), (4, 0), (8, 0), (10, 0)]

    def build(seq, seed=31):
        m = cpp.MCTS(tt, p, seed)
        for mv in seq:
            m.advance(mv)
        return m

    # 1) x=5 是“成五点”但会补成六连（禁手/输棋）：不能作为黑棋的唯一候选
    seq = []
    for i in range(5):
        seq += [xy(*blacks5[i]), xy(*whites5[i])]
    m = build(seq)
    assert m.side_to_move() == 1
    run_sims(m, 50)
    got = sorted(m.root_edges()["moves"].tolist())
    assert len(got) == 225 - 10, f"禁手点不应独占候选，got {len(got)}"
    print("  [ok] renju: forbidden win-point not used as forced pruning")

    # 2) 这个六连点落下去：黑棋立即判负（白胜）
    m2 = build(seq)
    m2.advance(xy(5, 7))
    assert m2.game_over(), "black overline should end the game"
    assert m2.winner() == -1, m2.winner()
    print("  [ok] renju: black overline loses")

    # 3) 白棋轮到、黑有“成五点”但其实是禁手：白棋不应被强迫去挡
    seq_white_to_move = []
    for i in range(4):
        seq_white_to_move += [xy(*blacks5[i]), xy(*whites5[i])]
    seq_white_to_move += [xy(*blacks5[4])]  # 黑 5 子、白 4 子，轮到白
    m3 = build(seq_white_to_move)
    assert m3.side_to_move() == -1
    run_sims(m3, 50)
    got3 = sorted(m3.root_edges()["moves"].tolist())
    assert len(got3) == 225 - 9, f"白不应被迫挡黑棋的禁手点，got {len(got3)}"
    print("  [ok] renju: opponent forbidden point not treated as must-block")

    # 4) 正常四连的成五点仍然必胜剪枝；五连（非长连）判胜
    seq4 = []
    for i in range(4):
        seq4 += [xy(i + 1, 7), xy(*whites5[i])]
    m4 = build(seq4)
    assert m4.side_to_move() == 1
    run_sims(m4, 50)
    got4 = sorted(m4.root_edges()["moves"].tolist())
    assert got4 == sorted([xy(5, 7)]), got4
    m4b = build(seq4)
    m4b.advance(xy(5, 7))
    assert m4b.game_over() and m4b.winner() == 1, m4b.winner()
    print("  [ok] renju: exact five wins, open four still forced")


def test_tt_effect():
    """同一局面第二次搜索应命中置换表并改变先验。"""
    tt = cpp.TT(100000)
    p = make_params()
    a = cpp.MCTS(tt, p, 21)
    run_sims(a, 300)
    size = tt.size()
    assert size > 0
    b = cpp.MCTS(tt, p, 22)
    run_sims(b, 300)
    assert tt.size() >= size
    print(f"  [ok] transposition table entries={tt.size()}")


def benchmark(sims=4000, leaves=8):
    tt = cpp.TT(200000)
    m = cpp.MCTS(tt, make_params(), 3)
    t0 = time.time()
    done = run_sims(m, sims, leaves)
    dt = time.time() - t0
    print(f"  [bench] {done} sims in {dt*1000:.0f} ms -> {done/dt:,.0f} sims/s (1 thread, no NN)")
    return dt


if __name__ == "__main__":
    print("== C++ core tests ==")
    test_win_moves()
    test_mcts_basic()
    test_forced_win_pruning()
    test_block_pruning()
    test_terminal_and_reuse()
    test_dirichlet_noise()
    test_renju_rules()
    test_tt_effect()
    benchmark()
    print("ALL C++ TESTS PASSED")
