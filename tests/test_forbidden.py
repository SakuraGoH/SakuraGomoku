"""禁手判定自测（仅黑：长连 / 四四 / 三三）。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import numpy as np  # noqa: E402

from gomoku import _gomoku_cpp as cpp  # noqa: E402

B = 15


def idx(x, y):
    return y * B + x


def board(stones):
    c = np.zeros(225, np.int8)
    for (x, y, col) in stones:
        c[idx(x, y)] = col
    return c


def show(tag, got, want):
    ok = "OK " if got == want else "FAIL"
    print(f"  [{ok}] {tag}: forbidden={got} (期望 {want})")
    return got == want


results = []
# 1) 长连：黑已有 x=3..7 五连，再下 x=8 -> 6 连，禁手
c = board([(x, 7, 1) for x in range(3, 8)])
results.append(show("长连（x=3..7 再下 8）", cpp.is_forbidden(c, idx(8, 7), 1), True))

# 2) 恰好五连（x=3..6 再下 7）-> 不是长连，允许
c = board([(x, 7, 1) for x in range(3, 7)])
results.append(show("成五（x=3..6 再下 7）", cpp.is_forbidden(c, idx(7, 7), 1), False))

# 3) 四四：横竖各一个冲四/活四
c = board([(3, 7, 1), (4, 7, 1), (5, 7, 1), (6, 4, 1), (6, 5, 1), (6, 6, 1)])
results.append(show("四四（(6,7) 横竖同时成四）", cpp.is_forbidden(c, idx(6, 7), 1), True))

# 4) 三三：横竖各一个活三
c = board([(5, 7, 1), (6, 7, 1), (7, 5, 1), (7, 6, 1)])
results.append(show("三三（(7,7) 横竖同时成活三）", cpp.is_forbidden(c, idx(7, 7), 1), True))

# 5) 单个活三：允许
c = board([(5, 7, 1), (6, 7, 1)])
results.append(show("单个活三（(7,7)）", cpp.is_forbidden(c, idx(7, 7), 1), False))

# 6) 白棋永远不受限
c = board([(x, 7, -1) for x in range(3, 8)])
results.append(show("白棋长连", cpp.is_forbidden(c, idx(8, 7), -1), False))

# 7) 空盘中心
results.append(show("空盘中心", cpp.is_forbidden(board([]), idx(7, 7), 1), False))

# 8) 四三（合法）：横向 X.XXX（一个四）+ 斜向活三。
#    旧实现把“四里包含的那个三”也当成三，误判成三三禁手。
stones = [
    (7, 7, 1), (7, 6, -1), (8, 6, 1), (6, 8, -1), (9, 7, 1), (6, 6, -1),
    (7, 5, 1), (10, 8, -1), (9, 5, 1), (8, 5, -1), (9, 4, 1), (9, 6, -1),
    (10, 7, 1), (6, 7, -1), (10, 4, 1), (11, 3, -1), (6, 4, 1), (5, 3, -1),
    (8, 4, 1), (7, 4, -1),
]
results.append(show("四三（M8，合法）", cpp.is_forbidden(board(stones), idx(11, 7), 1), False))

# 9) 成五优先于三三：黑棋落下成五的同时还形成竖向活三，应判胜不判禁手
c = board([(3, 7, 1), (4, 7, 1), (5, 7, 1), (6, 7, 1), (7, 5, 1), (7, 6, 1)])
results.append(show("成五+活三（应合法）", cpp.is_forbidden(c, idx(7, 7), 1), False))

print("\n全部通过" if all(results) else "\n有失败项")
sys.exit(0 if all(results) else 1)
