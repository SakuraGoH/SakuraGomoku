"""纯 Python MCTS：给 GUI / 没有 C++ 扩展的环境用。

与 ``_gomoku_cpp`` 语义一致：PUCT、虚拟损失批量收集、必胜/必堵剪枝、
根节点 Dirichlet 噪声 + 访问下限、温度采样。速度约为 C++ 版的 1/20，
但 GUI 里做几百次模拟的实时分析足够，而且不需要编译器。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import SearchConfig
from .features import BOARD_SIZE, NUM_CELLS

WINLEN = 5

# ---------------------------------------------------------------------------
# 二面体对称（8 个变换）与稳定子：开局对称剪枝用
# ---------------------------------------------------------------------------
_SYM_PERMS: Optional[List[np.ndarray]] = None


def _sym_perms() -> List[np.ndarray]:
    """第 k 个变换的置换索引：cells[perm[k]][i] 就是 i 的像。"""
    global _SYM_PERMS
    if _SYM_PERMS is None:
        idx = np.arange(NUM_CELLS, dtype=np.int32)
        x = idx % BOARD_SIZE
        y = idx // BOARD_SIZE
        L = BOARD_SIZE - 1
        coords = [
            (x, y),          # 0 恒等
            (y, L - x),      # 1 逆时针 90°
            (L - x, L - y),  # 2 旋转 180°
            (L - y, x),      # 3 逆时针 270°
            (L - x, y),      # 4 左右镜像
            (x, L - y),      # 5 上下镜像
            (y, x),          # 6 主对角
            (L - y, L - x),  # 7 副对角
        ]
        _SYM_PERMS = [(c[1] * BOARD_SIZE + c[0]).astype(np.int32) for c in coords]
    return _SYM_PERMS


def _stabilizer(cells: np.ndarray) -> List[int]:
    """使该局面保持不变的变换编号（至少含 0）。"""
    perms = _sym_perms()
    return [k for k in range(8) if np.array_equal(cells, cells[perms[k]])]



# ---------------------------------------------------------------------------
# 规则
# ---------------------------------------------------------------------------
def _build_lines() -> List[List[int]]:
    lines: List[List[int]] = []
    for y in range(BOARD_SIZE):
        lines.append([y * BOARD_SIZE + x for x in range(BOARD_SIZE)])
    for x in range(BOARD_SIZE):
        lines.append([y * BOARD_SIZE + x for y in range(BOARD_SIZE)])
    for d in range(-(BOARD_SIZE - WINLEN), BOARD_SIZE - WINLEN + 1):
        line = [y * BOARD_SIZE + (y + d) for y in range(BOARD_SIZE) if 0 <= y + d < BOARD_SIZE]
        if len(line) >= WINLEN:
            lines.append(line)
    for d in range(WINLEN - 1, 2 * BOARD_SIZE - WINLEN):
        line = [y * BOARD_SIZE + (d - y) for y in range(BOARD_SIZE) if 0 <= d - y < BOARD_SIZE]
        if len(line) >= WINLEN:
            lines.append(line)
    return lines


LINES: List[List[int]] = _build_lines()


def wins_at(cells2d: np.ndarray, mv: int, color: int) -> bool:
    """cells2d 为 (15,15)，mv 已落子；判断是否五连。"""
    y, x = mv // BOARD_SIZE, mv % BOARD_SIZE
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            k = 1
            while k < WINLEN:
                yy, xx = y + dy * k * s, x + dx * k * s
                if 0 <= yy < BOARD_SIZE and 0 <= xx < BOARD_SIZE and cells2d[yy][xx] == color:
                    cnt += 1
                    k += 1
                else:
                    break
        if cnt >= WINLEN:
            return True
    return False


def find_win_moves(cells: np.ndarray, color: int) -> List[int]:
    """所有能立刻成五的空点。"""
    out: List[int] = []
    seen = set()
    for line in LINES:
        n = len(line)
        for i in range(n - WINLEN + 1):
            stones = 0
            empty = -1
            empties = 0
            for k in range(WINLEN):
                v = cells[line[i + k]]
                if v == color:
                    stones += 1
                elif v == 0:
                    empties += 1
                    empty = line[i + k]
                    if empties > 1:
                        break
                else:
                    stones = -1
                    break
            if stones == WINLEN - 1 and empties == 1 and empty not in seen:
                seen.add(empty)
                out.append(empty)
    return out


# ---------------------------------------------------------------------------
# 树结构
# ---------------------------------------------------------------------------
@dataclass
class _Edge:
    move: int
    parent: "_Node"
    p: float = 0.0
    n: int = 0
    w: float = 0.0
    floor: bool = False


@dataclass
class _Node:
    cells: np.ndarray
    to_move: int
    last: int = -1
    prev: int = -1
    ply: int = 0
    visits: int = 0
    vsum: float = 0.0
    expanded: bool = False
    terminal: bool = False
    term_value: float = 0.0
    pending: int = 0
    edges: List[_Edge] = field(default_factory=list)
    children: Dict[int, "_Node"] = field(default_factory=dict)

    @property
    def value(self) -> float:
        return self.vsum / self.visits if self.visits > 0 else 0.0


class PyMCTS:
    def __init__(self, cfg: SearchConfig, rng: Optional[np.random.Generator] = None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()
        self.root = self._make_node(np.zeros(NUM_CELLS, np.int8), 1, -1, -1, 0)

    # ------------------------------------------------------------------
    def _make_node(self, cells, to_move, last, prev, ply) -> _Node:
        nd = _Node(cells=cells, to_move=to_move, last=last, prev=prev, ply=ply)
        if last >= 0:
            board2d = cells.reshape(BOARD_SIZE, BOARD_SIZE)
            mover = -to_move  # 刚下子的那一方
            # 有禁手：黑棋落在禁手点直接判负（本节点行棋方获胜）
            if (int(getattr(self.cfg, "rule", 0)) == 1 and mover == 1
                    and self._is_forbidden(cells, last, mover)):
                nd.terminal = True
                nd.term_value = 1.0
            elif wins_at(board2d, last, mover):
                nd.terminal = True
                nd.term_value = -1.0
            elif ply >= NUM_CELLS:
                nd.terminal = True
                nd.term_value = 0.0
        return nd

    @staticmethod
    def _is_forbidden(cells, mv: int, color: int) -> bool:
        try:
            from . import _gomoku_cpp as cpp

            before = cells.copy()
            before[mv] = 0
            return bool(cpp.is_forbidden(before, int(mv), int(color)))
        except Exception:  # noqa: BLE001 - 没有编译扩展时退回不判禁手
            return False

    def set_moves(self, moves: List[int]) -> None:
        self.root = self._make_node(np.zeros(NUM_CELLS, np.int8), 1, -1, -1, 0)
        for m in moves:
            self.advance(m)

    @property
    def n_visits(self) -> int:
        return self.root.visits

    @property
    def ply(self) -> int:
        return self.root.ply

    @property
    def to_move(self) -> int:
        return self.root.to_move

    def game_over(self) -> bool:
        return self.root.terminal

    def winner(self) -> int:
        if not self.root.terminal:
            return 0
        # term_value 是本节点行棋方视角：<0 输、>0 赢（对方下禁手）、0 和棋
        if self.root.term_value < 0:
            return -self.root.to_move
        if self.root.term_value > 0:
            return self.root.to_move
        return 0

    # ------------------------------------------------------------------
    def apply_root_noise(self) -> None:
        r = self.root
        if not r.expanded or not r.edges:
            return
        eps = float(self.cfg.dirichlet_eps)
        noise = self.rng.dirichlet([float(self.cfg.dirichlet_alpha)] * len(r.edges))
        for e, nz in zip(r.edges, noise):
            e.p = (1.0 - eps) * e.p + eps * float(nz)

    def _candidates(self, nd: _Node) -> List[int]:
        empties = np.flatnonzero(nd.cells == 0).tolist()
        if not self.cfg.prune_forced or not empties:
            return empties
        mine = find_win_moves(nd.cells, nd.to_move)
        if int(getattr(self.cfg, "rule", 0)) == 1 and nd.to_move == 1:
            mine = [m for m in mine if not self._is_forbidden(nd.cells, m, 1)]
        if mine:
            return mine
        theirs = find_win_moves(nd.cells, -nd.to_move)
        if int(getattr(self.cfg, "rule", 0)) == 1 and -nd.to_move == 1:
            theirs = [m for m in theirs if not self._is_forbidden(nd.cells, m, 1)]
        return theirs if theirs else empties

    def _expand(self, nd: _Node, priors: np.ndarray) -> None:
        cand = np.asarray(self._candidates(nd), dtype=np.int32)
        nd.expanded = True
        if cand.size == 0:
            nd.terminal = True
            nd.term_value = 0.0
            return

        # ---- 开局对称剪枝：局面有非平凡对称时，把等价着法合并成一个轨道 ----
        merged = False
        if (bool(getattr(self.cfg, "symmetry_prune", True))
                and nd.ply <= int(getattr(self.cfg, "symmetry_ply_limit", 6))
                and cand.size > 1):
            stab = _stabilizer(nd.cells)
            if len(stab) > 1:
                perms = _sym_perms()
                reps = np.minimum.reduce([perms[k][cand] for k in stab])
                acc: Dict[int, float] = {}
                for rep, m in zip(reps.tolist(), cand.tolist()):
                    acc[rep] = acc.get(rep, 0.0) + max(0.0, float(priors[m]))
                cand = np.fromiter(sorted(acc.keys()), dtype=np.int32, count=len(acc))
                merged = True
                merged_ps = np.array([acc[int(m)] for m in cand], dtype=np.float64)
            else:
                stab = []
        else:
            stab = []

        if merged:
            ps = merged_ps
        else:
            ps = np.array([max(0.0, float(priors[m])) for m in cand], dtype=np.float64)
        s = ps.sum()
        ps = ps / s if s > 1e-12 else np.full(len(cand), 1.0 / len(cand))
        nd.edges = [_Edge(move=int(m), parent=nd, p=float(p)) for m, p in zip(cand, ps)]
        if nd is self.root:
            k = min(int(self.cfg.root_floor_topk), len(nd.edges))
            for i in np.argsort([-e.p for e in nd.edges], kind="stable")[:k]:
                nd.edges[int(i)].floor = True

    def _select(self, nd: _Node) -> _Edge:
        is_root = nd is self.root
        if is_root and self.cfg.root_visit_floor > 0:
            tagged = [e for e in nd.edges if e.floor and e.n < int(self.cfg.root_visit_floor)]
            if tagged:
                return min(tagged, key=lambda e: e.n)
        fpu = nd.value - float(self.cfg.fpu_reduction)
        c = float(self.cfg.c_puct_root) if is_root else float(self.cfg.c_puct)
        sqrt_n = math.sqrt(nd.visits + 1.0)
        best, best_s = nd.edges[0], -1e300
        for e in nd.edges:
            q = e.w / e.n if e.n > 0 else fpu
            s = q + c * e.p * sqrt_n / (1.0 + e.n)
            if s > best_s:
                best_s, best = s, e
        return best

    # ------------------------------------------------------------------
    def collect(self, k: int) -> Tuple[List[_Node], List[List[_Edge]]]:
        leaves: List[_Node] = []
        paths: List[List[_Edge]] = []
        terminals = 0
        for _ in range(k):
            nd = self.root
            path: List[_Edge] = []
            while True:
                if nd.terminal:
                    self._backup(path, nd.term_value)
                    terminals += 1
                    break
                if not nd.expanded:
                    if nd.pending > 0:
                        self._abort(path)
                        break
                    nd.pending += 1
                    leaves.append(nd)
                    paths.append(path)
                    break
                e = self._select(nd)
                e.n += 1
                e.w -= float(self.cfg.virtual_loss)
                nd.visits += 1
                path.append(e)
                child = nd.children.get(e.move)
                if child is None:
                    child = self._child(nd, e.move)
                    nd.children[e.move] = child
                nd = child
        # 整批都撞终局：强制展开一个没建过/没访问过的根候选，避免访问数卡死
        if not leaves and terminals:
            forced = self._force_expand_root()
            if forced is not None:
                leaves.append(forced[0])
                paths.append(forced[1])
        return leaves, paths

    def _force_expand_root(self):
        r = self.root
        if not r.expanded or not r.edges:
            return None
        cand = [e for e in r.edges if e.move not in r.children]
        if not cand:
            cand = sorted(r.edges, key=lambda e: e.n)[:1]
        if not cand:
            return None
        e = max(cand, key=lambda x: x.p)
        child = r.children.get(e.move)
        if child is None:
            child = self._child(r, e.move)
            r.children[e.move] = child
        if child.terminal or child.pending > 0:
            return None
        e.n += 1
        e.w -= float(self.cfg.virtual_loss)
        r.visits += 1
        child.pending += 1
        return child, [e]

    def _child(self, nd: _Node, move: int) -> _Node:
        cells = nd.cells.copy()
        cells[move] = nd.to_move
        return self._make_node(cells, -nd.to_move, move, nd.last, nd.ply + 1)

    def _backup(self, path: List[_Edge], value: float) -> None:
        # value 是「叶子行棋方视角」；最深的那条边属于它的对手，
        # 所以从最深边开始要取反，之后逐层翻转。
        v = -value
        for e in reversed(path):
            e.w += v + float(self.cfg.virtual_loss)
            e.parent.vsum += v
            v = -v

    def _abort(self, path: List[_Edge]) -> None:
        for e in reversed(path):
            e.w += float(self.cfg.virtual_loss)
            if e.n > 0:
                e.n -= 1
            if e.parent.visits > 0:
                e.parent.visits -= 1

    def apply_eval(self, leaves, paths, priors: np.ndarray, values: np.ndarray) -> None:
        for i, nd in enumerate(leaves):
            nd.pending = 0
            self._expand(nd, priors[i])
            self._backup(paths[i], float(values[i]))

    # ------------------------------------------------------------------
    def _root_orbit_mask(self) -> Optional[List[int]]:
        """根节点是否做过对称合并；是则返回稳定子，否则 None。"""
        r = self.root
        if not bool(getattr(self.cfg, "symmetry_prune", True)):
            return None
        if r.ply > int(getattr(self.cfg, "symmetry_ply_limit", 6)):
            return None
        stab = _stabilizer(r.cells)
        return stab if len(stab) > 1 else None

    def _root_items(self) -> Tuple[List[int], List[int], List[float], List[float]]:
        """根边；做过对称合并时展开成每个等价着法（访问/先验按轨道大小均摊）。"""
        r = self.root
        stab = self._root_orbit_mask()
        moves: List[int] = []
        ns: List[int] = []
        ws: List[float] = []
        ps: List[float] = []
        if stab is None:
            for e in r.edges:
                moves.append(e.move)
                ns.append(e.n)
                ws.append(e.w)
                ps.append(e.p)
            return moves, ns, ws, ps
        perms = _sym_perms()
        for e in r.edges:
            orbit = []
            for k in stab:
                mv = int(perms[k][e.move])
                if mv not in orbit:
                    orbit.append(mv)
            kk = max(1, len(orbit))
            per_n, rem = divmod(int(e.n), kk)
            for j, mv in enumerate(orbit):
                add = 1 if rem > 0 else 0
                if rem > 0:
                    rem -= 1
                moves.append(mv)
                ns.append(per_n + add)
                ws.append(e.w / kk)
                ps.append(e.p / kk)
        return moves, ns, ws, ps

    def root_edges(self) -> Dict[str, Any]:
        moves, ns, ws, ps = self._root_items()
        n = np.array(ns, dtype=np.int32)
        w = np.array(ws, dtype=np.float32)
        return {
            "moves": moves,
            "n": n,
            "p": np.array(ps, dtype=np.float32),
            "q": np.where(n > 0, w / np.maximum(n, 1), 0.0).astype(np.float32),
        }

    def root_value(self) -> float:
        return self.root.value

    def root_policy(self, temp: float) -> np.ndarray:
        out = np.zeros(NUM_CELLS, np.float32)
        moves, ns, _ws, _ps = self._root_items()
        if not moves:
            return out
        n = np.asarray(ns, dtype=np.float64)
        if temp <= 1e-3:
            order = sorted(range(len(moves)), key=lambda i: (n[i], _ps[i]), reverse=True)
            out[moves[order[0]]] = 1.0
            return out
        mx = n.max() or 1.0
        w = np.power(n / mx, 1.0 / temp)
        s = w.sum()
        if s <= 0:
            out[moves[int(np.argmax(n))]] = 1.0
            return out
        for mv, x in zip(moves, w / s):
            out[mv] = float(x)
        return out

    def advance(self, move: int) -> None:
        r = self.root
        child = r.children.get(move)
        if child is None:
            if r.cells[move] != 0:
                raise ValueError(f"illegal move {move}")
            child = self._child(r, move)
        child.last = move
        child.prev = r.last
        self.root = child
