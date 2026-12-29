"""自对弈：批量 MCTS 驱动、温度退火、1% 坏棋探索、快/全搜索混合、fork 中盘续弈。"""
from __future__ import annotations

import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config, GateConfig, SearchConfig, SelfPlayConfig
from .features import NUM_CELLS, check_winner, final_score_margin
from .mcts import (
    NetEvaluator,
    build_leaf_arrays,
    make_params,
    make_tt,
    obs_from_leaf_batch,
    obs_from_tree,
    priors_from_logits,
)
from .types import GameRecord, Position, result_value


def available_cpus() -> int:
    """容器实际的 CPU 配额（cgroup v2 / v1），拿不到时退回 os.cpu_count()。"""
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
            quota, period = f.read().split()
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except Exception:  # noqa: BLE001 - 非 Linux / 无 cgroup 时忽略
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except Exception:  # noqa: BLE001
        pass
    return os.cpu_count() or 1


@dataclass
class _Slot:
    tree: Any
    moves: List[int]
    positions: List[Position]
    root_values: List[float]
    root_visits: List[int]   # 每手的根节点访问数（sims），与 root_values 对齐
    target_sims: int
    source: int                # 0 = 快速搜索, 1 = 完整搜索
    game_id: str
    net_black: int
    net_white: int
    rule: str = "free"         # free = 无禁手, renju = 有禁手（仅黑禁手）
    index: int = 0
    started_at: float = 0.0
    forked_from: Optional[str] = None
    fork_ply: int = 0
    cut: bool = False          # 达到 max_plies 提前封盘
    exhausted: bool = False    # 搜索已无法产出新叶子
    notes: Dict[str, Any] = field(default_factory=dict)


class SelfPlayRunner:
    """驱动多局并行自对弈；一局一个 C++ 树，共享置换表。"""

    def __init__(
        self,
        cfg: Config,
        evaluator: NetEvaluator,
        tt,
        rng: np.random.Generator,
        fork_source: Optional[Callable[[], Optional[Tuple[List[int], List[float], str, int]]]] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        concurrency: Optional[int] = None,
        player_name: str = "",
        match_names: Tuple[str, str] = ("test", "best"),
        rule_mix: float = 0.5,
        dual_rules: bool = False,
    ) -> None:
        self.cfg = cfg
        self.ev = evaluator
        self.tt = tt
        self.rng = rng
        self.fork_source = fork_source
        self.on_event = on_event
        self.player_name = str(player_name)  # 自对弈使用的权重名（打印用）
        self.match_names = (str(match_names[0]), str(match_names[1]))
        self.rule_mix = float(min(max(rule_mix, 0.0), 1.0))  # 无禁手占比
        self.dual_rules = bool(dual_rules)
        # 两套搜索参数：唯一区别是 rule（0 无禁手 / 1 有禁手）
        self.params_free = make_params(cfg.search)
        self.params_renju = make_params(cfg.search)
        self.params_renju.rule = 1
        self.params = self.params_free
        self.s = cfg.search
        self.sp = cfg.selfplay
        self.concurrency = int(concurrency or cfg.selfplay.concurrent_games)
        requested = int(getattr(cfg.selfplay, "threads", 0) or 0)
        self.threads = requested if requested > 0 else min(16, available_cpus())
        self._game_counter = 0
        self.evals = 0  # 本 runner 生命周期内评估过的叶子数（吞吐统计）

    def _emit(self, kind: str, **payload: Any) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)

    # ------------------------------------------------------------------ 自对弈
    def run(self, n_games: int, iteration: int = 0) -> List[GameRecord]:
        return self._play(n_games, iteration, collect_records=True, match=False)

    # ------------------------------------------------------------------ gate
    def run_match(
        self,
        n_games: int,
        sims: int,
        gate: GateConfig,
        iteration: int = 0,
        names: Tuple[str, str] | None = None,
        rule: str = "free",
    ) -> List[Dict[str, Any]]:
        """新权重(0) vs 旧权重(1)。返回每局结果字典（含着法与双方权重名）。"""
        self._gate_rule = rule if rule in ("free", "renju") else "free"
        self._gate_sims = int(sims)
        self._gate = gate
        if names is not None:
            self.match_names = (str(names[0]), str(names[1]))
        # 颜色互换的两局（index 2k / 2k+1）共用同一个随机开局，抵消先手优势
        self._gate_seed = int(self.rng.integers(0, 2**31 - 1))
        records = self._play(n_games, iteration, collect_records=False, match=True)
        return records  # type: ignore[return-value]

    def _opening_moves(self, pair_id: int) -> List[int]:
        """第 pair_id 对局使用的固定随机开局（只要求合法、不重复）。"""
        n = int(getattr(self._gate, "random_opening_plies", 0))
        if n <= 0:
            return []
        rng = np.random.default_rng(self._gate_seed + pair_id)
        cells = np.zeros(NUM_CELLS, dtype=np.int8)
        moves: List[int] = []
        for _ in range(min(n, NUM_CELLS)):
            legal = np.nonzero(cells == 0)[0]
            mv = int(legal[int(rng.integers(0, legal.size))])
            cells[mv] = 1
            moves.append(mv)
        return moves

    # ------------------------------------------------------------------ 内部
    def _new_slot(self, index: int, match: bool, iteration: int) -> _Slot:
        prefix: List[int] = []
        prefix_values: List[float] = []
        prefix_visits: List[int] = []
        forked_from: Optional[str] = None
        fork_ply = 0
        if not match and self.fork_source is not None and self.rng.random() < self.sp.fork_ratio:
            got = self.fork_source()
            if got is not None:
                prefix, prefix_values, forked_from, fork_ply = got
                # 前缀来自历史棋谱，没有当时的 sims 记录
                prefix_visits = [0] * len(prefix)

        net_black, net_white = 0, 0
        if match:
            # 轮换先后手，黑白各半
            if index % 2 == 0:
                net_black, net_white = 0, 1
            else:
                net_black, net_white = 1, 0
            # 同一 pair（2k/2k+1）用同一个随机开局，两局只差颜色
            prefix = self._opening_moves(index // 2)
            # 随机开局没有经过搜索，价值/sims 记为 0（SGF 里这几手不写标签）
            prefix_values = [0.0] * len(prefix)
            prefix_visits = [0] * len(prefix)

        if match:
            source = 1
            target = self._gate_sims
        else:
            source = 1 if self.rng.random() < self.s.full_ratio else 0
            target = self.s.full_sims if source == 1 else self.s.fast_sims

        # 规则：自对弈按 rule_mix 概率混合；gate 用固定规则（在 run_match 里设置）
        rule = getattr(self, "_gate_rule", None) if match else None
        if rule is None:
            rule = "free" if self.rng.random() < self.rule_mix else "renju"

        tree = self._make_tree(prefix, rule)
        self._game_counter += 1
        gid = f"i{iteration:04d}_{index:05d}_{uuid.uuid4().hex[:8]}"
        slot = _Slot(
            tree=tree,
            moves=list(prefix),
            positions=[],
            root_values=list(prefix_values),
            root_visits=list(prefix_visits),
            target_sims=target,
            source=source,
            game_id=gid,
            net_black=net_black,
            net_white=net_white,
            rule=rule,
            index=index,
            started_at=time.time(),
            forked_from=forked_from,
            fork_ply=fork_ply,
            notes=(
                {
                    "fast_sims": int(self.s.fast_sims),
                    "full_sims": int(self.s.full_sims),
                    "full_ratio": float(self.s.full_ratio),
                }
                if not match
                else {}
            ),
        )
        if not match:
            tree.apply_root_noise()
        return slot

    def _make_tree(self, prefix: Sequence[int], rule: str = "free"):
        from . import _gomoku_cpp as cpp

        params = self.params_renju if rule == "renju" else self.params_free
        seed = int(self.rng.integers(1, 2**63 - 1))
        tree = cpp.MCTS(self.tt, params, seed)
        if prefix:
            tree.set_moves(list(prefix))
        return tree

    def _play(
        self,
        n_games: int,
        iteration: int,
        collect_records: bool,
        match: bool,
    ) -> List[Any]:
        slots: List[_Slot] = []
        finished: List[Any] = []
        next_index = 0
        stagnant = 0
        t_start = time.time()
        prev_active = 0
        k = int(self.s.leaves_per_game)
        # gate 提前收敛：任一方胜局先到 win_threshold 就停掉剩余对局
        stop_at = 0
        if match and getattr(self, "_gate", None) is not None:
            try:
                stop_at = max(0, int(getattr(self._gate, "win_threshold", 0) or 0))
            except Exception:  # noqa: BLE001
                stop_at = 0
        stop_at = min(stop_at, int(n_games))
        stopped_early = False
        # C++ 选树/回传在线程池里并行；GPU 推理留在主线程
        pool = (
            ThreadPoolExecutor(max_workers=min(self.threads, max(1, self.concurrency)))
            if self.threads > 1
            else None
        )

        def finish_slot(slot: _Slot) -> None:
            nonlocal stopped_early
            result = self._close(slot, iteration, collect_records, match)
            finished.append(result)
            if match:
                new_won = int(result["winner"])
                winner_color = int(result["winner_color"])
                if new_won > 0:
                    winner_name = self.match_names[0]
                elif new_won < 0:
                    winner_name = self.match_names[1]
                else:
                    winner_name = "draw"
            else:
                new_won = int(getattr(result, "winner", 0))
                winner_color = new_won
                winner_name = ""
            self._emit(
                "game_finish",
                index=slot.index,
                finished=len(finished),
                total=n_games,
                active=len(slots),
                plies=len(slot.moves),
                winner=new_won,
                winner_color=winner_color,
                winner_name=winner_name,
                using=self.player_name,
                net_black=slot.net_black,
                net_white=slot.net_white,
                game=result,  # 供上层实时写 SGF（自对弈是 GameRecord，gate 是 dict）
                game_seconds=time.time() - slot.started_at,
                elapsed=time.time() - t_start,
            )
            # 任一方胜局数先到 win_threshold：标记提前结束（剩余对局直接丢弃）
            if match and stop_at > 0 and not stopped_early:
                new_wins = sum(1 for r in finished if int(r["winner"]) > 0)
                old_wins = sum(1 for r in finished if int(r["winner"]) < 0)
                if new_wins >= stop_at or old_wins >= stop_at:
                    stopped_early = True
                    self._emit(
                        "gate_stop",
                        finished=len(finished),
                        total=n_games,
                        new_wins=new_wins,
                        old_wins=old_wins,
                        threshold=stop_at,
                    )

        while len(finished) < n_games:
            if stopped_early:
                # 已经有结论：把还在下/还没开始的对局全部丢掉
                slots = []
                break
            while len(slots) < self.concurrency and next_index < n_games:
                slot = self._new_slot(next_index, match, iteration)
                slots.append(slot)
                next_index += 1
                self._emit(
                    "game_start",
                    index=slot.index,
                    active=len(slots),
                    started=next_index,
                    total=n_games,
                )
            prev_active = len(slots)

            # 1) 搜索完成（或搜索已穷尽）→ 落子
            alive: List[_Slot] = []
            progressed = False
            for slot in slots:
                if slot.cut:
                    finish_slot(slot)
                    progressed = True
                    continue
                if slot.tree.game_over():
                    finish_slot(slot)
                    progressed = True
                    continue
                if slot.tree.root_visits() >= slot.target_sims or slot.exhausted:
                    self._finalize_move(slot, match)
                    progressed = True
                    if slot.tree.game_over() or slot.cut:
                        finish_slot(slot)
                        continue
                alive.append(slot)
            slots = alive
            # 所有对局都已发车后，活跃线程数只减不增 —— 逐步释放
            if next_index >= n_games and len(slots) < prev_active:
                self._emit(
                    "release",
                    active=len(slots),
                    finished=len(finished),
                    total=n_games,
                    remaining=len(slots),
                )
            if not slots:
                if not progressed:
                    raise RuntimeError("Self-play stalled: no active games and no progress")
                stagnant = 0
                continue

            # 2) 收集叶子（C++ 部分在线程池里并行，GIL 已由绑定释放）
            parts: List[Tuple[_Slot, dict]] = []
            total = 0
            if pool is not None:
                list(pool.map(lambda tr: tr.collect_raw(k), [s.tree for s in slots]))
                batches = [(s, s.tree.take_batch()) for s in slots]
            else:
                batches = [(s, s.tree.collect(k)) for s in slots]
            for slot, batch in batches:
                if batch["n"] > 0:
                    parts.append((slot, batch))
                    total += int(batch["n"])
                elif not slot.tree.game_over():
                    # 树已无可评估叶子（例如必应着法的所有子节点都是终局），
                    # 视为搜索完成，下一轮直接落子，避免空转。
                    slot.exhausted = True
            if total == 0:
                stagnant += 1
                if stagnant > 8:
                    raise RuntimeError("Self-play stalled: no evaluable leaves produced for several rounds")
                continue
            stagnant = 0

            # 3) 批量推理
            obs, legal = build_leaf_arrays(parts, total)
            self.evals += total
            if match:
                which = np.empty(total, dtype=np.int32)
                off = 0
                for slot, b in parts:
                    n = int(b["n"])
                    # 叶子的行棋方决定用哪个网络
                    to_move = b["to_move"]
                    which[off : off + n] = np.where(
                        to_move == 1, slot.net_black, slot.net_white
                    )
                    off += n
                logits, values = self.ev(obs, which)
            elif self.dual_rules and getattr(self.ev, "n_nets", 1) > 1:
                # 双规则：每行按所属对局的规则选 free(0) / renju(1) 的权重
                which = np.fromiter(
                    (0 if slot.rule == "free" else 1 for slot, b in parts
                     for _ in range(int(b["n"]))),
                    dtype=np.int32, count=total,
                )
                logits, values = self.ev(obs, which)
            else:
                logits, values = self.ev(obs)

            # 4) 写回先验并回传（同样并行）
            if pool is not None:
                jobs = []
                off = 0
                for slot, b in parts:
                    n = int(b["n"])
                    priors = priors_from_logits(logits[off : off + n], legal[off : off + n])
                    jobs.append(
                        pool.submit(slot.tree.apply_eval, b["ids"], priors, values[off : off + n])
                    )
                    off += n
                for job in jobs:
                    job.result()
            else:
                off = 0
                for slot, b in parts:
                    n = int(b["n"])
                    priors = priors_from_logits(logits[off : off + n], legal[off : off + n])
                    slot.tree.apply_eval(b["ids"], priors, values[off : off + n])
                    off += n

        if pool is not None:
            pool.shutdown(wait=True)
        return finished

    def _finalize_move(self, slot: _Slot, match: bool) -> None:
        tree = slot.tree
        slot.exhausted = False
        obs, to_move, _last, _prev, ply = obs_from_tree(tree)
        pi = tree.root_policy(1.0).astype(np.float32)
        root_value = float(tree.root_value())
        cells = tree.current_cells()

        if match:
            opening = int(getattr(self._gate, "random_opening_plies", 0))
            sample_until = opening + int(self._gate.temp_moves)
            prob = tree.root_policy(1.0)
            total = float(prob.sum())
            if ply < sample_until and total > 0:
                # 开局后仍按访问分布采样，保证每个 pair 内部也有差异
                mv = int(self.rng.choice(NUM_CELLS, p=(prob / total)))
            else:
                mv = int(np.argmax(tree.root_policy(0.0)))
        else:
            temp = self.s.temp_init if ply < self.s.temp_moves else self.s.temp_final
            mv = -1
            bad = self.s.bad_move_prob > 0 and self.rng.random() < self.s.bad_move_prob
            if bad:
                mv = self._pick_bad_move(tree, cells)
            if mv < 0:
                prob = tree.root_policy(temp)
                total = float(prob.sum())
                if not np.isfinite(total) or total <= 0:
                    prob = (cells == 0).astype(np.float32)
                    total = float(prob.sum())
                prob = prob / total
                mv = int(self.rng.choice(NUM_CELLS, p=prob))
            source = 2 if bad else slot.source
            slot.positions.append(
                Position(
                    obs=obs,
                    policy=pi,
                    value=0.0,
                    score=0.0,
                    player=to_move,
                    source=source,
                    root_value=root_value,
                )
            )

        slot.moves.append(mv)
        slot.root_values.append(root_value)
        slot.root_visits.append(int(tree.root_visits()))  # 这一手搜索用了多少 sims
        tree.advance(mv)
        if tree.game_over():
            return
        if len(slot.moves) >= self.sp.max_plies:
            slot.cut = True
            return
        if match:
            slot.target_sims = self._gate_sims
        else:
            # 每一手重新抽签：约 full_ratio 的手用完整搜索，其余用快速搜索
            slot.source = 1 if self.rng.random() < self.s.full_ratio else 0
            slot.target_sims = (
                self.s.full_sims if slot.source == 1 else self.s.fast_sims
            )
            tree.apply_root_noise()

    def _pick_bad_move(self, tree, cells: np.ndarray) -> int:
        legal = np.nonzero(cells == 0)[0]
        if legal.size == 0:
            return -1
        info = tree.root_edges()
        visits = np.zeros(NUM_CELLS, dtype=np.int64)
        if len(info["moves"]):
            visits[info["moves"]] = info["n"]
        order = legal[np.argsort(visits[legal], kind="stable")]
        k = max(1, int(round(len(order) * float(self.s.bad_move_window))))
        return int(order[self.rng.integers(0, k)])

    def _close(self, slot: _Slot, iteration: int, collect_records: bool, match: bool) -> Any:
        winner = int(slot.tree.winner())
        if match:
            new_is_black = slot.net_black == 0
            winner_color = int(winner)
            if winner == 0:
                new_won = 0
            else:
                new_won = 1 if ((winner == 1) == new_is_black) else -1
            return {
                "winner": new_won,               # 新权重视角 +1/-1/0
                "winner_color": winner_color,    # 胜方颜色 +1 黑 / -1 白 / 0 和
                "moves": list(slot.moves),
                "plies": len(slot.moves),
                "net_black": slot.net_black,
                "net_white": slot.net_white,
                "root_values": list(slot.root_values),
                "root_visits": list(slot.root_visits),
            }

        if len(slot.moves) >= self.s.max_plies and not slot.tree.game_over():
            winner = 0
        margin = final_score_margin(slot.moves) / 10.0
        if not collect_records:
            return winner
        for pos in slot.positions:
            pos.value = float(result_value(winner, pos.player))
            pos.score = float(margin * (1.0 if pos.player == 1 else -1.0))
        return GameRecord(
            moves=list(slot.moves),
            positions=list(slot.positions),
            winner=winner,
            score_margin=float(margin),
            iteration=iteration,
            game_id=slot.game_id,
            forked_from=slot.forked_from,
            fork_ply=slot.fork_ply,
            root_values=list(slot.root_values),
            root_visits=list(slot.root_visits),
            rule=slot.rule,
            notes=dict(slot.notes),
        )


def make_runner(
    cfg: Config,
    net,
    device: str,
    rng: np.random.Generator,
    fork_source=None,
    tt=None,
) -> SelfPlayRunner:
    ev = NetEvaluator([net], device=device, bf16=cfg.train.bf16)
    if tt is None:
        tt = make_tt(cfg.search)
    return SelfPlayRunner(cfg, ev, tt, rng, fork_source=fork_source)
