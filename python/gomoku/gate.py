"""Gate：候选权重 vs 当前最强权重，默认 200 局至少 100 胜才晋升。"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .config import Config
from .mcts import NetEvaluator, make_tt
from .selfplay import SelfPlayRunner


def run_gate(
    cfg: Config,
    candidate,
    current,
    device: str,
    rng: np.random.Generator,
    iteration: int = 0,
    log: Optional[Callable[[str], None]] = None,
    on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    candidate_name: str = "test",
    best_name: str = "best",
) -> Dict[str, Any]:
    gate = cfg.gate
    ev = NetEvaluator([candidate, current], device=device, bf16=cfg.train.bf16)
    tt = make_tt(cfg.search)
    runner = SelfPlayRunner(
        cfg,
        ev,
        tt,
        rng,
        fork_source=None,
        on_event=on_event,
        concurrency=gate.concurrent_games,
        match_names=(candidate_name, best_name),
    )
    results: List[Dict[str, Any]] = runner.run_match(
        int(gate.games), int(gate.sims), gate, iteration,
        names=(candidate_name, best_name),
    )

    new_wins = int(sum(1 for r in results if r["winner"] > 0))
    old_wins = int(sum(1 for r in results if r["winner"] < 0))
    draws = int(sum(1 for r in results if r["winner"] == 0))
    total = max(1, len(results))
    win_rate = new_wins / total
    # 晋升规则：只看胜负，赢的比输的多就通过；平局不计入比较。
    promoted = new_wins > old_wins
    early = len(results) < int(gate.games)
    if log:
        log(
            f"Gate  result  games={len(results)}/{int(gate.games)} new={new_wins} "
            f"old={old_wins} draw={draws} win_rate={win_rate:.3f}  "
            f"-> {'PASS' if promoted else 'FAIL'} (rule: pass if new wins > old wins; draws excluded)"
            + (f"  [early stop: reached {int(gate.win_threshold)} wins]" if early else "")
        )
    return {
        "new_wins": new_wins,
        "old_wins": old_wins,
        "draws": draws,
        "games": len(results),
        "planned_games": int(gate.games),
        "early_stopped": early,
        "win_rate": win_rate,
        "threshold": int(gate.win_threshold),
        "required": old_wins + 1,
        "promoted": promoted,
        "records": results,  # 每局着法，供上层写 gate 棋谱
    }
