"""Elo bookkeeping for the training loop.

Every rule (``free`` / ``renju``) has its own rating chain.  The first model
of a run (the random initialisation unless the run was resumed) is the anchor
with Elo 0.  When a candidate passes the gate for a rule, the Elo difference
against the previous champion of that rule is estimated from the gate results:

    x = wins + 0.5 * draws,  n = games
    p = (x + 0.5) / (n + 1)                    # Jeffreys-smoothed score
    delta = 400 * log10(p / (1 - p))
    SE(delta) = (400 / ln 10) / sqrt((n + 2) * p * (1 - p))

The 95% interval is ``delta +/- 1.9599639845 * SE(delta)``.  Cumulative Elo
is previous Elo + delta and its standard error combines the chain by
``SE_new = sqrt(SE_prev^2 + SE_delta^2)`` (independent gate matches).

The table is written by the training loop after every promotion:
``elo.json`` (state), ``elo_table.md`` (human-readable table) and
``elo.csv`` (spreadsheet-friendly copy).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from typing import Any, Dict, List, Optional

Z95 = 1.959963984540054
ELO_LOGIT_SCALE = 400.0 / math.log(10.0)
RULES = ("free", "renju")


def gate_elo(wins: int, losses: int, draws: int) -> Dict[str, Any]:
    """Estimate the Elo difference (candidate minus previous champion) and 95% CI.

    Draws count as half a win.  A Jeffreys (Beta(0.5, 0.5)) pseudo-count keeps
    the estimate and interval finite even for all-win / all-loss gate results.
    """
    n = int(wins) + int(losses) + int(draws)
    if n <= 0:
        raise ValueError("gate has no games to rate")
    x = float(wins) + 0.5 * float(draws)
    p = (x + 0.5) / (n + 1.0)
    delta = ELO_LOGIT_SCALE * math.log(p / (1.0 - p))
    se = ELO_LOGIT_SCALE / math.sqrt((n + 2.0) * p * (1.0 - p))
    return {
        "games": n,
        "wins": int(wins),
        "losses": int(losses),
        "draws": int(draws),
        "score": x / n,
        "smoothed_score": p,
        "delta_elo": delta,
        "se": se,
        "ci95": [delta - Z95 * se, delta + Z95 * se],
    }


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class EloTable:
    """Per-rule Elo table state plus markdown/CSV rendering."""

    def __init__(self, state: Optional[Dict[str, Any]] = None):
        self.state: Dict[str, Any] = state or {
            "version": 1,
            "scale": 400.0,
            "confidence": 0.95,
            "z": Z95,
            "anchor": "random initial weight = 0 (each rule)",
            "method": ("gate score (draws=0.5), Jeffreys smoothing +0.5/+0.5; "
                       "delta=400*log10(p/(1-p)); normal-approx 95% CI; "
                       "cumulative SE=sqrt(SE_prev^2+SE_gate^2)"),
            "rules": {r: [] for r in RULES},
        }
        self.state.setdefault("rules", {})
        for r in RULES:
            self.state["rules"].setdefault(r, [])

    # ------------------------------------------------------------------ load/save
    @classmethod
    def load(cls, path: str) -> "EloTable":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def load_or_empty(cls, path: str) -> "EloTable":
        if os.path.exists(path):
            try:
                return cls.load(path)
            except Exception:  # noqa: BLE001
                pass
        return cls()

    def last(self, rule: str) -> Optional[Dict[str, Any]]:
        entries = self.state["rules"].get(rule) or []
        return entries[-1] if entries else None

    # ------------------------------------------------------------------ update
    def anchor(self, rule: str, file: str, generation: int = 0, iteration: int = 0,
               step: int = 0, samples: int = 0, when: Optional[str] = None) -> Dict[str, Any]:
        entries = self.state["rules"][rule]
        if entries:
            return entries[0]
        entry = {
            "rule": rule,
            "index": 0,
            "type": "anchor",
            "time": when or _now(),
            "file": file,
            "generation": int(generation),
            "iteration": int(iteration),
            "global_step": int(step),
            "samples": int(samples),
            "opponent": "",
            "games": 0, "wins": 0, "losses": 0, "draws": 0, "score": None,
            "delta_elo": 0.0, "delta_se": 0.0, "delta_ci95": [0.0, 0.0],
            "elo": 0.0, "se": 0.0, "ci95": [0.0, 0.0],
        }
        entries.append(entry)
        return entry

    def add_promotion(self, rule: str, file: str, generation: int, iteration: int,
                      step: int, samples: int, gate: Dict[str, Any],
                      opponent: str = "", when: Optional[str] = None) -> Dict[str, Any]:
        prev = self.last(rule)
        if prev is None:
            raise ValueError(f"Elo table has no anchor for rule {rule!r}")
        g = gate_elo(int(gate.get("new_wins", 0)), int(gate.get("old_wins", 0)),
                     int(gate.get("draws", 0)))
        elo = float(prev["elo"]) + g["delta_elo"]
        se = math.sqrt(float(prev.get("se", 0.0)) ** 2 + g["se"] ** 2)
        entry = {
            "rule": rule,
            "index": len(self.state["rules"][rule]),
            "type": "promotion",
            "time": when or _now(),
            "file": file,
            "generation": int(generation),
            "iteration": int(iteration),
            "global_step": int(step),
            "samples": int(samples),
            "opponent": opponent,
            "games": g["games"], "wins": g["wins"], "losses": g["losses"],
            "draws": g["draws"], "score": g["score"],
            "delta_elo": g["delta_elo"], "delta_se": g["se"],
            "delta_ci95": g["ci95"],
            "elo": elo, "se": se,
            "ci95": [elo - Z95 * se, elo + Z95 * se],
        }
        self.state["rules"][rule].append(entry)
        return entry

    # ------------------------------------------------------------------ output
    def write(self, run_dir: str) -> None:
        """Write elo.json, elo_table.md and elo.csv into run_dir."""
        os.makedirs(run_dir, exist_ok=True)
        tmp = os.path.join(run_dir, "elo.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(run_dir, "elo.json"))

        def fmt(v: float) -> str:
            return f"{v:+.1f}"

        lines: List[str] = [
            "# SakuraGomoku Elo 表 / Elo Table",
            "",
            f"- 生成时间 / Generated: {_now()}",
            "- 初始随机权重 = 0（free、renju 各自独立计分）。 / "
            "Initial random weight = 0 (separate rating chains for free and renju).",
            "- 95% 置信区间：gate 得分率（和棋记 0.5）经 Jeffreys +0.5/+0.5 平滑后做 logit 变换；"
            "累计 Elo 的标准误按 sqrt(SE_prev² + SE_gate²) 合成。 / "
            "95% CI: gate score (draws=0.5) with Jeffreys +0.5/+0.5 smoothing on the logit scale; "
            "cumulative SE = sqrt(SE_prev² + SE_gate²).",
            "",
        ]
        for rule in RULES:
            lines += [f"## {rule}", "",
                      "| # | 时间 / Time | 权重 / File | gen | step | gate W-L-D | 得分率 / Score "
                      "| ΔElo [95% CI] | Elo [95% CI] |",
                      "|---:|---|---|---:|---:|---|---:|---|---|"]
            for e in self.state["rules"].get(rule, []):
                if e["type"] == "anchor":
                    gate_txt, score_txt, delta_txt = "-", "-", "-"
                    elo_txt = f"{e['elo']:.1f} [0.0, 0.0]"
                else:
                    gate_txt = f"{e['wins']}-{e['losses']}-{e['draws']}"
                    score_txt = f"{e['score']:.3f}"
                    delta_txt = (f"{fmt(e['delta_elo'])} "
                                 f"[{fmt(e['delta_ci95'][0])}, {fmt(e['delta_ci95'][1])}]")
                    elo_txt = (f"{e['elo']:.1f} "
                               f"[{fmt(e['ci95'][0])}, {fmt(e['ci95'][1])}]")
                lines.append(
                    f"| {e['index']} | {e['time']} | {e['file']} | {e['generation']} | "
                    f"{e['global_step']} | {gate_txt} | {score_txt} | {delta_txt} | {elo_txt} |")
            lines.append("")
        with open(os.path.join(run_dir, "elo_table.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        cols = ["rule", "index", "time", "file", "generation", "iteration", "global_step",
                "samples", "gate_wins", "gate_losses", "gate_draws", "gate_games", "score",
                "delta_elo", "delta_ci_low", "delta_ci_high", "elo", "ci_low", "ci_high",
                "se", "opponent"]
        with open(os.path.join(run_dir, "elo.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for rule in RULES:
                for e in self.state["rules"].get(rule, []):
                    w.writerow([
                        rule, e["index"], e["time"], e["file"], e["generation"],
                        e["iteration"], e["global_step"], e["samples"], e["wins"],
                        e["losses"], e["draws"], e["games"],
                        "" if e["score"] is None else f"{e['score']:.6f}",
                        e["delta_elo"], e["delta_ci95"][0], e["delta_ci95"][1],
                        e["elo"], e["ci95"][0], e["ci95"][1], e["se"], e["opponent"],
                    ])
