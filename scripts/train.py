#!/usr/bin/env python3
"""SakuraGomoku 训练自动命令（前台运行，逐局打印进度）。

用法::

    python scripts/train.py \
        --run runs/main \
        --selfplay configs/selfplay.json \
        --gate configs/gate.json \
        --train configs/train.json

常用临时覆盖::

    --games 64 --batch-size 256 --min-rows 4096 --max-reuse 4 --window-rows 60000
    --iterations 3 --device cuda

目录语义：
    <run>/models     当前最强权重（自对弈使用，晋升时新增文件，不覆写）
    <run>/test       训练完成、等待 gate 的权重
    <run>/rejected   gate 未通过的权重
    <run>/ckpt/latest.pt          完整训练状态，每轮覆盖，不参与 gate
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from gomoku.config import Config, merge_section  # noqa: E402
from gomoku.loop import Logger, TrainingLoop  # noqa: E402


def _read(path: str | None) -> dict:
    if not path:
        return {}
    if not os.path.exists(path):
        raise SystemExit(f"config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_config(args) -> Config:
    cfg = Config()

    sp = _read(args.selfplay)
    for section in ("search", "selfplay"):
        if section in sp:
            merge_section(getattr(cfg, section), sp[section])

    gt = _read(args.gate)
    if "gate" in gt:
        merge_section(cfg.gate, gt["gate"])

    tr = _read(args.train)
    for section in ("run", "train", "model"):
        if section in tr:
            merge_section(getattr(cfg, section), tr[section])

    # 命令行覆盖
    if args.games is not None:
        cfg.run.games_per_iter = int(args.games)
    if args.batch_size is not None:
        cfg.train.batch_size = int(args.batch_size)
    if args.min_rows is not None:
        cfg.run.min_rows_to_train = int(args.min_rows)
    if args.max_reuse is not None:
        cfg.run.max_reuse_per_row = int(args.max_reuse)
    if args.window_rows is not None:
        cfg.run.window_rows = int(args.window_rows)
    if args.iterations is not None:
        cfg.run.iterations = int(args.iterations)
    if args.device:
        cfg.loop.device = args.device
    if args.concurrent is not None:
        cfg.selfplay.concurrent_games = int(args.concurrent)
        cfg.gate.concurrent_games = int(args.concurrent)
    if args.fast_sims is not None:
        cfg.search.fast_sims = int(args.fast_sims)
    if args.full_sims is not None:
        cfg.search.full_sims = int(args.full_sims)
    if args.gate_games is not None:
        cfg.gate.games = int(args.gate_games)
    if args.gate_sims is not None:
        cfg.gate.sims = int(args.gate_sims)
    if args.gate_threshold is not None:
        cfg.gate.win_threshold = int(args.gate_threshold)
    if args.print_every is not None:
        cfg.train.print_every_steps = int(args.print_every)
    if args.gate_games == 0:
        cfg.gate.enabled = False
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="SakuraGomoku self-play training loop")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "main"))
    ap.add_argument("--selfplay", default=os.path.join(ROOT, "configs", "selfplay.json"))
    ap.add_argument("--gate", default=os.path.join(ROOT, "configs", "gate.json"))
    ap.add_argument("--train", default=os.path.join(ROOT, "configs", "train.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--iterations", type=int, default=None,
                    help="number of iterations to run (0/default = unlimited)")
    ap.add_argument("--games", type=int, default=None, help="self-play games per iteration")
    ap.add_argument("--batch-size", type=int, default=None, help="training batch size")
    ap.add_argument("--min-rows", type=int, default=None,
                    help="minimum number of data rows before training starts")
    ap.add_argument("--max-reuse", type=int, default=None,
                    help="maximum reuse count per data row")
    ap.add_argument("--window-rows", type=int, default=None,
                    help="sliding data window size in rows")
    ap.add_argument("--concurrent", type=int, default=None, help="number of concurrent games")
    ap.add_argument("--fast-sims", type=int, default=None, help="fast search sims")
    ap.add_argument("--full-sims", type=int, default=None, help="full search sims")
    ap.add_argument("--gate-games", type=int, default=None, help="gate games (0 = disable gate)")
    ap.add_argument("--gate-sims", type=int, default=None, help="gate sims per move")
    ap.add_argument("--gate-threshold", type=int, default=None,
                    help="wins required for gate promotion")
    ap.add_argument("--print-every", type=int, default=None,
                    help="print intermediate metrics every N steps within an epoch "
                         "(0 = only at epoch end)")
    args = ap.parse_args()

    cfg = build_config(args)
    run_dir = os.path.abspath(args.run)
    log = Logger(os.path.join(run_dir, "logs", "train.log"))
    log("=" * 78)
    log("SakuraGomoku AlphaZero training")
    log(
        f"run={run_dir}  games/iter={cfg.run.games_per_iter}  concurrent={cfg.selfplay.concurrent_games}  "
        f"batch={cfg.train.batch_size}  max_reuse={cfg.run.max_reuse_per_row}  "
        f"min_rows={cfg.run.min_rows_to_train}  window_rows={cfg.run.window_rows}"
    )
    log(
        f"fast_sims={cfg.search.fast_sims} full_sims={cfg.search.full_sims} "
        f"full_ratio={cfg.search.full_ratio} fork_ratio={cfg.selfplay.fork_ratio} "
        f"gate={cfg.gate.games}g>={cfg.gate.win_threshold}w @ {cfg.gate.sims} sims"
    )
    log("=" * 78)
    try:
        loop = TrainingLoop(cfg, run_dir, log, device=args.device)
        loop.run(args.iterations)
    except KeyboardInterrupt:
        log("Interrupted by user (KeyboardInterrupt).")
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
