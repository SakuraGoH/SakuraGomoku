"""训练主循环：自对弈 → 写数据 → 训练 → 检查点 → 导出权重 → gate → 迭代。

权重目录语义（见 weights.py）：
    models/   当前最强权重，自对弈使用，每次晋升新增文件、不覆写
    test/     训练完成待 gate 的权重
    rejected/ gate 未通过的权重
检查点只有一份（ckpt/latest.pt），每轮覆盖，不参与晋升。
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import Config
from .dual import DualModel, DualTrainer, split_games
from .elo import EloTable
from .fork import ForkPool
from .gate import run_gate
from .mcts import NetEvaluator, make_tt
from .replay import ReplayBuffer
from .selfplay import SelfPlayRunner
from .sgf import SgfStream
from .types import GameRecord
from .weights import WeightStore, component_summary, param_table

WINNER_CHAR = {1: "B", -1: "W", 0: "D"}


def format_config_block(title: str, sections: List[Tuple[str, Any]]) -> str:
    """把若干 dataclass 配置段格式化成一块可读文本（每行两个字段）。"""
    lines: List[str] = [f"{title}"]
    for name, obj in sections:
        lines.append(f"  [{name}]")
        current: List[str] = []
        for f in fields(type(obj)):
            current.append(f"{f.name}={getattr(obj, f.name)}")
            if len(current) == 2:
                lines.append("    " + "  ".join(current))
                current = []
        if current:
            lines.append("    " + "  ".join(current))
    return "\n".join(lines)


class Logger:
    """把日志按类别分文件：selfplay-<ts>.log / train-<ts>.log / gate-<ts>.log。

    每轮迭代调用 ``begin_iteration`` 会切一组新文件，避免出现单个巨型 train.log。
    """

    CATS = ("selfplay", "train", "gate")

    def __init__(self, path: str):
        # 兼容旧用法：传进来的如果是文件路径，就取它的目录当日志目录
        if path.endswith(".log"):
            self.dir = os.path.dirname(path) or "."
        else:
            self.dir = path
        os.makedirs(self.dir, exist_ok=True)
        self._ts = time.strftime("%Y%m%d-%H%M%S")
        self._files: dict = {}

    def begin_iteration(self, iteration: int) -> None:
        for f in self._files.values():
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        self._files = {}
        self._ts = time.strftime("%Y%m%d-%H%M%S")
        self._iteration = iteration

    def _file(self, cat: str):
        f = self._files.get(cat)
        if f is None:
            f = open(os.path.join(self.dir, f"{cat}-{self._ts}.log"), "a",
                     encoding="utf-8", buffering=1)
            self._files[cat] = f
        return f

    @staticmethod
    def _route(msg: str) -> str:
        low = msg.lower()
        if "gate" in low:
            return "gate"
        if "self-play" in low or "selfplay" in low or "[selfplay]" in low:
            return "selfplay"
        return "train"

    def __call__(self, msg: str, console: bool = True) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        if console:
            print(line, flush=True)
        self._file(self._route(msg)).write(line + "\n")

    def close(self) -> None:
        for f in self._files.values():
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        self._files = {}


class TrainingLoop:
    def __init__(self, cfg: Config, run_dir: str, log: Logger, device: Optional[str] = None):
        import torch

        from .model import build_model
        from .trainer import AlphaZeroTrainer

        self.torch = torch
        self.cfg = cfg
        self.log = log
        self.run_dir = os.path.abspath(run_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # 旧运行目录兼容：把旧的 checkpoints/ 迁到 ckpt/（checkpoints 易与文件 API 冲突）
        old_ckpt = os.path.join(self.run_dir, "checkpoints")
        new_ckpt = os.path.join(self.run_dir, "ckpt")
        if os.path.isdir(old_ckpt) and not os.path.exists(new_ckpt):
            os.replace(old_ckpt, new_ckpt)

        for sub in (
            "data/sgf",
            "data/gate_sgf",
            "data/shards",
            "ckpt",
            "logs",
            "models",
            "test",
            "rejected",
        ):
            os.makedirs(os.path.join(self.run_dir, sub), exist_ok=True)
        self.data_dir = os.path.join(self.run_dir, "data")
        self.sgf_root = os.path.join(self.data_dir, "sgf")
        self.gate_sgf_root = os.path.join(self.data_dir, "gate_sgf")
        self.shard_dir = os.path.join(self.data_dir, "shards")
        self.ckpt_dir = os.path.join(self.run_dir, "ckpt")
        self.ckpt_path = os.path.join(self.ckpt_dir, "latest.pt")
        self.state_path = os.path.join(self.ckpt_dir, "run_state.json")
        self.elo_path = os.path.join(self.run_dir, "elo.json")
        self.elo: Optional[EloTable] = None
        cfg.save(os.path.join(self.run_dir, "config.json"))

        seed = int(cfg.loop.seed)
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.store = WeightStore(self.run_dir)
        self.play_model = build_model(cfg.model).to(self.device)          # free（无禁手）
        self.renju_model = build_model(cfg.model).to(self.device)         # renju（有禁手）
        self.trainer = AlphaZeroTrainer(
            build_model(cfg.model).to(self.device),
            cfg.train,
            str(self.device),
            cfg.train.total_steps,
        )
        self.renju_trainer = AlphaZeroTrainer(
            build_model(cfg.model).to(self.device),
            cfg.train,
            str(self.device),
            cfg.train.total_steps,
        )
        self.buffer = ReplayBuffer(
            self.shard_dir,
            max_shards=cfg.train.max_shards,
            seed=seed,
            max_reuse_per_row=cfg.run.max_reuse_per_row,
            window_rows=cfg.run.window_rows,
            keep_all=bool(getattr(cfg.run, "keep_all_data", True)),
        )
        # 有禁手的数据单独放一个目录，和自由规则的数据绝不混用
        self.renju_buffer = ReplayBuffer(
            os.path.join(self.shard_dir, "renju"),
            max_shards=cfg.train.max_shards,
            seed=seed + 1,
            max_reuse_per_row=cfg.run.max_reuse_per_row,
            window_rows=cfg.run.window_rows,
            keep_all=bool(getattr(cfg.run, "keep_all_data", True)),
        )
        self.fork_pool = ForkPool(self.sgf_root, cfg, self.rng)
        self.tt = make_tt(cfg.search)
        self.iteration = 0
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ 启动
    @property
    def current_weight_name(self) -> str:
        path = self.store.current_path()
        return os.path.basename(path) if path else "(none)"

    def _load_model(self, path: str, rule: str = "free"):
        from .arch import ArchSpec
        from .model import build_model

        spec_dict = None
        try:
            spec_dict = self.store.read_arch_spec(path)
        except Exception:  # noqa: BLE001 - 读不到就退回当前架构文件
            spec_dict = None
        cfg = self.cfg.model
        cfg.arch_spec = ArchSpec.from_dict(spec_dict) if spec_dict else None
        model = build_model(cfg).to(self.device)
        self.store.load_into(model, path, which=rule)
        model.eval()
        return model

    # ------------------------------------------------------------------ Elo
    def _elo_init(self) -> None:
        """Create/load the Elo table; anchor the initial (random) weight at 0."""
        self.elo = EloTable.load_or_empty(self.elo_path)
        per = self.store.per_rule()
        changed = False
        for rule in ("free", "renju"):
            if self.elo.last(rule) is not None:
                continue
            meta = per.get(rule) or {}
            file = meta.get("file") or os.path.basename(self.store.current_path() or "")
            path = os.path.join(self.store.models_dir, file)
            step = samples = 0
            try:
                payload = self.torch.load(path, map_location="cpu", weights_only=False)
                step = int(payload.get("global_step", 0))
                samples = int(payload.get("samples", 0))
            except Exception:  # noqa: BLE001
                pass
            self.elo.anchor(
                rule, file=file,
                generation=int(meta.get("generation", self.store.generation())),
                iteration=int(meta.get("iteration", 0)), step=step, samples=samples,
            )
            changed = True
            self.log(f"Elo  anchor  [{rule}]  {file} = 0")
        if changed or not os.path.exists(os.path.join(self.run_dir, "elo_table.md")):
            self.elo.write(self.run_dir)
        last = {r: self.elo.last(r) for r in ("free", "renju")}
        self.log(
            "Elo  table -> elo_table.md (also elo.json / elo.csv)  "
            + "  ".join(f"{r}={last[r]['elo']:.1f}" for r in ("free", "renju") if last[r])
        )

    def _elo_record(self, rule: str, gate_result: Dict[str, Any], dst: str,
                    iteration: int, opponent: str = "") -> Optional[Dict[str, Any]]:
        """Record one promoted generation for ``rule`` from this gate result."""
        if self.elo is None:
            self._elo_init()
        assert self.elo is not None
        file = os.path.basename(dst)
        gen = int((self.store.per_rule().get(rule) or {}).get("generation", self.store.generation()))
        prev = self.elo.last(rule)
        if prev is not None and prev.get("file") == file and int(prev.get("generation", -1)) == gen:
            return prev  # idempotent (e.g. after an interrupted run)
        step = samples = 0
        try:
            payload = self.torch.load(dst, map_location="cpu", weights_only=False)
            step = int(payload.get("global_step", 0))
            samples = int(payload.get("samples", 0))
        except Exception:  # noqa: BLE001
            pass
        entry = self.elo.add_promotion(
            rule, file=file, generation=gen, iteration=iteration,
            step=step, samples=samples, gate=gate_result, opponent=opponent,
        )
        self.elo.write(self.run_dir)
        lo, hi = entry["ci95"]
        dlo, dhi = entry["delta_ci95"]
        self.log(
            f"Elo  [{rule}]  {(prev or {}).get('elo', 0.0):.1f} -> {entry['elo']:.1f}  "
            f"Δ={entry['delta_elo']:+.1f} (95% CI {dlo:+.1f}..{dhi:+.1f})  "
            f"Elo CI95 [{lo:.1f}, {hi:.1f}]  gate {entry['wins']}-{entry['losses']}-{entry['draws']}  "
            f"{file}"
        )
        return entry

    def bootstrap(self) -> None:
        torch = self.torch
        cfg = self.cfg
        log = self.log

        model = self.play_model
        log("=" * 78)
        log(f"Model  {model.extra_repr()}")
        log("Parameter table (name / shape / numel):")
        for line in param_table(model).splitlines():
            log(line)
        log("Parameter summary by component:")
        for line in component_summary(model):
            log(line)
        log("=" * 78)

        cur = self.store.current_path()
        if cur and cfg.loop.resume:
            self.store.load_into(model, cur, which="free")
            model.to(self.device).eval()
            self.store.load_into(self.trainer.model, cur, which="free")
            self.trainer.model.to(self.device)
            # 有禁手：权重文件里没有就保持随机初始化（第一次启用时从零开始）
            ok_r = self.store.load_into(self.renju_model, cur, which="renju")
            self.renju_model.to(self.device).eval()
            self.store.load_into(self.renju_trainer.model, cur, which="renju")
            self.renju_trainer.model.to(self.device)
            log(f"Loaded current best weights: {os.path.basename(cur)} (generation {self.store.generation()})")
            pr = self.store.per_rule()
            log(f"  per_rule -> free={pr['free'].get('file')}(gen {pr['free'].get('generation')})  "
                f"renju={pr['renju'].get('file')}(gen {pr['renju'].get('generation')})")
            log("  free  -> reusing existing free weights (continuing free training)")
            log("  renju -> " + ("reusing renju weights from the file"
                                   if ok_r else "not in file; random init (starting from scratch)"))
        else:
            model.eval()
            path = self.store.save_random_init(model, cfg.model)
            self.trainer.model.load_state_dict(model.state_dict())
            self.renju_model.load_state_dict(model.state_dict())
            self.renju_trainer.model.load_state_dict(model.state_dict())
            log(f"Initialised random weights -> {os.path.basename(path)} (self-play starts from random)")
        model.eval()
        self.trainer.model.to(self.device)

        start = 0
        if cfg.loop.resume and os.path.exists(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    st = json.load(f)
                start = int(st.get("next_iteration", 0))
            except Exception as exc:  # noqa: BLE001
                log(f"WARN: failed to read run_state.json ({exc!r}); starting from iteration 0")
        if cfg.loop.resume and os.path.exists(self.ckpt_path):
            try:
                dual = DualTrainer({"free": self.trainer, "renju": self.renju_trainer})
                meta = dual.load_checkpoint(self.ckpt_path)
                log(
                    f"Resumed training state: iteration={meta.get('iteration')} "
                    f"global_step={meta.get('global_step')} next_iteration={start}"
                )
                # 把两套参数从检查点同步到推理用的模型
                per = meta.get("per_rule") or {}
                self.play_model.load_state_dict(self.trainer.model.state_dict())
                if not (per.get("renju") or {}).get("fresh"):
                    self.renju_model.load_state_dict(self.renju_trainer.model.state_dict())
                else:
                    log("  renju -> rule not present in checkpoint; keeping random init (starting from scratch)")
                self.play_model.eval()
                self.renju_model.eval()
                overrides = meta.get("cfg_overrides") or {}
                if overrides:
                    log(
                        "WARN: checkpoint hyperparameters differ from the current config; "
                        "using the current config (checkpoint restores only model/optimizer/step):"
                    )
                    for key, diff in sorted(overrides.items()):
                        log(
                            f"    {key}: checkpoint={diff['checkpoint']} -> using={diff['using']}"
                        )
            except Exception as exc:  # noqa: BLE001
                log(f"WARN: failed to load checkpoint ({exc!r}); training state restarts from current weights")
        self.iteration = start
        log(f"Run dir: {self.run_dir}")
        log(f"Weights: {self.store.describe()}")
        log(f"Buffer: {self.buffer.stats()}")
        log(f"Run settings: games/iter={cfg.run.games_per_iter} batch={cfg.train.batch_size} "
            f"min_rows={cfg.run.min_rows_to_train} max_reuse={cfg.run.max_reuse_per_row} "
            f"window_rows={cfg.run.window_rows}")
        self._elo_init()

    # ------------------------------------------------------------------ 自对弈
    def _selfplay(self, iteration: int) -> List[Any]:
        cfg = self.cfg
        total_games = int(cfg.run.games_per_iter)
        if total_games <= 0:
            raise ValueError(
                f"run.games_per_iter must be positive (got {total_games}); "
                f"check the run section of configs/train.json"
            )
        self.log(
            format_config_block(
                f"Self-play config (iteration {iteration}); games this iteration={total_games} "
                f"(from run.games_per_iter in configs/train.json)",
                [("search", cfg.search), ("selfplay", cfg.selfplay)],
            )
        )
        # 实时写入：每完成一局立刻追加一行并 flush，方便 tail -f 查验
        sgf_path = os.path.join(self.sgf_root, f"iter_{iteration:05d}.sgf")
        stream = SgfStream(sgf_path)

        def on_event(kind: str, p: Dict[str, Any]) -> None:
            if kind == "game_start":
                self.log(
                    f"Game Started   active={p['active']:>3}  started={p['started']}/{p['total']}"
                )
            elif kind == "game_finish":
                game = p.get("game")
                if game is not None:
                    stream.add(game)
                # 自对弈不打印胜者，改打印本局用的是哪份权重
                self.log(
                    f"Game Finished  {p['finished']}/{p['total']}  active={p['active']:>3}  "
                    f"plies={p['plies']:>3}  game={p['game_seconds']:.1f}s  "
                    f"elapsed={p['elapsed']:.1f}s  using {p.get('using') or self.current_weight_name}"
                )
            elif kind == "release":
                self.log(f"Release thread  active={p['active']}  remaining={p['remaining']}")

        self.fork_pool.refresh()
        current = self.current_weight_name
        self.log(
            f"Self-play  games={total_games} concurrent={cfg.selfplay.concurrent_games} "
            f"fast_sims={cfg.search.fast_sims} full_sims={cfg.search.full_sims} "
            f"full_ratio={cfg.search.full_ratio} fork_ratio={cfg.selfplay.fork_ratio} "
            f"fork_pool={len(self.fork_pool.games)} games  using {current}"
        )
        ev = NetEvaluator([self.play_model, self.renju_model], device=str(self.device),
                          bf16=cfg.train.bf16)
        runner = SelfPlayRunner(
            cfg,
            ev,
            self.tt,
            self.rng,
            fork_source=self.fork_pool,
            on_event=on_event,
            player_name=current,
            rule_mix=float(getattr(cfg.run, "rule_mix", 0.5)),
            dual_rules=True,
        )
        t0 = time.time()
        try:
            games = runner.run(total_games, iteration=iteration)
        finally:
            stream.close()
        dt = time.time() - t0
        wins = {1: 0, -1: 0, 0: 0}
        for g in games:
            wins[g.winner] = wins.get(g.winner, 0) + 1
        forked = sum(1 for g in games if g.forked_from)
        avg_len = float(np.mean([len(g.moves) for g in games])) if games else 0.0
        self.log(
            f"Self-play done  games={len(games)}  B/W/D={wins.get(1, 0)}/{wins.get(-1, 0)}/{wins.get(0, 0)}  "
            f"forked={forked}  avg_len={avg_len:.1f}  evals={runner.evals:,}  "
            f"throughput={runner.evals / max(dt, 1e-9):,.0f} evals/s  elapsed={dt:.1f}s"
        )
        return games

    # ------------------------------------------------------------------ 训练
    def _train(self, iteration: int) -> Dict[str, float]:
        cfg = self.cfg
        log = self.log

        def on_step(
            epoch_no: int,
            epochs: int,
            step_in_epoch: int,
            steps_in_epoch: int,
            m: Dict[str, float],
            secs: float,
        ) -> None:
            # epoch 内部的子周期：看损失和准确率在 epoch 中间的走势
            log(
                f"Train  e{epoch_no}/{epochs} step {step_in_epoch:>4}/{steps_in_epoch}  [free]  "
                f"policy_loss={m['policy_loss']:.4f}  value_loss={m['value_loss']:.4f}  "
                f"top1={m['policy_top1']:.3f}  loss={m['loss']:.4f}  "
                f"lr={m['lr']:.2e}  window={secs:.1f}s"
            )

        def on_epoch(epoch: int, epochs: int, m: Dict[str, float], secs: float) -> None:
            # 三个主指标单独一行：策略损失、价值损失、第一选点预测准确率
            log(
                f"Train  epoch {epoch}/{epochs}  [free]  "
                f"policy_loss={m['policy_loss']:.4f}  value_loss={m['value_loss']:.4f}  "
                f"top1={m['policy_top1']:.3f}\n"
                f"       loss={m['loss']:.4f}  short={m['short_loss']:.4f}  "
                f"margin={m['margin_loss']:.4f}  deep={m['deep_loss']:.4f}  "
                f"lr={m['lr']:.2e}  steps={int(m['steps'])}  "
                f"samples={int(m['samples'])}  epoch_time={secs:.1f}s"
            )

        log(
            f"Train  start  [free]  iterations buffered={len(self.buffer)}  valid={self.buffer.valid_len()}  "
            f"batch={cfg.train.batch_size}  epochs={cfg.train.epochs_per_iter}"
        )
        t0 = time.time()
        metrics = self.trainer.train_iteration(
            self.buffer, iteration, on_epoch=on_epoch, on_step=on_step
        )
        dt = time.time() - t0
        self.buffer.flush_uses()
        log(
            f"Train  done  [free]  epochs={int(metrics.get('epochs', 0))}/{cfg.train.epochs_per_iter}  "
            f"steps={int(metrics.get('steps', 0))}  samples={int(metrics.get('samples', 0))}  "
            f"policy_loss={metrics['policy_loss']:.4f}  value_loss={metrics['value_loss']:.4f}  "
            f"top1={metrics.get('policy_top1', 0.0):.3f}  loss={metrics['loss']:.4f}  "
            f"lr={metrics['lr']:.2e}  "
            f"buffer_exhausted={bool(metrics.get('buffer_exhausted', 0))}  total={dt:.1f}s"
        )

        # ---- 有禁手：只吃自己规则的数据 ----
        if self.renju_buffer.valid_len() >= cfg.run.min_rows_to_train:
            def on_step_r(
                epoch_no: int,
                epochs: int,
                step_in_epoch: int,
                steps_in_epoch: int,
                m: Dict[str, float],
                secs: float,
            ) -> None:
                # 和有禁手 epoch 汇总一样，把 epoch 内部的子周期也打出来
                log(
                    f"Train  e{epoch_no}/{epochs} step {step_in_epoch:>4}/{steps_in_epoch}  "
                    f"[renju]  policy_loss={m['policy_loss']:.4f}  value_loss={m['value_loss']:.4f}  "
                    f"top1={m['policy_top1']:.3f}  loss={m['loss']:.4f}  "
                    f"lr={m['lr']:.2e}  window={secs:.1f}s"
                )

            def on_epoch_r(epoch: int, epochs: int, m: Dict[str, float], secs: float) -> None:
                log(
                    f"Train  epoch {epoch}/{epochs}  [renju]  "
                    f"policy_loss={m['policy_loss']:.4f}  value_loss={m['value_loss']:.4f}  "
                    f"top1={m['policy_top1']:.3f}  loss={m['loss']:.4f}  lr={m['lr']:.2e}"
                )

            t1 = time.time()
            log(
                f"Train  start  [renju]  iterations buffered={len(self.renju_buffer)}  "
                f"valid={self.renju_buffer.valid_len()}  batch={cfg.train.batch_size}  "
                f"epochs={cfg.train.epochs_per_iter}"
            )
            m_r = self.renju_trainer.train_iteration(
                self.renju_buffer, iteration, on_epoch=on_epoch_r, on_step=on_step_r
            )
            self.renju_buffer.flush_uses()
            log(
                f"Train  done  [renju]  steps={int(m_r.get('steps', 0))}  "
                f"samples={int(m_r.get('samples', 0))}  "
                f"policy_loss={m_r['policy_loss']:.4f}  value_loss={m_r['value_loss']:.4f}  "
                f"top1={m_r.get('policy_top1', 0.0):.3f}  total={time.time() - t1:.1f}s"
            )
            metrics.update({f"renju_{k}": v for k, v in m_r.items()})
        else:
            log(f"Train  [renju] skipped  valid_rows={self.renju_buffer.valid_len()} < min_rows_to_train")
        return metrics

    # ------------------------------------------------------------------ gate
    def _gate(self, iteration: int, candidate_path: str, rule: str = "free") -> Dict[str, Any]:
        cfg = self.cfg
        log = self.log
        best_path = self.store.current_path()
        cand_name = os.path.basename(candidate_path)
        best_name = os.path.basename(best_path or "")
        self.log(
            format_config_block(
                f"Gate config (iteration {iteration}, candidate={cand_name})",
                [("gate", cfg.gate)],
            )
        )
        # gate 的 MCTS 沿用 search 段，这里把真正影响对局的几项单独列出
        self.log(
            f"Gate  search: c_puct={cfg.search.c_puct} c_puct_root={cfg.search.c_puct_root} "
            f"root_floor={cfg.search.root_visit_floor}/{cfg.search.root_floor_topk} "
            f"fpu={cfg.search.fpu_reduction} prune_forced={cfg.search.prune_forced} "
            f"tt={cfg.search.tt_enabled}({cfg.search.tt_max_entries}) "
            f"virtual_loss={cfg.search.virtual_loss} leaves_per_game={cfg.search.leaves_per_game}"
        )
        log(f"Gate  candidate={cand_name}  best={best_name}")

        tally = {"test": 0, "best": 0, "draw": 0, "as_black": 0, "as_white": 0, "black_wins": 0, "white_wins": 0}

        # gate 棋谱同样实时写入：每完赛一局立刻追加一行
        stem = os.path.splitext(cand_name)[0]
        gate_path = os.path.join(self.gate_sgf_root, f"iter_{iteration:05d}_{stem}_{rule}.sgf")
        stream = SgfStream(gate_path)
        seq = {"n": 0}

        def to_record(game: Dict[str, Any]) -> GameRecord:
            idx = seq["n"]
            seq["n"] += 1
            return GameRecord(
                moves=list(game["moves"]),
                positions=[],
                winner=int(game["winner_color"]),
                iteration=iteration,
                game_id=f"gate_i{iteration:04d}_{idx:04d}",
                black_player=cand_name if game["net_black"] == 0 else best_name,
                white_player=cand_name if game["net_white"] == 0 else best_name,
                root_values=list(game.get("root_values") or []),
                root_visits=list(game.get("root_visits") or []),
                rule=rule,   # 否则 SGF 里会一律写成 RU[free]
            )

        def on_event(kind: str, p: Dict[str, Any]) -> None:
            if kind != "game_finish":
                return
            game = p.get("game")
            if isinstance(game, dict):
                stream.add(to_record(game))
            if p.get("net_black") == 0:
                tally["as_black"] += 1
            else:
                tally["as_white"] += 1
            if p["winner"] > 0:
                tally["test"] += 1
                who, colour = p.get("winner_name", cand_name), p.get("winner_color", 0)
                if colour == 1:
                    tally["black_wins"] += 1
                elif colour == -1:
                    tally["white_wins"] += 1
            elif p["winner"] < 0:
                tally["best"] += 1
                who, colour = p.get("winner_name", best_name), p.get("winner_color", 0)
            else:
                tally["draw"] += 1
                who, colour = "draw", 0
            colour_text = {1: "B", -1: "W"}.get(int(colour), "-")
            draw_text = f"  draw {tally['draw']}" if tally["draw"] else ""
            # 每一局都打印：谁赢了（TEST=待测新权重 / BEST=当前最强）+ 执的什么颜色
            log(
                f"Gate  game {p['finished']}/{p['total']}  active={p['active']:>3}  "
                f"winner={who}({colour_text})  test {tally['test']} : {tally['best']} best{draw_text}  "
                f"plies={p['plies']:>3}  game={p['game_seconds']:.1f}s  elapsed={p['elapsed']:.1f}s"
            )

        candidate = self._load_model(candidate_path, rule=rule)
        prev_rule = int(getattr(cfg.search, "rule", 0))
        cfg.search.rule = 1 if rule == "renju" else 0
        current = self.renju_model if rule == "renju" else self.play_model
        try:
            res = run_gate(
                cfg,
                candidate,
                current,
                str(self.device),
                self.rng,
                iteration=iteration,
                log=log,
                on_event=on_event,
                candidate_name=cand_name,
                best_name=best_name,
            )
        finally:
            cfg.search.rule = prev_rule
            stream.close()
        res["test_as_black"] = tally["black_wins"]
        res["test_as_white"] = tally["white_wins"]
        res["games_as_black"] = tally["as_black"]
        res["games_as_white"] = tally["as_white"]
        log(
            f"Gate  split  {cand_name} as black {tally['black_wins']}/{tally['as_black']}  "
            f"{cand_name} as white {tally['white_wins']}/{tally['as_white']}"
        )
        log(f"Gate  sgf -> {os.path.relpath(gate_path, self.run_dir)}  games={stream.count}")
        res["rule"] = rule
        res["gate_sgf"] = os.path.basename(gate_path)
        # 晋升/拒绝由 _gate_all 统一决定（两种规则都通过才晋升这份文件）
        return res

    def _gate_all(self, iteration: int, candidate_path: str) -> Dict[str, Any]:
        """按规则分别 gate；两种规则都通过才晋升同一个权重文件。"""
        cfg = self.cfg
        log = self.log
        results: Dict[str, Any] = {}
        prev_files = {
            r: (self.store.per_rule().get(r) or {}).get("file", "")
            for r in ("free", "renju")
        }
        for rule in ("free", "renju"):
            rule_text = "renju (forbidden moves)" if rule == "renju" else "free"
            log(f"Gate  [{rule}] start ({cfg.gate.games} games, rule={rule_text})")
            results[rule] = self._gate(iteration, candidate_path, rule=rule)
        passed = [r for r, v in results.items() if v.get("promoted")]
        detail = {r: (int(v.get("new_wins", 0)), int(v.get("games", 0))) for r, v in results.items()}
        if len(passed) == len(results):
            dst = self.store.promote(candidate_path)
            log(f"Gate  PROMOTE both rules passed {detail}  -> models/{os.path.basename(dst)}")
            out = {"promoted": True, "promoted_path": dst, "per_rule": detail, "promoted_rules": passed}
        elif passed:
            # 各自独立晋升：只替换通过的那条规则的参数，另一条保持当前 best
            dst = self.store.promote_rule(candidate_path, passed[0])
            log(f"Gate  PROMOTE [{passed[0]}]  {detail} -> models/{os.path.basename(dst)} "
                f"(other rule keeps current best)")
            out = {"promoted": True, "promoted_path": dst, "per_rule": detail, "promoted_rules": passed}
        else:
            dst = self.store.reject(candidate_path)
            log(f"Gate  REJECT  {detail} -> rejected/{os.path.basename(dst)}  (current best unchanged)")
            out = {"promoted": False, "rejected_path": dst, "per_rule": detail, "promoted_rules": []}
        if out.get("promoted_path"):
            dst = out["promoted_path"]
            self.store.load_into(self.play_model, dst, which="free")
            self.play_model.to(self.device).eval()
            self.store.load_into(self.renju_model, dst, which="renju")
            self.renju_model.to(self.device).eval()
            pr = self.store.per_rule()
            log(f"Gate  current weights -> free={pr['free'].get('file')}(gen {pr['free'].get('generation')})  "
                f"renju={pr['renju'].get('file')}(gen {pr['renju'].get('generation')})  "
                f"[combined file {os.path.basename(dst)}]")
        out["elo"] = {}
        if out.get("promoted"):
            per_rule = self.store.per_rule()
            for rule in passed:
                meta = per_rule.get(rule) or {}
                path_r = os.path.join(self.store.models_dir, meta.get("file", ""))
                if os.path.isfile(path_r):
                    entry = self._elo_record(rule, results[rule], path_r, iteration,
                                             prev_files.get(rule, ""))
                    if entry is not None:
                        out["elo"][rule] = {
                            "elo": round(float(entry["elo"]), 2),
                            "ci95": [round(float(x), 2) for x in entry["ci95"]],
                            "delta_elo": round(float(entry["delta_elo"]), 2),
                        }
        out["games"] = int(sum(r.get("games", 0) for r in results.values()))
        out["new_wins"] = int(sum(r.get("new_wins", 0) for r in results.values()))
        return out

    def _gate_pending(self, iteration: int) -> Optional[Dict[str, Any]]:
        """test/ 里所有待测权重：从最新导出的开始 gate，直到有一个通过。"""
        if not self.store.list_candidates():
            return None
        self.log(
            f"Gate  {len(self.store.list_candidates())} candidate weight(s) in test/; "
            f"running gate before this iteration's self-play/training"
        )
        promoted: Optional[Dict[str, Any]] = None
        while True:
            candidates = self.store.list_candidates()
            if not candidates:
                break
            res = self._gate_all(iteration, candidates[0])
            if res["promoted"]:
                promoted = res
                # 剩下的更旧候选已被新 best 取代，直接归档
                for stale in self.store.list_candidates():
                    dst = self.store.reject(stale)
                    self.log(f"Gate  superseded -> rejected/{os.path.basename(dst)}")
                break
        return promoted

    # ------------------------------------------------------------------ 一轮
    def run_iteration(self) -> Dict[str, Any]:
        cfg = self.cfg
        it = self.iteration
        if hasattr(self.log, "begin_iteration"):
            self.log.begin_iteration(it)     # 每轮切一组新日志文件
        t0 = time.time()
        stats: Dict[str, Any] = {
            "iteration": it,
            "generation": self.store.generation(),
            "best": os.path.basename(self.store.current_path() or ""),
        }

        # 0) test/ 里若有待测权重，必须先 gate，再进行新的训练
        if cfg.gate.enabled and cfg.gate.games > 0:
            res = self._gate_pending(it)
            if res is not None:
                stats.update(
                    {f"gate_{k}": v for k, v in res.items() if k not in ("promoted_path", "records")}
                )
                stats["promoted"] = True
        stats["generation"] = self.store.generation()
        stats["best"] = os.path.basename(self.store.current_path() or "")
        if self.elo is not None:
            for rule in ("free", "renju"):
                last = self.elo.last(rule)
                if last is not None:
                    stats[f"elo_{rule}"] = round(float(last["elo"]), 2)

        # 1) 自对弈
        games = self._selfplay(it)
        wins = {1: 0, -1: 0, 0: 0}
        for g in games:
            wins[g.winner] = wins.get(g.winner, 0) + 1
        n_pos = sum(len(g) for g in games)
        stats.update(
            games=len(games),
            positions=n_pos,
            black_wins=wins.get(1, 0),
            white_wins=wins.get(-1, 0),
            draws=wins.get(0, 0),
            forked=sum(1 for g in games if g.forked_from),
            avg_len=float(np.mean([len(g.moves) for g in games])) if games else 0.0,
        )

        # 2) SGF 已在自对弈过程中实时写入；这里只写 shard（按规则分目录）
        sgf_path = os.path.join(self.sgf_root, f"iter_{it:05d}.sgf")
        parts = split_games(games)
        shard = ""
        if parts["free"]:
            shard = self.buffer.add_games(parts["free"], it)
        if parts["renju"]:
            self.renju_buffer.add_games(parts["renju"], it)
        valid = self.buffer.valid_len()
        valid_renju = self.renju_buffer.valid_len()
        self.log(
            f"Data  new_rows={n_pos}  games_free={len(parts['free'])} games_renju={len(parts['renju'])}  "
            f"buffer_free={len(self.buffer)} (valid {valid})  buffer_renju={len(self.renju_buffer)} (valid {valid_renju})  "
            f"sgf={os.path.basename(sgf_path)}"
        )
        stats.update(buffer_rows=len(self.buffer), valid_rows=valid,
                     buffer_rows_renju=len(self.renju_buffer), valid_rows_renju=valid_renju,
                     shard=os.path.basename(shard) if shard else "", sgf=os.path.basename(sgf_path))

        # 3) 训练（数据不够就回到自对弈）
        trained = False
        if max(valid, valid_renju) < cfg.run.min_rows_to_train:
            self.log(
                f"Train  skipped  valid_rows free={valid} renju={valid_renju} < "
                f"min_rows_to_train={cfg.run.min_rows_to_train}; returning to self-play to collect more data"
            )
            stats["trained"] = False
        else:
            metrics = self._train(it)
            trained = True
            stats["trained"] = True
            stats.update({f"train_{k}": v for k, v in metrics.items()})

            # 4) 检查点（覆盖式，永远最新）+ 从检查点导出权重
            dual = DualTrainer({"free": self.trainer, "renju": self.renju_trainer})
            dual.save_checkpoint(self.ckpt_path, it, extra={"generation": self.store.generation()})
            self.log(f"Checkpoint  written -> {self.ckpt_path}  (global_step={dual.global_step})")
            ckpt = self.torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            from .model import build_model
            from .dual import DualModel

            exported = DualModel(lambda: build_model(cfg.model),
                                 spec=getattr(cfg.model, "arch_spec", None))
            exported.load_state_dicts(ckpt.get("models", {"free": ckpt["model"]}))
            exported.eval()
            steps = int(ckpt.get("global_step", dual.global_step))
            cand = self.store.export_test(
                exported, cfg.model, it, steps,
                samples=steps * int(cfg.train.batch_size),
            )
            self.log(f"Export  checkpoint -> {os.path.relpath(cand, self.run_dir)}  "
                     f"(free + renju parameter sets)")
            stats["exported"] = os.path.basename(cand)
            del ckpt, exported

            self.log(
                "Gate  candidate exported to test/; gate runs at the start of the next iteration before new training"
            )

        stats["iter_sec"] = time.time() - t0
        stats.setdefault("promoted", False)
        self.history.append(stats)
        with open(os.path.join(self.run_dir, "logs", "metrics.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(stats, ensure_ascii=False) + "\n")
        with open(os.path.join(self.run_dir, "status.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "next_iteration": it + 1,
                    "generation": self.store.generation(),
                    "global_step": int(self.trainer.global_step),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        self.log(
            f"Iteration {it} done  trained={trained}  promoted={stats.get('promoted')}  "
            f"gen={stats['generation']}  elapsed={stats['iter_sec']:.1f}s"
        )
        self.iteration += 1
        return stats

    def run(self, iterations: Optional[int] = None) -> None:
        self.bootstrap()
        limit = int(iterations if iterations is not None else self.cfg.run.iterations)
        if limit <= 0:
            self.log(f"=== training loop start at iteration {self.iteration} (no iteration limit) ===")
            while True:
                self.run_iteration()
        else:
            self.log(f"=== training loop start: {self.iteration} .. {limit - 1} ===")
            for _ in range(self.iteration, limit):
                self.run_iteration()
            self.log("=== training loop finished ===")
