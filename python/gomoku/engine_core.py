"""SakuraGomoku 引擎核心：权重的加载、推理后端、搜索控制。

被 ``scripts/engine_server.py``（JSON 协议服务端）复用；
与具体协议无关，只提供：

    Engine(weights=..., backend=..., device=..., root_noise=...)
        .new_game() / .play(mv) / .undo() / .genmove(sims)
        .start_analyze(interval, on_info) / .stop_analyze()
        .snapshot() -> dict（候选点 / 胜率 / 访问数 / 评估）
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .config import BOARD_SIZE, Config, load_config
from .features import encode_position

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve_weights(arg: str) -> str:
    """支持具体文件 / 目录 / latest（目录里最新的 .pt）。"""
    if arg and os.path.isfile(arg):
        return arg
    folder = arg if (arg and os.path.isdir(arg)) else os.path.join(ROOT, "runs", "main", "models")
    cands = [os.path.join(folder, f) for f in os.listdir(folder)] if os.path.isdir(folder) else []
    cands = [p for p in cands if p.endswith((".pt", ".pth"))]
    return max(cands, key=os.path.getmtime) if cands else ""


class Engine:
    def __init__(
        self,
        cfg: Optional[Config] = None,
        weights: str = "",
        backend: str = "generic",
        device: str = "auto",
        root_noise: float = 0.0,
        use_cpp: bool = False,
        rule: str = "free",
        gpus: str = "",
    ):
        import torch

        from .model import build_model

        self.cfg = cfg or Config()
        self.rule = rule if rule in ("free", "renju") else "free"
        self.cfg.search.rule = 1 if self.rule == "renju" else 0
        # 叶子批量：一次评估多少叶子（吞吐关键，默认 64）
        self.eval_batch = int(os.environ.get("SAKURA_EVAL_BATCH", "64"))
        self.backend = backend
        self.device = device
        self.gpus = gpus
        if self.cfg.model.arch_file and not os.path.isabs(self.cfg.model.arch_file):
            self.cfg.model.arch_file = os.path.join(ROOT, self.cfg.model.arch_file)
        if root_noise >= 0:
            self.cfg.search.dirichlet_eps = float(root_noise)
        # 分析模式下给前 K 个候选访问下限，避免算力全堆在第一选点
        self.cfg.search.root_visit_floor = max(int(self.cfg.search.root_visit_floor), 6)
        self.cfg.search.root_floor_topk = max(int(self.cfg.search.root_floor_topk), 12)

        self.weight_path = resolve_weights(weights) if weights else ""
        # 权重文件里存了架构（b12c128 / b12c256 ...），优先按它建模型，
        # 否则拿 128 的 arch.toml 去加载 256 权重会直接 shape mismatch。
        sd_for_infer = None
        if self.weight_path:
            payload0 = torch.load(self.weight_path, map_location="cpu", weights_only=False)
            sd_for_infer = (payload0.get("models") or {}).get(self.rule) or payload0.get("model")
            try:
                from .arch import ArchSpec
                from .weights import WeightStore

                spec_dict = WeightStore.read_arch_spec(self.weight_path)
                if spec_dict:
                    self.cfg.model.arch_spec = ArchSpec.from_dict(spec_dict)
                elif sd_for_infer is not None:
                    self._infer_arch(sd_for_infer)
            except Exception as exc:  # noqa: BLE001
                print(f"[engine] 读取架构失败: {exc!r}", file=sys.stderr)
        model = build_model(self.cfg.model)
        if self.weight_path:
            payload = torch.load(self.weight_path, map_location="cpu", weights_only=False)
            from .weights import WeightStore

            if not WeightStore.load_weights_into(model, self.weight_path, which=self.rule):
                model.load_state_dict(payload.get("model", payload))
            self.weight_meta = {
                "path": self.weight_path,
                "iteration": payload.get("iteration"),
                "global_step": payload.get("global_step"),
                "tag": payload.get("tag"),
            }
        else:
            self.weight_meta = {"path": "", "iteration": None, "global_step": None, "tag": "random"}
        self.model = model
        self.evaluator = self._make_evaluator(model, backend, device)
        self.lock = threading.Lock()
        self._an_lock = threading.Lock()
        self.use_cpp = bool(use_cpp)
        self.moves: List[int] = []
        self.mcts = None
        self.is_cpp = False
        self._reset_tree()
        self._an_thread: Optional[threading.Thread] = None
        self._an_stop = threading.Event()
        self._an_interval = 0.1
        self._an_cb: Optional[Callable[[Dict[str, Any]], None]] = None
        self._noised_ply = -1

    # ------------------------------------------------------------------
    def _infer_arch(self, sd: dict) -> None:
        """权重里没有 arch_spec 时，直接从 state_dict 反推架构（不限特定宽度）。"""
        from .arch import infer_arch_from_state_dict

        deep_layer = 4
        try:
            from .arch import load_arch

            base = self.cfg.model.arch_file or "configs/arch.toml"
            deep_layer = load_arch(base if os.path.isabs(base)
                                   else os.path.join(ROOT, base)).deep_value_layer
        except Exception:  # noqa: BLE001
            pass
        try:
            spec = infer_arch_from_state_dict(sd, board_size=self.cfg.model.board_size,
                                              deep_value_layer=deep_layer)
        except Exception as exc:  # noqa: BLE001
            print(f"[engine] 架构推断失败，退回配置文件: {exc!r}", file=sys.stderr)
            return
        self.cfg.model.arch_spec = spec
        print(f"[engine] 从权重推断架构: channels={spec.stem['channels']}, "
              f"blocks={len(spec.blocks)}, gpool={sum(1 for b in spec.blocks if b.get('gpool'))}",
              file=sys.stderr)

    def _make_evaluator(self, model, backend: str, device: str):
        from .evaluator import build_evaluator

        ev, label = build_evaluator(model, backend, device,
                                    weight_path=self.weight_path, cfg=self.cfg,
                                    gpus=self.gpus)
        self.backend_label = label
        return ev

    # ------------------------------------------------------------------
    def _reset_tree(self):
        if self.use_cpp:
            try:
                from . import _gomoku_cpp as cpp
                from .mcts import make_params, make_tt

                self.mcts = cpp.MCTS(make_tt(self.cfg.search), make_params(self.cfg.search),
                                     int(time.time() * 1000) % 2 ** 31)
                self.is_cpp = True
                if self.moves:
                    self.mcts.set_moves(self.moves)
                return
            except Exception:  # noqa: BLE001
                pass
        from .py_mcts import PyMCTS

        self.mcts = PyMCTS(self.cfg.search)
        self.is_cpp = False
        if self.moves:
            self.mcts.set_moves(self.moves)

    def set_rule(self, rule: str) -> Dict[str, Any]:
        """切换规则（free 无禁手 / renju 有禁手）：换权重、换搜索参数、清空棋局。"""
        rule = rule if rule in ("free", "renju") else "free"
        with self.lock:
            self.rule = rule
            self.cfg.search.rule = 1 if rule == "renju" else 0
            loaded = False
            if self.weight_path:
                from .weights import WeightStore

                loaded = WeightStore.load_weights_into(self.model, self.weight_path, which=rule)
            # 换了权重，ONNX 的导出图也要重建
            try:
                self.evaluator = self._make_evaluator(self.model, self.backend, self.device)
            except Exception:  # noqa: BLE001
                pass
            self.moves = []
            self._reset_tree()
            self._noised_ply = -1
            return {"rule": rule, "weights": self.weight_meta, "weights_loaded": bool(loaded)}

    def _visits(self) -> int:
        return int(self.mcts.root_visits()) if self.is_cpp else int(self.mcts.n_visits)

    def _collect(self, k: int):
        if self.is_cpp:
            from .mcts import build_leaf_arrays

            b = self.mcts.collect(k)
            if int(b["n"]) == 0:
                return None
            return build_leaf_arrays([(None, b)], int(b["n"]))[0], b
        leaves, paths = self.mcts.collect(k)
        if not leaves:
            return None
        obs = np.stack([
            encode_position(nd.cells * nd.to_move, nd.to_move, nd.last, nd.prev, nd.ply)
            for nd in leaves
        ])
        return obs, (leaves, paths)

    def _apply(self, token, logits, values):
        lg = logits.astype(np.float32)
        lg -= lg.max(axis=1, keepdims=True)
        priors = np.exp(lg)
        s = priors.sum(axis=1, keepdims=True)
        priors = np.where(s > 0, priors / np.maximum(s, 1e-12), 1.0 / priors.shape[1])
        if self.is_cpp:
            self.mcts.apply_eval(token["ids"], priors, values)
        else:
            leaves, paths = token
            self.mcts.apply_eval(leaves, paths, priors, values)

    def _ensure_root_noise(self):
        try:
            ply = int(self.mcts.ply()) if self.is_cpp else int(self.mcts.ply)
        except Exception:  # noqa: BLE001
            return
        if ply == self._noised_ply:
            return
        info = self.mcts.root_edges()
        if len(info.get("moves", [])) == 0:
            return
        try:
            self.mcts.apply_root_noise()
            self._noised_ply = ply
        except Exception:  # noqa: BLE001
            pass

    def _step(self) -> bool:
        with self.lock:
            self._ensure_root_noise()
            got = self._collect(self.eval_batch)
            if got is None:
                return False
            obs, token = got
            logits, values = self.evaluator(obs)
            self._apply(token, logits, values)
        return True

    # ------------------------------------------------------------------ 局面
    def new_game(self) -> None:
        with self.lock:
            self.moves = []
            self._reset_tree()
            self._noised_ply = -1

    def play(self, move: int) -> None:
        with self.lock:
            self.moves.append(int(move))
            self.mcts.advance(int(move))

    def undo(self) -> None:
        with self.lock:
            if self.moves:
                self.moves.pop()
                self._reset_tree()
                self._noised_ply = -1

    def game_over(self) -> bool:
        return bool(self.mcts.game_over())

    def winner(self) -> int:
        return int(self.mcts.winner())

    def to_move(self) -> int:
        return int(self.mcts.side_to_move()) if self.is_cpp else int(self.mcts.to_move)

    # ------------------------------------------------------------------ 输出
    def snapshot(self, topk: int = 12) -> Dict[str, Any]:
        info = self.mcts.root_edges()
        moves = [int(m) for m in info["moves"]]
        n = np.asarray(info["n"], dtype=np.float32)
        if "q" in info:
            q = np.asarray(info["q"], dtype=np.float32)
        else:
            w = np.asarray(info.get("w", np.zeros_like(n)), dtype=np.float32)
            q = np.where(n > 0, w / np.maximum(n, 1.0), 0.0).astype(np.float32)
        p = np.asarray(info.get("p", np.zeros_like(n)), dtype=np.float32)
        q = np.nan_to_num(q, nan=0.0)
        order = np.argsort(-n)[:topk]
        try:
            value = float(self.mcts.root_value())
        except Exception:  # noqa: BLE001
            value = 0.0
        if value != value or abs(value) > 1.0:
            value = 0.0
        return {
            "moves": [moves[i] for i in order],
            "visits": [int(n[i]) for i in order],
            "winrates": [float(min(0.99, max(0.01, 0.5 * (q[i] + 1.0)))) for i in order],
            "priors": [float(p[i]) for i in order],
            "total_visits": self._visits(),
            "value": value,
            "to_move": self.to_move(),
            "ply": len(self.moves),
            "game_over": self.game_over(),
            "rule": self.rule,
        }

    # ------------------------------------------------------------------ 搜索
    def genmove(self, sims: int = 800, time_budget: float = 10.0,
                on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
                progress_interval: float = 0.1) -> Dict[str, Any]:
        """搜索并落子。

        sims <= 0：不限访问数；time_budget <= 0：不限时间。
        两者都给上限时**先到者为准**（对战约束就是靠这个）。
        on_progress：搜索过程中周期性回调当前快照（给 GUI 实时显示选点/胜率）。
        """
        if sims <= 0 and time_budget <= 0:
            time_budget = 10.0   # 两个都不限时兜底 10 秒，避免永不返回
        t0 = time.time()
        last_report = 0.0
        # 至少先展开根节点一次，否则极小时间预算下会返回空着法
        if not self._step():
            time.sleep(0.01)
        while True:
            stop = False
            if sims > 0 and self._visits() >= sims:
                stop = True
            if time_budget > 0 and time.time() - t0 >= time_budget:
                stop = True
            if stop:
                break
            if not self._step():
                time.sleep(0.01)
            if on_progress is not None:
                now = time.time()
                if now - last_report >= progress_interval:
                    last_report = now
                    try:
                        on_progress(self.snapshot(12))
                    except Exception:  # noqa: BLE001
                        pass
                if self.game_over():
                    break
        snap = self.snapshot()
        if not snap["moves"]:
            return {"move": None, "reason": "no_legal_move", **snap}
        mv = int(snap["moves"][0])
        self.play(mv)
        out = dict(snap)
        out["move"] = mv
        return out

    # ------------------------------------------------------------------
    def start_analyze(self, interval: float, on_info: Callable[[Dict[str, Any]], None]) -> None:
        with self._an_lock:
            self._an_interval = float(interval)
            self._an_cb = on_info
            th = self._an_thread
            if th is not None and th.is_alive():
                if not self._an_stop.is_set():
                    return  # 已经在跑，只更新参数/回调
                th.join(timeout=0.5)  # 正在退出，等它退干净再起新的
            self._an_stop = threading.Event()
            self._an_thread = threading.Thread(
                target=self._analyze_loop, args=(self._an_stop,), daemon=True
            )
            self._an_thread.start()

    def stop_analyze(self) -> None:
        self._an_stop.set()
        th = self._an_thread
        if th is not None and th.is_alive():
            th.join(timeout=0.5)

    def _analyze_loop(self, stop: threading.Event) -> None:
        last = 0.0
        idle = 0
        while not stop.is_set():
            ok = self._step()
            if not ok:
                idle += 1
                if idle == 60:
                    # 取不到叶子：重建树清 pending 残留，保证无限分析
                    self.mcts.set_moves(list(self.moves))
                    self._noised_ply = -1
                    idle = 0
                time.sleep(0.01)
                continue
            idle = 0
            now = time.time()
            if now - last >= self._an_interval:
                last = now
                snap = self.snapshot()
                cb = self._an_cb
                if cb is not None:
                    try:
                        cb(snap)
                    except Exception:  # noqa: BLE001
                        pass
