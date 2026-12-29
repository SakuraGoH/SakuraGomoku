"""SakuraGomoku GTP 引擎：给 Lizzie / LizzieYzy 等支持 GTP 的图形界面用。

支持的命令：
    protocol_version / name / version / list_commands
    boardsize / clear_board / komi / time_settings / kgs-time_settings
    play <color> <coord> / undo / genmove <color>
    lz-analyze <interval_ms>      # Leela Zero 格式（Lizzie 默认）
    kata-analyze <interval_ms>    # KataGo 格式（Lizzie 也认）
    stop / quit

分析输出格式（与 Leela Zero 一致，Lizzie 的 parseInfo 按 " info " 切分）：
    info move D4 visits 120 winrate 0.5231 order 0 pv D4 Q16 info move Q16 ...

用法：
    python scripts/gtp_server.py --weights runs/main/models/gen_0001_i0000.pt
    python scripts/gtp_server.py --weights ... --backend generic --sims 800
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from typing import List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from gomoku.config import BOARD_SIZE, NUM_CELLS, Config, load_config  # noqa: E402
from gomoku.features import build_obs, check_winner  # noqa: E402


def _limit_torch_threads() -> None:
    """每局只分配一个 CPU 线程（32 路并行时不把主机线程打爆）。"""
    n = int(os.environ.get("SAKURA_TORCH_THREADS", "0") or 0)
    if n <= 0:
        return
    try:
        import torch

        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(1)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass


_limit_torch_threads()

GTP_COLS = "ABCDEFGHJKLMNOPQRST"  # 跳过 I


def to_gtp(mv: int, size: int = BOARD_SIZE) -> str:
    x, y = mv % size, mv // size
    return f"{GTP_COLS[x]}{size - y}"


def from_gtp(s: str, size: int = BOARD_SIZE) -> Optional[int]:
    s = s.strip().upper()
    if s in ("PASS", "RESIGN", ""):
        return None
    col = GTP_COLS.index(s[0])
    row = int(s[1:])
    return (size - row) * size + col


class Engine:
    """持有网络 + MCTS，提供 analyze / genmove。"""

    def __init__(self, cfg: Config, weights: str, backend: str, sims: int, device: str,
                 use_python: bool = True, root_noise: float = -1.0, rule: str = "free",
                 time_budget: float = 0.0, gpus: str = ""):
        import torch

        from gomoku.model import build_model

        self.cfg = cfg
        self.rule = rule if rule in ("free", "renju") else "free"
        cfg.search.rule = 1 if self.rule == "renju" else 0
        self.sims = int(sims)
        self.batch = int(os.environ.get("SAKURA_GTP_BATCH", "64"))
        self.time_budget = float(time_budget)
        self.use_python = bool(use_python)        # 宽根噪声：-1 = 用配置里的值，0 = 关闭
        if root_noise >= 0:
            cfg.search.dirichlet_eps = float(root_noise)
        # 分析模式下给前 K 个候选一个访问下限，避免所有算力都堆在第一选点，
        # 其它候选的胜率因为样本太少而全是 50%。
        cfg.search.root_visit_floor = max(int(cfg.search.root_visit_floor), 6)
        cfg.search.root_floor_topk = max(int(cfg.search.root_floor_topk), 12)
        self._noised_ply = -1
        self.weight_path = weights
        self.gpus = gpus
        self.rule = getattr(self, "rule", "free")
        # 权重里没存架构时，从 state_dict 反推（支持任意宽度/块数的权重）
        if weights and os.path.isfile(weights):
            try:
                from gomoku.arch import infer_arch_from_state_dict

                payload0 = torch.load(weights, map_location="cpu", weights_only=False)
                sd0 = (payload0.get("models") or {}).get(self.rule) or payload0.get("model")
                if sd0 is not None:
                    cfg.model.arch_spec = infer_arch_from_state_dict(sd0)
            except Exception:  # noqa: BLE001
                pass
        model = build_model(cfg.model)
        if weights and os.path.isfile(weights):
            payload = torch.load(weights, map_location="cpu", weights_only=False)
            from gomoku.weights import WeightStore

            loaded = WeightStore.load_weights_into(model, weights, which=self.rule)
            if not loaded:
                model.load_state_dict(payload.get("model", payload))
            if isinstance(payload, dict):
                print(f"[gtp] weights: {weights}  rule={self.rule} "
                      f"iteration={payload.get('iteration')} "
                      f"global_step={payload.get('global_step')} tag={payload.get('tag')}",
                      file=sys.stderr)
        else:
            print(f"[gtp] weights: 未找到 {weights!r}，使用随机初始化", file=sys.stderr)
        self.evaluator = self._make_evaluator(model, backend, device)
        self.lock = threading.Lock()
        self._an_lock = threading.Lock()
        self.moves: List[int] = []
        self.mcts = None
        self._reset_tree()

    # ------------------------------------------------------------------
    def _make_evaluator(self, model, backend: str, device: str):
        from gomoku.evaluator import build_evaluator

        ev, label = build_evaluator(model, backend, device,
                                    weight_path=self.weight_path, cfg=self.cfg,
                                    gpus=self.gpus)
        self.backend_label = label
        return ev

    # ------------------------------------------------------------------
    def _reset_tree(self):
        from gomoku.mcts import make_params, make_tt

        try:
            if self.use_python:
                raise RuntimeError("use python mcts")
            from gomoku import _gomoku_cpp as cpp

            self.mcts = cpp.MCTS(make_tt(self.cfg.search), make_params(self.cfg.search),
                                 int(time.time() * 1000) % 2**31)
            self.is_cpp = True
        except Exception:  # noqa: BLE001
            from gomoku.py_mcts import PyMCTS

            self.mcts = PyMCTS(self.cfg.search)
            self.is_cpp = False
        if self.moves:
            self.mcts.set_moves(self.moves)

    def play(self, mv: int):
        self.moves.append(mv)
        self.mcts.advance(mv)

    def undo(self):
        if self.moves:
            self.moves.pop()
            self._reset_tree()

    def clear(self):
        self.moves = []
        self._reset_tree()

    # ------------------------------------------------------------------
    def _visits(self) -> int:
        return int(self.mcts.root_visits()) if self.is_cpp else int(self.mcts.n_visits)

    def _collect(self, k: int):
        if self.is_cpp:
            from gomoku.mcts import build_leaf_arrays

            b = self.mcts.collect(k)
            if int(b["n"]) == 0:
                return None
            obs = build_leaf_arrays([(None, b)], int(b["n"]))[0]
            return obs, b
        leaves, paths = self.mcts.collect(k)
        if not leaves:
            return None
        from gomoku.features import encode_position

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

    # ------------------------------------------------------------------
    def _ensure_root_noise(self):
        """根节点展开后加一次 Dirichlet 宽根噪声，避免搜索只吃第一选点。"""
        try:
            ply = int(self.mcts.ply()) if self.is_cpp else int(self.mcts.ply)
        except Exception:  # noqa: BLE001
            return
        if ply == self._noised_ply:
            return
        try:
            info = self.mcts.root_edges()
        except Exception:  # noqa: BLE001
            return
        if len(info.get("moves", [])) == 0:
            return  # 根还没展开，下一轮再试
        try:
            self.mcts.apply_root_noise()
            self._noised_ply = ply
        except Exception:  # noqa: BLE001
            pass

    def start_analysis(self, interval: float, out=sys.stdout) -> None:
        """单条常驻分析线程：重复的 lz-analyze 只更新参数，不杀线程、不重复创建。

        之前每次 lz-analyze 都新建线程，多个分析线程并发抢同一棵树，
        取出的叶子互相冲突（pending 卡住），访问数到几百就停。
        """
        with self._an_lock:
            self._ensure_root_noise()
            self._an_interval = float(interval)
            self._an_out = out
            th = getattr(self, "_an_thread", None)
            if th is not None and th.is_alive():
                return
            self._an_stop = threading.Event()
            self._an_thread = threading.Thread(
                target=self._analyze_loop, args=(self._an_stop,), daemon=True
            )
            self._an_thread.start()

    def stop_analysis(self) -> None:
        stop = getattr(self, "_an_stop", None)
        if stop is None:
            return
        stop.set()

    def _analyze_loop(self, stop: threading.Event) -> None:
        out = self._an_out
        last = 0.0
        last_report = 0.0
        emitted = 0
        errors = 0
        idle = 0
        print("[gtp] analyze start", file=sys.stderr)
        while not stop.is_set():
            try:
                with self.lock:
                    self._ensure_root_noise()
                    got = self._collect(self.batch)
                    if got is not None:
                        obs, token = got
                        logits, values = self.evaluator(obs)
                        # 关键：取出叶子后必须立刻回填，不能被 stop 打断
                        self._apply(token, logits, values)
                        idle = 0
                    else:
                        idle += 1
                        if idle == 50:
                            # 连续取不到叶子：重建搜索树清掉 pending/虚拟损失残留，
                            # 保证分析能无限继续（Lizzie 不叫停就一直算）
                            print("[gtp] analyze: collect 空转，重建搜索树",
                                  file=sys.stderr)
                            self._reset_tree()
                            idle = 0
                            continue
            except Exception as exc:  # noqa: BLE001
                errors += 1
                print(f"[gtp] analyze error: {exc!r}", file=sys.stderr)
                if errors > 20:
                    break
                time.sleep(0.05)
                continue
            if idle:
                time.sleep(0.02)
                continue
            now = time.time()
            interval = getattr(self, "_an_interval", 0.1)
            if now - last_report >= 5.0:
                print(f"[gtp] analyze visits={self._visits()} idle={idle} "
                      f"emitted={emitted}", file=sys.stderr)
                last_report = now
            if now - last >= interval or emitted == 0:
                line = self.info_line()
                if line:
                    out.write(line + "\n")
                    out.flush()
                    emitted += 1
                last = now
        line = self.info_line()
        if line:
            out.write(line + "\n")
            out.flush()
        print(f"[gtp] analyze stop, emitted={emitted} errors={errors}", file=sys.stderr)

    def info_line(self, topk: int = 12) -> str:
        m = self.mcts
        info = m.root_edges()
        moves = list(info["moves"])
        n = np.asarray(info["n"])
        if len(moves) == 0 or n.size == 0:
            return ""
        if "q" in info:
            q = np.asarray(info["q"])
        else:
            w = np.asarray(info.get("w", np.zeros_like(n, dtype=np.float32)))
            q = np.where(n > 0, w / np.maximum(n, 1), 0.0)
        q = np.nan_to_num(q, nan=0.0)
        total = float(n.sum())
        order = np.argsort(-n)[:topk]
        parts = []
        for rank, i in enumerate(order):
            if int(n[i]) <= 0:
                continue
            wr = 0.5 * (float(q[i]) + 1.0)
            # 注意：LizzieYzy 的 MoveData.fromInfo 用 Integer.parseInt 解析 winrate，
            # 必须发整数百分比（如 49），发 0.4938 会抛 NumberFormatException 整行丢弃。
            wr_pct = int(round(min(0.99, max(0.01, wr)) * 100))
            mv = to_gtp(int(moves[i]))
            parts.append(f"info move {mv} visits {int(n[i])} winrate {wr_pct} "
                         f"order {rank} pv {mv}")
        return " ".join(parts)

    def genmove(self, color: int, time_budget: float = 10.0) -> str:
        """--sims 0 表示不设访问上限：改用 time_budget 秒兜底，避免永不返回。"""
        target = self.sims
        if self.time_budget > 0:
            time_budget = self.time_budget
        t0 = time.time()
        while True:
            if target > 0:
                if self._visits() >= target:
                    break
            elif time.time() - t0 >= time_budget:
                break
            with self.lock:
                got = self._collect(self.batch)
                if got is None:
                    time.sleep(0.01)
                    continue
                obs, token = got
                logits, values = self.evaluator(obs)
                self._apply(token, logits, values)
        info = self.mcts.root_edges()
        n = np.asarray(info["n"])
        if len(info["moves"]) == 0 or n.size == 0 or n.max() <= 0:
            return "pass"
        mv = int(info["moves"][int(np.argmax(n))])
        self.play(mv)
        return to_gtp(mv)


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="",
                    help="权重文件路径；留空或写 latest / 目录 = 自动选目录里最新的 .pt")
    ap.add_argument("--config", default="")
    ap.add_argument("--backend", default="generic",
                    choices=("cuda", "cpu", "generic", "onnx", "openvino", "torch"),
                    help="cuda = PyTorch CUDA；cpu = ONNX Runtime CPU(AVX2)；"
                         "generic = 自动选择 ONNX Runtime GPU provider（NVIDIA/AMD/Intel）与 CPU 回落；"
                         "onnx / openvino / torch = generic 的兼容别名")
    ap.add_argument("--gpus", default="",
                    help="多卡推理：逗号分隔的 GPU 编号（如 0,1）或 all；默认自动选择单卡")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--time", type=float, default=0.0,
                    help="每步时间预算（秒）；>0 时忽略 --sims，按时间搜索")
    ap.add_argument("--root-noise", type=float, default=-1.0,
                    help="根节点 Dirichlet 噪声强度（0=关闭；默认用配置里的 0.25）")
    ap.add_argument("--engine", default="python", choices=("python", "cpp"),
                    help="分析用 MCTS：python 稳定（访问数持续增长），cpp 更快")
    ap.add_argument("--rule", default="free", choices=("free", "renju"),
                    help="free = 无禁手；renju = 有禁手（仅黑：长连/四四/三三判负）")
    ap.add_argument("--log", default=os.path.join(ROOT, "runs", "gtp_debug.log"))
    args = ap.parse_args()

    cfg = load_config(args.config or None) if args.config else Config()
    arch = cfg.model.arch_file
    if arch and not os.path.isabs(arch):
        cfg.model.arch_file = os.path.join(ROOT, arch)

    def resolve_weights(arg: str) -> str:
        """--weights 支持：具体文件 / 目录 / latest（取目录里最新的 .pt）。"""
        if arg and os.path.isfile(arg):
            return arg
        folder = arg if (arg and os.path.isdir(arg)) else os.path.join(ROOT, "runs", "main", "models")
        import glob as _glob

        cands = _glob.glob(os.path.join(folder, "*.pt"))
        if not cands:
            return arg
        return max(cands, key=os.path.getmtime)

    weights_path = resolve_weights(args.weights)

    # 引擎在后台加载：Lizzie 启动后立刻发 protocol_version/name 等命令，
    # 若先同步加载（导出 ONNX / 加载模型要几秒）会被判超时。
    state: dict = {"engine": None, "pending": [], "ready": threading.Event()}

    def loader():
        try:
            state["engine"] = Engine(cfg, weights_path, args.backend, args.sims, args.device,
                                     use_python=(args.engine == "python"),
                                     root_noise=args.root_noise, rule=args.rule,
                                     time_budget=args.time, gpus=args.gpus)
            print("SakuraGomoku GTP engine ready", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"SakuraGomoku GTP engine load failed: {exc!r}", file=sys.stderr)
        finally:
            state["ready"].set()

    threading.Thread(target=loader, daemon=True).start()

    logf = None
    try:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        logf = open(args.log, "a", encoding="utf-8", buffering=1)
        logf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start ===\n")
    except Exception:  # noqa: BLE001
        logf = None

    def log(direction: str, text: str):
        if logf is not None:
            try:
                logf.write(f"{direction} {text}\n")
            except Exception:  # noqa: BLE001
                pass

    def wait_engine(timeout: float = 180.0):
        state["ready"].wait(timeout)
        eng = state["engine"]
        if eng is None:
            raise RuntimeError("engine 未加载成功")
        while state["pending"]:
            eng.play(state["pending"].pop(0))
        return eng

    stop_requested = [False]

    def _ensure_analysis(iv: float):
        try:
            eng = wait_engine()
            if not stop_requested[0]:
                eng.start_analysis(iv)
        except Exception as exc:  # noqa: BLE001
            log("!!", f"analyze: {exc!r}")
            print(f"[gtp] analyze thread failed: {exc!r}", file=sys.stderr)

    def reply(text: str, ok: bool = True):
        out = ("= " if ok else "? ") + text + "\n\n"
        log(">>", out.strip())
        sys.stdout.write(out)
        sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        log("<<", line)
        if line.startswith("stop") or line.startswith("halt"):
            stop_requested[0] = True
            if state["engine"] is not None:
                state["engine"].stop_analysis()
            reply("")
            continue
        if line.startswith("quit") or line.startswith("exit"):
            stop_requested[0] = True
            if state["engine"] is not None:
                state["engine"].stop_analysis()
            reply("")
            break
        cmd, _, rest = line.partition(" ")
        cmd = cmd.strip().lower()
        rest = rest.strip()
        try:
            if cmd == "protocol_version":
                reply("2")
            elif cmd == "name":
                reply("SakuraGomoku")
            elif cmd == "version":
                reply("1.0")
            elif cmd in ("list_commands",):
                reply("protocol_version name version boardsize clear_board komi "
                      "play genmove undo lz-analyze kata-analyze stop quit")
            elif cmd in ("boardsize", "rectangular_boardsize"):
                state["pending"].clear()
                if state["engine"] is not None:
                    state["engine"].clear()
                toks = [t for t in rest.split() if t.strip()]
                ok = True
                for t in toks[:2]:
                    try:
                        if int(t) != BOARD_SIZE:
                            ok = False
                    except ValueError:
                        pass
                if ok:
                    reply("")
                else:
                    reply(f"only {BOARD_SIZE}x{BOARD_SIZE} board is supported "
                          f"(got {' '.join(toks)}); 请在引擎设置里把棋盘宽高改成 {BOARD_SIZE}",
                          ok=False)
            elif cmd == "clear_board":
                state["pending"].clear()
                if state["engine"] is not None:
                    state["engine"].clear()
                reply("")
            elif cmd in ("komi", "time_settings", "kgs-time_settings", "clear_cache",
                         "set_free_handicap", "place_free_handicap"):
                reply("")
            elif cmd.startswith("kata-"):
                # KataGo 的扩展命令（kata-set-param / kata-set-feidao-info 等）：
                # 我们不是真的 KataGo，但必须回 "="，否则 Lizzie 会把引擎标记成出错并停止分析。
                reply("")
            elif cmd == "play":
                parts = rest.split()
                if len(parts) < 2:
                    reply("bad play", ok=False)
                else:
                    mv = from_gtp(parts[1])
                    if mv is not None:
                        if state["engine"] is not None and state["ready"].is_set():
                            state["engine"].play(mv)
                        else:
                            state["pending"].append(mv)
                    reply("")
            elif cmd == "undo":
                if state["engine"] is not None and state["ready"].is_set():
                    state["engine"].undo()
                elif state["pending"]:
                    state["pending"].pop()
                reply("")
            elif cmd == "genmove":
                color = 1 if rest.strip().upper().startswith("B") else -1
                if state["engine"] is not None:
                    state["engine"].stop_analysis()
                eng = wait_engine()
                reply(eng.genmove(color))
            elif cmd in ("lz-analyze", "kata-analyze", "analyze"):
                interval = 0.1
                for tok in rest.split():
                    try:
                        interval = max(0.02, float(tok) / 1000.0)
                        break
                    except ValueError:
                        continue
                # 先回 "="（Lizzie 收到应答才认这条命令），再确保常驻分析线程在跑。
                stop_requested[0] = False
                reply("")
                eng_now = state["engine"]
                if state["ready"].is_set() and eng_now is not None:
                    eng_now.start_analysis(interval)
                else:
                    threading.Thread(target=_ensure_analysis, args=(interval,),
                                     daemon=True).start()
            else:
                reply(f"unknown command {cmd}", ok=False)
        except Exception as exc:  # noqa: BLE001
            log("!!", repr(exc))
            reply(f"error: {exc}", ok=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
