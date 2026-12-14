"""GUI 侧的协议客户端：拉起 ``scripts/engine_server.py`` 子进程并收发 JSON 行。"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_root() -> str:
    """打包成 exe 后，配置/权重/引擎脚本都放在 exe 同目录（或它上级的仓库根）。"""
    if _frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return ROOT


def find_python() -> str:
    """打包后需要找到装了 torch / onnxruntime 的系统 Python 来跑引擎。"""
    env = os.environ.get("SAKURA_ENGINE_PYTHON", "")
    if env and os.path.isfile(env):
        return env
    if not _frozen():
        return sys.executable
    import shutil

    cands = []
    for p in (
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python", "Python311",
                     "python.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python", "Python312",
                     "python.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python", "Python313",
                     "python.exe"),
        r"C:\Python311\python.exe",
        r"C:\Python312\python.exe",
    ):
        if p and os.path.isfile(p):
            cands.append(p)
    for name in ("python", "python3"):
        p = shutil.which(name)
        # 跳过 Microsoft Store 的假 python（WindowsApps 里的执行别名）
        if p and "WindowsApps" not in p:
            cands.append(p)
    for p in cands:
        try:
            r = subprocess.run([p, "-c", "import sys;print(sys.version_info[0])"],
                               capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and r.stdout.strip().startswith("3"):
                return p
        except Exception:  # noqa: BLE001
            continue
    return cands[0] if cands else "python"


class EngineClient:
    def __init__(self, backend: str = "generic", weights: str = "", root_noise: float = 0.0,
                 rule: str = "free",
                 engine: str = "python", on_info: Optional[Callable[[Dict[str, Any]], None]] = None,
                 on_log: Optional[Callable[[str], None]] = None, gpus: str = ""):
        self.on_info = on_info
        self.on_log = on_log
        self._next_id = 1
        self._lock = threading.Lock()
        self._pending: Dict[int, threading.Event] = {}
        self._results: Dict[int, Dict[str, Any]] = {}
        self._closed = False
        self.hello: Dict[str, Any] = {}
        self._stderr_lines: "collections.deque[str]" = collections.deque(maxlen=60)

        server = os.path.join(app_root(), "scripts", "engine_server.py")
        if not os.path.isfile(server):
            server = os.path.join(ROOT, "scripts", "engine_server.py")
        extra = [
            "--weights", weights or "", "--backend", backend,
            "--root-noise", str(root_noise), "--engine", engine,
            "--rule", rule if rule in ("free", "renju") else "free",
            "--gpus", str(gpus),
        ]
# frozen 版只打包界面，引擎用系统 Python 跑（torch / onnxruntime 装在系统环境里）
        cmd = [find_python(), "-u", server] + extra
        # 关键：不要再弹一个控制台窗口（Windows 下控制台程序默认会新建窗口）
        popen_kw = {}
        if os.name == "nt":
            popen_kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0  # SW_HIDE
            popen_kw["startupinfo"] = si
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, cwd=app_root(), **popen_kw,
        )
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._err_reader, daemon=True).start()
        self.hello = self.request("hello", timeout=180)

    # ------------------------------------------------------------------
    def _err_reader(self):
        for line in self.proc.stderr:
            s = line.rstrip()
            self._stderr_lines.append(s)
            if self.on_log is not None:
                try:
                    self.on_log(s)
                except Exception:  # noqa: BLE001
                    pass

    def stderr_tail(self, n: int = 12) -> str:
        return "\n".join(list(self._stderr_lines)[-n:])

    def _reader(self):
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "info":
                cb = self.on_info
                if cb is not None:
                    try:
                        cb(msg.get("data") or {})
                    except Exception:  # noqa: BLE001
                        pass
            elif msg.get("type") == "reply":
                rid = msg.get("id")
                with self._lock:
                    self._results[rid] = msg
                    ev = self._pending.pop(rid, None)
                if ev is not None:
                    ev.set()
        self._closed = True
        with self._lock:
            for ev in self._pending.values():
                ev.set()

    # ------------------------------------------------------------------
    def request(self, cmd: str, timeout: float = 60.0, **kw) -> Dict[str, Any]:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            ev = threading.Event()
            self._pending[rid] = ev
        payload = {"id": rid, "cmd": cmd}
        payload.update(kw)
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"engine 进程已退出: {exc}") from exc
        if not ev.wait(timeout):
            raise RuntimeError(f"engine 响应超时: {cmd}")
        with self._lock:
            msg = self._results.pop(rid, None)
        if msg is None:
            tail = self.stderr_tail()
            rc = None
            try:
                rc = self.proc.poll()
            except Exception:  # noqa: BLE001
                pass
            detail = f"engine 无响应（进程退出码 {rc}）"
            if tail:
                detail += "\n\n引擎输出：\n" + tail
            raise RuntimeError(detail)
        if not msg.get("ok"):
            raise RuntimeError(str(msg.get("error")))
        return msg.get("result") or {}

    # ------------------------------------------------------------------
    def new_game(self):
        return self.request("new_game")

    def play(self, move: int):
        return self.request("play", move=int(move))

    def undo(self):
        return self.request("undo")

    def genmove(self, sims: int = 800, time_budget: float = 10.0):
        return self.request("genmove", timeout=3600, sims=int(sims),
                            time_budget=float(time_budget))

    def analyze(self, interval_ms: int = 100):
        return self.request("analyze", interval_ms=int(interval_ms))

    def stop_analyze(self):
        return self.request("stop_analyze")

    def state(self):
        return self.request("state")

    def set(self, weights: Optional[str] = None, backend: Optional[str] = None,
            rule: Optional[str] = None):
        kw = {}
        if weights is not None:
            kw["weights"] = weights
        if backend is not None:
            kw["backend"] = backend
        if rule is not None:
            kw["rule"] = rule
        return self.request("set", timeout=300, **kw)

    def set_rule(self, rule: str):
        """切换规则（free 无禁手 / renju 有禁手），会清空当前棋局。"""
        return self.set(rule=rule)

    def close(self):
        try:
            self.request("quit", timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.terminate()
        except Exception:  # noqa: BLE001
            pass
