"""OpenVINO Runtime 原生推理：GPU + NPU 同时使用（按 batch 切分并行）。

与 ``onnx_eval`` 的区别：不经过 onnxruntime 的 OpenVINO EP（对版本很敏感），
而是直接用 ``openvino.Core`` 读取 ONNX，分别编译到 GPU 和 NPU，两个
InferRequest 并行跑同一批的不同分片。

    ev = OpenVINOSplitEvaluator("runs/onnx/model.onnx", devices=("GPU", "NPU"))
    logits, values = ev(obs)
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def openvino_devices() -> List[str]:
    try:
        import openvino as ov

        return list(ov.Core().available_devices)
    except Exception:  # noqa: BLE001
        return []


def device_label(dev: str) -> str:
    return {"GPU": "GPU(OpenVINO)", "NPU": "NPU(OpenVINO)", "CPU": "CPU"}.get(dev, dev)


class OpenVINOSplitEvaluator:
    """把一批叶子按 ``ratio`` 拆给 GPU 和 NPU 并行推理。"""

    def __init__(
        self,
        onnx_path: str,
        devices: Sequence[str] = ("GPU", "NPU"),
        ratio: float = 0.7,
        verbose: bool = True,
        max_batch: int = 64,
    ):
        import openvino as ov

        self.ratio = float(min(max(ratio, 0.05), 0.95))
        self.max_batch = max(8, int(max_batch))
        core = ov.Core()
        # 编译缓存：同一份 ONNX + 同一设备，第二次加载直接复用编译结果
        try:
            cache_dir = os.path.join(os.path.dirname(os.path.abspath(onnx_path)), "ov_cache")
            os.makedirs(cache_dir, exist_ok=True)
            core.set_property({"CACHE_DIR": cache_dir})
        except Exception:  # noqa: BLE001
            pass
        available = list(core.available_devices)
        targets = [d for d in devices if d in available]
        if not targets:
            if verbose:
                print(f"[ov] 设备不可用（可用: {available}）")
        self._core = core
        self._onnx = onnx_path
        self._targets = targets
        want_auto = ratio <= 0
        cached_ratio = None
        if want_auto:
            cached_ratio = self._load_ratio()
        if cached_ratio is not None:
            self._compile(cached_ratio, verbose)
            self.ratio = cached_ratio
            if verbose:
                print(f"[ov] 使用缓存的切分比例 {cached_ratio:.2f}")
        else:
            self._compile(0.5 if want_auto else self.ratio, verbose)
            if want_auto and len(self.compiled) > 1:
                r = self._measure_ratio(verbose)
                self._compile(r, verbose=False)
                self.ratio = r
                self._save_ratio(r)
                if verbose:
                    print(f"[ov] 按实测吞吐重新编译，切分比例 {r:.2f}")

    def _compile(self, ratio: float, verbose: bool = True) -> None:
        import openvino as ov  # noqa: F401

        core, onnx_path, targets = self._core, self._onnx, self._targets
        self.ratio = float(min(max(ratio, 0.1), 0.9))
        B = self.max_batch
        n_dev = max(1, len(targets))
        if n_dev == 1:
            shapes = [B]
        else:
            # 每个设备至少 16，NPU 对极小的 batch 会编译失败
            first = int(round(B * self.ratio))
            first = min(B - 16, max(16, first))
            shapes = [first, B - first]
        self.compiled = []
        self.shapes = []
        self.labels = []
        self.used_devices = []
        # 输入平面数从导出的模型里读（7 = 加了棋盘掩码），不能写死 6
        in_planes = 7
        board = 15
        try:
            probe_model = core.read_model(onnx_path)
            pshape = probe_model.input(0).get_partial_shape()
            if pshape[1].is_static:
                in_planes = int(pshape[1].get_length())
            if pshape[2].is_static:
                board = int(pshape[2].get_length())
        except Exception:  # noqa: BLE001
            pass
        self.in_planes = in_planes
        self.board = board
        # GPU 默认用 fp16，本模型在 fp16 下结果明显失真（logits 符号都反了），
        # 必须显式要求 f32；NPU 只支持 f16，实测与 f32 接近。
        dev_opts = {"GPU": {"INFERENCE_PRECISION_HINT": "f32"}}
        timeout_s = float(__import__("os").environ.get("SAKURA_OV_COMPILE_TIMEOUT", "120"))
        for i, dev in enumerate(targets):
            try:
                m = core.read_model(onnx_path)
                m.reshape({0: [shapes[i], in_planes, board, board]})
                # 有些算子（如 axial attention）会让 NPU/GPU 插件编译卡死：
                # 放到子线程里限时等待，超时就跳过该设备。
                import threading

                box = {}

                def _work(mm=m, d=dev, o=dev_opts.get(dev, {})):
                    try:
                        box["cm"] = core.compile_model(mm, d, o)
                    except Exception as exc:  # noqa: BLE001
                        box["err"] = exc

                th = threading.Thread(target=_work, daemon=True)
                th.start()
                th.join(timeout_s)
                if th.is_alive():
                    if verbose:
                        print(f"[ov] {dev} 编译超过 {timeout_s:.0f}s，跳过该设备")
                    continue
                if "err" in box:
                    raise box["err"]
                cm = box["cm"]
                self.compiled.append(cm)
                self.shapes.append(shapes[i])
                self.used_devices.append(dev)
                self.labels.append(device_label(dev))
                if verbose:
                    print(f"[ov] {device_label(dev)} 编译完成 (batch={shapes[i]})")
            except Exception as exc:  # noqa: BLE001
                if verbose:
                    print(f"[ov] {dev} 编译失败: {exc!r}")
        if not self.compiled:
            raise RuntimeError("OpenVINO 没有任何可用设备")

    def _measure_ratio(self, verbose: bool = True) -> float:
        import time

        probe = np.random.default_rng(0).random(
            (self.max_batch, getattr(self, "in_planes", 7), getattr(self, "board", 15),
             getattr(self, "board", 15)), dtype=np.float32)
        speeds = []
        for i in range(len(self.compiled)):
            part = probe[: self.shapes[i]]
            for _ in range(3):
                self._run(i, part)
            t0 = time.time()
            for _ in range(5):
                self._run(i, part)
            dt = max(1e-6, (time.time() - t0) / 5)
            speeds.append(self.shapes[i] / dt)
        total = sum(speeds) or 1.0
        r = speeds[0] / total
        if verbose:
            print(f"[ov] 各设备吞吐: {[f'{s:.0f}/s' for s in speeds]}")
        return float(min(max(r, 0.1), 0.9))

    # ------------------------------------------------------------------
    def __call__(self, obs: np.ndarray, which=None):
        n = int(obs.shape[0])
        x = np.ascontiguousarray(obs.astype(np.float32, copy=False))
        B = self.max_batch
        if n > B:
            lg_parts, v_parts = [], []
            for lo in range(0, n, B):
                a, b = self._infer(x[lo:lo + B])
                lg_parts.append(a)
                v_parts.append(b)
            return np.concatenate(lg_parts, axis=0), np.concatenate(v_parts, axis=0)
        return self._infer(x)

    def _infer(self, x: np.ndarray):
        n = int(x.shape[0])
        B = self.max_batch
        if n < B:
            pad = np.zeros((B - n,) + x.shape[1:], dtype=np.float32)
            x = np.concatenate([x, pad], axis=0)
        if len(self.compiled) == 1:
            lg, vv = self._run(0, x[: self.shapes[0]])
            return lg[:n], vv[:n]
        import concurrent.futures

        bounds = [0]
        for s in self.shapes:
            bounds.append(bounds[-1] + s)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.compiled)) as pool:
            futs = [
                pool.submit(self._run, i, x[bounds[i]:bounds[i + 1]])
                for i in range(len(self.compiled))
            ]
            results = [f.result() for f in futs]
        lg = np.concatenate([r[0] for r in results], axis=0)
        vv = np.concatenate([r[1] for r in results], axis=0)
        return lg[:n], vv[:n]

    def _run(self, idx: int, x: np.ndarray):
        cm = self.compiled[idx]
        res = cm(x)
        n = int(x.shape[0])
        # OpenVINO 2024+ 返回的是 OVDict（Mapping，但不是 dict 子类），
        # 必须按输出端口取，不能按位置下标，否则拿到的是对象本身而不是数组。
        ports = list(cm.outputs)
        if hasattr(res, "keys"):
            try:
                policy = np.asarray(res[ports[0]], dtype=np.float32)
                value = np.asarray(res[ports[1]], dtype=np.float32).reshape(-1)
            except Exception:  # noqa: BLE001
                keys = list(res.keys())
                policy = np.asarray(res[keys[0]], dtype=np.float32)
                value = np.asarray(res[keys[1]], dtype=np.float32).reshape(-1)
        else:
            policy = np.asarray(res[0], dtype=np.float32)
            value = np.asarray(res[1], dtype=np.float32).reshape(-1)
        return policy.reshape(n, -1), value.reshape(-1)

    def stats(self) -> str:
        return " + ".join(self.labels)

    # ------------------------------------------------------------------
    def _ratio_path(self) -> str:
        import hashlib

        key = os.path.abspath(self._onnx) + "|" + "|".join(self._targets)
        h = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
        return os.path.join(os.path.dirname(os.path.abspath(self._onnx)),
                            "ov_cache", f"ratio_{h}.json")

    def _load_ratio(self) -> Optional[float]:
        try:
            import json

            p = self._ratio_path()
            if os.path.isfile(p):
                return float(json.load(open(p, encoding="utf-8"))["ratio"])
        except Exception:  # noqa: BLE001
            pass
        return None

    def _save_ratio(self, ratio: float) -> None:
        try:
            import json

            p = self._ratio_path()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump({"ratio": float(ratio)}, open(p, "w", encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

def build_ov_evaluator(
    onnx_path: str,
    devices: Sequence[str] = ("GPU", "NPU"),
    ratio: float = 0.7,
    verbose: bool = True,
) -> Optional[OpenVINOSplitEvaluator]:
    try:
        return OpenVINOSplitEvaluator(onnx_path, devices=devices, ratio=ratio, verbose=verbose)
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[ov] 初始化失败: {exc!r}")
        return None
