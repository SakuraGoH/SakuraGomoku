"""Evaluator factory for the supported inference backends.

    cuda     PyTorch on CUDA (requires torch.cuda)
    cpu      ONNX Runtime CPU (AVX2)
    generic  vendor-agnostic GPU backend with CPU fallback:
               1. ONNX Runtime GPU provider: CUDA (NVIDIA), ROCm (AMD),
                  DirectML (Windows, any DX12 GPU), OpenVINO EP (Intel)
               2. native OpenVINO GPU (Intel, OpenCL) when the `openvino` package exists
               3. PyTorch CUDA/ROCm when torch.cuda is available
               4. ONNX Runtime CPU
    onnx     alias of generic

Multi-GPU: pass ``gpus="0,1"`` (or ``gpus="all"``). PyTorch and ONNX Runtime GPU
paths split each evaluation batch across one model/session per listed GPU.
"""
from __future__ import annotations

import copy
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ALIASES = {
    "cuda": "cuda",
    "cpu": "cpu",
    "generic": "generic",
    "onnx": "generic",
    # Legacy GUI/builds used these names. Both now resolve to the vendor-agnostic
    # backend: "openvino" because native OpenVINO GPU is a generic fallback, and
    # "torch" because generic still falls back to PyTorch CUDA/ROCm.
    "openvino": "generic",
    "torch": "generic",
}


def normalize_backend(backend: Optional[str]) -> str:
    b = (backend or "generic").strip().lower()
    if b not in _ALIASES:
        raise ValueError(f"unknown backend {backend!r}; expected one of: cuda, cpu, generic")
    return _ALIASES[b]


class TorchEvaluator:
    """PyTorch evaluator on one or several CUDA devices.

    With several devices the model is replicated and each batch is split across
    the replicas (data-parallel inference), each replica running on its own GPU.
    """

    def __init__(self, model, devices: Sequence[str]):
        import torch

        self.torch = torch
        if isinstance(devices, str):
            devices = [devices]
        self.devices = list(devices)
        if len(self.devices) == 1:
            self.models = [model.to(self.devices[0]).eval()]
        else:
            base = model.cpu() if next(model.parameters()).is_cuda else model
            self.models = []
            for i, dev in enumerate(self.devices):
                m = base if i == 0 else copy.deepcopy(base)
                self.models.append(m.to(dev).eval())

    def _run(self, idx: int, obs: np.ndarray):
        with self.torch.no_grad():
            t = self.torch.from_numpy(np.ascontiguousarray(obs)).to(self.devices[idx])
            out = self.models[idx](t)
            return out["policy"].float().cpu().numpy(), out["value"].float().cpu().numpy()

    def __call__(self, obs: np.ndarray, which: Optional[Any] = None):
        n = int(obs.shape[0])
        ns = len(self.devices)
        if ns == 1 or n <= 1:
            return self._run(0, obs)
        parts = np.array_split(np.arange(n), ns)
        active = [(i, parts[i]) for i in range(ns) if len(parts[i]) > 0]
        results: List[Optional[Any]] = [None] * ns
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            futs = {pool.submit(self._run, i, obs[part]): i for i, part in active}
            for fut, i in futs.items():
                results[i] = fut.result()
        pols = [results[i][0] for i in range(ns) if results[i] is not None]
        vals = [results[i][1] for i in range(ns) if results[i] is not None]
        return np.concatenate(pols, axis=0), np.concatenate(vals, axis=0)

    def stats(self) -> str:
        return ",".join(self.devices)


def _torch_devices(backend: str, device: str, gpus: Any) -> List[str]:
    import torch

    from .onnx_eval import parse_gpus

    count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    ids = parse_gpus(gpus, max(1, count))
    if backend == "cuda":
        if count <= 0:
            raise RuntimeError("backend=cuda requires a CUDA GPU (torch.cuda is not available)")
        if ids is None:
            if device and device not in ("auto", "cuda"):
                if device.startswith("cuda"):
                    return [device]
                if device.isdigit():
                    return [f"cuda:{device}"]
            return ["cuda"]
        ids = [i for i in ids if 0 <= i < count]
        if not ids:
            raise RuntimeError(f"--gpus {gpus!r} selects no available CUDA device (found {count})")
        return [f"cuda:{i}" for i in ids]
    # fallback path inside generic (torch.cuda exists)
    if ids is not None and count > 0:
        ids = [i for i in ids if 0 <= i < count]
        if ids:
            return [f"cuda:{i}" for i in ids]
    return ["cuda"] if count > 0 else ["cpu"]


def build_evaluator(
    model,
    backend: str = "generic",
    device: str = "auto",
    weight_path: str = "",
    cfg: Any = None,
    gpus: Any = None,
    verbose: bool = True,
):
    """Return ``(evaluator, label)``.

    ``evaluator(obs)`` returns ``(policy_logits, value)`` numpy arrays.
    """
    backend = normalize_backend(backend)
    board_size = getattr(getattr(cfg, "model", None), "board_size", 15) or 15
    in_planes = getattr(getattr(cfg, "model", None), "in_planes", 7) or 7

    if backend == "cpu":
        from .onnx_eval import build_cpu_evaluator

        ev = build_cpu_evaluator(model, board_size, in_planes,
                                 cache_dir=os.path.join(ROOT, "runs", "onnx"),
                                 weight_path=weight_path, verbose=verbose)
        return ev, ev.stats()

    if backend == "cuda":
        devices = _torch_devices("cuda", device or "auto", gpus)
        ev = TorchEvaluator(model, devices)
        return ev, f"torch:{ev.stats()}"

    # generic: vendor-agnostic GPU first, then CPU
    # 1) ONNX Runtime GPU execution provider (CUDA / ROCm / DirectML / OpenVINO EP)
    try:
        from .onnx_eval import build_gpu_evaluator

        ev = build_gpu_evaluator(model, board_size, in_planes,
                                 cache_dir=os.path.join(ROOT, "runs", "onnx"),
                                 weight_path=weight_path, gpus=gpus, verbose=verbose)
        if ev is not None:
            return ev, ev.stats()
    except Exception as exc:  # noqa: BLE001
        print(f"[engine] onnx GPU backend unavailable: {exc!r}", file=sys.stderr)

    # 2) native OpenVINO GPU (Intel iGPU / Arc, via OpenCL)
    try:
        import openvino  # noqa: F401

        from .onnx_eval import ensure_onnx
        from .ov_eval import build_ov_evaluator

        path = ensure_onnx(model, board_size, in_planes,
                           cache_dir=os.path.join(ROOT, "runs", "onnx"),
                           weight_path=weight_path)
        ev = build_ov_evaluator(path, devices=("GPU",), ratio=0, verbose=verbose)
        if ev is not None:
            return ev, f"openvino:{ev.stats()}"
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"[engine] OpenVINO GPU backend unavailable: {exc!r}", file=sys.stderr)

    # 3) PyTorch CUDA / ROCm if available
    try:
        import torch

        if torch.cuda.is_available():
            devices = _torch_devices("cuda", "auto", gpus)
            ev = TorchEvaluator(model, devices)
            return ev, f"torch:{ev.stats()}"
    except Exception as exc:  # noqa: BLE001
        print(f"[engine] torch GPU backend unavailable: {exc!r}", file=sys.stderr)

    # 4) ONNX Runtime CPU
    from .onnx_eval import build_cpu_evaluator

    ev = build_cpu_evaluator(model, board_size, in_planes,
                             cache_dir=os.path.join(ROOT, "runs", "onnx"),
                             weight_path=weight_path, verbose=verbose)
    return ev, ev.stats()
