"""Evaluator factory for the three supported inference backends.

    cuda     PyTorch on a CUDA GPU (requires torch.cuda)
    cpu      ONNX Runtime CPU (AVX2)
    generic  PyTorch on the automatically chosen device (CUDA if available, else CPU)

Legacy names ``torch`` / ``onnx`` are accepted as aliases.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ALIASES = {
    "cuda": "cuda",
    "cpu": "cpu",
    "generic": "generic",
    "torch": "generic",
    "onnx": "cpu",
}


def normalize_backend(backend: Optional[str]) -> str:
    b = (backend or "generic").strip().lower()
    if b not in _ALIASES:
        raise ValueError(f"unknown backend {backend!r}; expected one of: cuda, cpu, generic")
    return _ALIASES[b]


class TorchEvaluator:
    """PyTorch evaluator (used by the cuda and generic backends)."""

    def __init__(self, model, device: str):
        import torch

        self.torch = torch
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, obs: np.ndarray, which: Optional[Any] = None):
        with self.torch.no_grad():
            t = self.torch.from_numpy(np.ascontiguousarray(obs)).to(self.device)
            out = self.model(t)
            return out["policy"].float().cpu().numpy(), out["value"].float().cpu().numpy()

    def stats(self) -> str:
        return self.device


def _resolve_torch_device(backend: str, device: str) -> Tuple[str, str]:
    import torch

    cuda = bool(torch.cuda.is_available())
    if backend == "cuda":
        if not cuda:
            raise RuntimeError("backend=cuda requires a CUDA GPU (torch.cuda is not available)")
        dev = "cuda" if not device or device == "auto" else device
        if dev.startswith("cuda") and not cuda:
            raise RuntimeError("CUDA device requested but torch.cuda is not available")
        return dev, f"torch:{dev}"
    # generic
    if device and device != "auto":
        dev = device
        if dev.startswith("cuda") and not cuda:
            dev = "cpu"
    else:
        dev = "cuda" if cuda else "cpu"
    return dev, f"torch:{dev}"


def build_evaluator(model, backend: str = "generic", device: str = "auto",
                    weight_path: str = "", cfg: Any = None):
    """Return ``(evaluator, label)``.

    ``evaluator(obs)`` returns ``(policy_logits, value)`` numpy arrays.
    """
    backend = normalize_backend(backend)
    if backend == "cpu":
        from .onnx_eval import build_cpu_evaluator

        board_size = getattr(getattr(cfg, "model", None), "board_size", 15) or 15
        in_planes = getattr(getattr(cfg, "model", None), "in_planes", 7) or 7
        ev = build_cpu_evaluator(
            model, board_size, in_planes,
            cache_dir=os.path.join(ROOT, "runs", "onnx"),
            weight_path=weight_path,
        )
        print(f"[engine] cpu backend ready: {ev.stats()}", file=sys.stderr)
        return ev, f"cpu-avx2:{ev.stats()}"

    dev, label = _resolve_torch_device(backend, device or "auto")
    ev = TorchEvaluator(model, dev)
    return ev, label
