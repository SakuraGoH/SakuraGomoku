"""ONNX Runtime backends.

Two backends use this module:

* ``generic`` -- auto-select an ONNX Runtime GPU execution provider across vendors
  (NVIDIA CUDA, AMD ROCm, Windows DirectML, Intel OpenVINO EP); when several GPUs
  are available and ``--gpus`` lists more than one, one ONNX session is created per
  GPU and batches are split across them. Falls back to ONNX Runtime CPU.
* ``cpu`` -- ONNX Runtime CPU (AVX2) only.

TensorRT is intentionally not used.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# Providers we are willing to use for GPU inference, in priority order.
# TensorrtExecutionProvider is intentionally excluded.
GPU_PROVIDERS = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "OpenVINOExecutionProvider",
)
PROVIDER_LABELS = {
    "CUDAExecutionProvider": "CUDA",
    "ROCMExecutionProvider": "ROCm",
    "DmlExecutionProvider": "DirectML",
    "OpenVINOExecutionProvider": "OpenVINO",
}


class _ExportWrapper(nn.Module):
    """Fix the network outputs to a tuple for ONNX export."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, obs):
        out = self.model(obs)
        return (
            out["policy"],
            out["value"],
            out["value_short"],
            out["margin"],
            out["value_deep"],
        )


def export_onnx(
    model: nn.Module,
    path: str,
    board_size: int = 15,
    in_planes: int = 7,
    opset: int = 17,
) -> str:
    """Export the network to ONNX with a dynamic batch dimension."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if os.path.isfile(path):
        return path
    was_training = model.training
    model.eval()
    dummy = torch.zeros(2, in_planes, board_size, board_size, dtype=torch.float32)
    orig_dev = next(model.parameters()).device
    wrapper = _ExportWrapper(model.cpu())
    wrapper.eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            path,
            input_names=["obs"],
            output_names=["policy", "value", "value_short", "margin", "value_deep"],
            dynamic_axes={"obs": {0: "n"}, "policy": {0: "n"}, "value": {0: "n"},
                          "value_short": {0: "n"}, "margin": {0: "n"}, "value_deep": {0: "n"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    model.to(orig_dev)
    if was_training:
        model.train()
    return path


def _model_tag(model: nn.Module, weight_path: str) -> str:
    spec = getattr(model, "spec", None)
    tag = "engine"
    try:
        if spec is not None:
            tag = f"engine_c{spec.stem.get('channels')}_b{len(spec.blocks)}"
    except Exception:  # noqa: BLE001
        pass
    if weight_path and os.path.isfile(weight_path):
        try:
            h = hashlib.md5()
            with open(weight_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            tag += f"_{h.hexdigest()[:10]}"
        except OSError:
            pass
    return tag


def ensure_onnx(
    model: nn.Module,
    board_size: int = 15,
    in_planes: int = 7,
    cache_dir: str = "runs/onnx",
    weight_path: str = "",
) -> str:
    """Export (or reuse) the ONNX file for this model/weight; return its path."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, _model_tag(model, weight_path) + ".onnx")
    export_onnx(model, path, board_size, in_planes)
    return path


def available_providers() -> List[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def parse_gpus(spec: Any, max_count: Optional[int] = None) -> Optional[List[int]]:
    """Parse a ``--gpus`` value.

    ``None`` / ``""`` means "not specified". ``"all"`` expands to 0..max_count-1.
    Otherwise a comma separated list of integer device ids is returned.
    """
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if not s:
        return None
    if s in ("all", "*"):
        return list(range(max(1, int(max_count or 1))))
    out: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out or None


def _session_options(threads: int = 1):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t = int(threads)
    if t > 0:
        so.intra_op_num_threads = t
        so.inter_op_num_threads = 1
    return so


class OnnxEvaluator:
    """One or more ONNX Runtime sessions; batches are split across sessions."""

    def __init__(
        self,
        onnx_path: str,
        specs: Sequence[Tuple[str, List[Tuple[str, Dict[str, Any]]]]],
        threads: int = 1,
        verbose: bool = True,
    ):
        import onnxruntime as ort

        self.path = onnx_path
        self.sessions: List[Any] = []
        self.labels: List[str] = []
        for label, providers in specs:
            try:
                sess = ort.InferenceSession(
                    onnx_path, sess_options=_session_options(threads), providers=providers)
                self.sessions.append(sess)
                self.labels.append(label)
                if verbose:
                    print(f"[onnx] {label} session ready: {sess.get_providers()}")
            except Exception as exc:  # noqa: BLE001
                if verbose:
                    print(f"[onnx] {label} session failed: {exc!r}")
        if not self.sessions:
            raise RuntimeError("no ONNX Runtime session could be created")
        self.input_name = self.sessions[0].get_inputs()[0].name

    def _run(self, idx: int, obs: np.ndarray):
        x = np.ascontiguousarray(obs.astype(np.float32, copy=False))
        out = self.sessions[idx].run(None, {self.input_name: x})
        return out[0], out[1]

    def __call__(self, obs: np.ndarray, which: Optional[Any] = None):
        n = int(obs.shape[0])
        ns = len(self.sessions)
        if ns == 1 or n <= 1:
            return self._run(0, obs)
        idx = np.array_split(np.arange(n), ns)
        active = [(i, idx[i]) for i in range(ns) if len(idx[i]) > 0]
        results: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * ns
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            futs = {pool.submit(self._run, i, obs[part]): i for i, part in active}
            for fut, i in futs.items():
                results[i] = fut.result()
        pols = [results[i][0] for i in range(ns) if results[i] is not None]
        vals = [results[i][1] for i in range(ns) if results[i] is not None]
        return np.concatenate(pols, axis=0), np.concatenate(vals, axis=0)

    def stats(self) -> str:
        return ",".join(self.labels)


def _provider_specs(provider: str, ids: List[int]) -> List[Tuple[str, List[Tuple[str, Dict[str, Any]]]]]:
    specs: List[Tuple[str, List[Tuple[str, Dict[str, Any]]]]] = []
    name = PROVIDER_LABELS.get(provider, provider.replace("ExecutionProvider", ""))
    for i in ids:
        if provider == "OpenVINOExecutionProvider":
            # OpenVINO EP accepts e.g. "GPU" or "GPU.0"; use the plain device for one id.
            dev = "GPU" if len(ids) == 1 else f"GPU.{i}"
            opts: Dict[str, Any] = {"device_type": dev}
            label = f"onnx:{name}:{dev}"
        else:
            opts = {"device_id": int(i)}
            label = f"onnx:{name}:{i}"
        specs.append((label, [(provider, opts), ("CPUExecutionProvider", {})]))
    return specs


def _gpu_ids_for(provider: str, gpus: Any) -> List[int]:
    if provider in ("CUDAExecutionProvider", "ROCMExecutionProvider"):
        max_n = 0
        try:
            max_n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            max_n = 0
        ids = parse_gpus(gpus, max_n or 1)
        return ids or [0]
    # DirectML / OpenVINO: device count is not exposed portably; default to one GPU.
    ids = parse_gpus(gpus, 1)
    return ids or [0]


def build_gpu_evaluator(
    model: nn.Module,
    board_size: int = 15,
    in_planes: int = 7,
    cache_dir: str = "runs/onnx",
    weight_path: str = "",
    gpus: Any = None,
    verbose: bool = True,
) -> Optional[OnnxEvaluator]:
    """Build an ONNX Runtime evaluator using the first working GPU provider."""
    provs = available_providers()
    if not provs:
        return None
    path = ensure_onnx(model, board_size, in_planes, cache_dir, weight_path)
    for provider in GPU_PROVIDERS:
        if provider not in provs:
            continue
        ids = _gpu_ids_for(provider, gpus)
        try:
            ev = OnnxEvaluator(path, _provider_specs(provider, ids), threads=1, verbose=verbose)
            return ev
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[onnx] {PROVIDER_LABELS.get(provider, provider)} unavailable: {exc!r}")
    return None


def build_cpu_evaluator(
    model: nn.Module,
    board_size: int = 15,
    in_planes: int = 7,
    cache_dir: str = "runs/onnx",
    weight_path: str = "",
    verbose: bool = True,
) -> OnnxEvaluator:
    """ONNX Runtime CPU (AVX2) evaluator."""
    threads = int(os.environ.get("SAKURA_ORT_THREADS", "1") or 1)
    path = ensure_onnx(model, board_size, in_planes, cache_dir, weight_path)
    return OnnxEvaluator(path, [("onnx:cpu", [("CPUExecutionProvider", {})])],
                         threads=threads, verbose=verbose)
