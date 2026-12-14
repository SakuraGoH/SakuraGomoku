"""ONNX Runtime CPU (AVX2) backend.

Used by ``--backend cpu``. The PyTorch model is exported once to ONNX and then
served by ONNX Runtime's CPU execution provider, which is considerably faster
than PyTorch CPU for the small-graph, batched inference used by MCTS.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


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


class OnnxCpuEvaluator:
    """Single-session ONNX Runtime CPU evaluator."""

    def __init__(self, onnx_path: str, threads: Optional[int] = None, verbose: bool = True):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t = int(threads if threads is not None else os.environ.get("SAKURA_ORT_THREADS", "0") or 0)
        if t > 0:
            so.intra_op_num_threads = t
        self.path = onnx_path
        self.session = ort.InferenceSession(
            onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        if verbose:
            print(f"[onnx] CPU session ready: {self.session.get_providers()}")

    def __call__(self, obs: np.ndarray, which: Optional[Any] = None):
        x = np.ascontiguousarray(obs.astype(np.float32, copy=False))
        out = self.session.run(None, {self.input_name: x})
        return out[0], out[1]

    def stats(self) -> str:
        return "CPU"


def build_cpu_evaluator(
    model: nn.Module,
    board_size: int = 15,
    in_planes: int = 7,
    cache_dir: str = "runs/onnx",
    weight_path: str = "",
    verbose: bool = True,
) -> OnnxCpuEvaluator:
    """Export the model (cached by architecture + weight hash) and build a CPU evaluator."""
    spec = getattr(model, "spec", None)
    tag = "cpu"
    try:
        if spec is not None:
            tag = f"cpu_c{spec.stem.get('channels')}_b{len(spec.blocks)}"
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
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{tag}.onnx")
    export_onnx(model, path, board_size, in_planes)
    return OnnxCpuEvaluator(path, verbose=verbose)
