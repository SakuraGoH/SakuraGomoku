"""权重仓库：models（当前最强，不覆写）/ test（待 gate）/ rejected（被拒）。

目录约定::

    <run>/models/gen_0000_i0000.pt      当前最强权重，自对弈使用；每次晋升新增一个文件
    <run>/models/LATEST.json            指针（文件名 + generation + iteration）
    <run>/test/test_i0042_s0123.pt      训练完成、等待 gate 的权重
    <run>/rejected/...                  gate 未通过，原样移入
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import torch

from .naming import weight_name


def _model_spec(model) -> Any:
    """取模型（或 DualModel 的子模型）的 ArchSpec。"""
    spec = getattr(model, "spec", None)
    if spec is not None:
        return spec
    sub = getattr(model, "models", None)
    if sub is not None:
        try:
            return getattr(next(iter(sub.values())), "spec", None)
        except Exception:  # noqa: BLE001
            return None
    return None


def param_table(model) -> str:
    """逐张量列出名字 / 形状 / 参数量，并给出总计。"""
    lines: List[str] = []
    lines.append(f"{'parameter':<46}{'shape':<20}{'numel':>12}")
    lines.append("-" * 78)
    total = 0
    trainable = 0
    for name, p in model.named_parameters():
        numel = int(p.numel())
        total += numel
        if p.requires_grad:
            trainable += numel
        shape = "(" + ", ".join(str(s) for s in p.shape) + ")"
        lines.append(f"{name:<46}{shape:<20}{numel:>12,}")
    lines.append("-" * 78)
    lines.append(f"{'TOTAL':<46}{'':<20}{total:>12,}")
    lines.append(f"{'TRAINABLE':<46}{'':<20}{trainable:>12,}")
    return "\n".join(lines)


def component_summary(model) -> List[str]:
    """按顶层组件（embed / blocks / heads / norms）汇总参数量。"""
    buckets: Dict[str, int] = {}
    for name, p in model.named_parameters():
        head = name.split(".")[0]
        if head == "blocks":
            parts = name.split(".")
            head = f"blocks.{parts[1]}" if len(parts) > 2 else "blocks"
        buckets[head] = buckets.get(head, 0) + int(p.numel())
    out = [f"  {k:<24}{v:>12,}" for k, v in buckets.items()]
    out.append(f"  {'TOTAL':<24}{sum(buckets.values()):>12,}")
    return out


class WeightStore:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.models_dir = os.path.join(self.root, "models")
        self.test_dir = os.path.join(self.root, "test")
        self.rejected_dir = os.path.join(self.root, "rejected")
        for d in (self.models_dir, self.test_dir, self.rejected_dir):
            os.makedirs(d, exist_ok=True)
        self.latest_json = os.path.join(self.models_dir, "LATEST.json")

    # ------------------------------------------------------------------ 状态
    def _read_latest(self) -> Dict[str, Any]:
        if os.path.exists(self.latest_json):
            with open(self.latest_json, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def current_path(self) -> Optional[str]:
        meta = self._read_latest()
        name = meta.get("file")
        if name and os.path.exists(os.path.join(self.models_dir, name)):
            return os.path.join(self.models_dir, name)
        gens = sorted(f for f in os.listdir(self.models_dir) if f.endswith(".pt"))
        return os.path.join(self.models_dir, gens[-1]) if gens else None

    def generation(self) -> int:
        meta = self._read_latest()
        if "generation" in meta:
            return int(meta["generation"])
        gens = [f for f in os.listdir(self.models_dir) if f.startswith("gen_") and f.endswith(".pt")]
        return max((int(f.split("_")[1]) for f in gens), default=-1)

    def per_rule(self) -> Dict[str, Dict[str, Any]]:
        """每条规则当前 best 来自哪个文件/哪一代（各自独立晋升时会不同）。"""
        meta = self._read_latest()
        pr = meta.get("per_rule") or {}
        if pr:
            return pr
        name = os.path.basename(self.current_path() or "")
        gen = self.generation()
        return {r: {"file": name, "generation": gen} for r in ("free", "renju")}

    def describe(self) -> str:
        cur = self.current_path()
        n_test = len(self.list_candidates())
        return (
            f"models={os.path.basename(cur) if cur else '(none)'} gen={self.generation()} "
            f"test={n_test} rejected={len(os.listdir(self.rejected_dir))}"
        )

    # ------------------------------------------------------------------ 读写
    @staticmethod
    def _payload(model, model_cfg, iteration: int, global_step: int, tag: str,
                 samples: int = 0) -> Dict[str, Any]:
        spec = _model_spec(model)
        payload = {
            "model": model.state_dict(),
            "model_cfg": asdict(model_cfg),
            # 把解析后的架构一并存下来：以后改 arch.toml 也不影响旧权重复现
            "arch_spec": spec.to_dict() if spec is not None else None,
            "iteration": int(iteration),
            "global_step": int(global_step),
            "samples": int(samples),
            "tag": tag,
            "created_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        }
        # 双规则：一个文件里放两套参数（model 保持 = free，兼容旧读取方）
        if hasattr(model, "state_dicts"):
            try:
                sds = model.state_dicts()
                payload["models"] = sds
                payload["model"] = sds.get("free", payload["model"])
            except Exception:  # noqa: BLE001
                pass
        return payload

    @staticmethod
    def read_arch_spec(path: str) -> Optional[Dict[str, Any]]:
        """读出权重里保存的架构（用于重建网络结构）。"""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # 旧版 torch
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            return None
        return payload.get("arch_spec")

    def save_random_init(self, model, model_cfg) -> str:
        spec = _model_spec(model)
        name = weight_name(spec, 0, 0) + ".pt" if spec is not None else "gen_0_i0.pt"
        path = os.path.join(self.models_dir, name)
        if os.path.exists(path):
            return path
        torch.save(self._payload(model, model_cfg, 0, 0, "random-init"), path)
        self._write_latest(os.path.basename(path), 0, 0)
        return path

    def export_test(self, model, model_cfg, iteration: int, global_step: int,
                    samples: int = 0) -> str:
        spec = _model_spec(model)
        name = (weight_name(spec, global_step, samples) + ".pt" if spec is not None
                else f"test_i{iteration:04d}_s{int(global_step):06d}.pt")
        path = os.path.join(self.test_dir, name)
        tmp = path + ".tmp"
        torch.save(self._payload(model, model_cfg, iteration, global_step, "test",
                                 samples=samples), tmp)
        os.replace(tmp, path)
        return path

    def list_candidates(self) -> List[str]:
        """test/ 下的候选权重，按修改时间从新到旧。"""
        files = [
            os.path.join(self.test_dir, f)
            for f in os.listdir(self.test_dir)
            if f.endswith(".pt") and not f.endswith(".tmp")
        ]
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return files

    def promote(self, candidate_path: str) -> str:
        """把通过 gate 的权重放入 models/（新增文件，不覆写）。"""
        gen = self.generation() + 1
        meta = torch.load(candidate_path, map_location="cpu", weights_only=False)
        iteration = int(meta.get("iteration", 0))
        spec = meta.get("arch_spec")
        if spec:
            from .arch import ArchSpec

            name = weight_name(ArchSpec.from_dict(spec),
                               int(meta.get("global_step", 0)),
                               int(meta.get("samples", 0))) + ".pt"
        else:
            name = f"gen_{gen}_i{iteration}.pt"
        dst = os.path.join(self.models_dir, name)
        shutil.move(candidate_path, dst)
        self._write_latest(os.path.basename(dst), gen, iteration)
        return dst

    def promote_rule(self, candidate_path: str, which: str = "free") -> str:
        """只晋升一条规则的参数，另一条规则沿用当前 best。

        这样同一个权重文件里的 free / renju 可以来自不同代次，各自独立晋升。
        """
        cand = torch.load(candidate_path, map_location="cpu", weights_only=False)
        cur_path = self.current_path()
        cur = (torch.load(cur_path, map_location="cpu", weights_only=False)
               if cur_path and os.path.exists(cur_path) else {})
        models: Dict[str, Any] = dict(cur.get("models") or {})
        if not models and "model" in cur:
            models["free"] = cur["model"]
        cand_models = dict(cand.get("models") or {})
        new_sd = cand_models.get(which)
        if new_sd is None and which == "free":
            new_sd = cand.get("model")
        if new_sd is None:
            raise ValueError(f"candidate weights do not contain parameters for '{which}'")
        models[which] = new_sd
        for r in ("free", "renju"):
            if r not in models:
                models[r] = cand_models.get(r) or models.get("free")
        gen = self.generation() + 1
        iteration = int(cand.get("iteration", 0))
        spec = cand.get("arch_spec")
        if spec:
            from .arch import ArchSpec

            base = weight_name(ArchSpec.from_dict(spec),
                               int(cand.get("global_step", 0)),
                               int(cand.get("samples", 0)))
            name = f"{base}.pt"
        else:
            name = f"gen_{gen}_i{iteration}.pt"
        dst = os.path.join(self.models_dir, name)
        payload = dict(cand)
        payload["models"] = models
        payload["model"] = models.get("free", {})
        payload["tag"] = f"promote-{which}"
        torch.save(payload, dst)
        meta = self._read_latest()
        per_rule = dict(meta.get("per_rule") or {})
        per_rule[which] = {"file": os.path.basename(dst), "generation": gen,
                           "iteration": iteration}
        self._write_latest(os.path.basename(dst), gen, iteration, per_rule=per_rule)
        if os.path.exists(candidate_path):
            os.remove(candidate_path)  # 候选已被消费
        return dst

    def reject(self, candidate_path: str) -> str:
        dst = os.path.join(self.rejected_dir, os.path.basename(candidate_path))
        if os.path.exists(dst):
            os.remove(dst)
        shutil.move(candidate_path, dst)
        return dst

    @staticmethod
    def load_weights_into(model, path: str, which: str = "free") -> bool:
        """把文件里某条规则的参数读进 model（不需要 WeightStore 实例）。"""
        if not path or not os.path.exists(path):
            return False
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "models" in ckpt:
            sd = (ckpt.get("models") or {}).get(which)
            if sd is not None:
                if hasattr(model, "load_state_dicts"):
                    model.load_state_dicts({which: sd})
                else:
                    model.load_state_dict(sd)
                return True
            if which != "free":
                return False
        if which != "free":
            # 旧格式（单模型）文件里只有无禁手参数，不能拿来当有禁手权重
            return False
        if hasattr(model, "load_state_dicts"):
            model.load_state_dicts({"free": ckpt["model"]})
        else:
            model.load_state_dict(ckpt["model"])
        return True

    def load_into(self, model, path: str, which: str = "free") -> bool:
        return self.load_weights_into(model, path, which)

    def _write_latest(self, name: str, generation: int, iteration: int,
                      per_rule: Optional[Dict[str, Any]] = None) -> None:
        tmp = self.latest_json + ".tmp"
        data = {"file": name, "generation": generation, "iteration": iteration}
        if per_rule is not None:
            data["per_rule"] = per_rule
        else:
            # 整份晋升：两条规则都指向这个文件
            data["per_rule"] = {r: {"file": name, "generation": generation,
                                   "iteration": iteration} for r in ("free", "renju")}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.latest_json)
