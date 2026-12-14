"""双规则（无禁手 / 有禁手）共用一个权重文件的基础设施。

一个权重文件里放两套参数：

    {"model": <free 的 state_dict>,          # 兼容旧读取方
     "models": {"free": {...}, "renju": {...}},
     "model_cfg": ..., "arch_spec": ..., "iteration": ..., "tag": ...}

``DualModel`` 持有两个独立的网络实例，参数互不干扰；
``DualTrainer`` 让两套参数各自只吃自己规则的数据。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn as nn

RULES = ("free", "renju")


class DualModel(nn.Module):
    """两套参数打包在一起：models["free"] / models["renju"]。"""

    def __init__(self, build, spec=None):
        super().__init__()
        self.models = nn.ModuleDict({r: build() for r in RULES})
        self.spec = spec

    # ------------------------------------------------------------------
    def state_dicts(self) -> Dict[str, Dict[str, torch.Tensor]]:
        return {r: m.state_dict() for r, m in self.models.items()}

    def load_state_dicts(self, sd: Dict[str, Dict[str, torch.Tensor]], strict: bool = True):
        for r in RULES:
            if r in sd:
                self.models[r].load_state_dict(sd[r], strict=strict)

    def get(self, rule: str) -> nn.Module:
        return self.models[rule if rule in self.models else "free"]

    def param_count(self) -> Dict[str, int]:
        return {r: int(sum(p.numel() for p in m.parameters() if p.requires_grad))
                for r, m in self.models.items()}

    def extra_repr(self) -> str:
        return "dual(" + ", ".join(f"{r}:{self.param_count()[r]:,}" for r in RULES) + ")"


def split_games(games: Iterable[Any]) -> Dict[str, List[Any]]:
    """按规则拆分对局（缺省 rule 视为 free）。"""
    out: Dict[str, List[Any]] = {r: [] for r in RULES}
    for g in games:
        rule = str(getattr(g, "rule", "free") or "free")
        out[rule if rule in out else "free"].append(g)
    return out


class DualTrainer:
    """把两个 AlphaZeroTrainer 组合起来：各自训练、各自保存。"""

    def __init__(self, trainers: Dict[str, Any]):
        self.trainers = trainers

    @property
    def global_step(self) -> int:
        return max((t.global_step for t in self.trainers.values()), default=0)

    def state_dicts(self) -> Dict[str, Any]:
        return {r: t.state_dict() for r, t in self.trainers.items()}

    def save_checkpoint(self, path: str, iteration: int, extra: Optional[Dict[str, Any]] = None):
        payload = {
            "format_version": 2,
            "dual": True,
            "models": {},
            "optimizers": {},
            "cfg": None,
            "total_steps": None,
            "global_step": self.global_step,
            "iteration": int(iteration),
        }
        for r, t in self.trainers.items():
            st = t.state_dict()
            payload["models"][r] = st["model"]
            payload["optimizers"][r] = st["optimizer"]
            if payload["cfg"] is None:
                payload["cfg"] = st["cfg"]
                payload["total_steps"] = st["total_steps"]
        # 兼容单模型读取方：model = free
        payload["model"] = payload["models"].get("free", {})
        if extra:
            for k, v in extra.items():
                if k not in payload:
                    payload[k] = v
        abs_path = os.path.abspath(path)
        # 覆盖前先备份旧格式（单模型）检查点，避免以后想回退时没得用
        if os.path.exists(abs_path):
            try:
                old = torch.load(abs_path, map_location="cpu", weights_only=False)
                if isinstance(old, dict) and not old.get("dual"):
                    backup = abs_path + ".v1bak"
                    if not os.path.exists(backup):
                        import shutil

                        shutil.copy2(abs_path, backup)
            except Exception:  # noqa: BLE001
                pass
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(payload, abs_path)
        return abs_path

    def load_checkpoint(self, path: str, restore_cfg: bool = False) -> Dict[str, Any]:
        state = torch.load(path, map_location="cpu", weights_only=False)
        out = {}
        per_rule_models = state.get("models") or {}
        for r, t in self.trainers.items():
            has_model = r in per_rule_models or (r == "free" and "model" in state)
            if not has_model:
                # 这条规则在检查点里不存在（例如第一次启用有禁手）：
                # 保持随机初始化，步数从 0 开始，别继承另一条规则的模型/优化器/进度
                out[r] = {"global_step": 0, "fresh": True}
                continue
            sd = dict(state)
            sd["model"] = per_rule_models.get(r, state.get("model"))
            opt = (state.get("optimizers") or {}).get(r)
            if opt is not None:
                sd["optimizer"] = opt
            elif r != "free":
                sd.pop("optimizer", None)  # 旧格式没有分规则优化器
            t.load_state_dict(sd, restore_cfg=restore_cfg)
            out[r] = {"global_step": t.global_step, "fresh": False}
        meta = {k: v for k, v in state.items() if k not in ("model", "models", "optimizers", "optimizer")}
        meta["global_step"] = self.global_step
        meta["per_rule"] = out
        return meta
