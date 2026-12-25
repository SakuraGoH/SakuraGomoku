"""权重命名：sakura-b<块数>c<通道>-<架构>-s<累计步数>-d<累计数据量>。

例：
    sakura-b8c256-cna-s123456-d123456789.pt

- blocks / channels  → 架构里的块数与主干通道数
- arch tag           → 块类型缩写（cnn / cna / cnax ...）
- s                  → 累计优化步数（global_step）
- d                  → 累计训练样本数（steps × batch_size）
"""
from __future__ import annotations

from typing import Any, Dict, Optional

ARCH_TAGS = {
    "nested": "nbt",
    "convnext": "cn",
    "axial": "ax",
    "bottleneck": "b",
    "basic": "r",
    "conv": "c",
}


def arch_tag(spec: Any) -> str:
    """把架构里的块类型压成短标签：cnn（纯卷积）/ cna（ConvNeXt+Axial）/ 其他按序拼接。"""
    types = [str(blk.get("type", "")) for blk in (getattr(spec, "blocks", []) or [])]
    present = set(types)
    if not present:
        return "cnn"
    if present <= {"bottleneck", "basic", "conv"}:
        return "cnn"
    if present <= {"convnext", "axial"}:
        return "cna"
    order = []
    for t in types:
        code = ARCH_TAGS.get(t, "x")
        if code not in order:
            order.append(code)
    return "".join(order)[:12]


def stem_channels(spec: Any) -> int:
    try:
        return int(spec.stem.get("channels"))
    except Exception:  # noqa: BLE001
        return 0


def weight_name(spec: Any, steps: int, samples: int, project: str = "sakura") -> str:
    """生成标准权重名（不含 .pt）。"""
    blocks = len(getattr(spec, "blocks", []) or [])
    chans = stem_channels(spec)
    return (f"{project}-b{blocks}c{chans}-{arch_tag(spec)}"
            f"-s{max(0, int(steps))}-d{max(0, int(samples))}")
