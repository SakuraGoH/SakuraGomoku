"""网络架构注册表：把"层怎么堆"从训练配置里独立出来。

架构写在独立的 TOML 文件里（默认 ``configs/arch.toml``），TOML 原生支持注释，
可以自由组合残差块类型、数量、瓶颈压缩比、GAP 池化位置、通道数等。

    from gomoku.arch import load_arch, BLOCK_REGISTRY, describe_registry
    spec = load_arch("configs/arch.toml")
    print(describe_registry())   # 打印可选的块类型和参数含义

注册表结构：

.. code-block:: python

    BLOCK_REGISTRY["bottleneck"] = {
        "cls": BottleneckBlock,
        "doc": "……",
        "params": {"ratio": "……", "bottleneck": "……"},
    }
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .blocks import (AxialBlock, BasicBlock, BottleneckBlock, ConvBlock,
                     ConvNeXtBlock, NestedBottleneckBlock)

# ---------------------------------------------------------------------------
# 残差块注册表：新增块类型时在这里登记（并实现 __init__(in_ch, out_ch, dropout, gpool, **kw)）
# ---------------------------------------------------------------------------
BLOCK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "bottleneck": {
        "cls": BottleneckBlock,
        "doc": "嵌套瓶颈残差块：1x1(in→b) → 3x3(b→b) → 1x1(b→out)，BN+SiLU，瓶颈在块内部",
        "params": {
            "ratio": "压缩比，瓶颈宽度 b = channels / ratio（默认 2.0）",
            "bottleneck": "直接指定瓶颈宽度（写了就忽略 ratio，适合精确控制 b）",
        },
    },
    "nested": {
        "cls": NestedBottleneckBlock,
        "doc": "KataGo 风格嵌套瓶颈块（NBT）：1x1(C→C/2) → 两组各两层 3x3 残差 → 1x1(C/2→C)，外层再残差",
        "params": {
            "ratio": "压缩比，瓶颈宽度 b = channels / ratio（默认 2.0，即 C/2）",
            "bottleneck": "直接指定瓶颈宽度（写了就忽略 ratio）",
        },
    },
    "basic": {
        "cls": BasicBlock,
        "doc": "ResNet 基础块：3x3 → 3x3，无瓶颈",
        "params": {},
    },
    "convnext": {
        "cls": ConvNeXtBlock,
        "doc": "ConvNeXt 块：BN → 7x7 depthwise → 1x1 升维 → SiLU → 1x1 降维",
        "params": {
            "ratio": "MLP 升维比例（默认 2，原版 4 太贵）",
            "kernel": "depthwise 卷积核大小（默认 7）",
        },
    },
    "axial": {
        "cls": AxialBlock,
        "doc": "轴向注意力块：行 attention + 列 attention + MLP，两跳覆盖全盘",
        "params": {
            "heads": "注意力头数（默认 8）",
            "ratio": "MLP 升维比例（默认 2）",
        },
    },
    "conv": {
        "cls": ConvBlock,
        "doc": "单层卷积块：BN → SiLU → 3x3/1x1，适合轻量或降维段",
        "params": {"kernel": "卷积核大小，3（默认）或 1"},
    },
}

# 所有块都支持的公共键
_COMMON_KEYS = {"type", "channels", "repeat", "dropout", "gpool"}
_TOP_KEYS = {"board_size", "in_planes", "dropout", "deep_value_layer", "stem", "blocks",
             "policy_head", "value_head"}


class ArchError(ValueError):
    """架构文件格式错误。"""


@dataclass
class ArchSpec:
    """解析后的架构描述（可 JSON 序列化，权重里会一并保存以保证可复现）。"""

    board_size: int = 15
    in_planes: int = 6
    dropout: float = 0.1
    deep_value_layer: int = 4
    stem: Dict[str, Any] = field(default_factory=dict)
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    policy_head: Dict[str, Any] = field(default_factory=dict)
    value_head: Dict[str, Any] = field(default_factory=dict)
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "board_size": self.board_size,
            "in_planes": self.in_planes,
            "dropout": self.dropout,
            "deep_value_layer": self.deep_value_layer,
            "stem": dict(self.stem),
            "blocks": [dict(b) for b in self.blocks],
            "policy_head": dict(self.policy_head),
            "value_head": dict(self.value_head),
            "source": self.source,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ArchSpec":        return ArchSpec(
            board_size=int(d.get("board_size", 15)),
            in_planes=int(d.get("in_planes", 6)),
            dropout=float(d.get("dropout", 0.1)),
            deep_value_layer=int(d.get("deep_value_layer", 4)),
            stem=dict(d.get("stem") or {}),
            blocks=[dict(b) for b in (d.get("blocks") or [])],
            policy_head=dict(d.get("policy_head") or {}),
            value_head=dict(d.get("value_head") or {}),
            source=str(d.get("source", "")),
        )


def describe_registry() -> str:
    """生成注册表说明（块类型 + 参数含义），也用于写进架构文件的注释。"""
    lines = []
    for name, info in BLOCK_REGISTRY.items():
        lines.append(f"* {name}: {info['doc']}")
        for key, doc in info["params"].items():
            lines.append(f"    - {key}: {doc}")
    return "\n".join(lines)


def _check_keys(section: str, data: Dict[str, Any], allowed: set) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ArchError(
            f"{section} 里有未知参数 {sorted(unknown)}；可用参数：{sorted(allowed)}"
        )


def _normalize_block(raw: Dict[str, Any], index: int, prev_ch: int, default_dropout: float):
    if "type" not in raw:
        raise ArchError(f"第 {index} 个 [[blocks]] 缺少 type 字段")
    btype = str(raw["type"])
    if btype not in BLOCK_REGISTRY:
        raise ArchError(
            f"第 {index} 个块 type={btype!r} 未注册；可用类型：{sorted(BLOCK_REGISTRY)}"
        )
    allowed = _COMMON_KEYS | set(BLOCK_REGISTRY[btype]["params"])
    _check_keys(f"第 {index} 个块({btype})", raw, allowed)
    out = dict(raw)
    out["channels"] = int(raw.get("channels", prev_ch))
    out["dropout"] = float(raw.get("dropout", default_dropout))
    out["gpool"] = bool(raw.get("gpool", False))
    out.setdefault("ratio", 2.0)
    return out


def parse_arch(data: Dict[str, Any], source: str = "<dict>") -> ArchSpec:
    """把 TOML 解析出的字典规范化成 ArchSpec。"""
    _check_keys("根配置", data, _TOP_KEYS)
    dropout = float(data.get("dropout", 0.1))
    stem = dict(data.get("stem") or {"channels": 128, "kernel": 3})
    if "channels" not in stem:
        raise ArchError("缺少 [stem].channels")
    stem_ch = int(stem["channels"])

    raw_blocks = data.get("blocks") or []
    if not raw_blocks:
        raise ArchError("至少要有一个 [[blocks]]")

    blocks: List[Dict[str, Any]] = []
    prev_ch = stem_ch
    for raw in raw_blocks:
        repeat = int(raw.get("repeat", 1))
        if repeat <= 0:
            raise ArchError("repeat 必须为正")
        base = {k: v for k, v in raw.items() if k != "repeat"}
        for _ in range(repeat):
            nb = _normalize_block(base, len(blocks) + 1, prev_ch, dropout)
            prev_ch = nb["channels"]
            blocks.append(nb)

    deep = int(data.get("deep_value_layer", 4))
    if not 1 <= deep <= len(blocks):
        raise ArchError(
            f"deep_value_layer={deep} 超出范围：当前共 {len(blocks)} 个块（1..{len(blocks)}）"
        )

    return ArchSpec(
        board_size=int(data.get("board_size", 15)),
        in_planes=int(data.get("in_planes", 6)),
        dropout=dropout,
        deep_value_layer=deep,
        stem=stem,
        blocks=blocks,
        policy_head=dict(data.get("policy_head") or {"channels": 2}),
        value_head=dict(data.get("value_head") or {"channels": 1, "hidden": 128}),
        source=source,
    )


def load_arch(path: str | Path) -> ArchSpec:
    """从 TOML 文件读取架构；``arch.toml`` 里的注释会被完整保留在文件里。"""
    import tomllib

    p = Path(path)
    if not p.is_file():
        raise ArchError(f"架构文件不存在：{p}")
    with open(p, "rb") as f:
        data = tomllib.load(f)
    return parse_arch(data, source=str(p))


def build_block(spec: Dict[str, Any], in_ch: int):
    """按一行 block 配置构造对应的 nn.Module。"""
    cls = BLOCK_REGISTRY[spec["type"]]["cls"]
    kwargs = {k: v for k, v in spec.items() if k not in ("type", "channels", "repeat")}
    return cls(in_ch, int(spec["channels"]), **kwargs)


def block_param_count(spec: Dict[str, Any], in_ch: int) -> int:
    return sum(p.numel() for p in build_block(spec, in_ch).parameters())

def infer_arch_from_state_dict(sd, board_size: int = 15,
                               deep_value_layer: int = 4) -> "ArchSpec":
    """从 state_dict 反推架构，让加载器不依赖某个特定架构文件。

    支持本仓库的残差块（bottleneck / nested / basic / conv / convnext / axial）与四个价值头；
    无法推断的超参（dropout / deep_value_layer）取默认值。
    """
    import re as _re

    def _shape(key):
        return tuple(sd[key].shape) if key in sd else None

    stem_key = "stem_conv.weight"
    if stem_key not in sd:
        raise ArchError("state_dict 里找不到 stem_conv.weight，无法推断架构")
    in_planes, stem_ch, k = _shape(stem_key)[1], _shape(stem_key)[0], _shape(stem_key)[2]
    stem = {"channels": int(stem_ch), "kernel": int(k)}

    idx = sorted({int(m.group(1)) for m in
                  (_re.match(r"blocks\.(\d+)\.", key) for key in sd) if m})
    blocks = []
    ch = int(stem_ch)
    for i in idx:
        pre = f"blocks.{i}."
        has_c3 = pre + "conv3.weight" in sd
        has_gpool = (pre + "gpool.conv.weight") in sd
        has_dw = pre + "dw.weight" in sd
        has_qkv = pre + "qkv.weight" in sd
        if has_qkv:  # axial 注意力块
            qkv = _shape(pre + "qkv.weight")      # (3*out, in, 1, 1)
            out = int(qkv[0]) // 3
            pw1 = _shape(pre + "pw1.weight")      # (hid, out, 1, 1)
            hid = int(pw1[0]) if pw1 else out * 2
            blk = {"type": "axial", "channels": out,
                   "ratio": round(hid / max(out, 1), 4)}
        elif has_dw:  # ConvNeXt 块
            bn = _shape(pre + "bn.weight")
            dw = _shape(pre + "dw.weight")        # (C, 1, k, k)
            out = int(bn[0]) if bn else int(dw[0])
            pw1 = _shape(pre + "pw1.weight")      # (hid, out, 1, 1)
            hid = int(pw1[0]) if pw1 else out * 2
            blk = {"type": "convnext", "channels": out,
                   "ratio": round(hid / max(out, 1), 4),
                   "kernel": int(dw[2]) if dw else 7}
        elif pre + "conv4.weight" in sd and pre + "conv6.weight" in sd:  # nested bottleneck
            c2 = _shape(pre + "conv2.weight")     # (b, b, 3, 3)
            c6 = _shape(pre + "conv6.weight")     # (out, b, 1, 1)
            b = int(c2[0])
            out = int(c6[0])
            blk = {"type": "nested", "channels": out, "bottleneck": b,
                   "ratio": round(out / max(b, 1), 4)}
        elif has_c3:  # bottleneck
            c1 = _shape(pre + "conv1.weight")     # (b, in, 1, 1)
            c2 = _shape(pre + "conv2.weight")     # (b, b, k, k)
            c3 = _shape(pre + "conv3.weight")     # (out, b, 1, 1)
            b = int(c2[0])
            out = int(c3[0])
            blk = {"type": "bottleneck", "channels": out, "bottleneck": b,
                   "ratio": round(out / max(b, 1), 4)}
        elif pre + "conv2.weight" in sd and _shape(pre + "conv2.weight")[2] == 3:
            c2 = _shape(pre + "conv2.weight")
            out = int(c2[0])
            blk = {"type": "basic", "channels": out}
        else:
            c1 = _shape(pre + "conv1.weight")
            out = int(c1[0])
            blk = {"type": "conv", "channels": out, "kernel": int(c1[2])}
        if has_gpool:
            blk["gpool"] = True
        blocks.append(blk)
        ch = int(blk["channels"])

    ph = _shape("policy_head.conv.weight")
    policy_head = {"channels": int(ph[0]) if ph else 2}
    vh = _shape("value_head.fc.weight")
    value_head = {"channels": 1, "hidden": int(vh[0]) if vh else 128}

    return ArchSpec(
        board_size=int(board_size), in_planes=int(in_planes), dropout=0.1,
        deep_value_layer=int(deep_value_layer), stem=stem, blocks=blocks,
        policy_head=policy_head, value_head=value_head, source="inferred",
    )
