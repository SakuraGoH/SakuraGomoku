"""CNN + 残差网络，架构由 ``ArchSpec``（configs/arch.toml）完全描述。

网络由三部分组成，全部来自架构文件：

    stem   : 3x3 卷积 + BN + SiLU
    blocks : 按 [[blocks]] 顺序堆叠（块类型见 arch.BLOCK_REGISTRY）
    heads  : policy（1x1 -> BN -> SiLU -> FC）+ 4 个价值头（1x1 -> BN -> SiLU -> MLP -> tanh）

输出键与 Transformer 版一致：policy / value / value_short / margin / value_deep。
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .arch import ArchSpec, build_block


class _PolicyHead(nn.Module):
    def __init__(self, channels: int, n_cells: int, out_channels: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()
        self.fc = nn.Linear(out_channels * n_cells, n_cells)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn(self.conv(x)))
        return self.fc(h.flatten(1))


class _ValueHead(nn.Module):
    def __init__(self, channels: int, n_cells: int, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.act = nn.SiLU()
        self.fc1 = nn.Linear(n_cells, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn(self.conv(x))).flatten(1)
        h = self.drop(self.act(self.fc1(h)))
        return torch.tanh(self.fc2(h)).squeeze(-1)


class GomokuCNN(nn.Module):
    """按 ArchSpec 拼装的 CNN + 残差网络。"""

    def __init__(self, spec: ArchSpec):
        super().__init__()
        self.spec = spec
        self.board_size = int(spec.board_size)
        self.in_planes = int(spec.in_planes)
        self.n_cells = self.board_size * self.board_size
        self.dropout = float(spec.dropout)

        stem = spec.stem
        stem_ch = int(stem["channels"])
        kernel = int(stem.get("kernel", 3))
        self.stem_conv = nn.Conv2d(
            self.in_planes, stem_ch, kernel_size=kernel, padding=kernel // 2, bias=False
        )
        self.stem_bn = nn.BatchNorm2d(stem_ch)
        self.act = nn.SiLU()

        blocks = []
        channels = stem_ch
        for raw in spec.blocks:
            blocks.append(build_block(raw, channels))
            channels = int(raw["channels"])
        self.blocks = nn.ModuleList(blocks)
        self.channels = channels
        self.deep_value_layer = int(spec.deep_value_layer)
        self.trunk_bn = nn.BatchNorm2d(channels)
        self.deep_bn = nn.BatchNorm2d(channels)

        ph = spec.policy_head
        vh = spec.value_head
        self.policy_head = _PolicyHead(
            channels, self.n_cells, int(ph.get("channels", 2))
        )
        hidden = int(vh.get("hidden", 128))
        self.value_head = _ValueHead(channels, self.n_cells, hidden, self.dropout)
        self.short_value_head = _ValueHead(channels, self.n_cells, hidden, self.dropout)
        self.margin_head = _ValueHead(channels, self.n_cells, hidden, self.dropout)
        self.deep_value_head = _ValueHead(channels, self.n_cells, hidden, self.dropout)

    # ------------------------------------------------------------------
    def forward_features(self, obs: torch.Tensor):
        x = obs.to(dtype=self.stem_conv.weight.dtype)
        h = self.act(self.stem_bn(self.stem_conv(x)))
        deep = None
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i + 1 == self.deep_value_layer:
                deep = h
        if deep is None:
            deep = h
        return self.act(self.trunk_bn(h)), self.act(self.deep_bn(deep))

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat, deep = self.forward_features(obs)
        return {
            "policy": self.policy_head(feat),
            "value": self.value_head(feat),
            "value_short": self.short_value_head(feat),
            "margin": self.margin_head(feat),
            "value_deep": self.deep_value_head(deep),
        }

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def extra_repr(self) -> str:
        return (
            f"arch=cnn, stem={self.spec.stem}, blocks={len(self.blocks)}, "
            f"channels={self.channels}, deep_value_layer={self.deep_value_layer}, "
            f"source={self.spec.source}"
        )
