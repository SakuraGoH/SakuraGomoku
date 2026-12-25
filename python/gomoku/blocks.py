"""残差块注册表：所有可用的块类型都在这里实现。

每个块统一签名：``__init__(in_ch, out_ch, dropout, gpool, **kwargs)``，
``gpool=True`` 时在块内嵌入全局平均池化分支（GAP -> 1x1 -> 广播加回）。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Gpool(nn.Module):
    """全局平均池化分支：GAP -> 1x1 通道混合 -> (B,C,1,1)。"""

    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class _BlockBase(nn.Module):
    """公共部分：残差捷径、GAP、激活。"""

    def __init__(self, in_ch: int, out_ch: int, dropout: float, gpool: bool):
        super().__init__()
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.gpool = _Gpool(in_ch) if gpool else None
        self.short = (
            None if in_ch == out_ch else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch)
            )
        )

    def _combine(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.gpool is not None:
            h = h + self.gpool(x)
        s = x if self.short is None else self.short(x)
        return s + self.drop(h)


class BottleneckBlock(_BlockBase):
    """嵌套瓶颈块：1x1(in→b) → 3x3(b→b) → 1x1(b→out)，瓶颈在块内部。

    参数：
        ratio       压缩比，b = out_ch / ratio（默认 2）
        bottleneck  直接指定瓶颈宽度（优先于 ratio）
        gpool       是否嵌入全局平均池化分支
    """

    def __init__(self, in_ch, out_ch, dropout=0.0, gpool=False, ratio=2.0, bottleneck=None):
        super().__init__(in_ch, out_ch, dropout, gpool)
        b = int(bottleneck) if bottleneck else max(1, int(round(out_ch / float(ratio))))
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, b, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(b, b, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(b)
        self.conv3 = nn.Conv2d(b, out_ch, 1, bias=False)
        self.bottleneck = b

    def forward(self, x):
        h = self.act(self.bn1(x))
        h = self.conv1(h)
        h = self.act(self.bn2(h))
        h = self.conv2(h)
        h = self.act(self.bn3(h))
        h = self.conv3(h)
        return self._combine(x, h)


class NestedBottleneckBlock(_BlockBase):
    """Nested bottleneck residual block (KataGo-style NBT).

    1x1(in→b) reduces to the bottleneck width; two nested 3x3 residual groups
    run at the bottleneck width; 1x1(b→out) restores the block width; the
    original full-width input is added by the outer residual connection.

        x  -- Norm+SiLU+1x1(C→C/2) --> h
        h  --> [Norm+SiLU+3x3 → Norm+SiLU+3x3] + h --> h
        h  --> [Norm+SiLU+3x3 → Norm+SiLU+3x3] + h --> h
        out = x + dropout(Norm+SiLU+1x1(C/2→C)(h))
    """

    def __init__(self, in_ch, out_ch, dropout=0.0, gpool=False, ratio=2.0, bottleneck=None):
        super().__init__(in_ch, out_ch, dropout, gpool)
        b = int(bottleneck) if bottleneck else max(1, int(round(out_ch / float(ratio))))
        self.bottleneck = b
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, b, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(b, b, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(b)
        self.conv3 = nn.Conv2d(b, b, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(b)
        self.conv4 = nn.Conv2d(b, b, 3, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(b)
        self.conv5 = nn.Conv2d(b, b, 3, padding=1, bias=False)
        self.bn6 = nn.BatchNorm2d(b)
        self.conv6 = nn.Conv2d(b, out_ch, 1, bias=False)

    def forward(self, x):
        h = self.conv1(self.act(self.bn1(x)))

        r = self.conv2(self.act(self.bn2(h)))
        r = self.conv3(self.act(self.bn3(r)))
        h = h + r

        r = self.conv4(self.act(self.bn4(h)))
        r = self.conv5(self.act(self.bn5(r)))
        h = h + r

        h = self.conv6(self.act(self.bn6(h)))
        return self._combine(x, h)


class BasicBlock(_BlockBase):
    """ResNet 基础块：3x3 → 3x3（无双瓶颈）。"""

    def __init__(self, in_ch, out_ch, dropout=0.0, gpool=False, **_):
        super().__init__(in_ch, out_ch, dropout, gpool)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)

    def forward(self, x):
        h = self.act(self.bn1(x))
        h = self.conv1(h)
        h = self.act(self.bn2(h))
        h = self.conv2(h)
        return self._combine(x, h)


class ConvBlock(_BlockBase):
    """单层卷积块：3x3 或 1x1（适合做轻量/降维段）。"""

    def __init__(self, in_ch, out_ch, dropout=0.0, gpool=False, kernel=3, **_):
        super().__init__(in_ch, out_ch, dropout, gpool)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, int(kernel), padding=int(kernel) // 2, bias=False
        )

    def forward(self, x):
        h = self.conv1(self.act(self.bn1(x)))
        return self._combine(x, h)


class ConvNeXtBlock(_BlockBase):
    """ConvNeXt 块：BN → 7x7 depthwise → 1x1 升维 → SiLU → 1x1 降维。

    棋盘只有 15x15，用 BN 代替原版 LayerNorm（更快、bf16 更稳）。
    参数：
        ratio   MLP 升维比例（默认 2，原版是 4，五子棋 2 足够）
        kernel  depthwise 卷积核（默认 7）
    """

    def __init__(self, in_ch, out_ch, dropout=0.0, gpool=False, ratio=2.0,
                 kernel=7, **_):
        super().__init__(in_ch, out_ch, dropout, gpool)
        hidden = max(1, int(round(out_ch * float(ratio))))
        k = int(kernel)
        self.bn = nn.BatchNorm2d(in_ch)
        self.dw = nn.Conv2d(in_ch, in_ch, k, padding=k // 2, groups=in_ch, bias=True)
        self.pw1 = nn.Conv2d(in_ch, hidden, 1, bias=True)
        self.act_mid = nn.SiLU()
        self.pw2 = nn.Conv2d(hidden, out_ch, 1, bias=True)

    def forward(self, x):
        h = self.dw(self.bn(x))
        h = self.pw1(h)
        h = self.act_mid(h)
        h = self.pw2(h)
        return self._combine(x, h)


class AxialBlock(_BlockBase):
    """轴向注意力块：先按行、再按列做 self-attention，再过一个 MLP。

    15x15 上行/列各有 15 个 token，注意力本身很便宜；
    行+列两跳就能覆盖全盘，不需要靠堆卷积扩大感受野。
    参数：
        heads  注意力头数（默认 8）
        ratio  MLP 升维比例（默认 2）
    """

    def __init__(self, in_ch, out_ch, dropout=0.0, gpool=False, heads=8, ratio=2.0, **_):
        super().__init__(in_ch, out_ch, dropout, gpool)
        self.heads = int(heads)
        self.dim = max(1, int(out_ch) // self.heads)
        self.bn = nn.BatchNorm2d(in_ch)
        self.qkv = nn.Conv2d(in_ch, out_ch * 3, 1, bias=True)
        self.proj = nn.Conv2d(out_ch, out_ch, 1, bias=True)
        hid = max(1, int(round(out_ch * float(ratio))))
        self.pw1 = nn.Conv2d(out_ch, hid, 1, bias=True)
        self.act_mid = nn.SiLU()
        self.pw2 = nn.Conv2d(hid, out_ch, 1, bias=True)

    @staticmethod
    def _attend(q, k, v):
        """q/k/v: (N, heads, seq, dim) → (N, heads, seq, dim)。"""
        scale = q.shape[-1] ** -0.5
        att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        return torch.matmul(att, v)

    def forward(self, x):
        b, c, hh, ww = x.shape
        h = self.bn(x)
        qkv = self.qkv(h).reshape(b, 3, self.heads, self.dim, hh, ww)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # 行注意力：序列长度 ww，批 = b*hh（reshape 用 -1，方便 ONNX 动态 batch 导出）
        qr = q.permute(0, 3, 1, 4, 2).reshape(-1, self.heads, ww, self.dim)
        kr = k.permute(0, 3, 1, 4, 2).reshape(-1, self.heads, ww, self.dim)
        vr = v.permute(0, 3, 1, 4, 2).reshape(-1, self.heads, ww, self.dim)
        out_r = self._attend(qr, kr, vr).reshape(-1, hh, self.heads, ww, self.dim)
        out_r = out_r.permute(0, 2, 4, 1, 3)  # (b, heads, dim, hh, ww)

        # 列注意力：序列长度 hh，批 = b*ww
        qc = q.permute(0, 4, 1, 3, 2).reshape(-1, self.heads, hh, self.dim)
        kc = k.permute(0, 4, 1, 3, 2).reshape(-1, self.heads, hh, self.dim)
        vc = v.permute(0, 4, 1, 3, 2).reshape(-1, self.heads, hh, self.dim)
        out_c = self._attend(qc, kc, vc).reshape(-1, ww, self.heads, hh, self.dim)
        out_c = out_c.permute(0, 2, 4, 3, 1)  # (b, heads, dim, hh, ww)

        h = self.proj((out_r + out_c).reshape(b, c, hh, ww))
        h = self.pw2(self.act_mid(self.pw1(h)))
        return self._combine(x, h)
