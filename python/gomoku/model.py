"""SakuraGomoku 策略 / 价值网络（Transformer + 2D RoPE + 双瓶颈）。

结构概要
--------
1. **输入嵌入**：``(B, 6, 15, 15)`` 观测按格展开成 225 个 token，每格 6 维特征
   经线性层投影到 ``d_model``；再叠加可学习的行 / 列嵌入，给 token 显式身份。
2. **2D RoPE**：每个 head 的 q / k 把 ``head_dim`` 拆成两半，前一半按 x 坐标旋转、
   后一半按 y 坐标旋转。每个半区的内部维度两两配对成一个二维旋转，第 i 对的角度为
   ``pos / base ** (2i / d_half)``（``d_half = head_dim / 2``）。旋转是正交变换，
   所以 q / k 的范数保持不变，且不同棋盘位置得到不同的旋转。
3. **FFN 瓶颈**：``Linear(d_model -> ffn_bottleneck) -> SiLU -> Linear(-> d_model)``，
   ``ffn_bottleneck < d_model``，用低秩前馈压缩每层参数量。
4. **潜在瓶颈 token（Perceiver 风格）**：``latent_tokens`` 个可学习 token 每
   ``bottleneck_every`` 层做一次三连操作：
   latent 作 query、棋盘 token 作 kv 的 cross-attention → latent 自注意力 →
   棋盘 token 作 query、latent 作 kv 的 cross-attention。三步都有残差 + LayerNorm，
   使全局信息能被压缩进极少量的 latent，再回注到每个棋盘 token。
5. ``qkv_bottleneck > 0`` 时，把 QKV 投影换成低秩 ``d_model -> qkv_bottleneck ->
   3 * d_model``，cross-attention 的 q / kv 投影同样走低秩。
6. 激活统一为 SiLU；输出 policy（225 个 logits）、value、value_short、margin 和
   来自第 ``deep_value_layer`` 层的 value_deep。所有值头都是“棋盘 token 均值 +
   latent 均值”拼接后的 MLP + tanh。

约定
----
* 输入观测采用 ``features.py`` 的编码：plane0 己方、plane1 对手、plane2 上一手、
  plane3 再上一手、plane4 行棋方颜色、plane5 手数 / 225。
* 动作索引 ``action = y * 15 + x``，policy 的 225 个 logits 与之一一对应。
* 网络内部对 RoPE 以 float32 计算，再转回输入 dtype，因此在 bf16 / fp16 推理时
  仍能保持旋转的数值稳定；``dropout=0`` 时前向完全确定。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BOARD_SIZE, IN_PLANES, ModelConfig

__all__ = [
    "apply_2d_rope",
    "build_2d_rope_cache",
    "GomokuNet",
]


# ---------------------------------------------------------------------------
# 2D RoPE
# ---------------------------------------------------------------------------
def build_2d_rope_cache(
    board_size: int = BOARD_SIZE,
    head_dim: int = 32,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """预计算 225 个棋盘格子的 2D RoPE 的 cos / sin。

    返回 ``(cos, sin)``，形状均为 ``(board_size * board_size, head_dim // 2)``：
    前 ``head_dim // 4`` 列对应 x 坐标，后 ``head_dim // 4`` 列对应 y 坐标。
    第 i 对旋转频率为 ``base ** (-2i / d_half)``，其中 ``d_half = head_dim // 2``。
    """
    if head_dim % 4 != 0:
        raise ValueError(
            f"2D RoPE 要求 head_dim 能被 4 整除（拆成 x/y 两半且每半两两配对），"
            f"当前 head_dim={head_dim}"
        )
    half = head_dim // 2          # 每个坐标轴分到的维度数
    pairs = half // 2             # 每个坐标轴内部的旋转对数
    # 角度 = pos / base ** (2i / d_half)，i = 0 .. pairs-1
    i = torch.arange(pairs, device=device, dtype=torch.float32)
    inv_freq = base ** (-2.0 * i / float(half))  # (pairs,)
    # token 排列与 features.py 一致：index = y * board_size + x
    idx = torch.arange(board_size * board_size, device=device, dtype=torch.float32)
    x = torch.remainder(idx, board_size)
    y = torch.floor_divide(idx, board_size)
    ang_x = x[:, None] * inv_freq[None, :]  # (N, pairs)
    ang_y = y[:, None] * inv_freq[None, :]  # (N, pairs)
    cos = torch.cat([torch.cos(ang_x), torch.cos(ang_y)], dim=-1)  # (N, half)
    sin = torch.cat([torch.sin(ang_x), torch.sin(ang_y)], dim=-1)  # (N, half)
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _rotate_pairs(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """把最后一维按 (2i, 2i+1) 配对做二维旋转。

    ``t``: ``(B, H, N, D)``；``cos`` / ``sin``: ``(N, D // 2)``。
    x 半区与 y 半区在最后一维上仍是按对排列的，因此可以直接整体 reshape。
    """
    b, h, n, d = t.shape
    pairs = t.reshape(b, h, n, d // 2, 2)
    c = cos.reshape(1, 1, n, d // 2)
    s = sin.reshape(1, 1, n, d // 2)
    even = pairs[..., 0]
    odd = pairs[..., 1]
    # [x0*cos - x1*sin, x0*sin + x1*cos]，每对都是正交旋转 => 范数不变
    out = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
    return out.reshape(b, h, n, d)


def apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    board_size: int = BOARD_SIZE,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对每个 head 的 q / k 施加二维旋转位置编码。

    Args:
        q, k: ``(B, H, N, head_dim)``，``N = board_size ** 2``。
        cos, sin: 可选的预计算缓存，形状 ``(N, head_dim // 2)``；缺省时按
            ``board_size`` / ``base`` 现场构造（并缓存到调用方）。
        board_size: 棋盘边长。
        base: RoPE 频率基数。

    Returns:
        ``(q_rot, k_rot)``，dtype 与输入一致。旋转在内部以 float32 计算，
        因此在 fp16 / bf16 下也不会损失精度。
    """
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(f"q / k 必须是 4 维 (B,H,N,D)，收到 {tuple(q.shape)} / {tuple(k.shape)}")
    if q.shape != k.shape:
        raise ValueError(f"q / k 形状必须一致，收到 {tuple(q.shape)} 与 {tuple(k.shape)}")
    head_dim = int(q.shape[-1])
    if head_dim % 4 != 0:
        raise ValueError(
            f"2D RoPE 要求 head_dim 能被 4 整除，当前 head_dim={head_dim}"
        )
    expected_n = board_size * board_size
    if int(q.shape[2]) != expected_n:
        raise ValueError(
            f"token 数 {q.shape[2]} 与 board_size={board_size} 不符（期望 {expected_n}）"
        )

    if cos is None or sin is None:
        cos, sin = build_2d_rope_cache(
            board_size=board_size, head_dim=head_dim, base=base,
            device=q.device, dtype=torch.float32,
        )
    else:
        cos = cos.to(device=q.device, dtype=torch.float32)
        sin = sin.to(device=q.device, dtype=torch.float32)
    if int(cos.shape[-1]) != head_dim // 2 or int(sin.shape[-1]) != head_dim // 2:
        raise ValueError(
            f"RoPE 缓存最后一维应为 head_dim//2={head_dim // 2}，"
            f"收到 cos={tuple(cos.shape)} sin={tuple(sin.shape)}"
        )
    if int(cos.shape[0]) != expected_n:
        raise ValueError(
            f"RoPE 缓存 token 数 {cos.shape[0]} 与 board_size={board_size} 不符"
        )

    out_dtype = q.dtype
    q_rot = _rotate_pairs(q.float(), cos, sin).to(out_dtype)
    k_rot = _rotate_pairs(k.float(), cos, sin).to(out_dtype)
    return q_rot, k_rot


# ---------------------------------------------------------------------------
# 基础组件
# ---------------------------------------------------------------------------
def _make_linear(d_in: int, d_out: int, bottleneck: int = 0) -> nn.Module:
    """返回 ``d_in -> d_out`` 的线性映射；``bottleneck > 0`` 时使用低秩两段式。"""
    if bottleneck and 0 < bottleneck < d_in:
        return nn.Sequential(
            nn.Linear(d_in, bottleneck, bias=False),
            nn.Linear(bottleneck, d_out),
        )
    return nn.Linear(d_in, d_out)


class _SelfAttention(nn.Module):
    """多头自注意力；只有 board token 会传入 RoPE 缓存（latent 自注意力不传）。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(
                f"d_model={cfg.d_model} 必须能被 n_heads={cfg.n_heads} 整除"
            )
        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(cfg.dropout)
        # qkv_bottleneck > 0 时：d_model -> qkv_bottleneck -> 3*d_model
        self.qkv = _make_linear(self.d_model, 3 * self.d_model, cfg.qkv_bottleneck)
        self.out = nn.Linear(self.d_model, self.d_model)
        self.out_drop = nn.Dropout(self.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if cos is not None and sin is not None:
            q, k = apply_2d_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).reshape(b, n, self.d_model)
        return self.out_drop(self.out(y))


class _CrossAttention(nn.Module):
    """标准多头 cross-attention（q 与 kv 来自不同 token 序列）。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(cfg.dropout)
        self.q_proj = _make_linear(self.d_model, self.d_model, cfg.qkv_bottleneck)
        self.kv_proj = _make_linear(self.d_model, 2 * self.d_model, cfg.qkv_bottleneck)
        self.out = nn.Linear(self.d_model, self.d_model)
        self.out_drop = nn.Dropout(self.dropout)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q_in.shape
        nkv = kv_in.shape[1]
        q = self.q_proj(q_in).reshape(b, nq, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).reshape(b, nkv, 2, self.n_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)  # (2, B, H, Nkv, D)
        k, v = kv[0], kv[1]
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).reshape(b, nq, self.d_model)
        return self.out_drop(self.out(y))


class _LatentBottleneck(nn.Module):
    """潜在 token 瓶颈：latent <- 棋盘，latent 自注意力，棋盘 <- latent。

    三步都是 pre-LN 残差块；latent 是无序集合，因此自注意力不加位置编码。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = int(cfg.d_model)
        # 1) latent 作 query、棋盘 token 作 kv
        self.ln_lat_cross = nn.LayerNorm(d)
        self.ln_board_kv = nn.LayerNorm(d)
        self.cross_latent_board = _CrossAttention(cfg)
        # 2) latent 内部自注意力（压缩全局信息）
        self.ln_lat_self = nn.LayerNorm(d)
        self.latent_self_attn = _SelfAttention(cfg)
        # 3) 棋盘 token 作 query、latent 作 kv（把全局信息回注每个格子）
        self.ln_board_q = nn.LayerNorm(d)
        self.ln_lat_kv = nn.LayerNorm(d)
        self.cross_board_latent = _CrossAttention(cfg)

    def forward(
        self, x: torch.Tensor, latent: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = latent + self.cross_latent_board(
            self.ln_lat_cross(latent), self.ln_board_kv(x)
        )
        latent = latent + self.latent_self_attn(self.ln_lat_self(latent))
        x = x + self.cross_board_latent(self.ln_board_q(x), self.ln_lat_kv(latent))
        return x, latent


class _Block(nn.Module):
    """一层 Transformer：自注意力 + FFN 瓶颈 (+ 周期性的 latent 瓶颈)。"""

    def __init__(self, cfg: ModelConfig, use_latent: bool):
        super().__init__()
        d = int(cfg.d_model)
        self.ln1 = nn.LayerNorm(d)
        self.attn = _SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(d)
        # FFN 瓶颈：d_model -> ffn_bottleneck -> d_model，中间用 SiLU
        self.ffn = nn.Sequential(
            nn.Linear(d, int(cfg.ffn_bottleneck)),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.ffn_bottleneck), d),
        )
        self.drop = nn.Dropout(float(cfg.dropout))
        self.latent = _LatentBottleneck(cfg) if use_latent else None

    def forward(
        self,
        x: torch.Tensor,
        latent: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.drop(self.attn(self.ln1(x), cos, sin))
        x = x + self.drop(self.ffn(self.ln2(x)))
        if self.latent is not None:
            x, latent = self.latent(x, latent)
        return x, latent


class _ValueHead(nn.Module):
    """全局池化后的值头 MLP，输出 tanh 标量。"""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        # 输入是 (棋盘 token 均值, latent 均值) 的拼接 => 2 * d_model
        self.fc1 = nn.Linear(2 * d_model, d_model)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_model, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc1(feat)))
        return torch.tanh(self.fc2(h)).squeeze(-1)


class _PolicyHead(nn.Module):
    """逐棋盘 token 输出一个 logit，形状 (B, 225)。"""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        hidden = max(32, d_model // 2)
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc1(x)))
        return self.fc2(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 网络主体
# ---------------------------------------------------------------------------
class GomokuNet(nn.Module):
    """五子棋 AlphaZero 网络。

    Args:
        cfg: :class:`~gomoku.config.ModelConfig`。

    ``forward(obs)`` 返回 ``dict[str, Tensor]``：

    ==============  ==============  ==========================================
    key             形状             含义
    ==============  ==============  ==========================================
    ``policy``      ``(B, 225)``    落子 logits（未 softmax，非法点由训练器屏蔽）
    ``value``       ``(B,)``        tanh，最终胜负（当前行棋方视角）
    ``value_short`` ``(B,)``        tanh，搜索根节点价值（短尺度辅助头）
    ``margin``      ``(B,)``        tanh，最终子数差 (黑 - 白) / 10
    ``value_deep``  ``(B,)``        tanh，第 ``deep_value_layer`` 层的深层监督价值
    ==============  ==============  ==========================================
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg  # 保存原始 dataclass，便于外部读取
        self.board_size = int(cfg.board_size)
        self.in_planes = int(cfg.in_planes)
        self.n_cells = self.board_size * self.board_size
        self.d_model = int(cfg.d_model)

        if self.d_model % int(cfg.n_heads) != 0:
            raise ValueError(
                f"d_model={self.d_model} 必须能被 n_heads={cfg.n_heads} 整除"
            )
        head_dim = self.d_model // int(cfg.n_heads)
        if head_dim % 4 != 0:
            raise ValueError(
                f"head_dim={head_dim} 必须能被 4 整除才能做 2D RoPE"
                f"（d_model={self.d_model}, n_heads={cfg.n_heads}）"
            )
        if int(cfg.ffn_bottleneck) >= self.d_model:
            raise ValueError(
                f"ffn_bottleneck={cfg.ffn_bottleneck} 必须小于 d_model={self.d_model}"
            )
        if int(cfg.latent_tokens) <= 0:
            raise ValueError("latent_tokens 必须为正")
        if int(cfg.bottleneck_every) <= 0:
            raise ValueError("bottleneck_every 必须为正")

        self.head_dim = head_dim
        # 深层价值监督取第 deep_value_layer 层之后的表示（至少 1 层、至多 n_layers 层）
        self.deep_value_layer = max(1, min(int(cfg.deep_value_layer), int(cfg.n_layers)))

        # ---- 1. 输入嵌入：6 维/格 -> d_model，再叠加行 / 列身份嵌入 ----
        self.input_proj = nn.Linear(self.in_planes, self.d_model)
        self.row_emb = nn.Parameter(torch.zeros(self.board_size, self.d_model))
        self.col_emb = nn.Parameter(torch.zeros(self.board_size, self.d_model))
        self.emb_drop = nn.Dropout(float(cfg.dropout))

        # ---- 潜在瓶颈 token（可学习，初始化为小随机向量）----
        self.latent_tokens = nn.Parameter(
            torch.zeros(int(cfg.latent_tokens), self.d_model)
        )

        # ---- Transformer 主体：每 bottleneck_every 层插入一次 latent 瓶颈 ----
        every = int(cfg.bottleneck_every)
        self.blocks = nn.ModuleList(
            [
                _Block(cfg, use_latent=((i + 1) % every == 0))
                for i in range(int(cfg.n_layers))
            ]
        )

        # ---- 归一化与输出头 ----
        self.norm_final = nn.LayerNorm(self.d_model)
        self.latent_norm = nn.LayerNorm(self.d_model)
        self.deep_norm = nn.LayerNorm(self.d_model)
        self.deep_latent_norm = nn.LayerNorm(self.d_model)
        self.policy_head = _PolicyHead(self.d_model, float(cfg.dropout))
        self.value_head = _ValueHead(self.d_model, float(cfg.dropout))
        self.short_value_head = _ValueHead(self.d_model, float(cfg.dropout))
        self.margin_head = _ValueHead(self.d_model, float(cfg.dropout))
        self.deep_value_head = _ValueHead(self.d_model, float(cfg.dropout))

        # RoPE 缓存（不以 buffer 形式注册，避免进入 state_dict；按 device/dtype 惰性构建）
        self._rope_cache: Dict[Tuple[str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

        self.apply(self._init_weights)
        nn.init.normal_(self.row_emb, std=0.02)
        nn.init.normal_(self.col_emb, std=0.02)
        nn.init.normal_(self.latent_tokens, std=0.02)

    # ------------------------------------------------------------------ init
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------ rope
    def _get_rope(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (str(device), dtype)
        cached = self._rope_cache.get(key)
        if cached is None:
            cached = build_2d_rope_cache(
                board_size=self.board_size,
                head_dim=self.head_dim,
                base=float(self.cfg.rope_base),
                device=device,
                dtype=dtype,
            )
            if len(self._rope_cache) >= 8:
                self._rope_cache.clear()
            self._rope_cache[key] = cached
        return cached

    # ---------------------------------------------------------------- embed
    def _embed(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() != 4:
            raise ValueError(
                f"obs 必须是 (B, {self.in_planes}, {self.board_size}, "
                f"{self.board_size})，收到 {tuple(obs.shape)}"
            )
        b, c, h, w = obs.shape
        if c != self.in_planes or h != self.board_size or w != self.board_size:
            raise ValueError(
                f"obs 形状应为 (B, {self.in_planes}, {self.board_size}, "
                f"{self.board_size})，收到 {tuple(obs.shape)}"
            )
        # 与权重 dtype 对齐，这样 model.half() / bfloat16() 后可直接用 float32 obs 推理
        obs = obs.to(dtype=self.input_proj.weight.dtype)
        tokens = obs.reshape(b, c, h * w).transpose(1, 2)  # (B, 225, 6)
        x = self.input_proj(tokens)                        # (B, 225, d_model)
        # token 排列为 y * 15 + x；分别叠加行 / 列可学习嵌入
        x = x.view(b, self.board_size, self.board_size, self.d_model)
        x = x + self.row_emb.view(1, self.board_size, 1, self.d_model)
        x = x + self.col_emb.view(1, 1, self.board_size, self.d_model)
        return self.emb_drop(x).reshape(b, self.n_cells, self.d_model)

    def _pool(self, x: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """全局池化：棋盘 token 均值 + latent 均值。"""
        return torch.cat([x.mean(dim=1), latent.mean(dim=1)], dim=-1)

    # --------------------------------------------------------------- forward
    def forward_features(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回最终表示 ``(board_tokens, latent_tokens)``，均已过 LayerNorm。"""
        b = obs.shape[0]
        x = self._embed(obs)
        latent = self.latent_tokens.unsqueeze(0).expand(b, -1, -1)
        cos, sin = self._get_rope(x.device, torch.float32)
        for block in self.blocks:
            x, latent = block(x, latent, cos, sin)
        return self.norm_final(x), self.latent_norm(latent)

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = obs.shape[0]
        x = self._embed(obs)
        latent = self.latent_tokens.unsqueeze(0).expand(b, -1, -1)
        # RoPE 缓存用 float32，apply_2d_rope 内部会自行 cast 回 q/k 的 dtype
        cos, sin = self._get_rope(x.device, torch.float32)

        deep_x: Optional[torch.Tensor] = None
        deep_latent: Optional[torch.Tensor] = None
        for i, block in enumerate(self.blocks):
            x, latent = block(x, latent, cos, sin)
            if i + 1 == self.deep_value_layer:
                deep_x, deep_latent = x, latent
        if deep_x is None or deep_latent is None:  # 理论上不会发生（已 clamp）
            deep_x, deep_latent = x, latent

        x_final = self.norm_final(x)
        latent_final = self.latent_norm(latent)
        deep_final = self.deep_norm(deep_x)
        deep_latent_final = self.deep_latent_norm(deep_latent)

        feat = self._pool(x_final, latent_final)
        deep_feat = self._pool(deep_final, deep_latent_final)

        return {
            "policy": self.policy_head(x_final),
            "value": self.value_head(feat),
            "value_short": self.short_value_head(feat),
            "margin": self.margin_head(feat),
            "value_deep": self.deep_value_head(deep_feat),
        }

    # ------------------------------------------------------------------ misc
    def param_count(self) -> int:
        """返回可训练参数总量（含所有 embedding / bias）。"""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def extra_repr(self) -> str:
        return (
            f"arch=transformer, board_size={self.board_size}, d_model={self.d_model}, "
            f"n_layers={len(self.blocks)}, n_heads={self.cfg.n_heads}, "
            f"ffn_bottleneck={self.cfg.ffn_bottleneck}, "
            f"latent_tokens={self.cfg.latent_tokens}, "
            f"bottleneck_every={self.cfg.bottleneck_every}, "
            f"qkv_bottleneck={self.cfg.qkv_bottleneck}, "
            f"deep_value_layer={self.deep_value_layer}"
        )


def build_model(cfg: ModelConfig) -> nn.Module:
    """按 ``cfg.arch`` 构造网络（"cnn" 或 "transformer"）。

    CNN 的层结构从 ``cfg.arch_file``（默认 ``configs/arch.toml``）读取；
    若调用方已把解析好的 ``ArchSpec`` 挂在 ``cfg.arch_spec`` 上（例如从权重里恢复），
    则优先使用它，保证旧权重不会因为架构文件被改动而无法加载。
    """
    arch = str(getattr(cfg, "arch", "transformer")).lower()
    if arch == "transformer":
        return GomokuNet(cfg)
    if arch == "cnn":
        from .arch import load_arch
        from .model_cnn import GomokuCNN

        spec = getattr(cfg, "arch_spec", None)
        if spec is None:
            spec = load_arch(getattr(cfg, "arch_file", "configs/arch.toml"))
            cfg.arch_spec = spec
        return GomokuCNN(spec)
    raise ValueError(f"未知模型架构 arch={arch!r}（应为 'cnn' 或 'transformer'）")
