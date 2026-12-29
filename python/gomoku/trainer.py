"""SakuraGomoku AlphaZero 训练器。

包含：

* :class:`LRSchedule` —— 线性 warmup + 余弦退火到 ``min_lr``；
* :class:`AlphaZeroTrainer` —— AdamW、多尺度损失（policy / value / value_short /
  margin / value_deep）、梯度裁剪、bf16 autocast、检查点读写。

损失设计
--------
设 ``p`` 为网络输出的 225 维 logits，``pi`` 为回放缓冲里的搜索策略目标：

* **策略**：先按合法点做目标平滑 ``pi = (1 - eps) * pi + eps * legal / n_legal``
  （``legal`` 由 ``obs`` 的 plane0 + plane1 == 0 推出），把非法点的 logits 置
  ``-inf`` 后做 ``log_softmax``，再计算软目标交叉熵 ``-sum(pi * log p)``。
  平滑让网络不必把概率压到 0 / 1，缓解搜索目标噪声。
* **价值**：``MSE(value, z)``，``z`` 是最终胜负；``MSE(value_deep, z)`` 让中间层
  也承担结果监督（深监督）。
* **短尺度价值**：``MSE(value_short, root_value)``，``root_value`` 是 MCTS 根节点
  的价值估计，尺度更短、更贴近搜索，给主干提供更密的梯度。
* **子数差**：``MSE(margin, score)``，``score`` 是 (黑子 - 白子) / 10。

各项加权求和：``policy_weight / value_weight / short_value_weight /
margin_weight / deep_value_weight``。

可复现性
--------
训练器自身不引入随机采样（batch 由 ``buffer.sample_batch`` 提供）；dropout 等
随机性走全局 torch RNG，测试里用 ``torch.manual_seed`` 固定；也可传入
``torch.Generator`` 供后续扩展使用。
"""
from __future__ import annotations

import contextlib
import math
import os
import time
from dataclasses import fields
from typing import Any, Callable, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TrainConfig
from .replay import BufferExhausted

__all__ = [
    "LRSchedule",
    "AlphaZeroTrainer",
    "legal_mask_from_obs",
    "policy_target_smooth",
]

LOSS_KEYS = ("loss", "policy_loss", "value_loss", "short_loss", "margin_loss", "deep_loss")


# ---------------------------------------------------------------------------
# 学习率
# ---------------------------------------------------------------------------
class LRSchedule:
    """线性 warmup + 余弦退火。

    第 ``step`` 步的学习率：

    * ``step < warmup_steps``：从 ``lr * 0.01`` 线性升到 ``lr``；
    * ``warmup_steps <= step < total_steps``：余弦退火到 ``min_lr``；
    * ``step >= total_steps``：保持 ``min_lr``。
    """

    def __init__(self, cfg: TrainConfig, total_steps: Optional[int] = None):
        self.cfg = cfg
        self.peak_lr = float(cfg.lr)
        self.min_lr = float(cfg.min_lr)
        self.warmup_steps = max(0, int(cfg.warmup_steps))
        if total_steps is None:
            total_steps = cfg.total_steps
        self.total_steps = max(1, int(total_steps))
        self.start_lr = self.peak_lr * 0.01

    def get(self, step: int) -> float:
        step = max(0, int(step))
        if self.warmup_steps > 0 and step < self.warmup_steps:
            t = step / float(self.warmup_steps)
            return self.start_lr + (self.peak_lr - self.start_lr) * t
        if step >= self.total_steps:
            return self.min_lr
        denom = self.total_steps - self.warmup_steps
        if denom <= 0:
            return self.min_lr
        progress = (step - self.warmup_steps) / float(denom)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

    def __call__(self, step: int) -> float:
        return self.get(step)

    def __repr__(self) -> str:
        return (
            f"LRSchedule(peak={self.peak_lr:g}, min={self.min_lr:g}, "
            f"warmup={self.warmup_steps}, total={self.total_steps})"
        )


# ---------------------------------------------------------------------------
# 损失辅助函数
# ---------------------------------------------------------------------------
def legal_mask_from_obs(obs: torch.Tensor) -> torch.Tensor:
    """由观测推导合法落子掩码。

    ``plane0``（己方）与 ``plane1``（对手）之和为 0 的格子为空点，即合法落子点。
    返回 ``(B, 225)`` bool。若某行一个空点都没有（棋盘已满的极端情况），
    为避免全 ``-inf`` 产生 NaN，退化为“全部合法”。
    """
    if obs.dim() != 4:
        raise ValueError(f"obs must be 4-D (B, C, H, W), got {tuple(obs.shape)}")
    occupied = obs[:, 0].abs() + obs[:, 1].abs()
    legal = occupied.reshape(obs.shape[0], -1) < 1e-6
    no_legal = ~legal.any(dim=1)
    if bool(no_legal.any()):
        legal = legal.clone()
        legal[no_legal] = True
    return legal


def policy_target_smooth(
    policy: torch.Tensor,
    legal: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """策略目标平滑：``pi = (1 - eps) * pi + eps * legal / n_legal``。

    额外做两点防御：非法点目标清零；最后按行归一化（若原目标已归一化则是恒等
    变换），避免数据里策略和不为 1 时损失尺度漂移。
    """
    if policy.shape != legal.shape:
        raise ValueError(
            f"policy {tuple(policy.shape)} and legal {tuple(legal.shape)} shapes do not match"
        )
    legal_f = legal.to(dtype=policy.dtype)
    num_legal = legal_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pi = torch.where(legal, policy.clamp_min(0.0), torch.zeros_like(policy))
    pi = (1.0 - float(eps)) * pi + float(eps) * legal_f / num_legal
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return pi


# ---------------------------------------------------------------------------
# 训练器
# ---------------------------------------------------------------------------
class AlphaZeroTrainer:
    """AlphaZero 训练循环。

    Args:
        model: :class:`~gomoku.model.GomokuNet` 实例。
        cfg: :class:`~gomoku.config.TrainConfig`。
        device: ``"cpu"`` / ``"cuda"`` / ``"xpu"`` 等。
        total_steps: 学习率 cosine 的总步数（通常远大于单次迭代步数）。
        generator: 可选 ``torch.Generator``，保留给需要训练器侧采样的场景。
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: TrainConfig,
        device: str,
        total_steps: int,
        generator: Optional[torch.Generator] = None,
    ):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        self.total_steps = max(1, int(total_steps))
        self.generator = generator
        self.global_step = 0
        self.iteration = 0
        # 最近一次 load_checkpoint 读到的元数据（iteration / generation / extra ...）
        self.checkpoint_meta: Dict[str, Any] = {}

        self.model.to(self.device)
        # AdamW：学习率每一步由 LRSchedule 覆盖，weight_decay 固定
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )
        self.scheduler = LRSchedule(cfg, self.total_steps)

        # bf16 不需要 GradScaler；按约定只在 CUDA 上开 autocast，CPU 上自动关闭。
        self._amp_enabled = self._bf16_autocast_available()
        self._amp_dtype = torch.bfloat16
        self._scaler = None

    # ---------------------------------------------------------------- helpers
    def _bf16_autocast_available(self) -> bool:
        """是否启用 bf16 autocast：仅 CUDA 且硬件支持 bf16；CPU 一律关闭。"""
        if not bool(self.cfg.bf16) or self.device.type != "cuda":
            return False
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001 - 旧驱动 / 非标准构建
            return False

    @contextlib.contextmanager
    def _autocast(self):
        if self._amp_enabled:
            with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype):
                yield
        else:
            yield

    def _to_device(self, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                out[key] = value.to(self.device, non_blocking=True)
            else:
                out[key] = torch.as_tensor(value, device=self.device)
        return out

    @staticmethod
    def _buffer_length(buffer: Any) -> int:
        try:
            return int(len(buffer))
        except (TypeError, AttributeError):
            return 0

    def _steps_per_epoch(self, buffer: Any, batch_size: int) -> int:
        return max(1, self._buffer_length(buffer) // max(1, batch_size))

    # --------------------------------------------------------------- losses
    def _compute_losses(
        self, batch: Mapping[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        obs = batch["obs"].float()
        target_policy = batch["policy"].float()
        if target_policy.dim() != 2:
            raise ValueError(
                f"policy target must be (B, 225), got {tuple(target_policy.shape)}"
            )

        out = self.model(obs)
        for key in ("policy", "value", "value_short", "margin", "value_deep"):
            if key not in out:
                raise KeyError(f"model output is missing '{key}'")

        # ---- 合法掩码：优先用 buffer 提供的，否则从 obs 推导 ----
        if "legal_mask" in batch and batch["legal_mask"] is not None:
            legal = batch["legal_mask"].bool()
            if legal.shape != target_policy.shape:
                raise ValueError(
                    f"legal_mask {tuple(legal.shape)} and policy "
                    f"{tuple(target_policy.shape)} shapes do not match"
                )
            if not bool(legal.any(dim=-1).all()):
                legal = legal.clone()
                legal[~legal.any(dim=-1)] = True
        else:
            legal = legal_mask_from_obs(obs)

        # ---- 策略：目标平滑 + 非法点 logits 置 -inf + 软目标交叉熵 ----
        pi = policy_target_smooth(target_policy, legal, self.cfg.policy_smooth_eps)
        logits = out["policy"].float().masked_fill(~legal, float("-inf"))
        log_prob = F.log_softmax(logits, dim=-1)
        # 非法点 log_prob 为 -inf，而 pi 在非法点为 0；直接把 0 * -inf 相乘会得到
        # NaN，所以先把非法点的 log_prob 归零（反向传播时该位置的梯度为 0）。
        log_prob = torch.where(legal, log_prob, torch.zeros_like(log_prob))
        policy_loss = -(pi * log_prob).sum(dim=-1).mean()

        # ---- 第一选点预测准确率：网络 argmax 是否等于搜索访问 argmax ----
        with torch.no_grad():
            pred_top1 = logits.argmax(dim=-1)
            target_top1 = target_policy.argmax(dim=-1)
            policy_top1 = (pred_top1 == target_top1).float().mean()

        # ---- 价值类损失：全部用 MSE，预测都在 tanh 后的 [-1, 1] ----
        z = batch["z"].float().reshape(-1)
        zeros = torch.zeros_like(z)
        root_value = batch["root_value"].float().reshape(-1) if "root_value" in batch else zeros
        score = batch["score"].float().reshape(-1) if "score" in batch else zeros

        value_loss = F.mse_loss(out["value"].float(), z)
        short_loss = F.mse_loss(out["value_short"].float(), root_value)
        margin_loss = F.mse_loss(out["margin"].float(), score)
        deep_loss = F.mse_loss(out["value_deep"].float(), z)

        total = (
            float(self.cfg.policy_weight) * policy_loss
            + float(self.cfg.value_weight) * value_loss
            + float(self.cfg.short_value_weight) * short_loss
            + float(self.cfg.margin_weight) * margin_loss
            + float(self.cfg.deep_value_weight) * deep_loss
        )
        return {
            "loss": total,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "short_loss": short_loss,
            "margin_loss": margin_loss,
            "deep_loss": deep_loss,
            "policy_top1": policy_top1,
        }

    # ------------------------------------------------------------ iteration
    def train_iteration(
        self,
        buffer: Any,
        iteration: int,
        on_epoch: Optional[Callable[[int, int, Dict[str, float], float], None]] = None,
        on_step: Optional[
            Callable[[int, int, int, int, Dict[str, float], float], None]
        ] = None,
    ) -> Dict[str, float]:
        """训练一轮（最多 ``epochs_per_iter`` 个 epoch 或 ``max_steps_per_iter`` 步）。

        Args:
            buffer: 需提供 ``sample_batch(batch_size) -> dict``；``len(buffer)``
                用于推算 epoch 长度（缺失时按 1 步处理）。
            iteration: 当前自对弈迭代编号，仅记录用。
            on_epoch: 可选回调 ``(epoch, total_epochs, metrics, seconds)``，
                每个 epoch 结束时调用一次，用于前台打印进度。

        Returns:
            ``{"loss", "policy_loss", "value_loss", "short_loss", "margin_loss",
            "deep_loss", "lr", "steps", "samples"}``（另附 ``global_step``）。
        """
        self.iteration = int(iteration)
        self.model.train()

        batch_size = max(1, int(self.cfg.batch_size))
        epochs = max(1, int(self.cfg.epochs_per_iter))
        steps_per_epoch = self._steps_per_epoch(buffer, batch_size)
        planned = epochs * steps_per_epoch
        cap = int(self.cfg.max_steps_per_iter)
        if cap > 0:
            planned = min(planned, cap)
        planned = max(1, planned)

        sums = {key: 0.0 for key in LOSS_KEYS}
        top1_sum = 0.0
        samples = 0
        lr_used = self.scheduler.get(self.global_step)
        done = 0
        epochs_done = 0
        stopped_early = False

        for epoch in range(epochs):
            if done >= planned:
                break
            ep_steps = min(steps_per_epoch, planned - done)
            ep_sums = {key: 0.0 for key in LOSS_KEYS}
            ep_top1 = 0.0
            ep_done = 0
            ep_samples = 0
            ep_lr = lr_used
            t_epoch = time.time()
            # ---- 子周期窗口：每 print_every_steps 步打印一次中间指标 ----
            log_every = int(getattr(self.cfg, "print_every_steps", 0) or 0)
            win_sums = {key: 0.0 for key in LOSS_KEYS}
            win_top1 = 0.0
            win_n = 0
            t_window = time.time()
            while ep_done < ep_steps:
                try:
                    batch = self._to_device(buffer.sample_batch(batch_size))
                except BufferExhausted:
                    stopped_early = True
                    break
                ep_lr = self.scheduler.get(self.global_step)
                for group in self.optimizer.param_groups:
                    group["lr"] = ep_lr

                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    losses = self._compute_losses(batch)
                losses["loss"].backward()

                # 梯度裁剪：在 step 之前做，bf16 梯度也会被规范到 float32 范数
                grad_clip = float(self.cfg.grad_clip)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

                self.optimizer.step()
                self.global_step += 1
                ep_done += 1
                ep_samples += int(batch["obs"].shape[0])

                for key in LOSS_KEYS:
                    ep_sums[key] += float(losses[key].detach().float().cpu())
                step_top1 = float(losses["policy_top1"].detach().float().cpu())
                ep_top1 += step_top1

                if log_every > 0:
                    for key in LOSS_KEYS:
                        win_sums[key] += float(losses[key].detach().float().cpu())
                    win_top1 += step_top1
                    win_n += 1
                    if win_n >= log_every and on_step is not None:
                        win_metrics = {
                            key: win_sums[key] / float(win_n) for key in LOSS_KEYS
                        }
                        win_metrics["policy_top1"] = win_top1 / float(win_n)
                        win_metrics["lr"] = float(ep_lr)
                        on_step(
                            epochs_done + 1,
                            epochs,
                            ep_done,
                            ep_steps,
                            win_metrics,
                            time.time() - t_window,
                        )
                        win_sums = {key: 0.0 for key in LOSS_KEYS}
                        win_top1 = 0.0
                        win_n = 0
                        t_window = time.time()

            if ep_done == 0:
                break
            done += ep_done
            samples += ep_samples
            epochs_done += 1
            lr_used = ep_lr
            for key in LOSS_KEYS:
                sums[key] += ep_sums[key]
            top1_sum += ep_top1
            epoch_metrics = {
                key: ep_sums[key] / float(ep_done) for key in LOSS_KEYS
            }
            epoch_metrics["policy_top1"] = ep_top1 / float(ep_done)
            epoch_metrics["lr"] = float(ep_lr)
            epoch_metrics["steps"] = float(ep_done)
            epoch_metrics["samples"] = float(ep_samples)
            if on_epoch is not None:
                on_epoch(epochs_done, epochs, epoch_metrics, time.time() - t_epoch)
            if stopped_early:
                break

        metrics: Dict[str, float] = {
            key: sums[key] / float(max(1, done)) for key in LOSS_KEYS
        }
        metrics["policy_top1"] = top1_sum / float(max(1, done))
        metrics["lr"] = float(lr_used)
        metrics["steps"] = float(done)
        metrics["samples"] = float(samples)
        metrics["global_step"] = float(self.global_step)
        metrics["epochs"] = float(epochs_done)
        metrics["buffer_exhausted"] = float(1.0 if stopped_early else 0.0)
        return metrics

    # ------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate_loss(
        self,
        model_or_self: Any = None,
        buffer: Any = None,
        batch_size: Optional[int] = None,
        max_batches: Optional[int] = 50,
    ) -> Dict[str, float]:
        """在 ``buffer`` 上计算平均损失（gate 日志用），不更新参数。

        宽松签名：``evaluate_loss(model, buffer, batch_size)``、
        ``evaluate_loss(buffer, batch_size)``、``evaluate_loss(buffer=buf,
        batch_size=64)`` 都可用。
        """
        # 允许把 buffer 当作第一个位置参数
        if model_or_self is not None and hasattr(model_or_self, "sample_batch"):
            if buffer is not None and not hasattr(buffer, "sample_batch"):
                if batch_size is None:
                    batch_size = buffer
                buffer = model_or_self
            elif buffer is None:
                buffer = model_or_self
            model_or_self = None
        if buffer is None or not hasattr(buffer, "sample_batch"):
            raise ValueError("evaluate_loss requires a buffer")

        if model_or_self is None or model_or_self is self:
            model = self.model
        else:
            model = model_or_self
        model = model.to(self.device)

        batch_size = max(1, int(batch_size or self.cfg.batch_size))
        n_batches = self._steps_per_epoch(buffer, batch_size)
        if max_batches is not None:
            n_batches = max(1, min(n_batches, int(max_batches)))

        was_training = model.training
        model.eval()
        sums = {key: 0.0 for key in LOSS_KEYS}
        top1_sum = 0.0
        samples = 0
        try:
            for _ in range(n_batches):
                batch = self._to_device(buffer.sample_batch(batch_size))
                with self._autocast():
                    losses = self._compute_losses(batch)
                for key in LOSS_KEYS:
                    sums[key] += float(losses[key].detach().float().cpu())
                top1_sum += float(losses["policy_top1"].detach().float().cpu())
                samples += int(batch["obs"].shape[0])
        finally:
            if was_training:
                model.train()

        metrics: Dict[str, float] = {
            key: sums[key] / float(n_batches) for key in LOSS_KEYS
        }
        metrics["policy_top1"] = top1_sum / float(n_batches)
        metrics["batches"] = float(n_batches)
        metrics["samples"] = float(samples)
        return metrics

    # ------------------------------------------------------- state / checkpoint
    def state_dict(self) -> Dict[str, Any]:
        """完整训练状态：model、optimizer、global_step、iteration、cfg。"""
        from dataclasses import asdict

        return {
            "format_version": 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": int(self.global_step),
            "iteration": int(self.iteration),
            "total_steps": int(self.total_steps),
            "cfg": asdict(self.cfg),
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        strict: bool = True,
        restore_cfg: bool = False,
    ) -> "AlphaZeroTrainer":
        """恢复 :meth:`state_dict` 保存的状态；也兼容直接传 model 权重。

        ``restore_cfg=False``（默认）时不恢复检查点里的 ``cfg`` 和 ``total_steps``，
        **以当前配置文件/命令行传入的超参为准**。否则你在配置文件里改的
        ``epochs_per_iter`` / ``lr`` / ``weight_decay`` 会被断点里的旧值悄悄盖掉。
        两者的差异记录在返回的 ``checkpoint_meta["cfg_overrides"]`` 里。
        """
        state = dict(state)
        if "model" not in state:
            # 兼容直接传入 GomokuNet.state_dict() 的权重
            self.model.load_state_dict(state, strict=strict)
            return self

        self.model.load_state_dict(state["model"], strict=strict)
        if "optimizer" in state and state["optimizer"] is not None:
            try:
                self.optimizer.load_state_dict(state["optimizer"])
            except ValueError:
                # 参数集不一致（例如换了模型结构）时丢弃优化器状态，继续训练
                pass

        overrides: Dict[str, Dict[str, Any]] = {}
        if "cfg" in state and isinstance(state["cfg"], dict):
            valid = {f.name for f in fields(TrainConfig)}
            saved = {k: v for k, v in state["cfg"].items() if k in valid}
            if restore_cfg:
                self.cfg = TrainConfig(**saved)
            else:
                for key, old in saved.items():
                    new = getattr(self.cfg, key)
                    if new != old:
                        overrides[key] = {"checkpoint": old, "using": new}
            for group in self.optimizer.param_groups:
                group["weight_decay"] = float(self.cfg.weight_decay)

        self.global_step = int(state.get("global_step", self.global_step))
        self.iteration = int(state.get("iteration", self.iteration))
        if "total_steps" in state:
            ckpt_total = max(1, int(state["total_steps"]))
            if restore_cfg:
                self.total_steps = ckpt_total
            elif ckpt_total != self.total_steps:
                overrides["total_steps"] = {"checkpoint": ckpt_total, "using": self.total_steps}
        self.scheduler = LRSchedule(self.cfg, self.total_steps)
        # 恢复后立刻按断点步数对齐学习率，避免续训第一步前 optimizer.lr 停留在旧值
        for group in self.optimizer.param_groups:
            group["lr"] = self.scheduler.get(self.global_step)
        self._amp_enabled = self._bf16_autocast_available()
        self.checkpoint_meta = {"cfg_overrides": overrides}
        return self

    def save_checkpoint(
        self,
        path: str,
        iteration: Optional[int] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """覆盖式保存完整检查点（不参与 gate，仅用于断点续训）。

        Args:
            path: 目标文件路径；父目录不存在时自动创建。
            iteration: 若给定，则覆盖记录中的 iteration（并同步到 ``self.iteration``）。
            extra: 额外的元数据（如 ``{"generation": 3, "history": [...]}``），
                会一并写入检查点，并在 :meth:`load_checkpoint` 的返回值里带回。
                为保护训练状态，``model`` / ``optimizer`` 等核心键不会被覆盖。

        Returns:
            保存后的绝对路径。
        """
        state = self.state_dict()
        if iteration is not None:
            state["iteration"] = int(iteration)
            self.iteration = int(iteration)
        if extra:
            for key, value in extra.items():
                if key in state:
                    continue  # 不覆盖 model / optimizer / cfg 等核心字段
                state[key] = value
        abs_path = os.path.abspath(path)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(state, abs_path)
        return abs_path

    def load_checkpoint(self, path: str, restore_cfg: bool = False) -> Dict[str, Any]:
        """读取 :meth:`save_checkpoint` 写出的检查点。

        ``restore_cfg=False``（默认）时以当前配置为准，检查点里的旧超参只作为
        差异报告返回（``cfg_overrides``），不会覆盖配置文件。

        Returns:
            不含 ``model`` / ``optimizer`` 张量的元数据字典（含 ``iteration``、
            ``global_step``、``total_steps`` 以及保存时的 ``extra`` 字段），
            便于主循环读取 ``generation`` 等断点信息。训练器本身也已就地恢复。
        """
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:  # 旧版 torch 没有 weights_only 参数
            state = torch.load(path, map_location=self.device)
        self.load_state_dict(state, restore_cfg=restore_cfg)
        meta = {
            key: value
            for key, value in state.items()
            if key not in ("model", "optimizer")
        }
        meta["cfg_overrides"] = dict(getattr(self, "checkpoint_meta", {}).get("cfg_overrides", {}))
        self.checkpoint_meta = meta
        return meta
