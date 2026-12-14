"""CPU 测试：GomokuNet（2D RoPE / 瓶颈 / 多头输出）与 AlphaZeroTrainer。

运行方式::

    cd D:\\SakuraGomoku
    python tests/test_model_trainer.py

全部使用 CPU、只用 torch / numpy，不依赖 pytest。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

# 让 `import gomoku` 指向仓库里的 python/ 目录
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))

from gomoku.config import ModelConfig, TrainConfig  # noqa: E402
from gomoku import features  # noqa: E402
from gomoku.model import GomokuNet, apply_2d_rope, build_2d_rope_cache  # noqa: E402
from gomoku.trainer import (  # noqa: E402
    AlphaZeroTrainer,
    LRSchedule,
    legal_mask_from_obs,
    policy_target_smooth,
)

DEVICE = "cpu"

# 小配置：覆盖所有结构（低秩 QKV + latent 瓶颈 + 深层价值），但跑得快
SMALL_CFG = ModelConfig(
    d_model=64,
    n_layers=4,
    n_heads=4,
    ffn_bottleneck=24,
    latent_tokens=4,
    bottleneck_every=2,
    qkv_bottleneck=8,
    rope_base=10000.0,
    dropout=0.0,
    deep_value_layer=2,
)


def _make_obs(batch: int = 2, seed: int = 0) -> torch.Tensor:
    """构造合法观测：若干随机棋子 + 颜色 / 手数平面。"""
    g = torch.Generator().manual_seed(seed)
    obs = torch.zeros(batch, features.IN_PLANES, 15, 15)
    for b in range(batch):
        moves = torch.randperm(225, generator=g)[:8]
        for j, a in enumerate(moves.tolist()):
            obs[b, j % 2, a // 15, a % 15] = 1.0
        obs[b, 4] = float(b % 2)      # 行棋方颜色
        obs[b, 5] = 8.0 / 225.0       # 手数 / 225
    return obs


# ---------------------------------------------------------------------------
# 1. 前向形状 / dtype
# ---------------------------------------------------------------------------
def test_forward_shapes_and_dtypes() -> None:
    torch.manual_seed(0)
    model = GomokuNet(SMALL_CFG).to(DEVICE).eval()
    obs = _make_obs(2)
    with torch.no_grad():
        out = model(obs)

    expected_keys = {"policy", "value", "value_short", "margin", "value_deep"}
    assert set(out.keys()) == expected_keys, out.keys()
    assert out["policy"].shape == (2, 225), out["policy"].shape
    for key in ("value", "value_short", "margin", "value_deep"):
        assert out[key].shape == (2,), (key, out[key].shape)
        # tanh 输出必须在 [-1, 1]
        assert float(out[key].abs().max()) <= 1.0 + 1e-6, (key, out[key])
    assert out["policy"].dtype == torch.float32
    for key, tensor in out.items():
        assert torch.isfinite(tensor).all(), f"{key} 出现非有限值"

    # param_count 为正且等于 parameter 数
    n = model.param_count()
    assert n > 0 and n == sum(p.numel() for p in model.parameters())
    print(f"    small 配置参数量: {n:,}")

    default_model = GomokuNet(ModelConfig())
    print(f"    默认配置参数量: {default_model.param_count():,}")
    assert default_model.param_count() > 1_000_000

    # bf16 推理
    model_bf16 = GomokuNet(SMALL_CFG).to(DEVICE).to(torch.bfloat16).eval()
    with torch.no_grad():
        out_bf16 = model_bf16(obs.to(torch.bfloat16))
    for key, tensor in out_bf16.items():
        assert tensor.dtype == torch.bfloat16, (key, tensor.dtype)
        assert torch.isfinite(tensor).all(), f"bf16 {key} 非有限"
    print("    bf16 推理: OK")

    # float16 推理
    model_fp16 = GomokuNet(SMALL_CFG).to(DEVICE).to(torch.float16).eval()
    with torch.no_grad():
        out_fp16 = model_fp16(obs.half())
    for key, tensor in out_fp16.items():
        assert tensor.dtype == torch.float16, (key, tensor.dtype)
        assert torch.isfinite(tensor).all(), f"fp16 {key} 非有限"
    print("    fp16 推理: OK")

    # torch.autocast（CPU 上用 bf16 验证兼容性；float32 权重 + autocast）
    model_fp32 = GomokuNet(SMALL_CFG).to(DEVICE).eval()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_amp = model_fp32(obs)
    assert torch.isfinite(out_amp["policy"]).all()
    print(f"    autocast(cpu, bf16) 推理: OK (policy dtype={out_amp['policy'].dtype})")

    # forward_features 辅助接口
    with torch.no_grad():
        board_tokens, latent_tokens = model.forward_features(obs)
    assert board_tokens.shape == (2, 225, SMALL_CFG.d_model)
    assert latent_tokens.shape == (2, SMALL_CFG.latent_tokens, SMALL_CFG.d_model)
    print("    forward_features: OK")


# ---------------------------------------------------------------------------
# 2. 2D RoPE：范数保持、非恒等、位置相关、x/y 分离
# ---------------------------------------------------------------------------
def test_rope_2d() -> None:
    torch.manual_seed(0)
    head_dim = 16
    q = torch.randn(2, 4, 225, head_dim)
    k = torch.randn(2, 4, 225, head_dim)

    q_rot, k_rot = apply_2d_rope(q, k)
    assert q_rot.shape == q.shape and k_rot.shape == k.shape

    q_norm_err = (q.norm(dim=-1) - q_rot.norm(dim=-1)).abs().max().item()
    k_norm_err = (k.norm(dim=-1) - k_rot.norm(dim=-1)).abs().max().item()
    assert q_norm_err < 1e-4, q_norm_err
    assert k_norm_err < 1e-4, k_norm_err
    print(f"    RoPE 前后范数最大误差: q={q_norm_err:.3e}, k={k_norm_err:.3e}")

    # 不是恒等变换
    delta = (q_rot - q).abs().max().item()
    assert delta > 1e-3, delta
    print(f"    RoPE 非恒等（|rot - orig|max = {delta:.4f}）")

    # 所有位置共享同一个输入向量 => 旋转后必须随位置不同而不同
    base = torch.randn(1, 1, 1, head_dim)
    same = base.expand(1, 1, 225, head_dim).clone()
    same_rot, _ = apply_2d_rope(same, same)
    # (x=0,y=0) 角度为 0，旋转是恒等
    assert torch.allclose(same_rot[0, 0, 0], base[0, 0, 0], atol=1e-5)
    # x=1,y=0（index=1）与 x=0,y=1（index=15）得到不同旋转
    assert not torch.allclose(same_rot[0, 0, 1], same_rot[0, 0, 15], atol=1e-6)
    # 同一行不同 x 也不同
    assert not torch.allclose(same_rot[0, 0, 1], same_rot[0, 0, 2], atol=1e-6)
    # 同一列不同 y 也不同
    assert not torch.allclose(same_rot[0, 0, 15], same_rot[0, 0, 30], atol=1e-6)
    print("    RoPE 位置相关（x/y 分别旋转）: OK")

    # 缓存的形状与坐标约定
    cos, sin = build_2d_rope_cache(15, head_dim, 10000.0, torch.device("cpu"), torch.float32)
    assert cos.shape == (225, head_dim // 2)
    assert sin.shape == (225, head_dim // 2)
    # token index = y * 15 + x：index 1 的 x 角度应大于 0，y 角度为 0
    half = head_dim // 2
    pairs = half // 2
    assert cos[1, 0] < 1.0  # cos(angle) < 1
    assert abs(sin[1, 0] - np.sin(np.arccos(cos[1, 0].item()))) < 1e-5
    # 最后一个 token：x=14, y=14，x 半区与 y 半区都应该旋转
    assert not np.isclose(cos[224, 0].item(), 1.0)
    assert not np.isclose(cos[224, pairs].item(), 1.0)
    print("    RoPE 缓存形状 / 坐标映射: OK")

    # 换 base 会改变编码
    q_rot2, _ = apply_2d_rope(q, k, base=100.0)
    assert not torch.allclose(q_rot, q_rot2, atol=1e-6)

    # head_dim 必须能被 4 整除
    try:
        apply_2d_rope(torch.randn(1, 1, 225, 6), torch.randn(1, 1, 225, 6))
    except ValueError:
        pass
    else:
        raise AssertionError("head_dim 不能被 4 整除时应抛 ValueError")
    print("    非法 head_dim 校验: OK")


# ---------------------------------------------------------------------------
# 3. 参数梯度存在且有限
# ---------------------------------------------------------------------------
def test_gradients() -> None:
    torch.manual_seed(0)
    model = GomokuNet(SMALL_CFG).to(DEVICE).train()
    obs = _make_obs(4, seed=3)
    out = model(obs)
    loss = (
        out["policy"].pow(2).mean()
        + out["value"].pow(2).mean()
        + out["value_short"].pow(2).mean()
        + out["margin"].pow(2).mean()
        + out["value_deep"].pow(2).mean()
    )
    loss.backward()

    missing = [
        name for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing, f"缺少梯度: {missing[:10]}"
    bad = [
        name for name, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not bad, f"梯度非有限: {bad[:10]}"
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    {sum(1 for _ in model.parameters())} 个参数张量 / {total:,} 个参数全部有有限梯度")


# ---------------------------------------------------------------------------
# 假回放缓冲
# ---------------------------------------------------------------------------
class FakeBuffer:
    """固定数据集的回放缓冲替身：随机 obs / policy / z，``sample_batch`` 有放回采样。

    数据集固定且较小（默认 n=8），20 步训练可以在同一批随机目标上明显降低 loss；
    同时保留真实的随机策略目标与 z，用于验证损失函数与优化器行为。
    """

    def __init__(self, n: int = 8, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.n = n
        obs = torch.zeros(n, features.IN_PLANES, 15, 15)
        for i in range(n):
            moves = torch.randperm(225, generator=g)[:8]
            for j, a in enumerate(moves.tolist()):
                obs[i, j % 2, a // 15, a % 15] = 1.0
            obs[i, 4] = float(i % 2)          # 黑 / 白交替
            obs[i, 5] = 8.0 / 225.0
        legal = legal_mask_from_obs(obs)
        # 每个样本在合法点里随机取一个 one-hot 作为搜索策略目标
        picks = torch.multinomial(legal.float(), 1, generator=g).squeeze(-1)
        policy = torch.zeros(n, 225)
        policy[torch.arange(n), picks] = 1.0
        self.obs = obs
        self.policy = policy
        self.legal = legal
        self.z = torch.randint(0, 3, (n,), generator=g).float() - 1.0   # {-1, 0, +1}
        self.score = torch.rand(n, generator=g) * 2.0 - 1.0
        self.root_value = torch.rand(n, generator=g) * 2.0 - 1.0
        self._gen = torch.Generator().manual_seed(seed + 1)

    def __len__(self) -> int:
        return self.n

    def sample_batch(self, batch_size: int) -> dict:
        idx = torch.randint(0, self.n, (int(batch_size),), generator=self._gen)
        return {
            "obs": self.obs[idx],
            "policy": self.policy[idx],
            "z": self.z[idx],
            "score": self.score[idx],
            "root_value": self.root_value[idx],
            "legal_mask": self.legal[idx],
        }


# ---------------------------------------------------------------------------
# 4. 训练 20 步 + 学习率 warmup / cosine
# ---------------------------------------------------------------------------
def test_training_and_lr() -> None:
    # ---- 4a. 损失辅助函数 ----
    obs = _make_obs(1)
    legal = legal_mask_from_obs(obs)
    assert legal.shape == (1, 225)
    assert legal.sum().item() == 225 - 8  # 8 个子
    full = torch.zeros(1, features.IN_PLANES, 15, 15)
    assert legal_mask_from_obs(full).all()
    print("    legal_mask_from_obs: OK")

    target = torch.zeros(2, 225)
    target[0, 0] = 1.0                       # 非法点（obs[0] 的 0 号格是棋子）
    target[1, 100] = 1.0                     # 合法点
    legal2 = torch.ones(2, 225, dtype=torch.bool)
    legal2[0, 0] = False
    smoothed = policy_target_smooth(target, legal2, eps=0.03)
    assert torch.allclose(smoothed.sum(-1), torch.ones(2), atol=1e-6)
    assert smoothed[0, 0].item() == 0.0
    assert (smoothed[0, legal2[0]] > 0).all()
    print("    policy_target_smooth: OK")

    # ---- 4b. 学习率曲线 ----
    cfg = TrainConfig(
        batch_size=8,
        epochs_per_iter=2,
        max_steps_per_iter=1,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=10,
        total_steps=40,
        weight_decay=0.01,
        grad_clip=1.0,
        policy_smooth_eps=0.03,
        policy_weight=1.0,
        value_weight=1.0,
        short_value_weight=0.30,
        margin_weight=0.20,
        deep_value_weight=0.20,
        bf16=True,       # CPU 上应自动关闭 autocast
        num_workers=0,
    )
    schedule = LRSchedule(cfg, total_steps=40)
    checks = [0, 5, 9, 10, 20, 39, 40, 100]
    lrs = [schedule.get(s) for s in checks]
    print("    LR 曲线: " + ", ".join(f"step{s}={lr:.3e}" for s, lr in zip(checks, lrs)))
    assert abs(schedule.get(0) - cfg.lr * 0.01) < 1e-12
    assert all(lrs[i] < lrs[i + 1] for i in range(2))          # warmup 上升
    assert abs(schedule.get(10) - cfg.lr) < 1e-12              # warmup 结束 = peak
    assert abs(schedule.get(40) - cfg.min_lr) < 1e-12          # 到达 min_lr
    assert abs(schedule.get(100) - cfg.min_lr) < 1e-12         # 超过 total 后保持
    after = [schedule.get(s) for s in range(10, 41)]
    assert all(after[i] >= after[i + 1] - 1e-12 for i in range(len(after) - 1))
    print("    LR warmup / 余弦 / 下限保持: OK")

    # ---- 4c. 20 步训练（每步单独记录 loss，便于观察下降）----
    torch.manual_seed(0)
    buffer = FakeBuffer(n=8)  # 固定小数据集：20 步内能明显拟合随机目标
    model = GomokuNet(SMALL_CFG)
    trainer = AlphaZeroTrainer(model, cfg, device=DEVICE, total_steps=40)
    assert trainer.scheduler is not None
    losses = []
    lr_at = []
    t0 = time.time()
    for step in range(20):
        metrics = trainer.train_iteration(buffer, iteration=step)
        assert set(metrics) >= {
            "loss", "policy_loss", "value_loss", "short_loss",
            "margin_loss", "deep_loss", "policy_top1", "lr", "steps", "samples",
        }, metrics.keys()
        for key in ("loss", "policy_loss", "value_loss", "short_loss",
                    "margin_loss", "deep_loss", "policy_top1"):
            assert np.isfinite(metrics[key]), (step, key, metrics[key])
        assert 0.0 <= metrics["policy_top1"] <= 1.0, metrics["policy_top1"]
        assert metrics["steps"] == 1.0
        assert metrics["samples"] == 8.0
        losses.append(metrics["loss"])
        lr_at.append(metrics["lr"])
        if step in (0, 4, 9, 10, 15, 19):
            print(f"    step {step:2d}: loss={metrics['loss']:.4f} lr={metrics['lr']:.6f}")
    elapsed = time.time() - t0
    assert trainer.global_step == 20
    print(f"    20 步训练耗时 {elapsed:.2f}s；loss: first={losses[0]:.4f} "
          f"min={min(losses):.4f} last={losses[-1]:.4f}")
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    # 训练器的 lr 必须与 schedule 对齐（每步 step 从 0 开始）
    for step in (0, 5, 10, 19):
        assert abs(lr_at[step] - schedule.get(step)) < 1e-12, (step, lr_at[step], schedule.get(step))
    print("    20 步 loss 下降 / lr 与 schedule 对齐: OK")

    # ---- 4d. epoch 长度与 max_steps 上限 ----
    cfg2 = TrainConfig(
        batch_size=8, epochs_per_iter=2, max_steps_per_iter=7,
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=40,
    )
    torch.manual_seed(0)
    trainer2 = AlphaZeroTrainer(GomokuNet(SMALL_CFG), cfg2, device=DEVICE, total_steps=40)
    epoch_buffer = FakeBuffer(n=96)  # 96 // 8 = 每 epoch 12 步
    metrics2 = trainer2.train_iteration(epoch_buffer, iteration=0)
    assert metrics2["steps"] == 7.0, metrics2
    assert metrics2["samples"] == 7.0 * 8
    # len(buffer)=96, batch=8 => 每 epoch 12 步；2 epoch 应被 max_steps=7 截断
    print("    epoch / max_steps 上限: OK")

    # ---- 4e. evaluate_loss ----
    eval_metrics = trainer.evaluate_loss(model, buffer, 16)
    assert set(eval_metrics) >= {"loss", "policy_loss", "value_loss"}
    assert np.isfinite(eval_metrics["loss"])
    eval_metrics2 = trainer.evaluate_loss(buffer, 16)  # 宽松签名
    assert np.isfinite(eval_metrics2["loss"])
    print(f"    evaluate_loss: loss={eval_metrics['loss']:.4f} "
          f"(batches={eval_metrics['batches']:.0f})")


# ---------------------------------------------------------------------------
# 5. checkpoint 保存 / 加载后输出一致
# ---------------------------------------------------------------------------
def test_checkpoint_roundtrip() -> None:
    torch.manual_seed(0)
    cfg = TrainConfig(
        batch_size=8, epochs_per_iter=1, max_steps_per_iter=1,
        lr=1e-3, min_lr=1e-4, warmup_steps=4, total_steps=40,
        weight_decay=0.01, grad_clip=1.0,
    )
    buffer = FakeBuffer(n=32)
    model_a = GomokuNet(SMALL_CFG)
    trainer_a = AlphaZeroTrainer(model_a, cfg, device=DEVICE, total_steps=40)
    for i in range(3):
        trainer_a.train_iteration(buffer, iteration=i)

    fixed_obs = _make_obs(3, seed=7)
    model_a.eval()
    with torch.no_grad():
        ref = model_a(fixed_obs)
    ref = {k: v.clone() for k, v in ref.items()}

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "checkpoints", "iter_000003.pt")
        returned = trainer_a.save_checkpoint(path, iteration=3, extra={"generation": 2})
        assert returned == os.path.abspath(path)
        assert os.path.isfile(path)
        assert trainer_a.iteration == 3

        # 新模型：先用不同 seed 初始化，确保加载前权重不同
        torch.manual_seed(12345)
        model_b = GomokuNet(SMALL_CFG)
        # 默认策略：以当前传入的配置为准，检查点里的旧超参只报告、不覆盖
        new_cfg = TrainConfig(
            batch_size=8, epochs_per_iter=1, max_steps_per_iter=1, lr=0.5, total_steps=99
        )
        trainer_b = AlphaZeroTrainer(model_b, new_cfg, device=DEVICE, total_steps=99)
        meta = trainer_b.load_checkpoint(path)

        assert meta["iteration"] == 3
        assert meta["global_step"] == 3
        assert meta["total_steps"] == 40
        assert meta["generation"] == 2          # extra 元数据被带回
        assert "model" not in meta and "optimizer" not in meta
        assert trainer_b.global_step == trainer_a.global_step == 3
        assert trainer_b.iteration == 3
        # 配置优先：仍是构造时传入的值，检查点里的旧值被忽略
        assert trainer_b.cfg.lr == 0.5
        assert trainer_b.cfg.epochs_per_iter == 1
        assert trainer_b.total_steps == 99
        overrides = meta["cfg_overrides"]
        assert overrides["lr"]["checkpoint"] == cfg.lr, overrides
        assert overrides["total_steps"]["checkpoint"] == 40, overrides
        print("    续训以配置为准，旧超参只做差异报告: OK")

        # restore_cfg=True 时才恢复检查点超参
        trainer_b2 = AlphaZeroTrainer(
            GomokuNet(SMALL_CFG), new_cfg, device=DEVICE, total_steps=99
        )
        trainer_b2.load_checkpoint(path, restore_cfg=True)
        assert trainer_b2.cfg.lr == cfg.lr
        assert trainer_b2.cfg.batch_size == cfg.batch_size
        assert trainer_b2.total_steps == 40
        assert trainer_b2.scheduler.get(3) == trainer_a.scheduler.get(3)
        print("    restore_cfg=True 时恢复检查点超参: OK")

        # 参数逐元素一致
        state_a = trainer_a.model.state_dict()
        state_b = trainer_b.model.state_dict()
        assert state_a.keys() == state_b.keys()
        for key in state_a:
            assert torch.equal(state_a[key], state_b[key]), f"参数 {key} 不一致"
        print(f"    checkpoint 往返参数一致（{len(state_a)} 个张量）")

        # 前向输出逐元素一致
        model_b.eval()
        with torch.no_grad():
            got = model_b(fixed_obs)
        for key in ref:
            assert torch.equal(ref[key], got[key]), f"输出 {key} 不一致"
        print("    checkpoint 加载后前向输出逐元素一致: OK")

        # 继续训练一步，global_step 正常递增
        trainer_b.model.train()
        metrics = trainer_b.train_iteration(buffer, iteration=4)
        assert trainer_b.global_step == 4
        assert np.isfinite(metrics["loss"])
        print(f"    恢复后继续训练: global_step=4, loss={metrics['loss']:.4f}")

        # state_dict / load_state_dict 直接往返（不落盘）
        torch.manual_seed(999)
        model_c = GomokuNet(SMALL_CFG)
        trainer_c = AlphaZeroTrainer(model_c, cfg, device=DEVICE, total_steps=40)
        trainer_c.load_state_dict(trainer_a.state_dict())
        assert trainer_c.global_step == 3
        with torch.no_grad():
            got_c = model_c.eval()(fixed_obs)
        for key in ref:
            assert torch.allclose(ref[key], got_c[key], atol=0, rtol=0), key
        print("    state_dict / load_state_dict 直接往返: OK")

        # 续训时配置文件优先：检查点里的旧超参不得覆盖当前配置
        saved_cfg = dict(trainer_a.state_dict()["cfg"])
        saved_cfg["epochs_per_iter"] = 10
        model_d = GomokuNet(SMALL_CFG)
        trainer_d = AlphaZeroTrainer(
            model_d, TrainConfig(epochs_per_iter=2), device=DEVICE, total_steps=40
        )
        state_d = dict(trainer_a.state_dict())
        state_d["cfg"] = saved_cfg
        trainer_d.load_state_dict(state_d)
        assert trainer_d.cfg.epochs_per_iter == 2, trainer_d.cfg.epochs_per_iter
        assert trainer_d.global_step == 3
        overrides = getattr(trainer_d, "checkpoint_meta", {}).get("cfg_overrides", {})
        assert overrides.get("epochs_per_iter", {}).get("checkpoint") == 10, overrides
        print("    续训时配置优先（epochs 未被检查点覆盖）: OK")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    tests = [
        ("前向形状 / dtype / bf16 / fp16 / autocast", test_forward_shapes_and_dtypes),
        ("2D RoPE 范数 / 位置 / 非恒等", test_rope_2d),
        ("参数梯度存在且有限", test_gradients),
        ("20 步训练 + warmup / cosine", test_training_and_lr),
        ("checkpoint 保存 / 加载", test_checkpoint_roundtrip),
    ]
    failed = 0
    t_start = time.time()
    for index, (name, fn) in enumerate(tests, 1):
        print(f"[{index}/{len(tests)}] {name}")
        t0 = time.time()
        try:
            fn()
        except Exception:
            failed += 1
            print(f"    FAILED ({time.time() - t0:.2f}s)")
            traceback.print_exc()
        else:
            print(f"    PASSED ({time.time() - t0:.2f}s)")
        print()
    total = time.time() - t_start
    if failed:
        print(f"== {failed}/{len(tests)} 个测试失败，总耗时 {total:.2f}s ==")
        return 1
    print(f"== 全部 {len(tests)} 个测试通过，总耗时 {total:.2f}s ==")
    return 0


if __name__ == "__main__":
    torch.manual_seed(20261209)
    sys.exit(main())
