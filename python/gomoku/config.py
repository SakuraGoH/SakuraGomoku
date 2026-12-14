"""Central configuration for SakuraGomoku.

Everything the pipeline needs lives here as dataclasses so that a single JSON
file can reproduce a run exactly.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE  # 225
IN_PLANES = 7


@dataclass
class ModelConfig:
    board_size: int = BOARD_SIZE
    in_planes: int = IN_PLANES
    # "transformer" | "cnn"：两套架构都保留，由这个字段切换
    arch: str = "cnn"
    # CNN 的层结构写在独立的 TOML 注册表里（带注释，可自由改块类型/数量/池化位置等）
    arch_file: str = "configs/arch.toml"
    # ---------------- Transformer ----------------
    d_model: int = 192
    n_layers: int = 10
    n_heads: int = 6
    # 前馈瓶颈：d_model -> ffn_bottleneck -> d_model
    ffn_bottleneck: int = 72
    # 潜在瓶颈 token 数（Perceiver 风格全局压缩）
    latent_tokens: int = 12
    bottleneck_every: int = 3
    # QKV 低秩瓶颈（0 = 关闭）
    qkv_bottleneck: int = 0
    rope_base: float = 10000.0
    dropout: float = 0.0
    # 深层辅助价值头（在第 N 层导出辅助 value）
    deep_value_layer: int = 3

    @property
    def tokens(self) -> int:
        return self.board_size * self.board_size


@dataclass
class SearchConfig:
    # PUCT
    c_puct: float = 1.5
    c_puct_root: float = 1.5
    # 根节点探索 bonus：score += root_bonus / (1 + N_child)
    root_bonus: float = 0.02
    # 根节点访问数下限：保证先验最高的 topk 个候选各访问 floor 次
    root_visit_floor: int = 2
    root_floor_topk: int = 8
    # 首访价值（FPU）相对父价值的折扣
    fpu_reduction: float = 0.20
    # 狄利克雷噪声
    dirichlet_alpha: float = 0.03
    dirichlet_eps: float = 0.25
    # 必胜 / 必应剪枝
    prune_forced: bool = True
    # 置换表 / 局面哈希缓存
    tt_enabled: bool = True
    tt_max_entries: int = 1_500_000
    tt_min_visits: int = 2
    # 虚拟损失（并行叶子评估）
    virtual_loss: float = 1.0
    # 搜索预算：每一手按 full_ratio 概率抽签，决定这一手用快速还是完整搜索
    fast_sims: int = 48
    full_sims: int = 256
    full_ratio: float = 0.25
    # 每步收集多少叶子再送 GPU（每局）
    leaves_per_game: int = 16
    # 图搜索：合并树里相同的局面（同一个 MCTS 树内共享节点），减少重复搜索
    graph_search: bool = True
    # 规则：0 = 无禁手（自由五子棋）；1 = 有禁手（仅黑：长连/四四/三三判负）
    rule: int = 0
    # 开局对称剪枝：局面有非平凡对称时，把等价着法合并成一个轨道，
    # 省下的算力用于把开头几手算得更深。
    symmetry_prune: bool = True
    symmetry_ply_limit: int = 6
    # 温度退火
    temp_init: float = 1.0
    temp_moves: int = 12
    temp_final: float = 0.02
    # 1% 强行探索坏棋
    bad_move_prob: float = 0.01
    # “坏棋”定义：在访问数最低的这 proportion 候选里挑
    bad_move_window: float = 0.10
    max_plies: int = NUM_CELLS


@dataclass
class SelfPlayConfig:
    # 每轮对局数只保留在 RunConfig（configs/train.json 的 run.games_per_iter），
    # 这里不再重复定义，避免两个地方互相覆盖。
    # fork 比例：从历史棋谱的中盘继续
    fork_ratio: float = 0.20
    fork_min_ply: int = 10
    fork_max_ply: int = 60
    # 只从 |value| < 该阈值（胜率接近）的中盘开始
    fork_max_abs_value: float = 0.25
    fork_candidates: int = 8
    # 并发进行中的对局数
    concurrent_games: int = 64
    # C++ 搜索的线程数（0 = 自动按容器 CPU 配额，最多 16；1 = 关闭并行）
    threads: int = 0
    max_plies: int = NUM_CELLS
    # SGF / shard
    sgf_dirname: str = "sgf"
    shard_dirname: str = "shards"


@dataclass
class TrainConfig:
    batch_size: int = 512
    epochs_per_iter: int = 10
    max_steps_per_iter: int = 6000
    # 每个 epoch 内部每隔多少步打印一次中间指标（0 = 只在 epoch 结束时打印）
    print_every_steps: int = 50
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 2000
    total_steps: int = 500_000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # 策略目标平滑
    policy_smooth_eps: float = 0.03
    # 损失权重
    policy_weight: float = 1.0
    value_weight: float = 1.0
    short_value_weight: float = 0.30
    margin_weight: float = 0.20
    deep_value_weight: float = 0.20
    bf16: bool = True
    num_workers: int = 8
    # 回放缓冲
    max_shards: int = 40
    # 采样温度权重（默认均匀）
    sample_uniform: bool = True


@dataclass
class GateConfig:
    games: int = 200
    # 新权重胜局数下限
    win_threshold: int = 100
    sims: int = 80
    # 开局随机手数：同一对局（颜色互换的两局）共用同一个随机开局，抵消先手优势
    random_opening_plies: int = 8
    # 开局之后再用温度 1.0 采样多少手，之后转贪心
    temp_moves: int = 6
    concurrent_games: int = 64
    enabled: bool = True


@dataclass
class LoopConfig:
    iterations: int = 200
    device: str = "cuda"
    out_dir: str = "runs/default"
    seed: int = 20261209
    resume: bool = True

    def __post_init__(self) -> None:
        self.out_dir = os.path.abspath(self.out_dir)

    @property
    def weights_dir(self) -> str:
        return os.path.join(self.out_dir, "weights")

    @property
    def checkpoints_dir(self) -> str:
        return os.path.join(self.out_dir, "checkpoints")

    @property
    def data_dir(self) -> str:
        return os.path.join(self.out_dir, "data")

    @property
    def logs_dir(self) -> str:
        return os.path.join(self.out_dir, "logs")


@dataclass
class RunConfig:
    """训练自动命令的调度参数（scripts/train.py 读取）。"""

    games_per_iter: int = 256          # 该轮循环的对局数
    # 10 epochs × 窗口行数 才是单轮消耗量；这里的上限要留足余量，否则训练会中途耗尽数据
    max_reuse_per_row: int = 200       # 每行数据最大复用次数（0 = 不限）
    min_rows_to_train: int = 12000     # 能进入训练的最小数据行数，不够就回到自对弈
    window_rows: int = 250000          # 滑动数据窗口的数据行数（0 = 不限）
    iterations: int = 0                # 0 = 不设上限（由命令行/手动停止决定）
    # 自对弈数据永不删除：只把 window_rows 当成“采样窗口”，文件全部保留，
    # 便于以后换架构时能复用全部历史数据。
    keep_all_data: bool = True
    # 自对弈里「无禁手」对局的比例（0.5 = 两种规则各一半）
    rule_mix: float = 0.5


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    run: RunConfig = field(default_factory=RunConfig)

    # ---------- serialisation ----------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        cfg = cls()
        for f in fields(cls):
            if f.name not in raw:
                continue
            sub = getattr(cfg, f.name)
            if is_dataclass(sub):
                valid = {sf.name for sf in fields(type(sub))}
                for k, v in raw[f.name].items():
                    if k in valid:
                        setattr(sub, k, v)
        return cfg


def merge_section(obj, raw: Dict[str, Any]) -> None:
    """把 JSON 里的一段配置合并进 dataclass 实例（忽略未知键）。"""
    valid = {f.name for f in fields(type(obj))}
    for k, v in raw.items():
        if k in valid:
            setattr(obj, k, v)


def load_config(path: str | None = None) -> Config:
    if path and os.path.exists(path):
        return Config.load(path)
    return Config()
