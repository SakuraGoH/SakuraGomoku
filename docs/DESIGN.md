# SakuraGomoku — 设计概要 / Design Overview

## 中文

15×15 五子棋（Gomoku / 连珠 Renju）AlphaZero 风格自对弈系统：C++ 搜索 + PyTorch 网络与训练。

### 组成

| 部分 | 语言 | 位置 |
|---|---|---|
| 棋盘 / MCTS / 威胁剪枝 / 置换表 / 连珠禁手 | C++17 (pybind11) | `cpp/` |
| 网络（架构 TOML 驱动的卷积 / ConvNeXt / Axial 残差网络） | Python (PyTorch) | `python/gomoku/model*.py`, `arch.py`, `blocks.py` |
| 自对弈驱动 / fork / SGF | Python | `python/gomoku/selfplay.py`, `sgf.py` |
| 数据缓冲 / 对称增强 | Python | `python/gomoku/replay.py` |
| 训练（AdamW + warmup/cosine，多尺度价值损失） | Python | `python/gomoku/trainer.py` |
| gate / 主循环 / 检查点 | Python | `python/gomoku/gate.py`, `loop.py` |
| 推理后端 | Python | `python/gomoku/evaluator.py`, `onnx_eval.py`, `engine_core.py` |
| GTP / JSON-Lines 服务器 | Python | `scripts/gtp_server.py`, `python/gomoku/engine_server.py` |

### 关键约定

- 棋盘 15×15，`NUM_CELLS = 225`；观测张量 `(B, 7, 15, 15)` float32：
  - 0：当前行棋方棋子
  - 1：对手棋子
  - 2：对手上一手（最近一手）one-hot
  - 3：再上一手（当前行棋方上一手）one-hot
  - 4：行棋方颜色（1 = 黑，0 = 白）
  - 5：手数 / 225
  - 6：棋盘掩码（棋盘内恒为 1，用来区分“棋盘外”和“空点”）
- 动作索引 `action = y * 15 + x`；价值 `v` 相对当前行棋方，`+1` = 当前行棋方胜。
- 规则：
  - `free`：无禁手，任一方五连及以上获胜。
  - `renju`：黑棋长连 / 四四 / 三三为禁手（落禁手直接判负）；黑棋必须恰好五连获胜；白棋五连及以上获胜；成五优先于禁手。禁手判定使用标准 `ForbiddenPointFinder` 实现（`cpp/src/forbidden_finder.*`），且必胜/必应剪枝会过滤掉黑棋的禁手“成五点”。
- 搜索：PUCT、必胜/必应剪枝、置换表、图搜索（树内相同局面合并为 DAG）、虚拟损失、根节点访问下限/探索 bonus、Dirichlet 噪声、树复用、批量叶子收集。根节点可选对称剪枝（开局合并对称着法）。
- 网络：结构由 `configs/arch*.toml` 描述；块类型有 `bottleneck`、`nested`（KataGo 风格嵌套瓶颈 NBT：1x1 C→C/2，两组两层 3x3 嵌套残差，1x1 C/2→C，外层残差）、`basic`、`conv`、`convnext`、`axial`，均可选 `gpool` 全局池化分支；策略头输出 225 个着法 logits；价值头有 `value` / `value_short` / `margin` / `value_deep` 四个输出。默认架构为 `configs/arch_b12c256_nbt_axial.toml`（8 NBT + 2 Axial + 2 NBT）。
- 权重：`.pt` 文件内含 `free` / `renju` 两套参数（`models.free` / `models.renju`）及 `arch_spec`；`--rule` 选择其中一套。命名 `sakura-b<块数>c<通道>-<架构标签>-s<步数>-d<样本数>.pt`，架构标签见 `naming.py`。
- 训练：自对弈（`rule_mix` 混合 free/renju）→ SGF / shard → 训练 → checkpoint → 导出候选 → gate（与当前最强权重对局，胜场达标后晋升）→ 下一轮。检查点每轮覆盖，不参与晋升；权重晋升时新增文件、不覆盖旧文件。
- 推理后端只有：

  | 后端 | 实现 |
  |---|---|
  | `cuda` | PyTorch CUDA |
  | `cpu` | ONNX Runtime CPU (AVX2) |
  | `generic` | 跨厂商 GPU 后端，自动回落：ONNX Runtime GPU provider（CUDA/NVIDIA → ROCm/AMD → DirectML → OpenVINO EP）→ 原生 OpenVINO GPU（Intel，OpenCL）→ PyTorch CUDA → ONNX Runtime CPU |
  | `onnx` | `generic` 的别名 |

  多卡推理用 `--gpus 0,1`（或 `all`）；CUDA / generic 后端的 PyTorch 与 ONNX Runtime 路径会把评估 batch 分到多张卡。不包含 TensorRT、NPU 后端。

## English

An AlphaZero-style self-play system for 15×15 Gomoku and Renju: C++ search plus PyTorch networks and training.

### Components

| Part | Language | Location |
|---|---|---|
| Board / MCTS / threat pruning / transposition table / forbidden moves | C++17 (pybind11) | `cpp/` |
| Networks (TOML-driven residual CNNs with ConvNeXt/Axial blocks) | Python (PyTorch) | `python/gomoku/model*.py`, `arch.py`, `blocks.py` |
| Self-play driver / fork / SGF | Python | `python/gomoku/selfplay.py`, `sgf.py` |
| Replay buffer / symmetry augmentation | Python | `python/gomoku/replay.py` |
| Training (AdamW + warmup/cosine, multi-horizon value losses) | Python | `python/gomoku/trainer.py` |
| Gate / main loop / checkpoints | Python | `python/gomoku/gate.py`, `loop.py` |
| Inference backends | Python | `python/gomoku/evaluator.py`, `onnx_eval.py`, `engine_core.py` |
| GTP / JSON-Lines servers | Python | `scripts/gtp_server.py`, `python/gomoku/engine_server.py` |

### Conventions

- 15×15 board, `NUM_CELLS = 225`; observation tensor `(B, 7, 15, 15)` float32:
  - 0: side-to-move stones
  - 1: opponent stones
  - 2: opponent's last move (one-hot)
  - 3: the move before that (one-hot)
  - 4: side-to-move colour (1 = black, 0 = white)
  - 5: ply / 225
  - 6: board mask (1 inside the board, to distinguish outside-board padding from empty points)
- Action index `action = y * 15 + x`; value `v` is relative to the side to move, `+1` = side-to-move wins.
- Rules:
  - `free`: no forbidden moves; five or more in a row wins for either side.
  - `renju`: overline / double-four / double-three are forbidden for black (playing one loses immediately); black wins with exactly five; white wins with five or more; five takes precedence over forbidden shapes. Forbidden moves are checked with the standard `ForbiddenPointFinder` implementation (`cpp/src/forbidden_finder.*`), and forced-win / must-block pruning filters out forbidden black "winning points".
- Search: PUCT, forced-win / must-block pruning, transposition table, graph search (merging identical positions as a DAG), virtual loss, root visit floor / exploration bonus, Dirichlet noise, tree reuse, batched leaf collection. Optional root symmetry pruning merges equivalent opening moves.
- Network: structure is described by `configs/arch*.toml`. Block types: `bottleneck`, `nested` (KataGo-style nested bottleneck NBT: 1x1 C→C/2, two nested residual groups of two 3x3 convs at C/2, 1x1 C/2→C, outer residual), `basic`, `conv`, `convnext`, `axial`, each with an optional `gpool` global-pooling branch. The policy head outputs 225 move logits; value heads are `value` / `value_short` / `margin` / `value_deep`. Default architecture: `configs/arch_b12c256_nbt_axial.toml` (8 NBT + 2 Axial + 2 NBT).
- Weights: each `.pt` stores both `free` and `renju` parameter sets (`models.free` / `models.renju`) plus `arch_spec`; `--rule` selects one. Naming: `sakura-b<blocks>c<channels>-<arch-tag>-s<steps>-d<samples>.pt` (see `naming.py`).
- Training: self-play (`rule_mix` mixes free/renju) → SGF / shards → training → checkpoint → export candidate → gate (plays the current best; promotion on enough wins) → next iteration. Checkpoints are overwritten each round and never promoted; promoted weights are added as new files without overwriting older ones.
- Only three inference backends are provided:

  | Backend | Implementation |
  |---|---|
  | `cuda` | PyTorch CUDA |
  | `cpu` | ONNX Runtime CPU (AVX2) |
  | `generic` | Vendor-agnostic GPU backend with fallback: ONNX Runtime GPU provider (CUDA/NVIDIA → ROCm/AMD → DirectML → OpenVINO EP) → native OpenVINO GPU (Intel, OpenCL) → PyTorch CUDA → ONNX Runtime CPU |
  | `onnx` | Alias of `generic` |

  Multi-GPU inference: `--gpus 0,1` (or `all`); the PyTorch and ONNX Runtime paths of the CUDA / generic backends split each evaluation batch across the listed GPUs. TensorRT and NPU backends are not included.
