# SakuraGomoku

15×15 五子棋（Gomoku / 连珠 Renju）AlphaZero 风格自对弈训练与推理系统：**搜索用 C++，网络与训练用 PyTorch**。

An AlphaZero-style self-play training and inference system for 15×15 Gomoku and Renju: **C++ search, PyTorch network and training**.

> 本仓库只包含推理代码、训练代码、三份最新权重与相关文档。  
> This repository only ships inference code, training code, the three latest weights, and documentation.

---

## 中文

### 不包含的内容

以下部分已经移除或未上传，避免仓库臃肿：

- 图形界面（Tkinter GUI）
- Botzone 单文件机器人
- Gomocup 打包与编译脚本
- 训练数据（自对弈 shard、SGF、合并数据集，约 3 GB）与训练日志
- 对局 / 匹配（match）脚本、对局结果与棋谱
- 专用推理后端（TensorRT、NPU 等）不再提供；推理后端只保留 CUDA、CPU 与通用后端（通用后端会自适应 NVIDIA / AMD / Intel 显卡）

### 目录结构

```
cpp/src/                  C++17 搜索内核（棋盘、MCTS、禁手判定、pybind11 绑定）
python/gomoku/            网络、特征、训练、自对弈、回放缓冲、gate、引擎
scripts/                  GTP / JSON-Lines 推理服务器、训练入口、编译脚本
configs/                  网络架构（arch*.toml）与训练/自对弈/gate 配置
tests/                    单元测试
docs/                     设计、Lizzie 接入、引擎协议（中英双语）
*.pt                      根目录下的三份最新权重
```

### 权重

| 文件 | 架构 | 最新 step | 累计样本（step × batch） |
|---|---|---:|---:|
| `sakura-b12c128-cnn-s33148-d16971776.pt` | b12c128（12 个瓶颈块 × 128 通道） | 33,148 | 16,971,776（batch 512） |
| `sakura-b12c256-cnn-s80000-d81920000.pt` | b12c256（12 个瓶颈块 × 256 通道） | 80,000 | 81,920,000（batch 1024） |
| `sakura-b8c256-cna-s60000-d61440000.pt` | b8c256 CNA（6 ConvNeXt + 2 Axial，256 通道） | 60,000 | 61,440,000（batch 1024） |

权重命名规则（`python/gomoku/naming.py`）：

```
sakura-b<块数>c<通道>-<架构标签>-s<优化步数>-d<累计样本数>.pt
```

架构标签：`cnn` = 纯卷积残差网络；`cna` = ConvNeXt + Axial 注意力。  
权重文件同时保存 `free`（无禁手）与 `renju`（有禁手）两个规则头，推理时用 `--rule {free,renju}` 选择；文件中的 `global_step` 用于命名。`sakura-b8c256-cna-s60000...` 中 renju 头为 step 60,000、free 头为 step 58,000。

> 训练历史、规则修复记录见下文「训练历史」。权重可直接用于推理；训练默认从随机初始化开始，不会自动加载根目录权重。

### 安装

需要 Python 3.9+、PyTorch；推理后端说明：

| `--backend` | 实现 | 依赖 | 说明 |
|---|---|---|---|
| `cuda` | PyTorch + CUDA | 带 CUDA 的 `torch` | 强制使用 CUDA；无 CUDA 时报错 |
| `cpu` | ONNX Runtime CPU (AVX2) | `onnxruntime` | 仅 CPU；首次导出 ONNX（缓存到 `runs/onnx/`） |
| `generic` | 跨厂商 GPU 后端，自动回落 | `onnxruntime`（CPU 版或对应显卡的 GPU 版）+ `torch`；`openvino` 可选 | 默认。依次尝试：ONNX Runtime GPU provider（CUDA/NVIDIA → ROCm/AMD → DirectML/Windows → OpenVINO EP/Intel）→ 原生 OpenVINO GPU（Intel，OpenCL）→ PyTorch CUDA → ONNX Runtime CPU |
| `onnx` / `openvino` / `torch` | `generic` 的别名 | — | 兼容旧命令与旧版 GUI/exe（旧名 `openvino`、`torch` 都走 `generic`） |

多卡推理：`--gpus 0,1`（逗号分隔的卡号）或 `--gpus all`。`cuda` 与 `generic` 后端的 PyTorch / ONNX Runtime 路径会把每次评估的 batch 分到多张卡并行；不传时使用单卡。

```bash
python -m pip install -r requirements.txt
# Linux / macOS
bash scripts/build_cpp.sh
# Windows (PowerShell, 需要 MSVC)
pwsh -File scripts/build_cpp.ps1
```

GPU 版 ONNX Runtime 按显卡选装（替代 `onnxruntime`）：NVIDIA 用 `onnxruntime-gpu`；Windows 任意 DX12 显卡用 `onnxruntime-directml`；AMD ROCm 用对应的 ROCm 版 ONNX Runtime；Intel GPU 可装 `onnxruntime-openvino`，或安装 `openvino` 使用原生 GPU 回落。不安装 GPU 版时 `generic` 会回落到 CPU。导出 ONNX 需要 Python 包 `onnx`（已列在 `requirements.txt`）。

编译成功后会生成 `python/gomoku/_gomoku_cpp.<平台扩展名>`（C++ MCTS）。不编译时可以用 `--engine python`，但速度慢很多。

### 依赖与注意事项

- `onnxruntime`（推理运行时）与 `onnx`（`torch.onnx.export` 需要的 Python 包）是两个不同的依赖；`requirements.txt` 默认两者都会安装。训练入口（`scripts/train.py`）本身只依赖 `torch` / `numpy` / `pybind11`，不经过推理后端，不需要 `onnxruntime` / `onnx`。
- 各显卡的 ONNX Runtime GPU 包（`onnxruntime-gpu` / `onnxruntime-directml` / ROCm 版 / `onnxruntime-openvino`）与 `onnxruntime` 使用同一个 Python 模块名，**只能安装其中一个**。
- 没有安装 `onnxruntime` 时：
  - `--backend cuda` 仍可用（只依赖 PyTorch + CUDA）；
  - `--backend cpu` 不可用（该后端必须使用 ONNX Runtime CPU）；
  - `--backend generic` 会跳过 ONNX Runtime 路径：有 `openvino` 和 `onnx` 时尝试原生 OpenVINO GPU；有 CUDA/ROCm 版 PyTorch 时回落到 PyTorch GPU；都不满足则失败。**目前 generic 没有“最后回落到 PyTorch CPU”这一级**，纯 CPU 且只有 torch 的机器请安装 `onnxruntime`（以及 `onnx`）。
- 缺少 `onnx` 包时：ONNX 导出会失败，ONNX GPU / ONNX CPU 以及依赖导出文件的 OpenVINO 原生回落都不可用；此时只有 PyTorch CUDA（`--backend cuda`，或 `generic` 的 PyTorch 回落）能工作。
- 多卡推理的 `--gpus` 逻辑已实现（每卡一份 PyTorch 模型副本 / 一个 ONNX session，按 batch 拆分并行），但当前开发环境只有单卡，**真正多卡的吞吐尚未实测**；原生 OpenVINO 回落只使用单个 GPU 设备。
- 不提供 TensorRT / NPU 后端。

### 快速上手：推理

#### 方式一：GTP 命令行

```bash
# 通用后端（自动选择 NVIDIA/AMD/Intel GPU，回落到 CPU）
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --engine cpp --rule renju --sims 800

# 多卡推理
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --gpus 0,1 --engine cpp --rule renju --sims 800

# 也可以用 cuda 或 cpu 后端
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend cuda --engine cpp --rule free --sims 800
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend cpu --engine cpp --rule renju --sims 800
```

常用参数：

- `--weights FILE`：根目录下的 `.pt` 文件；权重自带架构信息，无需指定网络配置
- `--backend {cuda,cpu,generic,onnx}`：推理后端（见上表；`onnx` 是 `generic` 的别名）
- `--gpus 0,1`（或 `all`）：多卡推理；不传则自动选择单卡
- `--engine {cpp,python}`：搜索实现；编译了 `_gomoku_cpp` 后建议 `cpp`
- `--rule {free,renju}`：规则；`free` 无禁手，`renju` 有禁手（仅黑棋长连/四四/三三禁手）
- `--sims N`：每步访问数；`--time T`：每步时间预算（>0 时按时间）

最小 GTP 交互：

```
protocol_version
boardsize 15
clear_board
genmove B
```

Lizzie / LizzieYzy 接入见 [docs/LIZZIE.md](docs/LIZZIE.md)。

#### 方式二：JSON-Lines 引擎服务器

供外部界面或脚本通过 stdio 通信：

```bash
python scripts/engine_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --rule renju --engine cpp
```

协议见 [docs/PROTOCOL.md](docs/PROTOCOL.md)。

### 快速上手：训练

训练需要 C++ 扩展（自对弈使用 `_gomoku_cpp`），建议使用带 CUDA 的 GPU。

```bash
# 前台运行，逐轮打印进度
python scripts/train.py --run runs/main

# 或使用封装脚本（Linux）
bash scripts/start_train.sh

# 没有 GPU 时可以显式指定 CPU（会慢很多）
python scripts/train.py --run runs/main --device cpu
```

训练流程：自对弈（free / renju 按 `run.rule_mix` 混合）→ 写 SGF / shard → 训练 → 保存 checkpoint → 导出候选权重 → gate 晋升 → 下一轮。  
输出目录 `runs/<name>/`：

```
models/       已晋升/当前最强权重（gen_*.pt 或 sakura-*.pt）
test/         待 gate 的候选权重
rejected/     未通过 gate 的权重
ckpt/  latest.pt、run_state.json（完整训练状态，每轮覆盖）
data/sgf, data/shards, data/gate_sgf   自对弈与 gate 数据
logs/         训练 / gate 日志
status.json   最近一轮状态
elo.json      Elo 表状态（free / renju 各自一条链）
elo_table.md  Elo 表（Markdown，循环自动生成）
elo.csv       Elo 表（CSV，便于画图）
```

默认配置（`configs/selfplay.json`、`configs/gate.json`、`configs/train.json` 已恢复为代码默认值）：

- 自对弈：256 局/轮，64 并发，fast 48 / full 256 sims，full_ratio 0.25，fork_ratio 0.2
- 训练：batch 512，10 epochs/轮，最多 6000 step/轮，AdamW + warmup/cosine，bf16
- gate：200 局，胜 100 局晋升，80 sims
- 数据窗口 250,000 行，行最大复用 200，`rule_mix=0.5`
- 默认网络：`configs/arch_b12c256_nbt_axial.toml`（b12c256 NBT+Axial：8 个 NBT 块 → 2 个 Axial 块 → 2 个 NBT 块，256 通道）

切换网络架构：修改 `configs/train.json` 的 `model.arch_file`：

- `configs/arch.toml` → b12c128 CNN
- `configs/arch_b12c256.toml` → b12c256 CNN
- `configs/arch_b8c256_cna.toml` → b8c256 CNA
- `configs/arch_b12c256_nbt.toml` → b12c256 NBT（纯 NBT；每块 1x1 C→C/2，两组两层 3x3 嵌套残差，1x1 C/2→C，外层残差）
- `configs/arch_b12c256_nbt_axial.toml` → b12c256 NBT+Axial（默认；前 8 块 NBT，第 9、10 块 Axial，后 2 块 NBT）

常用临时覆盖：`--games`、`--concurrent`、`--fast-sims`、`--full-sims`、`--batch-size`、`--gate-games`、`--gate-sims`、`--gate-threshold`、`--iterations`、`--device`。  
继续训练：再次运行同一命令即可，会从 `ckpt/latest.pt` 和 `run_state.json` 恢复。

Elo 等级分（写在训练循环里自动维护）：初始 random 权重 Elo = 0（free、renju 各自一条评分链）。每次 gate 通过后，循环根据该规则的 gate 结果（W/L/D）计算相对上一任最强权重的 ΔElo 及 95% 置信区间，并累计到新 Elo；同时重写 `elo_table.md` / `elo.csv` / `elo.json`。计算方式：和棋记 0.5 分，得分率作 Jeffreys +0.5 平滑后做 logit→Elo；95% CI 用正态近似，累计 SE = sqrt(SE_prev² + SE_gate²)。gate 未通过不产生 Elo 行。

### 训练历史

时间均为 2026 年（北京时间）。历史训练使用过比仓库默认更大的规模：约 4608 局/轮、256 并发、batch 1024、fast 100–200 / full 600–800 sims、gate 400 局 @400 sims、数据窗口 250 万行；仓库默认值已调回较轻量的配置。

| 阶段 | 时间 | 架构 | 里程碑 |
|---|---|---|---|
| 1 | ≤ 12-11 | b12c128 CNN（12×128，batch 512） | 早期纯卷积网络；最新权重 step 33,148 |
| 2 | 12-11 → 12-13 | b12c256 CNN（12×256，batch 1024） | 替换 b12c128；最新权重 step 80,000（gen 58） |
| 3 | 12-13 → 12-25 | b8c256 CNA（6 ConvNeXt + 2 Axial，batch 1024） | 原主架构；free 头 step 58,000、renju 头 step 60,000 |

- 2026-12-13：b8c256 CNA 开始训练；初始权重由 free/renju 合并权重初始化（`cna_mix`），之后继续自对弈训练并逐代 gate 晋升。
- 2026-12-14：修复 renju 禁手判定。旧实现会把合法的「四三」误判为三三，并影响黑棋候选剪枝；现已改用标准 `ForbiddenPointFinder` 实现（长连/四四/三三；成五优先），并修复了必胜/必应剪枝把禁手点当威胁的问题。修复前的 renju 自对弈数据已归档（`runs/main/data/shards_renju_pre_fix`），修复后从 s54000 继续训练，新的 renju 数据重新生成；free 训练不受影响。之后晋升了 free s58000 与 renju s60000。
- 训练停止时（2026-12-15）：`ckpt/latest.pt` 为 step 64,000 / iteration 162，但尚未通过 gate，未导出为新权重；当前发布的 renju 最新权重仍为 s60000。
- 2026-12-15：与 KataGomo（官方 b24c256h8tflrs 权重，renju）进行同访问量测试，双方每步 1000 次访问（每手清空树后重放，确保都是全新的 1000 次模拟）、384 局，当前权重 48:336（12.5%，执黑 25.0%、执白 0.0%）。这说明修复后的 renju 权重仍需继续训练（白棋尤其需要补四三防守经验）。
- 2026-12-25：新增 KataGo 风格嵌套瓶颈块 `nested`（NBT），默认训练架构切换为 `configs/arch_b12c256_nbt.toml`（b12c256 NBT）；该架构尚无训练权重，仓库根目录三份权重仍对应上面的 CNN / CNA 架构。
- 2026-12-29：尝试 NBT + Axial 混合架构，新增 `configs/arch_b12c256_nbt_axial.toml` 并设为默认（前 8 块 NBT → 第 9、10 块 Axial → 后 2 块 NBT，保留第 4、8 块 gpool）。

### 测试

```bash
python tests/test_cpp.py
python tests/test_forbidden.py
python tests/test_data.py
python tests/test_model_trainer.py
python tests/test_buffer_window.py
python tests/test_sgf_collection.py
```

### 许可

MIT，见 [LICENSE](LICENSE)。

---

## English

### What is NOT included

The following are intentionally removed / not uploaded:

- Tkinter GUI
- Botzone single-file bot
- Gomocup build / packaging scripts
- Training data (self-play shards, SGFs, consolidated datasets, ~3 GB) and training logs
- Match scripts, match results, and game records
- Specialized inference backends (TensorRT, NPU, etc.) are no longer provided. Only CUDA, CPU, and the generic backend are available (the generic backend adapts to NVIDIA / AMD / Intel GPUs).

### Repository layout

```
cpp/src/                  C++17 search core (board, MCTS, forbidden moves, pybind11)
python/gomoku/            networks, features, training, self-play, replay, gate, engines
scripts/                  GTP / JSON-Lines inference servers, training entry, build scripts
configs/                  network architectures (arch*.toml) and train/selfplay/gate configs
tests/                    unit tests
docs/                     design, Lizzie integration, engine protocol (bilingual)
*.pt                      the three latest weights at the repository root
```

### Weights

| File | Architecture | Latest step | Training samples (step × batch) |
|---|---|---:|---:|
| `sakura-b12c128-cnn-s33148-d16971776.pt` | b12c128 (12 bottleneck blocks × 128 ch) | 33,148 | 16,971,776 (batch 512) |
| `sakura-b12c256-cnn-s80000-d81920000.pt` | b12c256 (12 bottleneck blocks × 256 ch) | 80,000 | 81,920,000 (batch 1024) |
| `sakura-b8c256-cna-s60000-d61440000.pt` | b8c256 CNA (6 ConvNeXt + 2 Axial, 256 ch) | 60,000 | 61,440,000 (batch 1024) |

Naming rule (`python/gomoku/naming.py`):

```
sakura-b<blocks>c<channels>-<arch-tag>-s<global_step>-d<samples>.pt
```

Architecture tags: `cnn` = pure convolutional residual network; `cna` = ConvNeXt + Axial attention.  
Each weight stores both a `free` (no forbidden moves) and a `renju` (forbidden moves for black) head; choose with `--rule {free,renju}`. The `global_step` stored in the file is used for naming. In `sakura-b8c256-cna-s60000-d61440000.pt`, the renju head is at step 60,000 and the free head at step 58,000.

> Training history and the rule fix are documented below. The weights can be used directly for inference. Training starts from random initialization by default and does not automatically load the weights at the repository root.

### Installation

Requires Python 3.9+ and PyTorch. Backend options:

| `--backend` | Implementation | Dependency | Notes |
|---|---|---|---|
| `cuda` | PyTorch + CUDA | CUDA-enabled `torch` | Forces CUDA; raises an error when unavailable |
| `cpu` | ONNX Runtime CPU (AVX2) | `onnxruntime` | CPU only; exports ONNX once (cached under `runs/onnx/`) |
| `generic` | Vendor-agnostic GPU backend with automatic fallback | `onnxruntime` (CPU or a GPU build) + `torch`; optional `openvino` | Default. Tries in order: ONNX Runtime GPU provider (CUDA/NVIDIA → ROCm/AMD → DirectML/Windows → OpenVINO EP/Intel) → native OpenVINO GPU (Intel, OpenCL) → PyTorch CUDA → ONNX Runtime CPU |
| `onnx` / `openvino` / `torch` | Aliases of `generic` | — | Legacy commands and old GUI/exe builds (old `openvino` and `torch` names use `generic`) |

Multi-GPU inference: `--gpus 0,1` (comma-separated device ids) or `--gpus all`. The PyTorch / ONNX Runtime paths of the `cuda` and `generic` backends split each evaluation batch across the listed GPUs. Without `--gpus` a single GPU is used.

```bash
python -m pip install -r requirements.txt
# Linux / macOS
bash scripts/build_cpp.sh
# Windows (PowerShell, MSVC required)
pwsh -File scripts/build_cpp.ps1
```

Install the GPU build of ONNX Runtime matching your GPU (instead of `onnxruntime`): `onnxruntime-gpu` for NVIDIA, `onnxruntime-directml` for any DirectX 12 GPU on Windows, the ROCm build of ONNX Runtime for AMD, or `onnxruntime-openvino` for Intel GPUs. Alternatively install `openvino` to use the native GPU fallback. Without a GPU build, `generic` falls back to CPU. The Python package `onnx` (listed in `requirements.txt`) is required for ONNX export.

This builds `python/gomoku/_gomoku_cpp.<platform-suffix>` (C++ MCTS). Without it you can still use `--engine python`, but it is much slower.

### Dependencies and caveats

- `onnxruntime` (the inference runtime) and `onnx` (the Python package required by `torch.onnx.export`) are different dependencies; `requirements.txt` installs both by default. The training entry (`scripts/train.py`) only needs `torch` / `numpy` / `pybind11` and does not go through the inference backends, so it does not need `onnxruntime` / `onnx`.
- The GPU builds of ONNX Runtime (`onnxruntime-gpu` / `onnxruntime-directml` / the ROCm build / `onnxruntime-openvino`) share the same Python module name as `onnxruntime`; install **only one** of them.
- Without `onnxruntime`:
  - `--backend cuda` still works (it only depends on PyTorch + CUDA);
  - `--backend cpu` does not work (it requires ONNX Runtime CPU);
  - `--backend generic` skips the ONNX Runtime paths: it tries the native OpenVINO GPU when both `openvino` and `onnx` are installed, then falls back to PyTorch GPU when torch CUDA/ROCm is available, and fails otherwise. **There is currently no final PyTorch CPU fallback in generic**, so on a CPU-only machine with just torch, install `onnxruntime` (and `onnx`).
- Without the `onnx` package: ONNX export fails, so both ONNX GPU / ONNX CPU and the native OpenVINO fallback (which needs the exported ONNX file) are unavailable; only PyTorch CUDA (`--backend cuda`, or the PyTorch fallback inside `generic`) can work.
- Multi-GPU `--gpus` logic is implemented (one PyTorch model replica / ONNX session per GPU, with the evaluation batch split across them), but the current development environment has a single GPU, so **actual multi-GPU throughput has not been benchmarked**; the native OpenVINO fallback uses a single GPU device.
- TensorRT / NPU backends are not provided.

### Quick start: inference

#### Option 1: GTP command line

```bash
# Generic backend (auto-selects an NVIDIA/AMD/Intel GPU, falls back to CPU)
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --engine cpp --rule renju --sims 800

# Multi-GPU inference
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --gpus 0,1 --engine cpp --rule renju --sims 800

# cuda or cpu backends
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend cuda --engine cpp --rule free --sims 800
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend cpu --engine cpp --rule renju --sims 800
```

Common options:

- `--weights FILE`: weight file (architecture is inferred from the weight)
- `--backend {cuda,cpu,generic,onnx}`: inference backend (table above; `onnx` is an alias of `generic`)
- `--gpus 0,1` (or `all`): multi-GPU inference; without it a single GPU is selected automatically
- `--engine {cpp,python}`: search implementation; `cpp` is recommended after building `_gomoku_cpp`
- `--rule {free,renju}`: game rule; `renju` forbids overline / double-four / double-three for black
- `--sims N`: visits per move; `--time T`: time budget per move (when > 0)

Minimal GTP session:

```
protocol_version
boardsize 15
clear_board
genmove B
```

Lizzie / LizzieYzy setup: see [docs/LIZZIE.md](docs/LIZZIE.md).

#### Option 2: JSON-Lines engine server

For external UIs / scripts over stdio:

```bash
python scripts/engine_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --rule renju --engine cpp
```

Protocol: [docs/PROTOCOL.md](docs/PROTOCOL.md).

### Quick start: training

Training needs the C++ extension (self-play uses `_gomoku_cpp`). A CUDA GPU is strongly recommended.

```bash
# Foreground; prints per-round progress
python scripts/train.py --run runs/main

# or the wrapper (Linux)
bash scripts/start_train.sh

# CPU-only (much slower)
python scripts/train.py --run runs/main --device cpu
```

Loop: self-play (free / renju mixed according to `run.rule_mix`) → write SGF / shards → train → checkpoint → export candidate → gate → next iteration.  
Output directory `runs/<name>/`:

```
models/       promoted / current-best weights (gen_*.pt or sakura-*.pt)
test/         candidate weights waiting for gate
rejected/     weights that failed the gate
ckpt/  latest.pt, run_state.json (full training state, overwritten each iteration)
data/sgf, data/shards, data/gate_sgf   self-play and gate data
logs/         training / gate logs
status.json   latest iteration status
elo.json      Elo table state (one rating chain each for free and renju)
elo_table.md  Elo table (Markdown, generated automatically by the training loop)
elo.csv       Elo table (CSV, easy to plot)
```

Default configs (`configs/selfplay.json`, `configs/gate.json`, `configs/train.json` are reset to the code defaults):

- Self-play: 256 games/iter, 64 concurrent games, fast 48 / full 256 sims, full_ratio 0.25, fork_ratio 0.2
- Training: batch 512, 10 epochs/iter, at most 6000 steps/iter, AdamW + warmup/cosine, bf16
- Gate: 200 games, promote with 100 wins, 80 sims
- Data window 250,000 rows, max 200 reuses per row, `rule_mix=0.5`
- Default architecture: `configs/arch_b12c256_nbt_axial.toml` (b12c256 NBT+Axial: 8 NBT blocks → 2 Axial blocks → 2 NBT blocks, 256 channels)

Switch architectures by editing `model.arch_file` in `configs/train.json`:

- `configs/arch.toml` → b12c128 CNN
- `configs/arch_b12c256.toml` → b12c256 CNN
- `configs/arch_b8c256_cna.toml` → b8c256 CNA
- `configs/arch_b12c256_nbt.toml` → b12c256 NBT (pure NBT; per block: 1x1 C→C/2, two nested residual groups of two 3x3 convs at C/2, 1x1 C/2→C, outer residual)
- `configs/arch_b12c256_nbt_axial.toml` → b12c256 NBT+Axial (default; first 8 blocks NBT, blocks 9-10 Axial, final 2 blocks NBT)

Frequently used overrides: `--games`, `--concurrent`, `--fast-sims`, `--full-sims`, `--batch-size`, `--gate-games`, `--gate-sims`, `--gate-threshold`, `--iterations`, `--device`.  
Resume training: run the same command again; it restores from `ckpt/latest.pt` and `run_state.json`.

Elo ratings (maintained automatically inside the training loop): the initial random weight is Elo 0 (separate rating chains for free and renju). After every gate pass, the loop uses that rule's gate result (W/L/D) to estimate ΔElo with a 95% confidence interval against the previous best weight, accumulates the new Elo, and rewrites `elo_table.md` / `elo.csv` / `elo.json`. Method: draws count as 0.5, the score gets Jeffreys +0.5 smoothing and a logit→Elo transform, the 95% CI uses a normal approximation, and the cumulative SE = sqrt(SE_prev² + SE_gate²). A failed gate adds no Elo row.

### Training history

Dates are in 2026 (UTC+8). Historical training used larger settings than the repository defaults: about 4608 games/iter, 256 concurrent games, batch 1024, fast 100–200 / full 600–800 sims, gate 400 games @400 sims, and a 2.5M-row data window. The repository defaults have been reset to lighter values.

| Stage | Date | Architecture | Milestone |
|---|---|---|---|
| 1 | ≤ Dec 11 | b12c128 CNN (12×128, batch 512) | Early pure-CNN network; latest weight at step 33,148 |
| 2 | Dec 11 → Dec 13 | b12c256 CNN (12×256, batch 1024) | Replaced b12c128; latest weight at step 80,000 (gen 58) |
| 3 | Dec 13 → Dec 25 | b8c256 CNA (6 ConvNeXt + 2 Axial, batch 1024) | Previous main architecture; free head at step 58,000, renju head at step 60,000 |

- 2026-12-13: b8c256 CNA training started. Initial weights were initialized from a merged free/renju checkpoint (`cna_mix`), then further trained by self-play and promoted through the gate.
- 2026-12-14: Fixed the renju forbidden-move logic. The old implementation misclassified legal four-three shapes as double-three, which also affected black forced-move pruning. It now uses the standard `ForbiddenPointFinder` (overline / double-four / double-three, with five taking precedence), and forced-win / must-block pruning no longer treats forbidden points as threats. Pre-fix renju self-play data was archived (`runs/main/data/shards_renju_pre_fix`); training resumed from s54000 and regenerated renju data. Free-rule training was unaffected. Later free s58000 and renju s60000 were promoted.
- At training stop (2026-12-15): `ckpt/latest.pt` was at step 64,000 / iteration 162 but had not passed the gate, so no new weight was exported; the latest published renju weight remains s60000.
- 2026-12-15: Equal-visit test against KataGomo (official b24c256h8tflrs weights, renju), 1000 visits per move for both sides (the tree is cleared and the history replayed before every move, so each move is exactly 1000 fresh simulations), 384 games. Current weights scored 48:336 (12.5%; as black 25.0%, as white 0.0%). The renju model still needs further training, especially white-side four-three defense.
- 2026-12-25: Added the KataGo-style nested bottleneck block `nested` (NBT) and switched the default training architecture to `configs/arch_b12c256_nbt.toml` (b12c256 NBT). No weights have been trained for this architecture yet; the three published weights at the repository root still correspond to the CNN / CNA architectures above.
- 2026-12-29: Added and made default the NBT + Axial hybrid `configs/arch_b12c256_nbt_axial.toml` (first 8 blocks NBT → blocks 9-10 Axial → final 2 blocks NBT; gpool kept at blocks 4 and 8).

### Tests

```bash
python tests/test_cpp.py
python tests/test_forbidden.py
python tests/test_data.py
python tests/test_model_trainer.py
python tests/test_buffer_window.py
python tests/test_sgf_collection.py
```

### License

MIT — see [LICENSE](LICENSE).
