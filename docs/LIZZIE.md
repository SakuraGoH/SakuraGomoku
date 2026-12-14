# 用 Lizzie / LizzieYzy 分析 SakuraGomoku / Using SakuraGomoku with Lizzie / LizzieYzy

## 中文

`scripts/gtp_server.py` 是一个标准 GTP 引擎，输出 Leela Zero 风格的
`info move … visits … winrate … order … pv …`，LizzieYzy 的 `parseInfo` 可以直接解析。
因此不需要修改 Lizzie，注册一个“外部引擎”即可。

### 1. 先手动确认引擎能跑

在仓库根目录运行（示例使用通用后端；CUDA 机器可换成 `--backend cuda`，只有 CPU 可用 `--backend cpu`）：

```bash
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --engine cpp --sims 800 --rule renju
```

如果没有编译 `_gomoku_cpp`，去掉 `--engine cpp`（默认使用较慢的 Python MCTS）。
然后手敲几行：

```
protocol_version
name
boardsize 15
clear_board
play B H8
genmove W
```

应能看到引擎返回坐标（如 `= G7`）。`--sims` 是每步访问数，`--time` 是每步时间上限（>0 时按时间）。

### 2. 在 LizzieYzy 里添加引擎

打开 LizzieYzy → **设置 / 引擎设置（Engine Settings）** → 添加引擎：

| 字段 | 填什么 |
|---|---|
| 引擎命令 / Command | `python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt --backend generic --engine cpp --sims 800 --rule renju`（路径使用绝对路径） |
| 工作目录 / Working dir | 仓库根目录 |
| 引擎类型 / Engine type | **LeelaZero**（Lizzie 会发送 `lz-analyze`） |
| 棋盘宽度 / 高度 | **15 / 15**（重要，默认 19 会导致选点错位或报错） |
| 规则 | 需要禁手时加 `--rule renju`，否则使用默认 `free` |

> 后端选择：`--backend cuda`（PyTorch CUDA）、`--backend cpu`（ONNX Runtime CPU AVX2，需要 `onnxruntime`）、`--backend generic`（默认，自动选择 NVIDIA/AMD/Intel GPU 的 ONNX Runtime GPU provider，或原生 OpenVINO GPU，最后回落到 CPU；`onnx` 是其别名）。多卡机器可加 `--gpus 0,1`。不提供 TensorRT / NPU 后端。

## English

`scripts/gtp_server.py` is a standard GTP engine that prints Leela Zero style lines such as
`info move … visits … winrate … order … pv …`, which LizzieYzy's `parseInfo` can parse directly.
No Lizzie source changes are needed; simply register it as an external engine.

### 1. Check the engine manually

From the repository root (the example uses the generic backend; use `--backend cuda` on a CUDA machine or `--backend cpu` for CPU-only):

```bash
python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --engine cpp --sims 800 --rule renju
```

If `_gomoku_cpp` has not been built, drop `--engine cpp` (the slower Python MCTS is used by default).
Then type a few commands:

```
protocol_version
name
boardsize 15
clear_board
play B H8
genmove W
```

The engine should return a coordinate (for example `= G7`). `--sims` is the number of visits per move; `--time` is the time budget per move (used when > 0).

### 2. Add the engine in LizzieYzy

Open LizzieYzy → **Engine Settings** → add an engine:

| Field | Value |
|---|---|
| Command | `python scripts/gtp_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt --backend generic --engine cpp --sims 800 --rule renju` (use absolute paths) |
| Working dir | repository root |
| Engine type | **LeelaZero** (Lizzie sends `lz-analyze`) |
| Board width / height | **15 / 15** (important; the default 19 causes misaligned moves or errors) |
| Rule | add `--rule renju` for forbidden moves; `free` is the default |

> Backend choice: `--backend cuda` (PyTorch CUDA), `--backend cpu` (ONNX Runtime CPU AVX2, requires `onnxruntime`), `--backend generic` (default; auto-selects an ONNX Runtime GPU provider for NVIDIA/AMD/Intel GPUs, or native OpenVINO GPU, and finally falls back to CPU; `onnx` is an alias). On multi-GPU machines add `--gpus 0,1`. TensorRT / NPU backends are not provided.
