# SakuraGomoku 引擎协议（v1）/ Engine Protocol (v1)

## 中文

`scripts/engine_server.py` 通过 stdio 上的 **JSON Lines**（每行一个 JSON）与外部前端通信，
可被任何语言/界面使用。它不是游戏 GUI，自身只负责棋盘状态与搜索。

### 启动

```bash
python scripts/engine_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --gpus 0,1 --root-noise 0.0 --engine cpp --rule renju
```

| 参数 | 说明 |
|---|---|
| `--weights` | 权重文件（`.pt`）；空字符串则随机初始化（仅调试用） |
| `--backend` | `cuda`（PyTorch CUDA）/ `cpu`（ONNX Runtime CPU AVX2）/ `generic`（默认；自动选择 NVIDIA/AMD/Intel GPU provider，回落到 CPU；`onnx` 为别名） |
| `--gpus` | 多卡推理：逗号分隔的 GPU 编号（如 `0,1`）或 `all`；默认单卡 |
| `--engine` | `python`（默认，稳定）/ `cpp`（编译 `_gomoku_cpp` 后更快） |
| `--rule` | `free`（默认）/ `renju`（黑棋有禁手） |
| `--root-noise` | 根节点 Dirichlet 噪声强度（分析默认 0） |
| `--config` | 可选，训练/自对弈配置文件（自对弈参数会用于分析） |

### 消息格式

请求：`{"id": 1, "cmd": "hello"}`  
响应：`{"type": "reply", "id": 1, "ok": true, "result": {...}}`；失败时 `"ok": false, "error": "..."`。  
分析期间会额外推送 `{"type": "info", "data": {...}}` 事件。

### 命令

| 请求 | 参数 | 返回 / 说明 |
|---|---|---|
| `hello` | — | `{name, protocol, board_size, backend, weights, ready, rule}` |
| `new_game` | — | `{ply: 0, to_move}` |
| `play` | `move`（0..224，`y*15+x`） | `{ply, to_move, game_over, winner}` |
| `undo` | — | `{ply, to_move}` |
| `genmove` | `sims`（默认 800）、`time_budget`（秒）、`stream`（默认 true） | 着法分析结果：`{move, visits, winrates, priors, moves, total_visits, value, ...}`；`stream` 时每 0.1s 推送 `info` |
| `analyze` | `interval_ms` | `{interval_ms}`，随后持续推送 `info` 事件 |
| `stop_analyze` | — | `{}` |
| `state` | — | 同分析信息的当前快照 |
| `set` | `weights`、`backend`、`rule`（均可选） | 切换权重/后端/规则；只切规则时不会重建进程 |
| `quit` | — | `{}` 后退出 |

规则：`free` 无禁手；`renju` 黑棋长连/四四/三三禁手，白棋不受限；详情见 `docs/DESIGN.md`。

## English

`scripts/engine_server.py` speaks **JSON Lines** over stdio (one JSON object per line) to an
external frontend, so it can be driven from any language or UI. It is not a GUI itself; it only
owns board state and search.

### Launch

```bash
python scripts/engine_server.py --weights sakura-b8c256-cna-s60000-d61440000.pt \
    --backend generic --gpus 0,1 --root-noise 0.0 --engine cpp --rule renju
```

| Option | Description |
|---|---|
| `--weights` | Weight file (`.pt`); empty string means random initialization (debug only) |
| `--backend` | `cuda` (PyTorch CUDA) / `cpu` (ONNX Runtime CPU AVX2) / `generic` (default; auto-selects an NVIDIA/AMD/Intel GPU provider and falls back to CPU; `onnx` is an alias) |
| `--gpus` | Multi-GPU inference: comma-separated GPU ids (e.g. `0,1`) or `all`; single GPU by default |
| `--engine` | `python` (default, reliable) / `cpp` (faster once `_gomoku_cpp` is built) |
| `--rule` | `free` (default) / `renju` (forbidden moves for black) |
| `--root-noise` | Root Dirichlet noise strength (0 for analysis) |
| `--config` | Optional training/self-play config file |

### Message format

Request: `{"id": 1, "cmd": "hello"}`  
Reply: `{"type": "reply", "id": 1, "ok": true, "result": {...}}`; on failure `"ok": false, "error": "..."`.  
During analysis the server also emits `{"type": "info", "data": {...}}` events.

### Commands

| Request | Parameters | Reply / notes |
|---|---|---|
| `hello` | — | `{name, protocol, board_size, backend, weights, ready, rule}` |
| `new_game` | — | `{ply: 0, to_move}` |
| `play` | `move` (0..224, `y*15+x`) | `{ply, to_move, game_over, winner}` |
| `undo` | — | `{ply, to_move}` |
| `genmove` | `sims` (default 800), `time_budget` (seconds), `stream` (default true) | Analysis result: `{move, visits, winrates, priors, moves, total_visits, value, ...}`; with `stream`, `info` events are emitted every 0.1 s |
| `analyze` | `interval_ms` | `{interval_ms}`; subsequent `info` events are streamed |
| `stop_analyze` | — | `{}` |
| `state` | — | Current analysis snapshot |
| `set` | `weights`, `backend`, `rule` (all optional) | Switch weights/backend/rule; changing only the rule avoids rebuilding the process |
| `quit` | — | Exit after replying `{}` |

Rules: `free` has no forbidden moves; under `renju` black may not make overline / double-four /
double-three while white is unrestricted. See `docs/DESIGN.md` for details.
