#!/usr/bin/env bash
# 前台启动训练（直接在当前终端输出；Ctrl-C 停止，检查点每轮覆盖写入，可续训）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
RUN="${RUN:-$ROOT/runs/main}"

cd "$ROOT"
export PYTHONPATH="$ROOT/python"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "$PY" "$ROOT/scripts/train.py" \
  --run "$RUN" \
  --selfplay "$ROOT/configs/selfplay.json" \
  --gate "$ROOT/configs/gate.json" \
  --train "$ROOT/configs/train.json" \
  "$@"
