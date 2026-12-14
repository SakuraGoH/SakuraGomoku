#!/usr/bin/env bash
# 编译 C++ 搜索内核为 Python 扩展（Linux / 远端 GPU 机器）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"

if ! "$PY" -c "import pybind11" >/dev/null 2>&1; then
  echo "[build] installing pybind11 ..."
  "$PY" -m pip install -q pybind11
fi

INC="$("$PY" -m pybind11 --includes)"
EXT="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
OUT="$ROOT/python/gomoku/_gomoku_cpp${EXT}"

FLAGS="-O3 -fPIC -shared -std=c++17 -fvisibility=hidden -funroll-loops"
# -march=native 在跨机器部署时可能不兼容，可用 NATIVE=0 关闭
if [ "${NATIVE:-1}" = "1" ]; then
  FLAGS="$FLAGS -march=native"
fi

echo "[build] compiling -> $OUT"
g++ $FLAGS $INC \
  "$ROOT/cpp/src/board.cpp" \
  "$ROOT/cpp/src/forbidden_finder.cpp" \
  "$ROOT/cpp/src/bindings.cpp" \
  -o "$OUT"

echo "[build] ok: $(ls -lh "$OUT" | awk '{print $5}')"
"$PY" -c "import sys; sys.path.insert(0, '$ROOT/python'); import gomoku._gomoku_cpp as c; print('[build] import ok, NCELLS check:', c.find_win_moves.__doc__ is not None)"
