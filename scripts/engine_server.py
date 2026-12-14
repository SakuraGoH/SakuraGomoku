"""引擎服务端入口（等价于 ``python -m gomoku.engine_server``）。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from gomoku.engine_server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
