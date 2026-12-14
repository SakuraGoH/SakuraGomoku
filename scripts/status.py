#!/usr/bin/env python3
"""查看训练状态：status.json、最近 metrics、日志尾部。"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(out: str) -> int:
    out = os.path.abspath(out)
    status = os.path.join(out, "status.json")
    metrics = os.path.join(out, "logs", "metrics.jsonl")
    print(f"== {out} ==")
    if os.path.exists(status):
        with open(status, encoding="utf-8") as f:
            st = json.load(f)
        print(json.dumps(st, ensure_ascii=False, indent=2))
    else:
        print("(no status.json yet)")
    if os.path.exists(metrics):
        with open(metrics, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        print(f"\n== last {min(8, len(rows))} iterations ==")
        for r in rows[-8:]:
            print(
                f"it={r.get('iteration')} gen={r.get('generation')} "
                f"loss={r.get('train_loss', float('nan')):.4f} "
                f"gate={r.get('gate_new_wins')}/{r.get('gate_games')} "
                f"promoted={r.get('promoted')} {r.get('iter_sec', 0):.0f}s"
            )
    log = os.path.join(out, "logs", "train.log")
    if os.path.exists(log):
        print("\n== log tail ==")
        with open(log, encoding="utf-8", errors="replace") as f:
            tail = f.readlines()[-25:]
        sys.stdout.write("".join(tail))
    return 0


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "main"))
