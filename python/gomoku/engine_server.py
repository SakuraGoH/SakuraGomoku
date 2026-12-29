"""SakuraGomoku 引擎服务端：JSON Lines 协议（stdio）。

与 GUI 完全解耦：一行一个 JSON 请求，一行一个 JSON 响应 / 事件。

请求（GUI -> 引擎）:
    {"id":1,"cmd":"hello"}
    {"id":2,"cmd":"new_game"}
    {"id":3,"cmd":"play","move":112}
    {"id":4,"cmd":"undo"}
    {"id":5,"cmd":"genmove","sims":800}
    {"id":6,"cmd":"analyze","interval_ms":100}
    {"id":7,"cmd":"stop_analyze"}
    {"id":8,"cmd":"state"}
    {"id":9,"cmd":"set","weights":"latest","backend":"generic","root_noise":0.25}
    {"id":10,"cmd":"quit"}

响应:
    {"type":"reply","id":N,"ok":true,"result":{...}}
    {"type":"reply","id":N,"ok":false,"error":"..."}

事件（分析过程中主动推送）:
    {"type":"info","data":{"moves":[...],"visits":[...],"winrates":[...],
                           "priors":[...],"total_visits":N,"value":v,
                           "to_move":1,"ply":12,"game_over":false}}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback

PROTOCOL_VERSION = 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--backend", default="generic",
                    choices=("cuda", "cpu", "generic", "onnx", "openvino", "torch"),
                    help="cuda / cpu / generic / onnx; legacy aliases openvino and torch map to generic")
    ap.add_argument("--gpus", default="",
                    help="多卡推理：逗号分隔的 GPU 编号（如 0,1）或 all；默认自动选择单卡")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--root-noise", type=float, default=0.0,
                    help="根节点噪声（分析用默认 0；自对弈/探索才需要 >0）")
    ap.add_argument("--engine", default="python", choices=("python", "cpp"))
    ap.add_argument("--rule", default="free", choices=("free", "renju"),
                    help="free = 无禁手（默认）；renju = 有禁手（黑：长连/四四/三三）")
    args = ap.parse_args(argv)

    out_lock = threading.Lock()

    def emit(obj: dict) -> None:
        with out_lock:
            sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    from .config import Config, load_config

    cfg = load_config(args.config or None) if args.config else Config()
    eng = None
    err = None
    try:
        from .engine_core import Engine

        eng = Engine(cfg, args.weights, args.backend, args.device,
                     root_noise=args.root_noise, use_cpp=(args.engine == "cpp"),
                     rule=args.rule, gpus=args.gpus)
    except Exception as exc:  # noqa: BLE001
        err = f"{exc!r}"
        traceback.print_exc(file=sys.stderr)

    def info_cb(snap):
        emit({"type": "info", "data": snap})

    def reply(rid, ok, result=None, error=None):
        msg = {"type": "reply", "id": rid, "ok": ok}
        if ok:
            msg["result"] = result or {}
        else:
            msg["error"] = error or "unknown error"
        emit(msg)

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            emit({"type": "reply", "id": None, "ok": False, "error": f"bad json: {exc}"})
            continue
        rid = req.get("id")
        cmd = str(req.get("cmd", ""))
        try:
            if cmd == "hello":
                reply(rid, True, {
                    "name": "SakuraGomoku",
                    "protocol": PROTOCOL_VERSION,
                    "board_size": int(cfg.model.board_size),
                    "backend": getattr(eng, "backend_label", ""),
                    "weights": getattr(eng, "weight_meta", {}),
                    "ready": eng is not None,
                    "rule": getattr(eng, "rule", args.rule),
                    "error": err,
                })
            elif eng is None:
                reply(rid, False, error=f"engine not ready: {err}")
            elif cmd == "new_game":
                eng.new_game()
                reply(rid, True, {"ply": 0, "to_move": eng.to_move()})
            elif cmd == "play":
                mv = req.get("move")
                if mv is None:
                    reply(rid, False, error="missing move")
                else:
                    eng.play(int(mv))
                    reply(rid, True, {"ply": len(eng.moves), "to_move": eng.to_move(),
                                      "game_over": eng.game_over(), "winner": eng.winner()})
            elif cmd == "undo":
                eng.undo()
                reply(rid, True, {"ply": len(eng.moves), "to_move": eng.to_move()})
            elif cmd == "genmove":
                eng.stop_analyze()
                last = [0.0]

                def _progress(snap, last=last):
                    now = __import__("time").time()
                    if now - last[0] >= 0.1:
                        last[0] = now
                        info_cb(snap)

                snap = eng.genmove(int(req.get("sims", 800)),
                                   float(req.get("time_budget", 10.0)),
                                   on_progress=_progress if req.get("stream", True) else None)
                reply(rid, True, snap)
            elif cmd == "analyze":
                iv = max(0.02, float(req.get("interval_ms", 100)) / 1000.0)
                eng.start_analyze(iv, info_cb)
                reply(rid, True, {"interval_ms": int(iv * 1000)})
            elif cmd == "stop_analyze":
                eng.stop_analyze()
                reply(rid, True, {})
            elif cmd == "state":
                reply(rid, True, eng.snapshot())
            elif cmd == "set":
                weights = req.get("weights")
                backend = req.get("backend")
                rule = req.get("rule")
                if weights is None and backend is None and rule is None:
                    reply(rid, True, {"unchanged": True})
                elif weights is None and backend is None and rule is not None:
                    # 只切规则：原地换权重 + 重建搜索树，不动进程
                    res = eng.set_rule(str(rule))
                    reply(rid, True, res)
                else:
                    from .engine_core import Engine

                    eng.stop_analyze()
                    moves = list(eng.moves)
                    eng = Engine(cfg,
                                 weights if weights is not None else eng.weight_path,
                                 backend or args.backend, args.device,
                                 root_noise=args.root_noise,
                                 use_cpp=(args.engine == "cpp"),
                                 rule=str(rule or getattr(eng, "rule", "free")),
                                 gpus=args.gpus)
                    for mv in moves:
                        eng.play(mv)
                    reply(rid, True, {"backend": eng.backend_label,
                                      "weights": eng.weight_meta,
                                      "rule": eng.rule})
            elif cmd == "quit":
                if eng is not None:
                    eng.stop_analyze()
                reply(rid, True, {})
                break
            else:
                reply(rid, False, error=f"unknown command {cmd!r}")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            reply(rid, False, error=f"{exc!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
