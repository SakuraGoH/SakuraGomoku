"""SGF 读写：把一局 ``GameRecord`` 落盘成线性 SGF，并解析回 ``moves``/``meta``。

设计取舍
--------
* 只处理**线性主线**（无分支、无变例），与自对弈"一局一文件"的产出方式一致；
  解析时容忍任意空白、换行以及属性顺序变化。
* 每手的根价值（fork 选点依据）写入自定义属性 ``RV``，**不使用** ``PV``，
  避免与 SGF 标准的"主变例"语义冲突；``GV`` 预留给后续全局价值。
* 所有属性值统一做 SGF 转义（``\\`` 与 ``]``），``notes`` 以 JSON 文本存进
  ``NT``，因此带方括号/反斜杠的备注也不会破坏棋谱结构。
* 坐标映射与工程其它部分一致：``action = y * 15 + x``，
  SGF 坐标字母 ``chr(ord('a') + x)`` / ``chr(ord('a') + y)``，第 0 手为黑。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from typing import Any, Dict, List, Optional, Tuple

from .features import BOARD_SIZE, NUM_CELLS, action_to_xy, xy_to_action
from .types import GameRecord

__all__ = [
    "write_sgf",
    "read_sgf",
    "write_games",
    "write_collection",
    "read_sgf_collection",
    "find_sgf_files",
    "game_hash",
    "SgfStream",
]

# 应用程序标识（SGF AP 属性）
_AP_NAME = "SakuraGomoku"
# 写入时使用的 UTF-8 编码
_ENCODING = "utf-8"
# 文件名中不安全字符（game_id / prefix 会被清洗）
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._\-]+")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _escape(value: str) -> str:
    r"""SGF 文本转义：先转义反斜杠，再转义右方括号。"""
    return str(value).replace("\\", "\\\\").replace("]", "\\]")


def _fmt_float(value: Any, digits: int = 4) -> str:
    """格式化为固定小数位；非有限值退化为 0，保证可被本模块解析回来。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if not math.isfinite(number):
        number = 0.0
    if number == 0.0:  # 把 -0.0 归一成 0.0
        number = 0.0
    return f"{number:.{digits}f}"


def _fmt_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_component(text: str, default: str = "game") -> str:
    """把任意字符串变成可用于文件名的片段。"""
    cleaned = _UNSAFE_NAME.sub("_", str(text)).strip("._-")
    return cleaned or default


def _as_list(value: Any) -> List[Any]:
    """把可能为 None / list / numpy 数组的字段安全地转成 list。

    显式处理 numpy 数组，避免 `array or []` 触发"布尔值不明确"异常。
    """
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def _move_to_sgf(action: int) -> str:
    """动作索引 -> 两位 SGF 坐标，例如 112 -> ``hh``。"""
    x, y = action_to_xy(int(action))
    return chr(ord("a") + x) + chr(ord("a") + y)


def _sgf_to_move(text: str) -> Optional[int]:
    """两位 SGF 坐标 -> 动作索引；越界/空值（pass）返回 None。"""
    text = text.strip()
    if len(text) != 2:
        return None
    x = ord(text[0]) - ord("a")
    y = ord(text[1]) - ord("a")
    if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
        return xy_to_action(x, y)
    return None


def _winner_to_re(winner: int) -> str:
    """胜负 -> SGF RE 属性值。"""
    if winner > 0:
        return "B+"
    if winner < 0:
        return "W+"
    return "0"


def _re_to_winner(text: str) -> int:
    """SGF RE 属性值 -> 1 / -1 / 0。"""
    text = text.strip()
    if not text:
        return 0
    head = text[0].upper()
    if head == "B":
        return 1
    if head == "W":
        return -1
    return 0


def _parse_properties(text: str) -> List[Tuple[str, List[str]]]:
    """极简线性 SGF 属性扫描器。

    返回 ``[(属性名, [值, ...]), ...]``，保持出现顺序；支持 ``\\]`` / ``\\\\``
    转义、多值属性和任意空白。不含分支/变例处理。
    """
    properties: List[Tuple[str, List[str]]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not ch.isalpha():
            i += 1
            continue
        # 属性名：连续字母
        j = i
        while j < n and text[j].isalpha():
            j += 1
        ident = text[i:j].upper()
        k = j
        while k < n and text[k].isspace():
            k += 1
        values: List[str] = []
        while k < n and text[k] == "[":
            k += 1
            buf: List[str] = []
            closed = False
            while k < n:
                cur = text[k]
                if cur == "\\" and k + 1 < n:
                    buf.append(text[k + 1])
                    k += 2
                    continue
                if cur == "]":
                    k += 1
                    closed = True
                    break
                buf.append(cur)
                k += 1
            if not closed:
                break
            values.append("".join(buf))
            while k < n and text[k].isspace():
                k += 1
        if values:
            properties.append((ident, values))
        i = k if k > i else j
    return properties


# ---------------------------------------------------------------------------
# 写
# ---------------------------------------------------------------------------

def game_hash(moves: List[int]) -> str:
    """由手顺生成稳定的对局哈希（局面序列完全由手顺决定）。

    同一段棋谱在自对弈日志、gate 日志和 SGF 的 ``GH`` 属性里是同一个值，
    方便快速比对两局是否完全相同。
    """
    payload = b"".join(struct.pack("<h", int(mv)) for mv in moves)
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


def _tree_text(record: GameRecord) -> str:
    """把一局棋渲染成单个 SGF game tree 文本（不含文件 IO）。"""
    moves_list = [int(m) for m in _as_list(record.moves)]
    parts: List[str] = [
        "GM[4]",
        "FF[4]",
        "CA[UTF-8]",
        f"SZ[{BOARD_SIZE}]",
        f"AP[{_AP_NAME}]",
        f"GN[{_escape(record.game_id or '')}]",
        f"GH[{game_hash(moves_list)}]",
        f"SI[{_fmt_int(record.iteration, 0)}]",
        f"GI[{_escape(record.game_id or '')}]",
        f"SM[{_fmt_float(record.score_margin)}]",
    ]

    # 每手根价值：fork 选点依据。只有自对弈（有训练样本）才写；
    # gate 局的开局是随机落子，写一串 0 只会干扰阅读。
    root_values = _as_list(record.root_values)
    if root_values and _as_list(record.positions):
        rv_text = ",".join(_fmt_float(v) for v in root_values)
        parts.append(f"RV[{_escape(rv_text)}]")

    # 对局双方与结果（read_sgf 会回读这些字段）
    parts.append(f"PB[{_escape(record.black_player or '')}]")
    parts.append(f"PW[{_escape(record.white_player or '')}]")
    parts.append(f"RE[{_winner_to_re(int(record.winner))}]")
    # 规则：RU[free] 无禁手 / RU[renju] 有禁手（仅黑：长连/四四/三三）
    parts.append(f"RU[{_escape(str(getattr(record, 'rule', 'free') or 'free'))}]")

    # fork 信息只在确实来自分支时写出
    if record.forked_from:
        parts.append(f"GF[{_escape(record.forked_from)}]")
        parts.append(f"FP[{_fmt_int(record.fork_ply, 0)}]")

    # 备注：JSON 字符串，做 SGF 转义
    if record.notes:
        notes_text = json.dumps(record.notes, ensure_ascii=False, sort_keys=True, default=str)
        parts.append(f"NT[{_escape(notes_text)}]")

    body = "".join(parts)

    moves: List[str] = []
    root_visits = [int(x) for x in _as_list(getattr(record, "root_visits", []) or [])]
    for index, action in enumerate(moves_list):
        if not (0 <= action < NUM_CELLS):
            raise ValueError(f"SGF 写入失败：第 {index} 手动作越界 {action}")
        colour = "B" if index % 2 == 0 else "W"
        segment = f";{colour}[{_move_to_sgf(action)}]"
        # 每一手都标注 [黑胜率 白胜率 sims]：root_values 是"行棋方视角"的价值，
        # 黑方在第 0/2/4... 手行棋，因此按手数奇偶换算成黑白胜率。
        if (
            index < len(root_values)
            and index < len(root_visits)
            and root_visits[index] > 0
        ):
            value = float(root_values[index])
            black_rate = (1.0 + value) / 2.0 if index % 2 == 0 else (1.0 - value) / 2.0
            black_rate = min(1.0, max(0.0, black_rate))
            segment += f"X[{black_rate:.4f},{1.0 - black_rate:.4f},{root_visits[index]}]"
        moves.append(segment)

    return "(;" + body + "".join(moves) + ")"


def write_sgf(path: str, record: GameRecord) -> None:
    """把一局棋写成标准 SGF 文件（目录不存在时自动创建）。

    属性布局::

        (;GM[4]FF[4]CA[UTF-8]SZ[15]AP[SakuraGomoku]SI[..]GI[..]SM[..]RV[..]
          PB[..]PW[..]RE[B+] [NT[..]] [GF[..] FP[..]] ;B[hh];W[hi]...)

    其中 ``RV`` 为每手根价值（逗号分隔、4 位小数），``GF``/``FP`` 仅在
    fork 局出现，``NT`` 仅在 ``record.notes`` 非空时以 JSON 文本写入。
    """
    text = _tree_text(record) + "\n"
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding=_ENCODING, newline="\n") as handle:
        handle.write(text)


def write_collection(path: str, records: List[GameRecord]) -> str:
    """把一整轮的棋谱写进**同一个** SGF 文件，**每局一行**（一行一棵树）。

    形如::

        (;GM[4]...GN[game_a]GH[3f2a...];B[hh]...)
        (;GM[4]...GN[game_b]GH[9c11...];B[hi]...)

    每棵树带 ``GH`` 手顺哈希，方便直接比对两段棋谱是否相同。
    返回写出的路径。
    """
    records = list(records)
    text = "\n".join(_tree_text(record) for record in records)
    if text:
        text += "\n"
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding=_ENCODING, newline="\n") as handle:
        handle.write(text)
    return path


def write_games(dir_path: str, records: List[GameRecord], prefix: str = "game") -> List[str]:
    """批量写 SGF，文件名为 ``<prefix>_<game_id>.sgf``，返回路径列表。"""
    os.makedirs(dir_path, exist_ok=True)
    safe_prefix = _safe_component(prefix, "game")
    written: List[str] = []
    used: set[str] = set()
    for index, record in enumerate(records):
        game_id = str(record.game_id or "").strip()
        if not game_id:
            # 没有 game_id 时用迭代号 + 序号兜底，避免互相覆盖
            game_id = f"iter{_fmt_int(record.iteration, 0):05d}_{index:04d}"
        stem = f"{safe_prefix}_{_safe_component(game_id)}"
        if stem in used:  # 同一批次内重名，追加序号
            stem = f"{stem}_{index:04d}"
        used.add(stem)
        path = os.path.join(dir_path, stem + ".sgf")
        write_sgf(path, record)
        written.append(path)
    return written


class SgfStream:
    """实时追加写入的 SGF collection：每完成一局立刻落一行并 flush。

    这样对局还在进行时就能 ``tail -f`` 棋谱查验，进程中断也不会丢掉已完赛的记录。
    """

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._handle = open(self.path, "w", encoding=_ENCODING, newline="\n")
        self.count = 0

    def add(self, record: GameRecord) -> int:
        """追加一局（一行一棵树），立即刷盘；返回累计局数。"""
        self._handle.write(_tree_text(record) + "\n")
        self._handle.flush()
        self.count += 1
        return self.count

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "SgfStream":
        return self

    def __exit__(self, *exc_info) -> None:  # noqa: ANN002
        self.close()


def find_sgf_files(dir_path: str) -> List[str]:
    """递归列出目录下的 ``*.sgf``（按路径排序）；目录不存在时返回空列表。

    同时兼容两种布局：新的"一轮一个 collection 文件"（``sgf/iter_00042.sgf``）
    与旧的"一局一文件"（``sgf/iter_00042/game_xxx.sgf``）。以 ``.`` 开头的目录
    （如检查点缓存）会被跳过。
    """
    if not dir_path or not os.path.isdir(dir_path):
        return []
    found: List[str] = []
    for base, dirs, files in os.walk(dir_path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in files:
            if name.lower().endswith(".sgf"):
                found.append(os.path.join(base, name))
    return sorted(found)


# ---------------------------------------------------------------------------
# 读
# ---------------------------------------------------------------------------

def _to_int(value: Optional[str], default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(float(value.strip()))
    except (TypeError, ValueError):
        return default


def _to_float(value: Optional[str], default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        number = float(value.strip())
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _split_trees(text: str) -> List[str]:
    """把 SGF collection 拆成若干棵顶层的 ``( ... )`` 树。

    只按括号深度切分，方括号内的 ``(`` / ``)`` 不参与计数，并处理 ``\\`` 转义。
    """
    trees: List[str] = []
    depth = 0
    start = -1
    in_value = False
    escaped = False
    for index, ch in enumerate(text):
        if in_value:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "]":
                in_value = False
            continue
        if ch == "[":
            in_value = True
        elif ch == "(":
            if depth == 0:
                start = index
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                trees.append(text[start : index + 1])
                start = -1
    return trees


def _empty_result() -> Dict[str, Any]:
    return {
        "moves": [],
        "meta": {
            "iteration": 0,
            "game_id": "",
            "hash": "",
            "score_margin": 0.0,
            "root_values": [],
            "forked_from": None,
            "fork_ply": 0,
            "black_player": "",
            "white_player": "",
            "winner": 0,
        },
    }


def _parse_tree(text: str) -> Dict[str, Any]:
    """解析单棵 SGF 树（线性主线）。"""
    properties = _parse_properties(text)

    moves: List[int] = []
    values: Dict[str, str] = {}
    for ident, raw_values in properties:
        if ident in ("B", "W"):
            move = _sgf_to_move(raw_values[0])
            if move is not None:
                moves.append(move)
            continue
        # 同名属性只取第一次出现（根节点属性都在落子之前）
        if ident not in values:
            values[ident] = raw_values[0]

    root_values: List[float] = []
    for chunk in values.get("RV", "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            number = float(chunk)
        except ValueError:
            continue
        if math.isfinite(number):
            root_values.append(number)

    forked_from = values.get("GF", "").strip() or None

    meta: Dict[str, Any] = {
        "iteration": _to_int(values.get("SI"), 0),
        "game_id": values.get("GI", "").strip(),
        "hash": values.get("GH", "").strip(),
        "score_margin": _to_float(values.get("SM"), 0.0),
        "root_values": root_values,
        "forked_from": forked_from,
        "fork_ply": _to_int(values.get("FP"), 0),
        "black_player": values.get("PB", "").strip(),
        "white_player": values.get("PW", "").strip(),
        "winner": _re_to_winner(values.get("RE", "")),
    }
    return {"moves": moves, "meta": meta}


def read_sgf(path: str) -> Dict[str, Any]:
    """读取 SGF 的第一棵树（兼容"一局一文件"的旧棋谱）。

    返回 ``{"moves": List[int], "meta": {...}}``；缺失属性给出安全默认值：
    """
    with open(path, "r", encoding="utf-8-sig") as handle:
        text = handle.read()
    trees = _split_trees(text)
    if not trees:
        return _empty_result()
    return _parse_tree(trees[0])


def read_sgf_collection(path: str) -> List[Dict[str, Any]]:
    """读取一个 SGF collection（一轮一个文件），返回每局一个 ``{"moves","meta"}``。"""
    with open(path, "r", encoding="utf-8-sig") as handle:
        text = handle.read()
    return [_parse_tree(tree) for tree in _split_trees(text)]
