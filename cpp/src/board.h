// 15x15 无禁手五子棋棋盘：位棋盘无关的紧凑数组实现 + Zobrist 哈希 + 威胁检测。
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace gomoku {

constexpr int BOARD = 15;
constexpr int NCELLS = BOARD * BOARD;  // 225
constexpr int WINLEN = 5;

extern uint64_t ZOBRIST[2][NCELLS];
extern uint64_t ZOBRIST_SIDE;
void init_zobrist();

inline int xy(int x, int y) { return y * BOARD + x; }
inline int cell_x(int c) { return c % BOARD; }
inline int cell_y(int c) { return c / BOARD; }

// ---------- 棋盘 ----------
struct Board {
  int8_t cells[NCELLS];
  int8_t to_move;    // 1 黑, -1 白
  int16_t ply;
  int16_t last_move;  // -1 表示无
  int16_t prev_move;
  uint64_t hash;

  void reset() {
    std::memset(cells, 0, sizeof(cells));
    to_move = 1;
    ply = 0;
    last_move = -1;
    prev_move = -1;
    hash = 0;  // 黑先
  }

  inline bool legal(int mv) const { return mv >= 0 && mv < NCELLS && cells[mv] == 0; }
  inline bool full() const { return ply >= NCELLS; }

  inline void play(int mv) {
    const int ci = (to_move == 1) ? 0 : 1;
    cells[mv] = to_move;
    hash ^= ZOBRIST[ci][mv] ^ ZOBRIST_SIDE;
    prev_move = last_move;
    last_move = (int16_t)mv;
    ++ply;
    to_move = (int8_t)(-to_move);
  }

  inline int count(int8_t color) const {
    int s = 0;
    for (int i = 0; i < NCELLS; ++i) s += (cells[i] == color);
    return s;
  }
};

// 判断落在 mv 的 color 是否形成五连（mv 处已是 color）。
bool wins_at(const int8_t* cells, int mv, int8_t color);

// 找出 color 一方所有“下一手直接成五”的空点（必胜点）。
// 用 5 格滑窗扫描四条方向的所有直线，O(直线窗口数 * 5)。
void find_win_moves(const int8_t* cells, int8_t color, std::vector<int>& out);

// 棋盘上所有空点。
void empty_moves(const int8_t* cells, std::vector<int>& out);

// 禁手判定（仅黑棋）：mv 处落黑子后是否构成
//   长连（>=6 子）、四四（同时形成两个四）、三三（同时形成两个活三）。
// cells 不包含 mv 处的棋子，函数内部临时落子。
bool is_forbidden(const int8_t* cells, int mv, int8_t color);

// 二面体变换（0..7）：0 恒等，1 逆时针 90°，2 旋转 180°，3 逆时针 270°，
// 4 左右镜像，5 上下镜像，6 主对角转置，7 副对角转置。
int transform_move(int mv, int k);

// 使局面保持不变的变换集合（稳定子），至少包含 0 号恒等变换。
// 空盘时返回全部 8 个；中盘通常只有恒等变换。
void board_stabilizer(const int8_t* cells, std::vector<int>& out);

// 真实终局判定（供根节点使用）：返回 +1 黑胜 / -1 白胜 / 0 无。
int real_winner(const int8_t* cells, int8_t to_move, int ply);

}  // namespace gomoku
