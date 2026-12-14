#include "board.h"
#include "forbidden_finder.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>

namespace gomoku {

uint64_t ZOBRIST[2][NCELLS];
uint64_t ZOBRIST_SIDE;

namespace {
inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
}  // namespace

void init_zobrist() {
  static std::once_flag once;
  std::call_once(once, [] {
    uint64_t s = 0x5A4B555241474F4DULL;  // "SAKURAGOM"
    for (int c = 0; c < 2; ++c)
      for (int i = 0; i < NCELLS; ++i) ZOBRIST[c][i] = splitmix64(s);
    ZOBRIST_SIDE = splitmix64(s);
  });
}

// 以 (x,y) 为中心、沿 (dx,dy) 双向统计同色连续子数。
static inline int run_length(const int8_t* cells, int x, int y, int dx, int dy, int8_t color) {
  int total = 1;
  for (int s = 1; s <= WINLEN; ++s) {
    const int nx = x + dx * s, ny = y + dy * s;
    if (nx < 0 || nx >= BOARD || ny < 0 || ny >= BOARD || cells[xy(nx, ny)] != color) break;
    ++total;
  }
  for (int s = 1; s <= WINLEN; ++s) {
    const int nx = x - dx * s, ny = y - dy * s;
    if (nx < 0 || nx >= BOARD || ny < 0 || ny >= BOARD || cells[xy(nx, ny)] != color) break;
    ++total;
  }
  return total;
}

bool wins_at(const int8_t* cells, int mv, int8_t color) {
  if (mv < 0 || mv >= NCELLS || cells[mv] != color) return false;
  const int x = cell_x(mv), y = cell_y(mv);
  static const int DX[4] = {1, 0, 1, 1};
  static const int DY[4] = {0, 1, 1, -1};
  for (int d = 0; d < 4; ++d) {
    if (run_length(cells, x, y, DX[d], DY[d], color) >= WINLEN) return true;
  }
  return false;
}

namespace {
struct LineTable {
  std::vector<std::vector<int>> lines;  // 每条长度 >= 5 的直线（含索引）
  LineTable() {
    static const int DX[4] = {1, 0, 1, 1};
    static const int DY[4] = {0, 1, 1, -1};
    for (int d = 0; d < 4; ++d) {
      const int dx = DX[d], dy = DY[d];
      for (int y = 0; y < BOARD; ++y) {
        for (int x = 0; x < BOARD; ++x) {
          // 只从“该方向的起点”开始，避免重复
          const int px = x - dx, py = y - dy;
          if (px >= 0 && px < BOARD && py >= 0 && py < BOARD) continue;
          std::vector<int> line;
          int cx = x, cy = y;
          while (cx >= 0 && cx < BOARD && cy >= 0 && cy < BOARD) {
            line.push_back(xy(cx, cy));
            cx += dx;
            cy += dy;
          }
          if ((int)line.size() >= WINLEN) lines.push_back(std::move(line));
        }
      }
    }
  }
};

const LineTable& line_table() {
  static LineTable table;
  return table;
}
}  // namespace

void find_win_moves(const int8_t* cells, int8_t color, std::vector<int>& out) {
  out.clear();
  const auto& lines = line_table().lines;
  for (const auto& line : lines) {
    const int n = (int)line.size();
    for (int i = 0; i + WINLEN <= n; ++i) {
      int stones = 0, empty = -1, empties = 0;
      for (int k = 0; k < WINLEN; ++k) {
        const int8_t v = cells[line[i + k]];
        if (v == color) {
          ++stones;
        } else if (v == 0) {
          ++empties;
          empty = line[i + k];
          if (empties > 1) break;
        } else {
          stones = -1;  // 被对手占据，窗口无效
          break;
        }
      }
      if (stones == WINLEN - 1 && empties == 1) {
        // 去重（同一空点可能属于多个窗口）
        bool dup = false;
        for (int m : out)
          if (m == empty) {
            dup = true;
            break;
          }
        if (!dup) out.push_back(empty);
      }
    }
  }
}

void empty_moves(const int8_t* cells, std::vector<int>& out) {
  out.clear();
  for (int i = 0; i < NCELLS; ++i)
    if (cells[i] == 0) out.push_back(i);
}

int real_winner(const int8_t* cells, int8_t to_move, int ply) {
  if (ply <= 0) return 0;
  // 最后一手是 to_move 的对手下的
  const int8_t last_color = (int8_t)(-to_move);
  // 需要知道最后一手位置：调用方通常用节点里的 last_move，这里做全盘扫描兜底
  for (int i = 0; i < NCELLS; ++i)
    if (cells[i] == last_color && wins_at(cells, i, last_color)) return last_color;
  return 0;
}

// ---------------------------------------------------------------------------
// 禁手（仅黑）：长连 / 四四 / 三三
// ---------------------------------------------------------------------------
namespace {

constexpr int DIRS[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

inline bool inside(int x, int y) { return x >= 0 && x < BOARD && y >= 0 && y < BOARD; }

// 过 (x,y) 沿 (dx,dy) 的连续同色子数（含自身）
int run_len(const int8_t* c, int x, int y, int dx, int dy, int8_t color) {
  int n = 1;
  for (int s : {1, -1}) {
    for (int k = 1; k < BOARD; ++k) {
      const int nx = x + dx * k * s, ny = y + dy * k * s;
      if (!inside(nx, ny) || c[ny * BOARD + nx] != color) break;
      ++n;
    }
  }
  return n;
}

// 该空点是否能让 color 成五（落子后 wins_at）
bool makes_five(const int8_t* c, int mv, int8_t color) {
  int8_t tmp[NCELLS];
  std::memcpy(tmp, c, NCELLS);
  tmp[mv] = color;
  return wins_at(tmp, mv, color);
}

// 落子后 color 的所有“成五点”（下一手能成五的空点）
void win_points_inplace(int8_t* c, int8_t color, std::vector<int>& out) { find_win_moves(c, color, out); }

}  // namespace

bool is_forbidden(const int8_t* cells, int mv, int8_t color) {
  // 使用 KataGomo/KataGo 的 ForbiddenPointFinder（标准连珠禁手判定，含三三递归合法性）。
  if (color != 1) return false;  // 只有黑棋有禁手
  if (mv < 0 || mv >= NCELLS || cells[mv] != 0) return false;
  CForbiddenPointFinder f(BOARD);
  for (int i = 0; i < NCELLS; ++i) {
    if (cells[i] == 1) f.SetStone(i % BOARD, i / BOARD, C_BLACK);
    else if (cells[i] == -1) f.SetStone(i % BOARD, i / BOARD, C_WHITE);
  }
  return f.isForbidden(mv % BOARD, mv / BOARD);
}

// ---------------------------------------------------------------------------
// 二面体对称（8 个变换）与稳定子
// ---------------------------------------------------------------------------
int transform_move(int mv, int k) {
  const int x = mv % BOARD, y = mv / BOARD;
  const int L = BOARD - 1;
  int nx = x, ny = y;
  switch (k & 7) {
    case 0: nx = x;      ny = y;      break;  // 恒等
    case 1: nx = y;      ny = L - x;  break;  // 逆时针 90°
    case 2: nx = L - x;  ny = L - y;  break;  // 180°
    case 3: nx = L - y;  ny = x;      break;  // 逆时针 270°
    case 4: nx = L - x;  ny = y;      break;  // 左右镜像
    case 5: nx = x;      ny = L - y;  break;  // 上下镜像
    case 6: nx = y;      ny = x;      break;  // 主对角转置
    case 7: nx = L - y;  ny = L - x;  break;  // 副对角转置
  }
  return ny * BOARD + nx;
}

void board_stabilizer(const int8_t* c, std::vector<int>& out) {
  out.clear();
  for (int k = 0; k < 8; ++k) {
    bool same = true;
    for (int i = 0; i < NCELLS; ++i) {
      if (c[transform_move(i, k)] != c[i]) {
        same = false;
        break;
      }
    }
    if (same) out.push_back(k);
  }
}

}  // namespace gomoku
