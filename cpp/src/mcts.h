// AlphaZero 风格 MCTS：PUCT + 必胜/必应剪枝 + 置换表 + 虚拟损失 + 根节点探索控制。
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

#include "board.h"

namespace gomoku {

struct Params {
  float c_puct = 1.5f;
  float c_puct_root = 1.5f;
  float root_bonus = 0.0f;      // 根节点探索 bonus：score += bonus/(1+N)
  int root_visit_floor = 0;     // 根子节点最少访问次数（仅对先验最高的 topk 个）
  int root_floor_topk = 8;
  float fpu_reduction = 0.20f;  // 首访价值折扣
  float dirichlet_alpha = 0.03f;
  float dirichlet_eps = 0.25f;
  bool prune_forced = true;     // 必胜 / 必应剪枝
  bool tt_enabled = true;       // 置换表 / 局面哈希缓存
  int tt_max_entries = 1500000;
  bool graph_search = true;     // 图搜索：树内相同局面合并（DAG）
  int rule = 0;                 // 0 = 无禁手；1 = 有禁手（黑：长连/四四/三三）
  int tt_min_visits = 2;
  float virtual_loss = 1.0f;    // 并行叶子评估的虚拟损失
  // 开局对称剪枝：局面有非平凡对称时，把等价着法合并成一个"轨道"，
  // 省下的算力用于把开头几手算得更深。
  bool symmetry_prune = true;
  int symmetry_ply_limit = 6;   // 只在手数 <= 该值的节点做合并
};

// ---------------- 置换表（分片加锁，支持多线程并发访问）----------------
struct TTEntry {
  float value = 0.0f;
  int32_t visits = 0;
  int16_t n = 0;
  int16_t moves[8] = {0};
  uint16_t probs[8] = {0};
};

class TT {
 public:
  static constexpr int kShards = 16;

  explicit TT(int max_entries)
      : max_(max_entries > 0 ? max_entries : 1), shard_max_((max_entries + kShards - 1) / kShards) {
    for (auto& s : shards_) s.map.reserve(1 << 12);
  }

  bool find(uint64_t h, TTEntry& out) const {
    const Shard& s = shard(h);
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.map.find(h);
    if (it == s.map.end()) return false;
    out = it->second;
    return true;
  }

  void upsert(uint64_t h, const int16_t* moves, const float* probs, int n) {
    Shard& s = shard(h);
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.map.find(h);
    if (it == s.map.end()) {
      if ((int)s.map.size() >= shard_max_) s.map.clear();  // 分片内简单淘汰
      TTEntry e;
      e.visits = 1;
      e.n = (int16_t)std::min(n, 8);
      for (int i = 0; i < e.n; ++i) {
        e.moves[i] = moves[i];
        float p = probs[i];
        p = std::max(0.0f, std::min(1.0f, p));
        e.probs[i] = (uint16_t)std::lround(p * 65535.0f);
      }
      s.map.emplace(h, e);
    } else {
      it->second.visits += 1;
    }
  }

  void add_visit(uint64_t h, float value) {
    Shard& s = shard(h);
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.map.find(h);
    if (it == s.map.end()) return;
    TTEntry& e = it->second;
    e.visits += 1;
    e.value = (e.visits <= 1) ? value : (0.9f * e.value + 0.1f * value);
  }

  void clear() {
    for (auto& s : shards_) {
      std::lock_guard<std::mutex> lock(s.mu);
      s.map.clear();
    }
  }

  size_t size() const {
    size_t total = 0;
    for (auto& s : shards_) {
      std::lock_guard<std::mutex> lock(s.mu);
      total += s.map.size();
    }
    return total;
  }

 private:
  struct Shard {
    mutable std::mutex mu;
    std::unordered_map<uint64_t, TTEntry> map;
  };
  Shard& shard(uint64_t h) { return shards_[h & (kShards - 1)]; }
  const Shard& shard(uint64_t h) const { return shards_[h & (kShards - 1)]; }

  std::array<Shard, kShards> shards_;
  int max_;
  int shard_max_;
};

// ---------------- 节点 / 边 ----------------
struct Edge {
  int16_t move = 0;
  int32_t child = -1;
  int32_t parent = -1;
  float p = 0.0f;
  float w = 0.0f;  // 从父节点行棋方视角的价值累计
  int32_t n = 0;
  uint8_t floor_tag = 0;  // 1 = 根节点前 K 个高先验候选（享受访问下限）
};

struct Node {
  uint64_t hash = 0;
  int32_t parent = -1;
  int32_t first_edge = 0;
  int32_t visits = 0;
  double vsum = 0.0;   // 从本节点行棋方视角
  int16_t n_edges = 0;
  int16_t move = -1;
  int16_t last_move = -1;
  int16_t prev_move = -1;
  int16_t ply = 0;
  int8_t to_move = 1;
  int8_t expanded = 0;
  int8_t term_value = 0;  // -1/0/+1，本节点行棋方视角
  int8_t term_real = 0;   // 1 = 真实终局（对局结束），0 = 搜索内证明
  int16_t pending = 0;
  int8_t cells[NCELLS] = {0};
};

// 一批待评估叶子。
struct LeafBatch {
  int n = 0;
  std::vector<int32_t> ids;
  std::vector<std::vector<int32_t>> paths;
  std::vector<int8_t> cells;      // n * NCELLS
  std::vector<int8_t> to_move;    // n
  std::vector<int32_t> last_move; // n
  std::vector<int32_t> prev_move; // n
  std::vector<int32_t> ply;       // n
  std::vector<uint8_t> legal;     // n * NCELLS

  void clear() {
    n = 0;
    ids.clear();
    paths.clear();
    cells.clear();
    to_move.clear();
    last_move.clear();
    prev_move.clear();
    ply.clear();
    legal.clear();
  }
  void reserve(int k) {
    ids.reserve(k);
    paths.reserve(k);
    cells.reserve((size_t)k * NCELLS);
    to_move.reserve(k);
    last_move.reserve(k);
    prev_move.reserve(k);
    ply.reserve(k);
    legal.reserve((size_t)k * NCELLS);
  }
};

// ---------------- MCTS ----------------
class MCTS {
 public:
  MCTS(TT* tt, const Params& p, uint64_t seed)
      : tt_(tt), p_(p), rng_(seed ? seed : 0x9E3779B97F4A7C15ULL) {
    init_zobrist();
    nodes_.reserve(1 << 16);
    edges_.reserve(1 << 20);
    reset();
  }

  void seed(uint64_t s) { rng_.seed(s ? s : 1); }

  void reset() {
    nodes_.clear();
    edges_.clear();
    pending_.clear();
    hash_index_.clear();
    root_ = 0;
    Node nd;
    std::memset(nd.cells, 0, NCELLS);
    nd.to_move = 1;
    nd.hash = 0;
    nodes_.push_back(nd);
    hash_index_.emplace(0ULL, 0);
    noise_pending_ = false;
    root_floor_p_ = 1e30f;
  }

  void set_moves(const std::vector<int>& moves) {
    reset();
    for (int m : moves) advance(m);
  }

  int32_t root() const { return root_; }

  // ---- 线程池接口：把"纯 C++ 计算"和"构造 Python 数组"拆成两步 ----
  // collect_raw 可在释放 GIL 的线程里并行执行；take_batch 必须回到主线程调用。
  void collect_raw(int k) { collect(k, batch_); }
  LeafBatch& batch() { return batch_; }
  const LeafBatch& batch() const { return batch_; }

  int root_visits() const { return nodes_[root_].visits; }
  float root_value() const {
    const Node& r = nodes_[root_];
    return r.visits > 0 ? (float)(r.vsum / r.visits) : 0.0f;
  }
  size_t node_count() const { return nodes_.size(); }
  size_t edge_count() const { return edges_.size(); }
  size_t merge_count() const { return merged_; }   // 图搜索合并次数（调试用）

  bool game_over() const { return nodes_[root_].term_real != 0; }
  // 1 黑胜 / -1 白胜 / 0 未结束或和棋
  int winner() const {
    const Node& r = nodes_[root_];
    if (!r.term_real) return 0;
    if (r.term_value < 0) return -r.to_move;  // 本节点行棋方输
    if (r.term_value > 0) return r.to_move;   // 本节点行棋方赢（如对方下禁手）
    return 0;
  }
  bool is_draw() const {
    const Node& r = nodes_[root_];
    return r.term_real && r.term_value == 0;
  }
  int ply() const { return nodes_[root_].ply; }

  void current_cells(int8_t* out) const {
    std::memcpy(out, nodes_[root_].cells, NCELLS);
  }
  int8_t side_to_move() const { return nodes_[root_].to_move; }
  int last_move() const { return nodes_[root_].last_move; }
  int prev_move() const { return nodes_[root_].prev_move; }

  // ---------- 选择 ----------
  int collect(int k, LeafBatch& batch) {
    batch.clear();
    if (k <= 0 || game_over()) return 0;
    batch.reserve(k);
    int got = 0;
    int terminals = 0;
    for (int i = 0; i < k; ++i) {
      const int r = simulate_one(batch);
      if (r == 1) {
        ++got;
      } else if (r == 0) {
        // 选中的叶子已经在上一轮排队等待评估（同一批次内重复命中）：
        // 本次模拟已完整回滚，直接结束本批，等评估回来再继续。
        break;
      } else {
        ++terminals;
      }
    }
    // 整批都撞终局（例如均匀价值下搜索钻进了全是终局的分支）：
    // 强制挑一个"还没建过/没访问过"的根候选展开，保证分析持续推进，
    // 否则 collect 会一直返回 0，访问数卡死。
    if (got == 0 && terminals > 0) {
      got = force_expand_root(batch);
    }
    return got;
  }

  // 强制展开一个未访问的根候选作为叶子（仅在整批撞终局时兜底使用）。
  int force_expand_root(LeafBatch& batch) {
    Node& r = nodes_[root_];
    if (!r.expanded || r.n_edges == 0) return 0;
    int best = -1;
    float bp = -1.0f;
    for (int i = 0; i < r.n_edges; ++i) {
      const Edge& e = edges_[r.first_edge + i];
      if (e.child < 0 && e.p > bp) {
        bp = e.p;
        best = i;
      }
    }
    if (best < 0) {  // 子节点都建过了：挑访问数最少的
      int bn = 1 << 30;
      for (int i = 0; i < r.n_edges; ++i) {
        const Edge& e = edges_[r.first_edge + i];
        if (e.n < bn) {
          bn = e.n;
          best = i;
        }
      }
    }
    if (best < 0) return 0;
    const int32_t eidx = r.first_edge + best;
    const int move = edges_[eidx].move;
    if (edges_[eidx].child < 0) edges_[eidx].child = create_child(root_, move);
    const int32_t child = edges_[eidx].child;
    Node& nd = nodes_[child];
    if (nd.term_real || nd.pending > 0) return 0;
    edges_[eidx].n += 1;
    edges_[eidx].w -= p_.virtual_loss;
    nodes_[root_].visits += 1;
    nd.pending += 1;
    scratch_path_.clear();
    scratch_path_.push_back(eidx);
    emit_leaf(child, batch, (int16_t)move, nodes_[root_].last_move);
    return 1;
  }

  // ---------- 回传 + 扩展 ----------
  void apply_eval(const int32_t* ids, const float* priors, const float* values, int n) {
    for (int i = 0; i < n; ++i) {
      std::vector<int32_t> path;
      pop_pending(ids[i], path);
      Node& nd = nodes_[ids[i]];
      if (nd.pending > 0) --nd.pending;
      nd.visits += 1;
      nd.vsum += values[i];
      if (!nd.expanded) {
        expand(ids[i], priors + (size_t)i * NCELLS);
        if (ids[i] == root_) update_root_floor();
      }
      backup(path, values[i]);
      if (tt_ && p_.tt_enabled) tt_->add_visit(nd.hash, values[i]);
    }
  }

  // ---------- 根节点噪声 ----------
  void apply_root_noise() {
    noise_pending_ = true;
    if (nodes_[root_].expanded) write_noise();
  }

  // ---------- 走子 / 树复用 ----------
  void advance(int move) {
    Node& r = nodes_[root_];
    if (move < 0 || move >= NCELLS || r.cells[move] != 0) {
      throw std::runtime_error("illegal move passed to MCTS::advance");
    }
    const int16_t old_last = r.last_move;
    int32_t child = -1;
    if (r.expanded) {
      for (int i = 0; i < r.n_edges; ++i) {
        Edge& e = edges_[r.first_edge + i];
        if (e.move == move) {
          child = e.child;
          break;
        }
      }
    }
    if (child < 0) child = create_child(root_, move);
    root_ = child;
    // 图搜索下新根节点可能是被合并的共享节点：last/prev 必须按当前路径重置
    nodes_[root_].parent = -1;
    nodes_[root_].last_move = (int16_t)move;
    nodes_[root_].prev_move = old_last;
    pending_.clear();
    noise_pending_ = false;
    update_root_floor();
  }

  // ---------- 输出 ----------
  // 返回访问分布（温度 temp）；temp <= 1e-3 时退化为 one-hot argmax。
  // 注意：低模拟数下大量边访问数相同，argmax 必须用"访问数 -> 先验"两级比较，
  // 否则会按边顺序（= 动作索引升序）决平，永远选到棋盘角落。
  void root_policy(float temp, float* out) const {
    std::memset(out, 0, sizeof(float) * NCELLS);
    const Node& r = nodes_[root_];
    if (!r.expanded || r.n_edges == 0) return;

    // 根节点如果做过对称合并，先把每个轨道的访问/先验均摊回所有等价着法，
    // 这样训练目标不会只教"一个方向"的同一手棋。
    std::vector<int> stab;
    bool orb = p_.symmetry_prune && r.ply <= p_.symmetry_ply_limit;
    if (orb) {
      board_stabilizer(r.cells, stab);
      orb = stab.size() > 1;
    }
    struct Item { int move; int n; float p; };
    std::vector<Item> items;
    int orbit_buf[8];
    for (int i = 0; i < r.n_edges; ++i) {
      const Edge& e = edges_[r.first_edge + i];
      if (!orb) {
        items.push_back({e.move, e.n, e.p});
        continue;
      }
      // 该代表的真实轨道（去重后大小可能只有 1/2/4，角上是 4、中心是 1）
      int k = 0;
      for (int s : stab) {
        const int mv = transform_move(e.move, s);
        bool dup = false;
        for (int j = 0; j < k; ++j) {
          if (orbit_buf[j] == mv) { dup = true; break; }
        }
        if (!dup) orbit_buf[k++] = mv;
      }
      if (k <= 0) { k = 1; orbit_buf[0] = e.move; }
      const int per_n = e.n / k;
      int rem_n = e.n - per_n * k;
      const float per_p = e.p / (float)k;
      for (int j = 0; j < k; ++j) {
        int n = per_n + (rem_n > 0 ? 1 : 0);
        if (rem_n > 0) --rem_n;
        items.push_back({orbit_buf[j], n, per_p});
      }
    }

    int best = -1, best_n = -1;
    float best_p = -1.0f;
    for (size_t i = 0; i < items.size(); ++i) {
      const Item& it = items[i];
      if (it.n > best_n || (it.n == best_n && it.p > best_p)) {
        best_n = it.n;
        best_p = it.p;
        best = (int)i;
      }
    }
    if (temp <= 1e-3f || best < 0 || best_n <= 0) {
      if (best >= 0) out[items[best].move] = 1.0f;
      return;
    }
    const float inv_t = 1.0f / temp;
    const double max_n = (double)best_n;
    double sum = 0.0;
    for (const Item& it : items) {
      const double ratio = (double)it.n / max_n;
      const double w = (ratio <= 0.0) ? 0.0 : std::pow(ratio, (double)inv_t);
      out[it.move] = (float)w;
      sum += w;
    }
    if (sum <= 0) {
      out[items[best].move] = 1.0f;
      return;
    }
    for (const Item& it : items) {
      out[it.move] = (float)(out[it.move] / sum);
    }
  }

  // 根节点各子边的 (move, P, N, W)；做过对称合并时展开成每个等价着法
  void root_edges(std::vector<int>& moves, std::vector<float>& ps, std::vector<int32_t>& ns,
                  std::vector<float>& ws) const {
    moves.clear();
    ps.clear();
    ns.clear();
    ws.clear();
    const Node& r = nodes_[root_];
    std::vector<int> stab;
    bool orb = p_.symmetry_prune && r.ply <= p_.symmetry_ply_limit;
    if (orb) {
      board_stabilizer(r.cells, stab);
      orb = stab.size() > 1;
    }
    for (int i = 0; i < r.n_edges; ++i) {
      const Edge& e = edges_[r.first_edge + i];
      const float q = e.n > 0 ? e.w / e.n : 0.0f;
      if (!orb) {
        moves.push_back(e.move);
        ps.push_back(e.p);
        ns.push_back(e.n);
        ws.push_back(q);
        continue;
      }
      int k = 0;
      int orbit_buf[8];
      for (int s : stab) {
        const int mv = transform_move(e.move, s);
        bool dup = false;
        for (int j = 0; j < k; ++j) {
          if (orbit_buf[j] == mv) { dup = true; break; }
        }
        if (!dup) orbit_buf[k++] = mv;
      }
      if (k <= 0) { k = 1; orbit_buf[0] = e.move; }
      const int per_n = e.n / k;
      int rem_n = e.n - per_n * k;
      for (int j = 0; j < k; ++j) {
        moves.push_back(orbit_buf[j]);
        ps.push_back(e.p / (float)k);
        ns.push_back(per_n + (rem_n > 0 ? 1 : 0));
        if (rem_n > 0) --rem_n;
        ws.push_back(q);
      }
    }
  }

  size_t tt_size() const { return tt_ ? tt_->size() : 0; }

  // 调试用：根节点内部状态
  void root_debug(int& expanded, int& n_edges, int& pending, int& term_value, int& term_real,
                  int& visits, int& ply, int& pending_queue) const {
    const Node& r = nodes_[root_];
    expanded = r.expanded;
    n_edges = r.n_edges;
    pending = r.pending;
    term_value = r.term_value;
    term_real = r.term_real;
    visits = r.visits;
    ply = r.ply;
    pending_queue = (int)pending_.size();
  }

 private:
  // 单次模拟：返回 1 = 产出一个待评估叶子；2 = 命中终局并已回传；0 = 重复叶子，已回滚。
  int simulate_one(LeafBatch& batch) {
    int32_t cur = root_;
    scratch_path_.clear();
    int16_t path_last = nodes_[root_].last_move;
    int16_t path_prev = nodes_[root_].prev_move;
    while (true) {
      Node& nd = nodes_[cur];
      if (nd.term_real || nd.term_value != 0) {
        backup(scratch_path_, (float)nd.term_value);
        return 2;
      }
      if (!nd.expanded) {
        if (nd.pending > 0) {  // 该叶子已在本批次排队，不能重复评估
          abort_path();
          return 0;
        }
        // 未扩展 → 叶子，先占位（虚拟损失已沿路径施加）
        nd.pending += 1;
        emit_leaf(cur, batch, path_last, path_prev);
        return 1;
      }
      if (nd.n_edges == 0) {  // 无路可走（理论上仅满盘）
        backup(scratch_path_, 0.0f);
        return 2;
      }
      const int32_t ei = select_edge(cur);
      const int32_t eidx = nd.first_edge + ei;
      Edge& e = edges_[eidx];
      const int move_here = e.move;
      e.n += 1;
      e.w -= p_.virtual_loss;
      nd.visits += 1;
      scratch_path_.push_back(eidx);
      if (e.child < 0) e.child = create_child(cur, move_here);
      cur = e.child;
      // 最后两手按"当前路径"记录：图搜索合并节点后，节点的 last/prev 可能来自别的路径
      path_prev = path_last;
      path_last = (int16_t)move_here;
    }
  }

  // 完整撤销一次未产生叶子的模拟（虚拟损失、访问计数、价值累计）。
  void abort_path() {
    for (int i = (int)scratch_path_.size() - 1; i >= 0; --i) {
      Edge& e = edges_[scratch_path_[i]];
      e.w += p_.virtual_loss;
      if (e.n > 0) e.n -= 1;
      Node& parent = nodes_[e.parent];
      if (parent.visits > 0) parent.visits -= 1;
    }
    scratch_path_.clear();
  }

  void emit_leaf(int32_t ni, LeafBatch& batch, int16_t path_last, int16_t path_prev) {
    Node& nd = nodes_[ni];
    batch.ids.push_back(ni);
    batch.paths.push_back(scratch_path_);
    batch.cells.insert(batch.cells.end(), nd.cells, nd.cells + NCELLS);
    batch.to_move.push_back(nd.to_move);
    batch.last_move.push_back(path_last);
    batch.prev_move.push_back(path_prev);
    batch.ply.push_back(nd.ply);
    for (int i = 0; i < NCELLS; ++i) batch.legal.push_back(nd.cells[i] == 0 ? 1 : 0);
    ++batch.n;
    pending_.emplace_back(ni, scratch_path_);
  }

  void pop_pending(int32_t id, std::vector<int32_t>& path) {
    for (auto it = pending_.begin(); it != pending_.end(); ++it) {
      if (it->first == id) {
        path = it->second;
        pending_.erase(it);
        return;
      }
    }
    path.clear();
  }

  void backup(const std::vector<int32_t>& path, float v) {
    float cur = v;
    for (int i = (int)path.size() - 1; i >= 0; --i) {
      Edge& e = edges_[path[i]];
      const float vp = -cur;
      e.w += vp + p_.virtual_loss;  // 还原虚拟损失 + 真实价值
      cur = vp;
      nodes_[e.parent].vsum += cur;
    }
  }

  int32_t select_edge(int32_t ni) {
    const Node& nd = nodes_[ni];
    const bool is_root = (ni == root_);
    const int n_edges = nd.n_edges;
    // 平局裁决：从随机起点遍历，避免"永远选边数组里最靠前的那条"。
    // 边的顺序等于动作索引（y*15+x），固定起点会在对称局面（如空棋盘）里
    // 系统性偏向低索引 → 棋盘上部/左侧，最终整盘棋都堆在那个区域。
    const int start = (n_edges > 1) ? (int)(rng_() % (uint32_t)n_edges) : 0;

    // 根节点访问下限：先满足先验最高的 topk 个候选各 floor 次
    if (is_root && p_.root_visit_floor > 0) {
      int32_t cand = -1;
      int32_t best_n = p_.root_visit_floor;
      auto consider_floor = [&](int i) {
        const Edge& e = edges_[nd.first_edge + i];
        if (e.floor_tag && e.n < best_n) {
          best_n = e.n;
          cand = i;
        }
      };
      for (int i = start; i < n_edges; ++i) consider_floor(i);
      for (int i = 0; i < start; ++i) consider_floor(i);
      if (cand >= 0) return cand;
    }

    const float parent_v = nd.visits > 0 ? (float)(nd.vsum / nd.visits) : 0.0f;
    const float fpu = parent_v - p_.fpu_reduction;
    const float c = is_root ? p_.c_puct_root : p_.c_puct;
    const float sqrt_n = std::sqrt((float)nd.visits + 1.0f);
    int32_t best = -1;
    double best_score = -1e300;
    auto consider = [&](int i) {
      const Edge& e = edges_[nd.first_edge + i];
      const float q = e.n > 0 ? (float)(e.w / e.n) : fpu;
      const float u = c * e.p * sqrt_n / (1.0f + e.n);
      double s = (double)q + (double)u;
      if (is_root && p_.root_bonus > 0.0f) s += (double)p_.root_bonus / (1.0 + e.n);
      if (s > best_score) {
        best_score = s;
        best = i;
      }
    };
    for (int i = start; i < n_edges; ++i) consider(i);
    for (int i = 0; i < start; ++i) consider(i);
    return best >= 0 ? best : 0;
  }

  int32_t create_child(int32_t pi, int move) {
    const Node parent = nodes_[pi];  // 复制，避免 vector 扩容失效
    if (move < 0 || move >= NCELLS || parent.cells[move] != 0) {
      throw std::runtime_error("illegal move passed to MCTS::create_child");
    }
    const int8_t color = parent.to_move;
    const uint64_t h = parent.hash ^ ZOBRIST[color == 1 ? 0 : 1][move] ^ ZOBRIST_SIDE;
    // 图搜索：同一个树内相同局面只保留一个节点（DAG），共享子树统计
    if (p_.graph_search) {
      auto it = hash_index_.find(h);
      if (it != hash_index_.end()) {
        ++merged_;
        return it->second;
      }
    }
    Node nd;
    std::memcpy(nd.cells, parent.cells, NCELLS);
    nd.cells[move] = color;
    nd.to_move = (int8_t)(-color);
    nd.ply = (int16_t)(parent.ply + 1);
    nd.prev_move = parent.last_move;
    nd.last_move = (int16_t)move;
    nd.parent = pi;
    nd.move = (int16_t)move;
    nd.hash = h;
    if (p_.rule == 1 && color == 1 && is_forbidden(parent.cells, move, color)) {
      // 黑棋下禁手：立即判负（本节点行棋方是白，判白胜）
      nd.term_real = 1;
      nd.term_value = 1;
    } else if (wins_at(nd.cells, move, color)) {
      nd.term_value = -1;  // 本节点行棋方（对手）已输
      nd.term_real = 1;
    } else if (nd.ply >= NCELLS) {
      nd.term_value = 0;
      nd.term_real = 1;
    }
    nodes_.push_back(nd);
    const int32_t idx = (int32_t)nodes_.size() - 1;
    if (p_.graph_search) hash_index_.emplace(h, idx);
    return idx;
  }

  // 生成候选着法（含必胜/必应剪枝）。
  void gather_moves(int32_t ni, std::vector<int>& out) {
    const Node& nd = nodes_[ni];
    empty_moves(nd.cells, out);
    if (!p_.prune_forced || out.empty()) return;
    find_win_moves(nd.cells, nd.to_move, scratch_wins_);
    drop_forbidden(nd.cells, nd.to_move, scratch_wins_);
    if (!scratch_wins_.empty()) {  // 我方有成五点：只考虑直接获胜
      out = scratch_wins_;
      return;
    }
    find_win_moves(nd.cells, (int8_t)(-nd.to_move), scratch_opp_wins_);
    drop_forbidden(nd.cells, (int8_t)(-nd.to_move), scratch_opp_wins_);
    if (!scratch_opp_wins_.empty()) {  // 对手有成五点：必须挡（多点则必败）
      out = scratch_opp_wins_;
    }
  }

  // renju 下黑棋的“成五点”里可能混有禁手（比如补成六连的冲四点）。
  // 这些点不是威胁（黑棋下下去直接输），不能拿来做必胜/必应剪枝。
  void drop_forbidden(const int8_t* cells, int8_t color, std::vector<int>& moves) const {
    if (p_.rule != 1 || color != 1) return;
    moves.erase(std::remove_if(moves.begin(), moves.end(),
                               [&](int mv) { return is_forbidden(cells, mv, color); }),
                moves.end());
  }

  void expand(int32_t ni, const float* priors) {
    Node& nd = nodes_[ni];
    gather_moves(ni, scratch_moves_);
    int n = (int)scratch_moves_.size();

    // ---- 开局对称剪枝：把等价着法合并成一个轨道 ----
    // 轨道代表 = 该着法在稳定子下所有像里的最小下标；轨道先验 = 所有成员先验之和。
    // 这样省下的分支因子会转化成本轨道更深的搜索，开局几手能算得更远。
    bool merged = false;
    if (p_.symmetry_prune && n > 1 && nd.ply <= p_.symmetry_ply_limit) {
      board_stabilizer(nd.cells, scratch_stab_);
      if (scratch_stab_.size() > 1) {
        scratch_ps_.assign(NCELLS, 0.0f);
        for (int i = 0; i < n; ++i) {
          const int mv = scratch_moves_[i];
          int rep = mv;
          for (int k : scratch_stab_) rep = std::min(rep, transform_move(mv, k));
          const float p = priors ? priors[mv] : 1.0f;
          scratch_ps_[rep] += (p > 0.0f ? p : 0.0f);
          scratch_moves_[i] = rep;
        }
        std::sort(scratch_moves_.begin(), scratch_moves_.begin() + n);
        n = (int)(std::unique(scratch_moves_.begin(), scratch_moves_.begin() + n) -
                  scratch_moves_.begin());
        scratch_p_merged_.assign(n, 0.0f);
        for (int i = 0; i < n; ++i) scratch_p_merged_[i] = scratch_ps_[scratch_moves_[i]];
        merged = true;
      }
    }

    nd.first_edge = (int32_t)edges_.size();
    nd.n_edges = (int16_t)n;
    nd.expanded = 1;
    if (n == 0) return;

    scratch_ps_.assign(n, 0.0f);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      float p;
      if (merged) {
        p = scratch_p_merged_[i];
      } else {
        p = priors ? priors[scratch_moves_[i]] : 1.0f;
      }
      if (!(p > 0.0f)) p = 0.0f;
      scratch_ps_[i] = p;
      sum += p;
    }
    if (sum <= 1e-12) {
      for (int i = 0; i < n; ++i) scratch_ps_[i] = 1.0f / (float)n;
    } else {
      for (int i = 0; i < n; ++i) scratch_ps_[i] = (float)(scratch_ps_[i] / sum);
    }

    // 置换表：融合历史上该局面的策略先验
    if (tt_ && p_.tt_enabled) {
      TTEntry te;
      if (tt_->find(nd.hash, te) && te.visits >= p_.tt_min_visits && te.n > 0) {
        scratch_tt_.assign(NCELLS, 0.0f);
        for (int i = 0; i < te.n; ++i) {
          scratch_tt_[te.moves[i]] = (float)te.probs[i] / 65535.0f;
        }
        double s2 = 0.0;
        for (int i = 0; i < n; ++i) {
          const float pt = scratch_tt_[scratch_moves_[i]];
          scratch_ps_[i] = 0.5f * scratch_ps_[i] + 0.5f * pt;
          s2 += scratch_ps_[i];
        }
        if (s2 > 1e-12)
          for (int i = 0; i < n; ++i) scratch_ps_[i] = (float)(scratch_ps_[i] / s2);
      }
    }

    // 写入边
    for (int i = 0; i < n; ++i) {
      Edge e;
      e.move = (int16_t)scratch_moves_[i];
      e.child = -1;
      e.parent = ni;
      e.p = scratch_ps_[i];
      e.w = 0.0f;
      e.n = 0;
      edges_.push_back(e);
    }

    // 更新置换表策略
    if (tt_ && p_.tt_enabled && n > 0) {
      // 取先验最高的 8 个
      scratch_idx_.resize(n);
      for (int i = 0; i < n; ++i) scratch_idx_[i] = i;
      const int k = std::min(n, 8);
      std::partial_sort(scratch_idx_.begin(), scratch_idx_.begin() + k, scratch_idx_.end(),
                        [&](int a, int b) { return scratch_ps_[a] > scratch_ps_[b]; });
      int16_t mv[8];
      float pr[8];
      for (int i = 0; i < k; ++i) {
        mv[i] = (int16_t)scratch_moves_[scratch_idx_[i]];
        pr[i] = scratch_ps_[scratch_idx_[i]];
      }
      tt_->upsert(nd.hash, mv, pr, k);
    }

    if (ni == root_) write_noise();
  }

  void write_noise() {
    if (!noise_pending_) return;
    Node& r = nodes_[root_];
    noise_pending_ = false;
    if (!r.expanded || r.n_edges <= 0) return;
    const float alpha = std::max(0.01f, p_.dirichlet_alpha);
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    std::vector<double> samples(r.n_edges);
    double sum = 0.0;
    for (int i = 0; i < r.n_edges; ++i) {
      samples[i] = gamma(rng_);
      sum += samples[i];
    }
    if (sum <= 1e-12) return;
    const float eps = p_.dirichlet_eps;
    for (int i = 0; i < r.n_edges; ++i) {
      Edge& e = edges_[r.first_edge + i];
      const double noise = samples[i] / sum;
      double p = (1.0 - eps) * (double)e.p + eps * noise;
      e.p = (float)p;
    }
    // 重新归一化（数值安全）
    double s = 0.0;
    for (int i = 0; i < r.n_edges; ++i) s += edges_[r.first_edge + i].p;
    if (s > 1e-12)
      for (int i = 0; i < r.n_edges; ++i) edges_[r.first_edge + i].p = (float)(edges_[r.first_edge + i].p / s);
    update_root_floor();
  }

  // 重新标记根节点的 top-K 高先验候选。原先用"先验 >= 第 K 大值"判断，
  // 先验大量并列时几乎全部着法都会被纳入保底集，导致访问数被摊成 1，
  // 最后 argmax 按边顺序决平，永远选索引最小的区域。
  void update_root_floor() {
    if (root_floor_first_ >= 0 && root_floor_n_ > 0) {
      for (int i = 0; i < root_floor_n_; ++i) edges_[root_floor_first_ + i].floor_tag = 0;
    }
    root_floor_first_ = -1;
    root_floor_n_ = 0;
    root_floor_p_ = 1e30f;
    if (p_.root_visit_floor <= 0) return;
    const Node& r = nodes_[root_];
    if (!r.expanded || r.n_edges <= 0) return;
    const int n = r.n_edges;
    const int k = std::min(std::max(1, p_.root_floor_topk), n);
    scratch_idx_.resize(n);
    for (int i = 0; i < n; ++i) scratch_idx_[i] = i;
    // 先打乱：先验几乎全相等时（训练初期很常见），避免按边下标决平导致
    // 保底访问永远落在棋盘上边缘（索引最小的那一批格子）。
    std::shuffle(scratch_idx_.begin(), scratch_idx_.end(), rng_);
    std::partial_sort(scratch_idx_.begin(), scratch_idx_.begin() + k, scratch_idx_.end(),
                      [&](int a, int b) {
                        return edges_[r.first_edge + a].p > edges_[r.first_edge + b].p;
                      });
    for (int i = 0; i < k; ++i) edges_[r.first_edge + scratch_idx_[i]].floor_tag = 1;
    root_floor_first_ = r.first_edge;
    root_floor_n_ = n;
    root_floor_p_ = edges_[r.first_edge + scratch_idx_[k - 1]].p;
  }

  TT* tt_;
  Params p_;
  std::mt19937_64 rng_;
  std::vector<Node> nodes_;
  std::vector<Edge> edges_;
  std::deque<std::pair<int32_t, std::vector<int32_t>>> pending_;
  int32_t root_ = 0;
  bool noise_pending_ = false;
  float root_floor_p_ = 1e30f;
  int32_t root_floor_first_ = -1;  // 上次标记的根边区间（用于清理）
  int root_floor_n_ = 0;

  std::vector<int32_t> scratch_path_;
  std::vector<int> scratch_moves_, scratch_wins_, scratch_opp_wins_, scratch_idx_;
  std::vector<int> scratch_stab_;                       // 局面稳定子（对称变换编号）
  std::vector<float> scratch_p_merged_;                 // 合并后每个轨道的先验
  std::vector<float> scratch_ps_, scratch_tt_;
  LeafBatch batch_;  // collect_raw 的结果，供 take_batch 在主线程转成数组
  std::unordered_map<uint64_t, int32_t> hash_index_;  // 图搜索：局面哈希 -> 节点索引
  size_t merged_ = 0;  // 图搜索命中的合并次数
};

}  // namespace gomoku
