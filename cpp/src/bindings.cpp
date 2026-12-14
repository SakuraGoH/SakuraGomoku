// pybind11 绑定：把 C++ MCTS 暴露给 Python（numpy 零拷贝输出）。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

#include "mcts.h"

namespace py = pybind11;
using namespace gomoku;

namespace {

template <typename T>
py::array_t<T> vec_to_array(const std::vector<T>& v) {
  py::array_t<T> arr((py::ssize_t)v.size());
  if (!v.empty()) std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(T));
  return arr;
}

template <typename T>
py::array_t<T> vec_to_array2(const std::vector<T>& v, py::ssize_t rows, py::ssize_t cols) {
  py::array_t<T> arr({rows, cols});
  if (rows > 0 && cols > 0 && !v.empty()) {
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(T));
  }
  return arr;
}

}  // namespace

PYBIND11_MODULE(_gomoku_cpp, m) {
  m.doc() = "SakuraGomoku C++ search core: board, threat pruning, AlphaZero MCTS.";

  py::class_<Params>(m, "Params")
      .def(py::init<>())
      .def_readwrite("c_puct", &Params::c_puct)
      .def_readwrite("c_puct_root", &Params::c_puct_root)
      .def_readwrite("root_bonus", &Params::root_bonus)
      .def_readwrite("root_visit_floor", &Params::root_visit_floor)
      .def_readwrite("root_floor_topk", &Params::root_floor_topk)
      .def_readwrite("fpu_reduction", &Params::fpu_reduction)
      .def_readwrite("dirichlet_alpha", &Params::dirichlet_alpha)
      .def_readwrite("dirichlet_eps", &Params::dirichlet_eps)
      .def_readwrite("prune_forced", &Params::prune_forced)
      .def_readwrite("tt_enabled", &Params::tt_enabled)
      .def_readwrite("tt_max_entries", &Params::tt_max_entries)
      .def_readwrite("tt_min_visits", &Params::tt_min_visits)
      .def_readwrite("rule", &Params::rule)
      .def_readwrite("symmetry_prune", &Params::symmetry_prune)
      .def_readwrite("symmetry_ply_limit", &Params::symmetry_ply_limit)
      .def_readwrite("graph_search", &Params::graph_search)
      .def_readwrite("virtual_loss", &Params::virtual_loss);

  py::class_<TT>(m, "TT")
      .def(py::init<int>(), py::arg("max_entries"))
      .def("size", &TT::size)
      .def("clear", &TT::clear);

  py::class_<MCTS>(m, "MCTS")
      .def(py::init<TT*, const Params&, uint64_t>(), py::arg("tt"), py::arg("params"),
           py::arg("seed") = 0, py::keep_alive<1, 2>())
      .def("reset", &MCTS::reset)
      .def("set_moves", &MCTS::set_moves, py::arg("moves"))
      .def("seed", &MCTS::seed)
      .def("advance", &MCTS::advance, py::arg("move"))
      .def("apply_root_noise", &MCTS::apply_root_noise)
      .def("root_visits", &MCTS::root_visits)
      .def("root_value", &MCTS::root_value)
      .def("node_count", &MCTS::node_count)
      .def("edge_count", &MCTS::edge_count)
      .def("merge_count", &MCTS::merge_count)
      .def("tt_size", &MCTS::tt_size)
      .def("game_over", &MCTS::game_over)
      .def("winner", &MCTS::winner)
      .def("is_draw", &MCTS::is_draw)
      .def("ply", &MCTS::ply)
      .def("side_to_move", &MCTS::side_to_move)
      .def("last_move", &MCTS::last_move)
      .def("prev_move", &MCTS::prev_move)
      .def("current_cells", [](const MCTS& self) {
        py::array_t<int8_t> arr(NCELLS);
        self.current_cells(arr.mutable_data());
        return arr;
      })
      .def("collect_raw",
           [](MCTS& self, int k) {
             // 纯 C++ 部分：释放 GIL，允许线程池并行
             py::gil_scoped_release release;
             self.collect_raw(k);
           },
           py::arg("k"))
      .def("take_batch", [](MCTS& self) {
        // 必须回到持有 GIL 的线程调用：只做数组拷贝，不做搜索
        const LeafBatch& batch = self.batch();
        const int n = batch.n;
        py::dict d;
        d["n"] = n;
        d["ids"] = vec_to_array<int32_t>(batch.ids);
        d["cells"] = vec_to_array2<int8_t>(batch.cells, n, NCELLS);
        d["to_move"] = vec_to_array<int8_t>(batch.to_move);
        d["last_move"] = vec_to_array<int32_t>(batch.last_move);
        d["prev_move"] = vec_to_array<int32_t>(batch.prev_move);
        d["ply"] = vec_to_array<int32_t>(batch.ply);
        d["legal"] = vec_to_array2<uint8_t>(batch.legal, n, NCELLS);
        return d;
      })
      .def("collect", [](MCTS& self, int k) {
        LeafBatch batch;
        const int n = self.collect(k, batch);
        py::dict d;
        d["n"] = n;
        d["ids"] = vec_to_array<int32_t>(batch.ids);
        d["cells"] = vec_to_array2<int8_t>(batch.cells, n, NCELLS);
        d["to_move"] = vec_to_array<int8_t>(batch.to_move);
        d["last_move"] = vec_to_array<int32_t>(batch.last_move);
        d["prev_move"] = vec_to_array<int32_t>(batch.prev_move);
        d["ply"] = vec_to_array<int32_t>(batch.ply);
        d["legal"] = vec_to_array2<uint8_t>(batch.legal, n, NCELLS);
        return d;
      })
      .def("apply_eval",
           [](MCTS& self, py::array_t<int32_t, py::array::c_style | py::array::forcecast> ids,
              py::array_t<float, py::array::c_style | py::array::forcecast> priors,
              py::array_t<float, py::array::c_style | py::array::forcecast> values) {
             const auto n = (int)ids.size();
             if (n == 0) return;
             const auto pb = priors.request();
             if (pb.ndim != 2 || pb.shape[0] != n || pb.shape[1] != NCELLS)
               throw std::runtime_error("priors must be (n, 225) float32");
             // 取出指针后释放 GIL，树内计算可以多线程并行
             const float* priors_ptr = (const float*)pb.ptr;
             py::gil_scoped_release release;
             self.apply_eval(ids.data(), priors_ptr, values.data(), n);
           },
           py::arg("ids"), py::arg("priors"), py::arg("values"))
      .def("root_policy",
           [](const MCTS& self, float temp) {
             py::array_t<float> arr(NCELLS);
             self.root_policy(temp, arr.mutable_data());
             return arr;
           },
           py::arg("temp") = 1.0f)
      .def("root_debug",
           [](const MCTS& self) {
             int expanded = 0, n_edges = 0, pending = 0, term_value = 0, term_real = 0;
             int visits = 0, ply = 0, pending_queue = 0;
             self.root_debug(expanded, n_edges, pending, term_value, term_real, visits, ply,
                             pending_queue);
             py::dict d;
             d["expanded"] = expanded;
             d["n_edges"] = n_edges;
             d["pending"] = pending;
             d["term_value"] = term_value;
             d["term_real"] = term_real;
             d["visits"] = visits;
             d["ply"] = ply;
             d["pending_queue"] = pending_queue;
             return d;
           })
      .def("root_edges",
           [](const MCTS& self) {
             std::vector<int> moves;
             std::vector<float> ps, ws;
             std::vector<int32_t> ns;
             self.root_edges(moves, ps, ns, ws);
             py::dict d;
             d["moves"] = vec_to_array<int32_t>(std::vector<int32_t>(moves.begin(), moves.end()));
             d["p"] = vec_to_array<float>(ps);
             d["n"] = vec_to_array<int32_t>(ns);
             d["w"] = vec_to_array<float>(ws);
             return d;
           });

  // 供单元测试使用：直接调用威胁检测
  m.def(
      "find_win_moves",
      [](py::array_t<int8_t, py::array::c_style | py::array::forcecast> cells, int color) {
        if (cells.size() != NCELLS) throw std::runtime_error("cells must have 225 entries");
        std::vector<int> out;
        find_win_moves(cells.data(), (int8_t)color, out);
        return vec_to_array<int32_t>(std::vector<int32_t>(out.begin(), out.end()));
      },
      py::arg("cells"), py::arg("color"));

  m.def(
      "is_forbidden",
      [](py::array_t<int8_t, py::array::c_style | py::array::forcecast> cells, int mv,
         int color) {
        if (cells.size() != NCELLS) throw std::runtime_error("cells must have 225 entries");
        return is_forbidden(cells.data(), mv, (int8_t)color);
      },
      py::arg("cells"), py::arg("mv"), py::arg("color") = 1);

  m.def(
      "wins_at",
      [](py::array_t<int8_t, py::array::c_style | py::array::forcecast> cells, int mv, int color) {
        return wins_at(cells.data(), mv, (int8_t)color);
      },
      py::arg("cells"), py::arg("mv"), py::arg("color"));

  m.def("init_zobrist", &init_zobrist);
}
