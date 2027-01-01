#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "inject/allocator.h"
#include "ipc/predicate_ir.h"

namespace cuproof {

inline uint64_t fnv1a_64_bytes(const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

enum class CaptureStatus : uint32_t {
  Idle = 0,
  Armed = 1,
  Captured = 2,
  Timeout = 3,
  NotReproduced = 4,
  TooLarge = 5,
  Capturing = 6,
  UnsupportedLaunch = 7,
};

struct ParamSpan {
  size_t offset = 0;
  size_t size = 0;
};

struct CapturedBuffer {
  uint64_t device_base = 0;
  std::vector<uint8_t> data;
  std::vector<uint8_t> ref_data;
};

struct ParamReloc {
  static constexpr uint32_t kIndirectBufFlag = 0x80000000u;
  static constexpr uint32_t kGlobalBufFlag = 0x40000000u;
  uint32_t param_idx = 0;
  uint32_t param_offset = 0;
  uint32_t buf_idx = 0;
  uint32_t pad = 0;
  uint64_t buf_offset = 0;
};

struct LaunchAttr {
  uint32_t id = 0;
  uint32_t v0 = 0;
  uint32_t v1 = 0;
  uint32_t v2 = 0;
};

enum class TensorMapKind : uint8_t {
  Tiled = 0,
  Im2col = 1,
};

struct TensorMapDesc {
  uint8_t kind = 0;
  uint8_t rank = 0;
  uint16_t pad0 = 0;
  uint32_t data_type = 0;
  uint64_t global_address = 0;
  uint64_t global_dim[5]{};
  uint64_t global_strides[4]{};
  uint32_t box_dim[5]{};
  int32_t lower_corner[3]{};
  int32_t upper_corner[3]{};
  uint32_t channels_per_pixel = 0;
  uint32_t pixels_per_column = 0;
  uint32_t element_strides[5]{};
  uint32_t interleave = 0;
  uint32_t swizzle = 0;
  uint32_t l2_promotion = 0;
  uint32_t oob_fill = 0;
};

struct TensorMapReloc {
  uint32_t param_idx = 0;
  uint32_t param_offset = 0;
  uint32_t buf_idx = 0;
  uint32_t pad = 0;
  uint64_t buf_offset = 0;
  TensorMapDesc desc{};
};

struct CapturedGlobal {
  std::string name;
  std::vector<uint8_t> data;
};

struct GraphKernelNode {
  std::string kernel_name;
  std::string ptx_or_cubin;
  uint32_t grid[3]{1, 1, 1};
  uint32_t block[3]{1, 1, 1};
  uint32_t smem_bytes = 0;
  bool is_extra_params = false;
  std::vector<std::vector<uint8_t>> params;
  std::vector<ParamReloc> relocs;
  std::vector<TensorMapReloc> tensor_map_relocs;
  std::vector<LaunchAttr> launch_attrs;
};

struct GraphEdge {
  uint32_t from = 0;
  uint32_t to = 0;
};

struct CapturedLaunch {
  std::string kernel_name;
  std::string ptx_or_cubin;
  uint32_t grid[3]{1, 1, 1};
  uint32_t block[3]{1, 1, 1};
  uint32_t cluster[3]{0, 0, 0};
  uint32_t smem_bytes = 0;
  bool is_extra_params = false;
  bool is_cooperative = false;
  bool is_graph = false;
  uint64_t live_duration_ns = 0;
  uint32_t sm_arch = 0;
  std::string gpu_name;
  std::vector<std::string> ptx_images;
  std::vector<CapturedBuffer> buffers;
  std::vector<std::vector<uint8_t>> params;
  std::vector<ParamReloc> relocs;
  std::vector<LaunchAttr> launch_attrs;
  std::vector<TensorMapReloc> tensor_map_relocs;
  std::vector<CapturedGlobal> globals;
  std::vector<GraphKernelNode> graph_nodes;
  std::vector<GraphEdge> graph_edges;

  void clear_payload() {
    buffers.clear();
    params.clear();
    relocs.clear();
    launch_attrs.clear();
    tensor_map_relocs.clear();
    globals.clear();
    graph_nodes.clear();
    graph_edges.clear();
    ptx_or_cubin.clear();
    ptx_images.clear();
    is_graph = false;
  }
};

class TensorMapRegistry {
 public:
  void record(const void* encoded_128, const TensorMapDesc& desc) {
    if (!encoded_128) return;
    uint64_t h = fnv1a_64_bytes(encoded_128, 128);
    std::lock_guard<std::mutex> lk(mu_);
    if (entries_.size() >= 65536 && entries_.find(h) == entries_.end()) entries_.clear();
    entries_[h] = desc;
    count_.store(entries_.size(), std::memory_order_release);
  }

  std::optional<TensorMapDesc> lookup(uint64_t hash) const {
    if (count_.load(std::memory_order_acquire) == 0) return std::nullopt;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(hash);
    if (it == entries_.end()) return std::nullopt;
    return it->second;
  }

  bool empty() const { return count_.load(std::memory_order_acquire) == 0; }

 private:
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, TensorMapDesc> entries_;
  std::atomic<size_t> count_{0};
};

class GlobalRegistry {
 public:
  struct Entry {
    uintptr_t module = 0;
    std::string name;
    uint64_t dptr = 0;
    size_t bytes = 0;
    bool dirty = false;
    bool is_library = false;
    std::vector<uint8_t> shadow;
  };

  void on_get_global(uintptr_t mod, std::string_view name, uint64_t dptr, size_t bytes,
                     bool is_library = false) {
    if (!dptr || !bytes || name.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_dptr_.find(dptr);
    if (it != by_dptr_.end()) {
      auto& e = entries_[it->second];
      if (mod) e.module = mod;
      if (is_library) e.is_library = true;
      e.name = std::string(name);
      e.bytes = bytes;
      return;
    }
    if (entries_.size() >= 16384) return;
    by_dptr_[dptr] = entries_.size();
    entries_.push_back({mod, std::string(name), dptr, bytes, false, is_library, {}});
    count_.store(entries_.size(), std::memory_order_release);
  }

  void on_htod(uint64_t dst, const void* src, size_t bytes) {
    if (!dst || !bytes || count_.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : entries_) {
      if (dst >= e.dptr && dst < e.dptr + e.bytes) {
        size_t off = static_cast<size_t>(dst - e.dptr);
        size_t n = std::min(bytes, e.bytes - off);
        e.dirty = true;
        if (src && e.bytes <= (16ull << 20)) {
          if (e.shadow.size() != e.bytes) e.shadow.assign(e.bytes, 0);
          std::memcpy(e.shadow.data() + off, src, n);
        }
        return;
      }
    }
  }

  template <typename CopyDtoH>
  bool collect(uintptr_t mod, uint64_t& total_bytes, uint64_t max_bytes, CopyDtoH&& copy_dtoh,
               std::vector<CapturedGlobal>& out) const {
    if (count_.load(std::memory_order_acquire) == 0) return true;
    std::vector<Entry> snap;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto& e : entries_) {
        if ((mod != 0 && e.module == mod) || e.is_library || (mod == 0 && e.dirty))
          snap.push_back(e);
      }
    }
    for (const auto& e : snap) {
      bool dup = false;
      for (const auto& g : out) {
        if (g.name == e.name) {
          dup = true;
          break;
        }
      }
      if (dup) continue;
      if (total_bytes + e.bytes > max_bytes) return false;
      CapturedGlobal cg;
      cg.name = e.name;
      cg.data.resize(e.bytes);
      if (!copy_dtoh(cg.data.data(), e.dptr, e.bytes)) {
        if (e.shadow.size() == e.bytes)
          cg.data = e.shadow;
        else
          continue;
      }
      total_bytes += e.bytes;
      out.push_back(std::move(cg));
    }
    return true;
  }

  bool empty() const { return count_.load(std::memory_order_acquire) == 0; }

 private:
  mutable std::mutex mu_;
  std::vector<Entry> entries_;
  std::unordered_map<uint64_t, size_t> by_dptr_;
  std::atomic<size_t> count_{0};
};

class GraphRegistry {
 public:
  struct NodeInfo {
    uintptr_t graph = 0;
    uintptr_t fn = 0;
    uintptr_t kern = 0;
    uintptr_t module = 0;
    std::string kernel_name;
    uint32_t grid[3]{1, 1, 1};
    uint32_t block[3]{1, 1, 1};
    uint32_t smem_bytes = 0;
    bool is_extra_params = false;
    bool is_memset = false;
    bool is_unsupported = false;
    bool is_disabled = false;
    uintptr_t parent_child_node = 0;
    std::vector<std::vector<uint8_t>> params;
    std::vector<ParamSpan> param_layout;
    std::vector<LaunchAttr> launch_attrs;
  };

  struct ExecSnapshot {
    std::vector<std::pair<uintptr_t, NodeInfo>> nodes;
    std::vector<std::pair<uintptr_t, uintptr_t>> edges;
  };

  void on_add_kernel_node(uintptr_t graph, uintptr_t node, NodeInfo info, const uintptr_t* deps,
                          size_t ndeps) {
    if (!graph || !node) return;
    info.graph = graph;
    std::lock_guard<std::mutex> lk(mu_);
    auto& g = graphs_[graph];
    if (nodes_.find(node) == nodes_.end()) g.node_order.push_back(node);
    nodes_[node] = std::move(info);
    for (size_t i = 0; i < ndeps; ++i) {
      if (deps && deps[i]) add_edge_locked(g, deps[i], node);
    }
  }

  void on_update_node_params(uintptr_t node, NodeInfo info) {
    if (!node) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = nodes_.find(node);
    if (it != nodes_.end()) {
      info.graph = it->second.graph;
      it->second = std::move(info);
    }
  }

  void on_exec_set_params(uintptr_t exec, uintptr_t node, NodeInfo info) {
    if (!exec || !node) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = exec_snapshots_.find(exec);
    if (sit != exec_snapshots_.end()) {
      for (auto& [nid, ni] : sit->second.nodes) {
        if (nid == node) {
          info.parent_child_node = ni.parent_child_node;
          info.is_disabled = ni.is_disabled;
          if (info.launch_attrs.empty()) info.launch_attrs = ni.launch_attrs;
          ni = info;
          break;
        }
      }
    }
    exec_overrides_[exec][node] = std::move(info);
  }

  void on_exec_set_enabled(uintptr_t exec, uintptr_t node, bool enabled) {
    if (!exec || !node) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (enabled)
      exec_disabled_[exec].erase(node);
    else
      exec_disabled_[exec].insert(node);
  }

  void on_exec_set_child_graph(uintptr_t exec, uintptr_t child_node, ExecSnapshot sub) {
    if (!exec || !child_node) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = exec_snapshots_.find(exec);
    if (sit == exec_snapshots_.end()) return;
    auto& snap = sit->second;
    std::unordered_set<uintptr_t> old_ids;
    for (const auto& [nid, ni] : snap.nodes)
      if (ni.parent_child_node == child_node) old_ids.insert(nid);
    std::vector<uintptr_t> in_ext, out_ext;
    for (const auto& [u, v] : snap.edges) {
      if (!old_ids.count(u) && old_ids.count(v)) in_ext.push_back(u);
      if (old_ids.count(u) && !old_ids.count(v)) out_ext.push_back(v);
    }
    snap.nodes.erase(
        std::remove_if(snap.nodes.begin(), snap.nodes.end(),
                       [&](const auto& kv) { return old_ids.count(kv.first) != 0; }),
        snap.nodes.end());
    snap.edges.erase(
        std::remove_if(snap.edges.begin(), snap.edges.end(),
                       [&](const auto& e) { return old_ids.count(e.first) || old_ids.count(e.second); }),
        snap.edges.end());
    std::unordered_set<uintptr_t> has_in, has_out;
    for (const auto& [u, v] : sub.edges) {
      has_out.insert(u);
      has_in.insert(v);
    }
    for (auto& [nid, ni] : sub.nodes) {
      ni.parent_child_node = child_node;
      if (!has_in.count(nid))
        for (uintptr_t u : in_ext) snap.edges.emplace_back(u, nid);
      if (!has_out.count(nid))
        for (uintptr_t v : out_ext) snap.edges.emplace_back(nid, v);
      snap.nodes.emplace_back(nid, std::move(ni));
    }
    for (const auto& e : sub.edges) snap.edges.push_back(e);
  }

  void on_add_dependencies(uintptr_t graph, const uintptr_t* from, const uintptr_t* to, size_t n) {
    if (!graph || !from || !to || !n) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& g = graphs_[graph];
    for (size_t i = 0; i < n; ++i) {
      if (from[i] && to[i]) add_edge_locked(g, from[i], to[i]);
    }
  }

  void on_clone_node(uintptr_t graph, uintptr_t orig_node, uintptr_t new_node) {
    if (!graph || !orig_node || !new_node) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = nodes_.find(orig_node);
    if (it == nodes_.end()) return;
    NodeInfo copy = it->second;
    copy.graph = graph;
    auto& g = graphs_[graph];
    if (nodes_.find(new_node) == nodes_.end()) g.node_order.push_back(new_node);
    nodes_[new_node] = std::move(copy);
  }

  void on_instantiate(uintptr_t exec, uintptr_t graph) {
    if (!exec || !graph) return;
    std::lock_guard<std::mutex> lk(mu_);
    ExecSnapshot snap;
    auto git = graphs_.find(graph);
    if (git != graphs_.end()) {
      for (uintptr_t nid : git->second.node_order) {
        auto nit = nodes_.find(nid);
        if (nit != nodes_.end()) snap.nodes.emplace_back(nid, nit->second);
      }
      snap.edges = git->second.edges;
    }
    exec_snapshots_[exec] = std::move(snap);
    exec_overrides_.erase(exec);
  }

  void on_instantiate_snapshot(uintptr_t exec, ExecSnapshot snap) {
    if (!exec) return;
    std::lock_guard<std::mutex> lk(mu_);
    exec_snapshots_[exec] = std::move(snap);
    exec_overrides_.erase(exec);
  }

  void on_destroy_graph(uintptr_t graph) {
    if (!graph) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = graphs_.find(graph);
    if (it != graphs_.end()) {
      for (uintptr_t n : it->second.node_order) nodes_.erase(n);
      graphs_.erase(it);
    }
  }

  void on_destroy_exec(uintptr_t exec) {
    if (!exec) return;
    std::lock_guard<std::mutex> lk(mu_);
    exec_snapshots_.erase(exec);
    exec_overrides_.erase(exec);
    exec_disabled_.erase(exec);
  }

  bool get_exec_graph(uintptr_t exec, std::vector<std::pair<uintptr_t, NodeInfo>>& out_nodes,
                      std::vector<std::pair<uintptr_t, uintptr_t>>& out_edges) const {
    out_nodes.clear();
    out_edges.clear();
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = exec_snapshots_.find(exec);
    if (sit == exec_snapshots_.end() || sit->second.nodes.empty()) return false;
    out_nodes = sit->second.nodes;
    out_edges = sit->second.edges;
    auto oit = exec_overrides_.find(exec);
    if (oit != exec_overrides_.end()) {
      for (auto& [nid, ni] : out_nodes) {
        auto nit = oit->second.find(nid);
        if (nit != oit->second.end()) ni = nit->second;
      }
    }
    auto dit = exec_disabled_.find(exec);
    if (dit != exec_disabled_.end()) {
      for (auto& [nid, ni] : out_nodes) {
        if (dit->second.count(nid)) ni.is_disabled = true;
      }
    }
    return true;
  }

  static std::vector<size_t> select_with_ancestors(
      const std::vector<std::pair<uintptr_t, NodeInfo>>& nodes,
      const std::vector<std::pair<uintptr_t, uintptr_t>>& edges,
      const std::vector<size_t>& matched, bool& has_unsupported) {
    has_unsupported = false;
    std::unordered_map<uintptr_t, std::vector<uintptr_t>> rev_adj;
    for (const auto& [u, v] : edges) rev_adj[v].push_back(u);
    std::unordered_set<uintptr_t> vis;
    std::vector<uintptr_t> stk;
    for (size_t idx : matched) {
      uintptr_t id = nodes[idx].first;
      if (vis.insert(id).second) stk.push_back(id);
    }
    while (!stk.empty()) {
      uintptr_t cur = stk.back();
      stk.pop_back();
      if (auto it = rev_adj.find(cur); it != rev_adj.end()) {
        for (uintptr_t prv : it->second)
          if (vis.insert(prv).second) stk.push_back(prv);
      }
    }
    std::vector<size_t> selected;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (!vis.count(nodes[i].first) || nodes[i].second.is_disabled) continue;
      if (nodes[i].second.is_unsupported) has_unsupported = true;
      selected.push_back(i);
    }
    return selected;
  }

 private:
  struct GraphData {
    std::vector<uintptr_t> node_order;
    std::vector<std::pair<uintptr_t, uintptr_t>> edges;
  };
  static void add_edge_locked(GraphData& g, uintptr_t u, uintptr_t v) {
    for (const auto& e : g.edges)
      if (e.first == u && e.second == v) return;
    g.edges.emplace_back(u, v);
  }
  mutable std::mutex mu_;
  std::unordered_map<uintptr_t, NodeInfo> nodes_;
  std::unordered_map<uintptr_t, GraphData> graphs_;
  std::unordered_map<uintptr_t, ExecSnapshot> exec_snapshots_;
  std::unordered_map<uintptr_t, std::unordered_map<uintptr_t, NodeInfo>> exec_overrides_;
  std::unordered_map<uintptr_t, std::unordered_set<uintptr_t>> exec_disabled_;
};

class ArmedCapture {
 public:
  void arm(std::string glob, uint32_t timeout_launches, uint64_t max_bytes) {
    target_glob_ = std::move(glob);
    remaining_ = timeout_launches;
    max_bytes_ = max_bytes;
    status_.store(static_cast<uint32_t>(CaptureStatus::Armed), std::memory_order_release);
  }

  bool try_claim() {
    uint32_t exp = static_cast<uint32_t>(CaptureStatus::Armed);
    return status_.compare_exchange_strong(exp, static_cast<uint32_t>(CaptureStatus::Capturing),
                                           std::memory_order_acq_rel, std::memory_order_acquire);
  }

  void release_non_match() {
    if (remaining_ > 0 && --remaining_ == 0) {
      status_.store(static_cast<uint32_t>(CaptureStatus::Timeout), std::memory_order_release);
    } else {
      status_.store(static_cast<uint32_t>(CaptureStatus::Armed), std::memory_order_release);
    }
  }

  void finish_capture() {
    status_.store(static_cast<uint32_t>(CaptureStatus::Captured), std::memory_order_release);
  }

  void rearm_after_fast_match() {
    if (remaining_ > 0 && --remaining_ == 0) {
      status_.store(static_cast<uint32_t>(CaptureStatus::NotReproduced), std::memory_order_release);
    } else {
      status_.store(static_cast<uint32_t>(CaptureStatus::Armed), std::memory_order_release);
    }
  }

  void disarm(CaptureStatus st) {
    remaining_ = 0;
    status_.store(static_cast<uint32_t>(st), std::memory_order_release);
  }

  bool matches_name(std::string_view kernel_name) const {
    return PredicateTable::glob_match(target_glob_, kernel_name);
  }

  CaptureStatus status() const {
    return static_cast<CaptureStatus>(status_.load(std::memory_order_acquire));
  }

  static std::vector<bool> parse_itanium_ptr_mask(std::string_view name, size_t nparams) {
    if (name.size() < 4 || name[0] != '_' || name[1] != 'Z') return {};
    size_t pos = 2;
    auto skip_num = [&]() -> size_t {
      size_t v = 0;
      while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9')
        v = v * 10 + static_cast<size_t>(name[pos++] - '0');
      return v;
    };
    auto skip_balanced = [&](char open, bool& ended_with_tmpl) -> bool {
      if (pos >= name.size() || name[pos] != open) return false;
      std::string stk;
      stk.push_back(open);
      ++pos;
      ended_with_tmpl = false;
      while (pos < name.size() && !stk.empty()) {
        char c = name[pos];
        if (c == 'N' || c == 'I' || c == 'X' || c == 'J' || c == 'Z') {
          stk.push_back(c);
          ++pos;
          if (stk.size() == 2) ended_with_tmpl = false;
        } else if (c == 'U' && pos + 1 < name.size() && (name[pos + 1] == 'l' || name[pos + 1] == 't')) {
          stk.push_back('U');
          pos += 2;
        } else if (c == 'L') {
          ++pos;
          if (pos < name.size() && !(name[pos] >= '0' && name[pos] <= '9')) {
            if (name[pos] == '_') {
              stk.push_back('L');
            } else {
              while (pos < name.size() && name[pos] != 'E') ++pos;
              if (pos >= name.size()) return false;
              ++pos;
            }
          }
        } else if (c == 'S' || c == 'T') {
          ++pos;
          if (c == 'S' && pos < name.size() && std::strchr("tabisod", name[pos]) != nullptr) {
            ++pos;
          } else {
            while (pos < name.size() && name[pos] != '_') ++pos;
            if (pos < name.size()) ++pos;
          }
        } else if (c == 'E') {
          char popped = stk.back();
          stk.pop_back();
          ++pos;
          if (stk.size() == 1 && open == 'N') ended_with_tmpl = (popped == 'I');
        } else if (c >= '0' && c <= '9') {
          size_t len = skip_num();
          if (len == 0 || pos + len > name.size()) return false;
          pos += len;
          if (stk.size() == 1) ended_with_tmpl = false;
        } else {
          ++pos;
        }
      }
      return stk.empty();
    };
    bool is_template = false;
    auto skip_name = [&]() -> bool {
      if (pos >= name.size()) return false;
      if (name[pos] == 'N') return skip_balanced('N', is_template);
      if (name[pos] == 'L') ++pos;
      size_t len = skip_num();
      if (len == 0 || pos + len > name.size()) return false;
      pos += len;
      if (pos < name.size() && name[pos] == 'I') {
        is_template = true;
        bool dummy = false;
        return skip_balanced('I', dummy);
      }
      return true;
    };
    if (!skip_name()) return {};
    std::vector<bool> mask;
    mask.reserve(nparams);
    auto skip_type = [&](auto&& self, bool& may_ptr) -> bool {
      if (pos >= name.size()) return false;
      while (pos < name.size() && (name[pos] == 'K' || name[pos] == 'V' || name[pos] == 'r')) ++pos;
      if (pos >= name.size()) return false;
      char c = name[pos];
      if (c == 'P' || c == 'R' || c == 'O') {
        may_ptr = true;
        ++pos;
        bool inner = false;
        return self(self, inner);
      }
      if (c == 'S' || c == 'T') {
        may_ptr = true;
        ++pos;
        if (c == 'S' && pos < name.size() && name[pos] == 't') {
          ++pos;
          size_t len = skip_num();
          if (len == 0 || pos + len > name.size()) return false;
          pos += len;
        } else if (c == 'S' && pos < name.size() && std::strchr("abisod", name[pos]) != nullptr) {
          ++pos;
        } else {
          while (pos < name.size() && name[pos] != '_') ++pos;
          if (pos >= name.size()) return false;
          ++pos;
        }
        if (pos < name.size() && name[pos] == 'I') {
          bool dummy = false;
          return skip_balanced('I', dummy);
        }
        return true;
      }
      if (c == 'N') {
        may_ptr = true;
        bool dummy = false;
        return skip_balanced('N', dummy);
      }
      if (c == 'u') {
        may_ptr = false;
        ++pos;
        size_t len = skip_num();
        if (len == 0 || pos + len > name.size()) return false;
        pos += len;
        return true;
      }
      if (c >= '0' && c <= '9') {
        may_ptr = true;
        size_t len = skip_num();
        if (len == 0 || pos + len > name.size()) return false;
        pos += len;
        if (pos < name.size() && name[pos] == 'I') {
          bool dummy = false;
          return skip_balanced('I', dummy);
        }
        return true;
      }
      if (c == 'D' && pos + 1 < name.size()) {
        may_ptr = false;
        pos += 2;
        return true;
      }
      if (std::strchr("vwbcahstijlmxynofdegz", c) != nullptr) {
        may_ptr = std::strchr("lmxy", c) != nullptr;
        ++pos;
        return true;
      }
      return false;
    };
    if (is_template) {
      bool ret_mp = false;
      if (!skip_type(skip_type, ret_mp)) return {};
    }
    while (pos < name.size() && mask.size() < nparams) {
      bool mp = true;
      if (!skip_type(skip_type, mp)) return {};
      mask.push_back(mp);
    }
    return (pos == name.size() && mask.size() == nparams) ? mask : std::vector<bool>{};
  }

  template <typename CopyDtoH>
  bool on_pre_launch(std::string_view kernel_name, const uint32_t grid[3], const uint32_t block[3],
                     uint32_t smem, const std::vector<std::vector<uint8_t>>& raw_params,
                     const AllocMap& allocs, CopyDtoH&& copy_dtoh, bool finalize = true,
                     const std::vector<ParamSpan>& param_layout = {}, bool is_extra = false,
                     const TensorMapRegistry* tm_reg = nullptr,
                     const GlobalRegistry* glb_reg = nullptr, uintptr_t module_handle = 0) {
    CaptureStatus st = status();
    if (st == CaptureStatus::Armed) {
      if (!try_claim()) return false;
    } else if (st != CaptureStatus::Capturing) {
      return false;
    }
    if (!PredicateTable::glob_match(target_glob_, kernel_name)) {
      release_non_match();
      return false;
    }

    std::unordered_map<uint64_t, uint32_t> base_to_idx;
    std::vector<CapturedBuffer> buffers;
    std::vector<ParamReloc> relocs;
    std::vector<TensorMapReloc> tm_relocs;
    std::vector<CapturedGlobal> globals;
    uint64_t total_bytes = 0;

    if (!scan_node_params(kernel_name, raw_params, param_layout, is_extra, allocs, tm_reg,
                          base_to_idx, buffers, total_bytes, copy_dtoh, relocs, tm_relocs))
      return false;
    if (glb_reg && !glb_reg->collect(module_handle, total_bytes, max_bytes_, copy_dtoh, globals)) {
      status_.store(static_cast<uint32_t>(CaptureStatus::TooLarge), std::memory_order_release);
      return false;
    }
    if (!scan_globals_for_ptrs(globals, allocs, base_to_idx, buffers, total_bytes, copy_dtoh,
                               relocs))
      return false;
    if (!scan_indirect_buffers(0, allocs, tm_reg, base_to_idx, buffers, total_bytes, copy_dtoh,
                               relocs, tm_relocs))
      return false;

    launch_.clear_payload();
    launch_.kernel_name = std::string(kernel_name);
    std::memcpy(launch_.grid, grid, sizeof(launch_.grid));
    std::memcpy(launch_.block, block, sizeof(launch_.block));
    launch_.smem_bytes = smem;
    launch_.is_extra_params = is_extra;
    launch_.is_graph = false;
    launch_.buffers = std::move(buffers);
    launch_.params = raw_params;
    launch_.relocs = std::move(relocs);
    launch_.tensor_map_relocs = std::move(tm_relocs);
    launch_.globals = std::move(globals);
    if (finalize)
      status_.store(static_cast<uint32_t>(CaptureStatus::Captured), std::memory_order_release);
    return true;
  }

  template <typename CopyDtoH>
  bool on_graph_pre_launch(const std::vector<std::pair<uintptr_t, GraphRegistry::NodeInfo>>& nodes,
                           const std::vector<std::pair<uintptr_t, uintptr_t>>& edges,
                           const AllocMap& allocs, CopyDtoH&& copy_dtoh, bool finalize = true,
                           const TensorMapRegistry* tm_reg = nullptr,
                           const GlobalRegistry* glb_reg = nullptr) {
    CaptureStatus st = status();
    if (st == CaptureStatus::Armed) {
      if (!try_claim()) return false;
    } else if (st != CaptureStatus::Capturing) {
      return false;
    }
    std::vector<size_t> matched;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (!nodes[i].second.is_memset && !nodes[i].second.is_unsupported &&
          !nodes[i].second.is_disabled &&
          PredicateTable::glob_match(target_glob_, nodes[i].second.kernel_name))
        matched.push_back(i);
    }
    if (matched.empty()) {
      release_non_match();
      return false;
    }
    bool has_unsupported = false;
    matched = GraphRegistry::select_with_ancestors(nodes, edges, matched, has_unsupported);
    if (has_unsupported) {
      disarm(CaptureStatus::UnsupportedLaunch);
      return false;
    }
    if (matched.size() == 1) {
      const auto& ni = nodes[matched[0]].second;
      bool ok = on_pre_launch(ni.kernel_name, ni.grid, ni.block, ni.smem_bytes, ni.params, allocs,
                              copy_dtoh, finalize, ni.param_layout, ni.is_extra_params, tm_reg,
                              glb_reg, ni.module);
      if (ok && !ni.launch_attrs.empty()) {
        launch_.launch_attrs = ni.launch_attrs;
        for (const auto& a : ni.launch_attrs) {
          if (a.id == 4) {
            launch_.cluster[0] = a.v0;
            launch_.cluster[1] = a.v1;
            launch_.cluster[2] = a.v2;
          } else if (a.id == 2 && a.v0) {
            launch_.is_cooperative = true;
          }
        }
      }
      return ok;
    }

    std::unordered_map<uint64_t, uint32_t> base_to_idx;
    std::vector<CapturedBuffer> buffers;
    std::vector<ParamReloc> ind_relocs;
    std::vector<TensorMapReloc> ind_tm_relocs;
    std::vector<CapturedGlobal> globals;
    std::vector<GraphKernelNode> gnodes;
    gnodes.reserve(matched.size());
    uint64_t total_bytes = 0;
    std::unordered_map<uintptr_t, uint32_t> id_to_idx;
    std::unordered_set<uintptr_t> seen_mods;

    for (size_t mi = 0; mi < matched.size(); ++mi) {
      const auto& [nid, ni] = nodes[matched[mi]];
      id_to_idx[nid] = static_cast<uint32_t>(mi);
      GraphKernelNode gn;
      gn.kernel_name = ni.kernel_name;
      std::memcpy(gn.grid, ni.grid, sizeof(gn.grid));
      std::memcpy(gn.block, ni.block, sizeof(gn.block));
      gn.smem_bytes = ni.smem_bytes;
      gn.is_extra_params = ni.is_extra_params;
      gn.params = ni.params;
      gn.launch_attrs = ni.launch_attrs;
      if (!scan_node_params(ni.kernel_name, ni.params, ni.param_layout, ni.is_extra_params, allocs,
                            tm_reg, base_to_idx, buffers, total_bytes, copy_dtoh, gn.relocs,
                            gn.tensor_map_relocs))
        return false;
      if (glb_reg && ni.module && seen_mods.insert(ni.module).second) {
        if (!glb_reg->collect(ni.module, total_bytes, max_bytes_, copy_dtoh, globals)) {
          status_.store(static_cast<uint32_t>(CaptureStatus::TooLarge), std::memory_order_release);
          return false;
        }
      }
      gnodes.push_back(std::move(gn));
    }
    if (glb_reg && seen_mods.empty()) {
      if (!glb_reg->collect(0, total_bytes, max_bytes_, copy_dtoh, globals)) {
        status_.store(static_cast<uint32_t>(CaptureStatus::TooLarge), std::memory_order_release);
        return false;
      }
    }
    if (!scan_globals_for_ptrs(globals, allocs, base_to_idx, buffers, total_bytes, copy_dtoh,
                               ind_relocs))
      return false;
    if (!scan_indirect_buffers(0, allocs, tm_reg, base_to_idx, buffers, total_bytes, copy_dtoh,
                               ind_relocs, ind_tm_relocs))
      return false;

    std::unordered_map<uintptr_t, std::vector<uintptr_t>> adj;
    for (const auto& [u, v] : edges) adj[u].push_back(v);
    std::vector<GraphEdge> gedges;
    std::unordered_set<uint64_t> edge_set;
    for (const auto& [src_id, src_idx] : id_to_idx) {
      std::vector<uintptr_t> stk;
      std::unordered_set<uintptr_t> vis;
      auto it = adj.find(src_id);
      if (it != adj.end()) {
        for (uintptr_t nxt : it->second) stk.push_back(nxt);
      }
      while (!stk.empty()) {
        uintptr_t cur = stk.back();
        stk.pop_back();
        if (!vis.insert(cur).second) continue;
        auto dit = id_to_idx.find(cur);
        if (dit != id_to_idx.end()) {
          if (dit->second != src_idx) {
            uint64_t ek = (static_cast<uint64_t>(src_idx) << 32) | dit->second;
            if (edge_set.insert(ek).second) gedges.push_back({src_idx, dit->second});
          }
          continue;
        }
        auto ait = adj.find(cur);
        if (ait != adj.end()) {
          for (uintptr_t nxt : ait->second) stk.push_back(nxt);
        }
      }
    }

    launch_.clear_payload();
    launch_.kernel_name = gnodes[0].kernel_name;
    std::memcpy(launch_.grid, gnodes[0].grid, sizeof(launch_.grid));
    std::memcpy(launch_.block, gnodes[0].block, sizeof(launch_.block));
    launch_.smem_bytes = gnodes[0].smem_bytes;
    launch_.is_graph = true;
    launch_.buffers = std::move(buffers);
    launch_.relocs = std::move(ind_relocs);
    launch_.tensor_map_relocs = std::move(ind_tm_relocs);
    launch_.globals = std::move(globals);
    launch_.graph_nodes = std::move(gnodes);
    launch_.graph_edges = std::move(gedges);
    if (finalize)
      status_.store(static_cast<uint32_t>(CaptureStatus::Captured), std::memory_order_release);
    return true;
  }

  CapturedLaunch& launch() { return launch_; }
  const CapturedLaunch& launch() const { return launch_; }

 private:
  template <typename CopyDtoH>
  int capture_ptr(uint64_t val, bool require_aligned, const AllocMap& allocs,
                  std::unordered_map<uint64_t, uint32_t>& base_to_idx,
                  std::vector<CapturedBuffer>& buffers, uint64_t& total_bytes,
                  CopyDtoH&& copy_dtoh, uint32_t& out_bidx, uint64_t& out_boff) {
    if (val < 0x100000ull) return 0;
    if (require_aligned && (val & 3ull) != 0) return 0;
    auto found = allocs.lookup(val);
    if (!found) return 0;
    uint64_t base = found->first;
    uint64_t sz = found->second;
    auto it = base_to_idx.find(base);
    if (it != base_to_idx.end()) {
      out_bidx = it->second;
      out_boff = val - base;
      return 1;
    }
    if (total_bytes + sz > max_bytes_) {
      status_.store(static_cast<uint32_t>(CaptureStatus::TooLarge), std::memory_order_release);
      return -1;
    }
    total_bytes += sz;
    uint32_t bidx = static_cast<uint32_t>(buffers.size());
    base_to_idx[base] = bidx;
    CapturedBuffer cb;
    cb.device_base = base;
    cb.data.resize(sz);
    if (sz > 0 && !copy_dtoh(cb.data.data(), base, sz)) {
      status_.store(static_cast<uint32_t>(CaptureStatus::NotReproduced),
                    std::memory_order_release);
      return -1;
    }
    buffers.push_back(std::move(cb));
    out_bidx = bidx;
    out_boff = val - base;
    return 1;
  }

  static bool in_ranges(size_t off, const std::vector<std::pair<size_t, size_t>>& ranges) {
    for (const auto& r : ranges)
      if (off >= r.first && off < r.second) return true;
    return false;
  }

  template <typename CopyDtoH>
  bool scan_node_params(std::string_view kernel_name,
                        const std::vector<std::vector<uint8_t>>& raw_params,
                        const std::vector<ParamSpan>& param_layout, bool is_extra,
                        const AllocMap& allocs, const TensorMapRegistry* tm_reg,
                        std::unordered_map<uint64_t, uint32_t>& base_to_idx,
                        std::vector<CapturedBuffer>& buffers, uint64_t& total_bytes,
                        CopyDtoH&& copy_dtoh, std::vector<ParamReloc>& relocs,
                        std::vector<TensorMapReloc>& tm_relocs) {
    std::vector<std::vector<std::pair<size_t, size_t>>> tm_skips(raw_params.size());
    if (tm_reg && !tm_reg->empty()) {
      for (uint32_t pi = 0; pi < raw_params.size(); ++pi) {
        const auto& pb = raw_params[pi];
        for (size_t off = 0; off + 128 <= pb.size(); off += 64) {
          auto desc = tm_reg->lookup(fnv1a_64_bytes(pb.data() + off, 128));
          if (!desc) continue;
          uint32_t bidx = 0;
          uint64_t boff = 0;
          int rc = capture_ptr(desc->global_address, false, allocs, base_to_idx, buffers,
                               total_bytes, copy_dtoh, bidx, boff);
          if (rc < 0) return false;
          if (rc > 0) {
            tm_relocs.push_back({pi, static_cast<uint32_t>(off), bidx, 0, boff, *desc});
            tm_skips[pi].emplace_back(off, off + 128);
            off += 64;
          }
        }
      }
    }

    if (is_extra && raw_params.size() == 1 && !param_layout.empty()) {
      const auto& pb = raw_params[0];
      auto ptr_mask = parse_itanium_ptr_mask(kernel_name, param_layout.size());
      for (size_t li = 0; li < param_layout.size(); ++li) {
        if (!ptr_mask.empty() && !ptr_mask[li]) continue;
        size_t p_off = param_layout[li].offset;
        size_t p_sz = param_layout[li].size;
        bool is_struct = p_sz > 8;
        for (size_t sub = 0; sub + 8 <= p_sz && p_off + sub + 8 <= pb.size(); sub += 8) {
          size_t off = p_off + sub;
          if (in_ranges(off, tm_skips[0])) continue;
          uint64_t val = 0;
          std::memcpy(&val, pb.data() + off, 8);
          uint32_t bidx = 0;
          uint64_t boff = 0;
          int rc = capture_ptr(val, is_struct, allocs, base_to_idx, buffers, total_bytes, copy_dtoh,
                               bidx, boff);
          if (rc < 0) return false;
          if (rc > 0) relocs.push_back({0, static_cast<uint32_t>(off), bidx, 0, boff});
        }
      }
      return true;
    }

    auto ptr_mask =
        is_extra ? std::vector<bool>{} : parse_itanium_ptr_mask(kernel_name, raw_params.size());
    for (uint32_t pi = 0; pi < raw_params.size(); ++pi) {
      if (!ptr_mask.empty() && !ptr_mask[pi]) continue;
      const auto& pb = raw_params[pi];
      bool is_struct = pb.size() > 8;
      for (size_t off = 0; off + 8 <= pb.size(); off += 8) {
        if (in_ranges(off, tm_skips[pi])) continue;
        uint64_t val = 0;
        std::memcpy(&val, pb.data() + off, 8);
        uint32_t bidx = 0;
        uint64_t boff = 0;
        int rc = capture_ptr(val, is_struct, allocs, base_to_idx, buffers, total_bytes, copy_dtoh,
                             bidx, boff);
        if (rc < 0) return false;
        if (rc > 0) relocs.push_back({pi, static_cast<uint32_t>(off), bidx, 0, boff});
      }
    }
    return true;
  }

  template <typename CopyDtoH>
  bool scan_globals_for_ptrs(const std::vector<CapturedGlobal>& globals, const AllocMap& allocs,
                             std::unordered_map<uint64_t, uint32_t>& base_to_idx,
                             std::vector<CapturedBuffer>& buffers, uint64_t& total_bytes,
                             CopyDtoH&& copy_dtoh, std::vector<ParamReloc>& relocs) {
    for (uint32_t gi = 0; gi < globals.size(); ++gi) {
      const auto& gd = globals[gi].data;
      if (gd.size() < 8 || gd.size() > (1ull << 20)) continue;
      for (size_t off = 0; off + 8 <= gd.size(); off += 8) {
        uint64_t val = 0;
        std::memcpy(&val, gd.data() + off, 8);
        uint32_t bidx = 0;
        uint64_t boff = 0;
        int rc = capture_ptr(val, true, allocs, base_to_idx, buffers, total_bytes, copy_dtoh, bidx,
                             boff);
        if (rc < 0) return false;
        if (rc > 0) {
          relocs.push_back({ParamReloc::kGlobalBufFlag | gi, static_cast<uint32_t>(off), bidx, 0,
                            boff});
        }
      }
    }
    return true;
  }

  template <typename CopyDtoH>
  bool scan_indirect_buffers(size_t scan_begin, const AllocMap& allocs,
                             const TensorMapRegistry* tm_reg,
                             std::unordered_map<uint64_t, uint32_t>& base_to_idx,
                             std::vector<CapturedBuffer>& buffers, uint64_t& total_bytes,
                             CopyDtoH&& copy_dtoh, std::vector<ParamReloc>& relocs,
                             std::vector<TensorMapReloc>& tm_relocs) {
    for (int depth = 0; depth < 3 && scan_begin < buffers.size(); ++depth) {
      size_t scan_end = buffers.size();
      for (size_t bi = scan_begin; bi < scan_end; ++bi) {
        const size_t dsz = buffers[bi].data.size();
        if (dsz == 0 || dsz > (1ull << 20) || (dsz % 8) != 0) continue;
        std::vector<std::pair<size_t, size_t>> skip;
        if (tm_reg && !tm_reg->empty()) {
          for (size_t off = 0; off + 128 <= dsz; off += 64) {
            auto desc = tm_reg->lookup(fnv1a_64_bytes(buffers[bi].data.data() + off, 128));
            if (!desc) continue;
            uint32_t bidx = 0;
            uint64_t boff = 0;
            int rc = capture_ptr(desc->global_address, false, allocs, base_to_idx, buffers,
                                 total_bytes, copy_dtoh, bidx, boff);
            if (rc < 0) return false;
            if (rc > 0) {
              tm_relocs.push_back({ParamReloc::kIndirectBufFlag | static_cast<uint32_t>(bi),
                                   static_cast<uint32_t>(off), bidx, 0, boff, *desc});
              skip.emplace_back(off, off + 128);
              off += 64;
            }
          }
        }
        for (size_t off = 0; off + 8 <= dsz; off += 8) {
          if (in_ranges(off, skip)) continue;
          uint64_t val = 0;
          std::memcpy(&val, buffers[bi].data.data() + off, 8);
          uint32_t bidx = 0;
          uint64_t boff = 0;
          int rc = capture_ptr(val, true, allocs, base_to_idx, buffers, total_bytes, copy_dtoh,
                               bidx, boff);
          if (rc < 0) return false;
          if (rc > 0) {
            relocs.push_back({ParamReloc::kIndirectBufFlag | static_cast<uint32_t>(bi),
                              static_cast<uint32_t>(off), bidx, 0, boff});
          }
        }
      }
      scan_begin = scan_end;
    }
    return true;
  }

  std::atomic<uint32_t> status_{static_cast<uint32_t>(CaptureStatus::Idle)};
  std::string target_glob_;
  uint32_t remaining_ = 0;
  uint64_t max_bytes_ = 512ull << 20;
  CapturedLaunch launch_;
};

}
