#pragma once
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>

namespace cuproof {

struct KernelHist {
  static constexpr uint32_t kSubBits = 6;
  static constexpr uint32_t kSubMask = (1u << kSubBits) - 1u;
  static constexpr uint32_t kBuckets = 64u + 26u * (1u << kSubBits);
  uint64_t count;
  uint64_t sum_ns;
  uint32_t min_ns;
  uint32_t max_ns;
  uint32_t buckets[kBuckets];

  static inline uint32_t bucket_of(uint32_t ns) {
    if (__builtin_expect(ns < 64, 0)) return ns;
    uint32_t msb = 31u - static_cast<uint32_t>(std::countl_zero(ns));
    return ((msb - 6u) << kSubBits) + (ns >> (msb - kSubBits));
  }

  static uint32_t bucket_lo(uint32_t idx) {
    if (idx < 64) return idx;
    uint32_t grp = (idx - 64) >> kSubBits;
    uint32_t sub = (idx - 64) & kSubMask;
    uint32_t base = 64u << grp;
    uint32_t step = base >> kSubBits;
    return base + sub * step;
  }

  static uint32_t bucket_width(uint32_t idx) {
    if (idx < 64) return 1;
    uint32_t grp = (idx - 64) >> kSubBits;
    return (64u << grp) >> kSubBits;
  }

  inline uint64_t record_fast(uint32_t ns) {
    if (__builtin_expect(ns < min_ns, 0)) min_ns = ns;
    if (__builtin_expect(ns > max_ns, 0)) max_ns = ns;
    uint64_t c = std::atomic_ref<uint64_t>(count).load(std::memory_order_relaxed) + 1;
    std::atomic_ref<uint64_t>(count).store(c, std::memory_order_relaxed);
    sum_ns += ns;
    ++buckets[bucket_of(ns)];
    return c;
  }

  inline uint64_t record_and_count(uint32_t ns) {
    uint64_t c = count;
    uint32_t mn = c ? min_ns : ns;
    min_ns = ns < mn ? ns : mn;
    max_ns = ns > max_ns ? ns : max_ns;
    count = c + 1;
    sum_ns += ns;
    ++buckets[bucket_of(ns)];
    return c + 1;
  }

  inline void record(uint32_t ns) { record_and_count(ns); }

  void merge(const KernelHist& o) {
    if (o.count == 0) return;
    if (count == 0 || o.min_ns < min_ns) min_ns = o.min_ns;
    if (o.max_ns > max_ns) max_ns = o.max_ns;
    count += o.count;
    sum_ns += o.sum_ns;
    uint32_t lo = bucket_of(o.min_ns);
    uint32_t hi = bucket_of(o.max_ns);
    uint32_t* __restrict dst = buckets;
    const uint32_t* __restrict src = o.buckets;
    for (uint32_t i = lo; i <= hi; ++i) dst[i] += src[i];
  }

  void percentiles_50_95_99(uint32_t& p50, uint32_t& p95, uint32_t& p99) const {
    if (count == 0) {
      p50 = p95 = p99 = 0;
      return;
    }
    double t50 = 0.50 * static_cast<double>(count - 1);
    double t95 = 0.95 * static_cast<double>(count - 1);
    double t99 = 0.99 * static_cast<double>(count - 1);
    uint64_t it50 = static_cast<uint64_t>(t50);
    uint64_t it95 = static_cast<uint64_t>(t95);
    uint64_t it99 = static_cast<uint64_t>(t99);
    p50 = p95 = p99 = max_ns;
    bool d50 = false, d95 = false;
    uint64_t acc = 0;
    uint32_t lo = bucket_of(min_ns);
    uint32_t hi = bucket_of(max_ns);
    for (uint32_t i = lo; i <= hi; ++i) {
      uint32_t b = buckets[i];
      if (b == 0) continue;
      uint64_t next = acc + b;
      if (!d50 && next > it50) {
        double frac = (t50 - static_cast<double>(acc)) / static_cast<double>(b);
        p50 = std::clamp(bucket_lo(i) + static_cast<uint32_t>(frac * static_cast<double>(bucket_width(i))), min_ns, max_ns);
        d50 = true;
      }
      if (!d95 && next > it95) {
        double frac = (t95 - static_cast<double>(acc)) / static_cast<double>(b);
        p95 = std::clamp(bucket_lo(i) + static_cast<uint32_t>(frac * static_cast<double>(bucket_width(i))), min_ns, max_ns);
        d95 = true;
      }
      if (next > it99) {
        double frac = (t99 - static_cast<double>(acc)) / static_cast<double>(b);
        p99 = std::clamp(bucket_lo(i) + static_cast<uint32_t>(frac * static_cast<double>(bucket_width(i))), min_ns, max_ns);
        return;
      }
      acc = next;
    }
  }

  uint32_t percentile(double p) const {
    if (count == 0) return 0;
    double target = p * static_cast<double>(count - 1);
    uint64_t itarget = static_cast<uint64_t>(target);
    uint64_t acc = 0;
    uint32_t lo = bucket_of(min_ns);
    uint32_t hi = bucket_of(max_ns);
    for (uint32_t i = lo; i <= hi; ++i) {
      uint32_t b = buckets[i];
      if (b == 0) continue;
      uint64_t next = acc + b;
      if (next > itarget) {
        double frac = (target - static_cast<double>(acc)) / static_cast<double>(b);
        uint32_t val = bucket_lo(i) + static_cast<uint32_t>(frac * static_cast<double>(bucket_width(i)));
        return std::clamp(val, min_ns, max_ns);
      }
      acc = next;
    }
    return max_ns;
  }
};

struct KernelMeta {
  uint32_t grid_x;
  uint32_t grid_y;
  uint32_t grid_z;
  uint32_t block_x;
  uint32_t block_y;
  uint32_t block_z;
  uint32_t regs;
  uint32_t smem_bytes;
  uint64_t queue_sum_ns;
  uint32_t queue_count;
  uint32_t graph_count;
  uint32_t flags_mask;
  uint32_t pad;

  inline void record(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                     uint32_t r, uint32_t sm, uint64_t qns, bool is_graph, uint32_t fl) {
    if (!block_x && bx) {
      grid_x = gx;
      grid_y = gy;
      grid_z = gz;
      block_x = bx;
      block_y = by;
      block_z = bz;
      regs = r;
      smem_bytes = sm;
    } else if (sm > smem_bytes) {
      smem_bytes = sm;
    }
    if (qns > 0) {
      queue_sum_ns += qns;
      ++queue_count;
    }
    if (is_graph) ++graph_count;
    flags_mask |= fl;
  }

  void merge(const KernelMeta& o) {
    if (!block_x && o.block_x) {
      grid_x = o.grid_x;
      grid_y = o.grid_y;
      grid_z = o.grid_z;
      block_x = o.block_x;
      block_y = o.block_y;
      block_z = o.block_z;
      regs = o.regs;
    }
    if (o.smem_bytes > smem_bytes) smem_bytes = o.smem_bytes;
    queue_sum_ns += o.queue_sum_ns;
    queue_count += o.queue_count;
    graph_count += o.graph_count;
    flags_mask |= o.flags_mask;
  }

  uint32_t est_occupancy_pct() const {
    uint64_t tpb = static_cast<uint64_t>(block_x) * (block_y ? block_y : 1u) * (block_z ? block_z : 1u);
    if (!tpb || tpb > 1024u) return 0;
    uint32_t warps_per_blk = static_cast<uint32_t>((tpb + 31u) / 32u);
    uint32_t max_blks = std::min<uint32_t>(32u, 64u / std::max<uint32_t>(1u, warps_per_blk));
    if (regs > 0) {
      uint32_t regs_per_warp = ((regs * 32u + 255u) / 256u) * 256u;
      uint32_t warps_by_regs = 65536u / std::max<uint32_t>(1u, regs_per_warp);
      max_blks = std::min<uint32_t>(max_blks, warps_by_regs / std::max<uint32_t>(1u, warps_per_blk));
    }
    if (smem_bytes > 0) {
      uint32_t sm_blk = ((smem_bytes + 127u) / 128u) * 128u;
      max_blks = std::min<uint32_t>(max_blks, 102400u / std::max<uint32_t>(1u, sm_blk));
    }
    uint32_t active_warps = std::min<uint32_t>(64u, max_blks * warps_per_blk);
    return (active_warps * 100u + 32u) / 64u;
  }
};

struct HistTable {
  static constexpr uint32_t kMaxTracked = 4096;
  std::atomic<uint32_t> used;
  std::atomic<uint32_t> overflow_count;
  uint32_t name_ids[kMaxTracked];
  KernelHist hists[kMaxTracked];
  KernelMeta metas[kMaxTracked];

  inline uint32_t alloc_slot(uint32_t name_id) {
    uint32_t u = used.load(std::memory_order_relaxed);
    if (u >= kMaxTracked) {
      overflow_count.fetch_add(1, std::memory_order_relaxed);
      return 0xffffffffu;
    }
    name_ids[u] = name_id;
    hists[u].min_ns = 0xffffffffu;
    metas[u] = {};
    used.store(u + 1, std::memory_order_release);
    return u;
  }

  inline void record_slot(uint32_t slot, uint32_t ns) {
    if (__builtin_expect(slot < kMaxTracked, 1)) hists[slot].record(ns);
  }

  inline void record(uint32_t name_id, uint32_t ns) {
    if (__builtin_expect(name_id - 1u < kMaxTracked, 1)) {
      uint32_t slot = name_id - 1u;
      if (name_ids[slot] == 0) {
        name_ids[slot] = name_id;
        uint32_t u = used.load(std::memory_order_relaxed);
        if (name_id > u) used.store(name_id, std::memory_order_release);
      }
      hists[slot].record(ns);
    }
  }

  const KernelHist* get_slot(uint32_t slot) const {
    if (slot >= kMaxTracked) return nullptr;
    return &hists[slot];
  }

  const KernelHist* get(uint32_t name_id) const {
    uint32_t u = used.load(std::memory_order_acquire);
    if (u > kMaxTracked) u = kMaxTracked;
    if (name_id > 0 && name_id <= kMaxTracked && name_ids[name_id - 1] == name_id)
      return &hists[name_id - 1];
    for (uint32_t i = 0; i < u; ++i)
      if (name_ids[i] == name_id) return &hists[i];
    return nullptr;
  }
};

}
