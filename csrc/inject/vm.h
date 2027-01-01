#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>
#include <vector>

#include "ipc/ring.h"

namespace cuproof {

class FastPathVM {
  struct FastEntry {
    KernelHist* kh = nullptr;
    uint64_t next_p50_refresh = std::numeric_limits<uint64_t>::max();
    uint32_t fast_thresh = 0;
    uint32_t cached_p50 = 0;
    uint16_t slot = 0xffffu;
  };

 public:
  explicit FastPathVM(SingleWriterRing& ring)
      : ring_(ring),
        entries_(256),
        entries_ptr_(entries_.data()),
        entries_cap_(256) {}

  struct BatchGuard {
    FastPathVM& vm;
    std::unique_lock<std::mutex> lk;
    explicit BatchGuard(FastPathVM& v) : vm(v), lk(v.mu_) {
      v.shared_.store(true, std::memory_order_relaxed);
    }
    inline void sync_rules(uint32_t nrules) { vm.sync_rules_locked(nrules); }
    inline uint32_t eval_fast(uint64_t event_id, uint32_t nid, uint64_t dur_ns, uint32_t nrules,
                              uint32_t warmup) {
      return vm.eval_fast_locked(event_id, nid, dur_ns, nrules, warmup);
    }
    inline void record_meta(uint32_t nid, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                            uint32_t by, uint32_t bz, uint32_t regs, uint32_t smem, uint64_t qns,
                            bool is_graph, uint32_t fl) {
      uint32_t idx = nid - 1u;
      if (__builtin_expect(idx < vm.entries_cap_, 1)) {
        uint16_t slot = vm.entries_ptr_[idx].slot;
        if (__builtin_expect(slot < HistTable::kMaxTracked, 1))
          vm.ring_.hists().metas[slot].record(gx, gy, gz, bx, by, bz, regs, smem, qns, is_graph, fl);
      }
    }
  };

  BatchGuard lock_batch() { return BatchGuard(*this); }

  inline void sync_rules(uint32_t nrules) {
    if (__builtin_expect(shared_.load(std::memory_order_relaxed), 0)) {
      std::lock_guard<std::mutex> lk(mu_);
      sync_rules_locked(nrules);
      return;
    }
    sync_rules_locked(nrules);
  }

  inline uint32_t eval_fast(uint64_t event_id, uint32_t nid, uint64_t dur_ns, uint32_t nrules,
                            uint32_t warmup) {
    if (__builtin_expect(shared_.load(std::memory_order_relaxed), 0)) {
      std::lock_guard<std::mutex> lk(mu_);
      return eval_fast_locked(event_id, nid, dur_ns, nrules, warmup);
    }
    return eval_fast_locked(event_id, nid, dur_ns, nrules, warmup);
  }

  inline void eval_one(EventRecord& e, uint32_t nrules, uint32_t warmup) {
    e.flags |= eval_fast(e.event_id, e.name_id, e.duration_ns, nrules, warmup);
  }

  void process_batch(std::span<EventRecord> batch) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& preds = ring_.predicates();
    uint32_t nrules = preds.count.load(std::memory_order_acquire);
    sync_rules_locked(nrules);
    uint32_t warmup = preds.warmup_steps;
    for (auto& e : batch) e.flags |= eval_fast_locked(e.event_id, e.name_id, e.duration_ns, nrules, warmup);
  }

 private:
  inline void sync_rules_locked(uint32_t nrules) {
    if (__builtin_expect(nrules != last_nrules_, 0)) {
      for (uint32_t i = 0; i < max_nid_; ++i) entries_[i].fast_thresh = 0;
      last_nrules_ = nrules;
    }
  }

  inline uint32_t eval_fast_locked(uint64_t event_id, uint32_t nid, uint64_t dur_ns,
                                   uint32_t nrules, uint32_t warmup) {
    uint32_t dur32 = dur_ns > 0xffffffffull ? 0xffffffffu : static_cast<uint32_t>(dur_ns);
    uint32_t idx = nid - 1u;
    if (__builtin_expect(idx < entries_cap_, 1)) {
      FastEntry& fe = entries_ptr_[idx];
      KernelHist* kh = fe.kh;
      if (__builtin_expect(kh != nullptr, 1)) {
        uint64_t cnt = kh->record_fast(dur32);
        if (__builtin_expect(dur_ns < fe.fast_thresh && cnt < fe.next_p50_refresh, 1)) return 0;
        if (__builtin_expect(nrules == 0, 0)) {
          fe.fast_thresh = std::numeric_limits<uint32_t>::max();
          return 0;
        }
        return eval_slow(event_id, nid, fe.slot, dur_ns, nrules, warmup);
      }
    }
    if (__builtin_expect(idx >= NameTable::kMaxNames, 0)) return 0;
    alloc_hist_slot_slow(nid, dur32);
    if (nrules == 0) return 0;
    FastEntry& fe = entries_ptr_[idx];
    return eval_slow(event_id, nid, fe.slot, dur_ns, nrules, warmup);
  }

  __attribute__((noinline)) void alloc_hist_slot_slow(uint32_t nid, uint32_t dur_ns) {
    if (nid > entries_.size()) {
      size_t nsz = entries_.size();
      while (nsz < nid) nsz <<= 1;
      if (nsz > NameTable::kMaxNames) nsz = NameTable::kMaxNames;
      entries_.resize(nsz);
      entries_ptr_ = entries_.data();
      entries_cap_ = static_cast<uint32_t>(nsz);
      if (!mask_cache_.empty()) {
        mask_cache_.resize(nsz, 0);
        cached_rules_.resize(nsz, 0);
      }
    }
    FastEntry& fe = entries_[nid - 1];
    if (fe.slot != 0xffffu) return;
    if (nid > max_nid_) max_nid_ = nid;
    uint32_t ns = ring_.hists().alloc_slot(nid);
    if (ns < HistTable::kMaxTracked) {
      fe.slot = static_cast<uint16_t>(ns);
      KernelHist* kh = &ring_.hists().hists[ns];
      fe.kh = kh;
      kh->record(dur_ns);
    } else {
      fe.slot = 0xfffeu;
    }
  }

  __attribute__((noinline)) uint32_t eval_slow(uint64_t event_id, uint32_t nid, uint32_t slot,
                                               uint64_t dur_ns, uint32_t nrules, uint32_t warmup) {
    FastEntry& fe = entries_[nid - 1];
    if (fe.kh && fe.kh->count >= fe.next_p50_refresh) {
      uint64_t step = std::max<uint64_t>(warmup, 64);
      fe.cached_p50 = fe.kh->percentile(0.5);
      fe.next_p50_refresh = fe.kh->count + step;
      fe.fast_thresh = 0;
    }
    uint64_t mask = match_mask(nid, nrules);
    if (mask == 0) {
      fe.fast_thresh = std::numeric_limits<uint32_t>::max();
      fe.next_p50_refresh = std::numeric_limits<uint64_t>::max();
      return 0;
    }
    const auto& preds = ring_.predicates();
    uint32_t min_gt = std::numeric_limits<uint32_t>::max();
    bool all_gt = true;
    bool uses_baseline = false;
    uint32_t flags = 0;

    while (mask) {
      uint32_t r = static_cast<uint32_t>(std::countr_zero(mask));
      mask &= mask - 1;
      const auto& p = preds.rules[r];
      uint32_t base_p50 = 0;
      uint64_t thresh = p.threshold_ns;
      if (p.metric == PredMetric::BaselineRatio) {
        uses_baseline = true;
        uint32_t p50 = fe.cached_p50;
        if (p50 == 0) {
          const KernelHist* kh = ring_.hists().get_slot(slot);
          if (!kh || kh->count <= warmup) {
            all_gt = false;
            continue;
          }
          p50 = kh->percentile(0.5);
          if (p50 == 0) {
            all_gt = false;
            continue;
          }
          fe.cached_p50 = p50;
          fe.next_p50_refresh = kh->count + std::max<uint64_t>(warmup, 64);
        }
        base_p50 = p50;
        thresh = static_cast<uint64_t>(static_cast<double>(p50) * p.ratio);
      }
      if (p.op == PredOp::Gt) {
        uint32_t t32 = thresh >= std::numeric_limits<uint32_t>::max()
                           ? std::numeric_limits<uint32_t>::max()
                           : static_cast<uint32_t>(thresh + 1);
        if (t32 < min_gt) min_gt = t32;
      } else if (p.op == PredOp::Ge) {
        uint32_t t32 = thresh >= std::numeric_limits<uint32_t>::max()
                           ? std::numeric_limits<uint32_t>::max()
                           : static_cast<uint32_t>(thresh);
        if (t32 < min_gt) min_gt = t32;
      } else {
        all_gt = false;
      }
      if (cmp(p.op, dur_ns, thresh)) {
        flags |= kFlagTriggered;
        ring_.triggers().push({event_id, p.rule_id, nid, dur_ns, base_p50});
      }
    }
    if (!uses_baseline) fe.next_p50_refresh = std::numeric_limits<uint64_t>::max();
    if (all_gt) fe.fast_thresh = min_gt;
    return flags;
  }

  static inline bool cmp(PredOp op, uint64_t a, uint64_t b) {
    switch (op) {
      case PredOp::Gt: return a > b;
      case PredOp::Ge: return a >= b;
      case PredOp::Lt: return a < b;
      case PredOp::Le: return a <= b;
    }
    return false;
  }

  inline uint64_t match_mask(uint32_t name_id, uint32_t nrules) {
    uint32_t idx = name_id - 1;
    if (mask_cache_.size() < entries_.size()) {
      mask_cache_.resize(entries_.size(), 0);
      cached_rules_.resize(entries_.size(), 0);
    }
    if (__builtin_expect(cached_rules_[idx] == nrules, 1)) return mask_cache_[idx];
    std::string_view name = ring_.names().get(name_id);
    uint64_t mask = 0;
    const auto& preds = ring_.predicates();
    for (uint32_t i = 0; i < nrules && i < 64; ++i) {
      auto m = preds.rules[i].metric;
      if (m != PredMetric::DurationNs && m != PredMetric::BaselineRatio) continue;
      if (PredicateTable::glob_match(preds.rules[i].name_glob, name)) mask |= (1ull << i);
    }
    mask_cache_[idx] = mask;
    cached_rules_[idx] = nrules;
    entries_[idx].fast_thresh = 0;
    return mask;
  }

  SingleWriterRing& ring_;
  std::mutex mu_;
  std::atomic<bool> shared_{false};
  uint32_t last_nrules_ = 0;
  uint32_t max_nid_ = 0;
  std::vector<FastEntry> entries_;
  FastEntry* entries_ptr_ = nullptr;
  uint32_t entries_cap_ = 0;
  std::vector<uint64_t> mask_cache_;
  std::vector<uint32_t> cached_rules_;
};

}
