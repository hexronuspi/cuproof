#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "ipc/ring.h"

namespace cuproof {

class AllocMap {
  struct Slot {
    uint64_t key = 0;
    uint64_t val = 0;
  };
  static constexpr uint64_t kTomb = 1;

  static inline uint64_t mix(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return k;
  }

  void rehash(size_t new_cap) {
    std::vector<Slot> old = std::move(table_);
    table_.assign(new_cap, Slot{0, 0});
    mask_ = new_cap - 1;
    tombstones_ = 0;
    for (const auto& s : old) {
      if (s.key > kTomb) {
        size_t i = static_cast<size_t>(mix(s.key)) & mask_;
        while (table_[i].key != 0) i = (i + 1) & mask_;
        table_[i] = s;
      }
    }
  }

 public:
  AllocMap() : table_(256), mask_(255) {}

  void attach(AllocSnapshot* stats) {
    std::lock_guard<std::mutex> lk(mu_);
    stats_ = stats;
  }

  void on_alloc(uint64_t ptr, uint64_t bytes, bool steady = false) {
    if (ptr <= kTomb || !bytes) return;
    std::lock_guard<std::mutex> lk(mu_);
    if ((size_ + tombstones_ + 1) * 10 >= table_.size() * 7)
      rehash(size_ * 2 >= table_.size() ? table_.size() * 2 : table_.size());
    size_t i = static_cast<size_t>(mix(ptr)) & mask_;
    size_t first_tomb = static_cast<size_t>(-1);
    for (;;) {
      uint64_t k = table_[i].key;
      if (k == ptr) {
        cur_bytes_ -= table_[i].val;
        table_[i].val = bytes;
        break;
      }
      if (k == 0) {
        size_t dst = first_tomb != static_cast<size_t>(-1) ? first_tomb : i;
        if (first_tomb != static_cast<size_t>(-1)) --tombstones_;
        table_[dst] = {ptr, bytes};
        ++size_;
        break;
      }
      if (k == kTomb && first_tomb == static_cast<size_t>(-1)) first_tomb = i;
      i = (i + 1) & mask_;
    }
    cur_bytes_ += bytes;
    if (cur_bytes_ > peak_bytes_) peak_bytes_ = cur_bytes_;
    if (ptr < min_ptr_.load(std::memory_order_relaxed))
      min_ptr_.store(ptr, std::memory_order_release);
    if (ptr + bytes > max_end_.load(std::memory_order_relaxed))
      max_end_.store(ptr + bytes, std::memory_order_release);
    ++alloc_count_;
    if (steady) ++steady_allocs_;
    sorted_dirty_ = true;
    sync_locked();
  }

  void on_free(uint64_t ptr) {
    if (ptr <= kTomb) return;
    std::lock_guard<std::mutex> lk(mu_);
    size_t i = static_cast<size_t>(mix(ptr)) & mask_;
    for (;;) {
      uint64_t k = table_[i].key;
      if (k == 0) return;
      if (k == ptr) {
        cur_bytes_ -= table_[i].val;
        table_[i].key = kTomb;
        table_[i].val = 0;
        --size_;
        ++tombstones_;
        ++free_count_;
        sorted_dirty_ = true;
        sync_locked();
        return;
      }
      i = (i + 1) & mask_;
    }
  }

  std::optional<std::pair<uint64_t, uint64_t>> lookup(uint64_t ptr) const {
    if (ptr <= kTomb) return std::nullopt;
    if (ptr < min_ptr_.load(std::memory_order_acquire) ||
        ptr >= max_end_.load(std::memory_order_acquire))
      return std::nullopt;
    std::lock_guard<std::mutex> lk(mu_);
    if (size_ == 0) return std::nullopt;
    size_t i = static_cast<size_t>(mix(ptr)) & mask_;
    for (;;) {
      uint64_t k = table_[i].key;
      if (k == 0) break;
      if (k == ptr) return std::make_pair(k, table_[i].val);
      i = (i + 1) & mask_;
    }
    if (sorted_dirty_) {
      sorted_.clear();
      sorted_.reserve(size_);
      for (const auto& s : table_)
        if (s.key > kTomb) sorted_.emplace_back(s.key, s.val);
      std::sort(sorted_.begin(), sorted_.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      sorted_dirty_ = false;
    }
    auto it = std::upper_bound(sorted_.begin(), sorted_.end(), ptr,
                               [](uint64_t p, const auto& kv) { return p < kv.first; });
    if (it == sorted_.begin()) return std::nullopt;
    --it;
    if (ptr < it->first + it->second) return *it;
    return std::nullopt;
  }

  size_t count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return size_;
  }

 private:
  void sync_locked() {
    if (!stats_) return;
    stats_->alloc_count = alloc_count_;
    stats_->free_count = free_count_;
    stats_->current_bytes = cur_bytes_;
    stats_->peak_bytes = peak_bytes_;
    stats_->steady_allocs = steady_allocs_;
  }

  mutable std::mutex mu_;
  std::vector<Slot> table_;
  size_t mask_ = 0;
  size_t size_ = 0;
  size_t tombstones_ = 0;
  mutable std::vector<std::pair<uint64_t, uint64_t>> sorted_;
  mutable bool sorted_dirty_ = false;
  AllocSnapshot* stats_ = nullptr;
  uint64_t alloc_count_ = 0;
  uint64_t free_count_ = 0;
  uint64_t cur_bytes_ = 0;
  uint64_t peak_bytes_ = 0;
  uint64_t steady_allocs_ = 0;
  std::atomic<uint64_t> min_ptr_{UINT64_MAX};
  std::atomic<uint64_t> max_end_{0};
};

}