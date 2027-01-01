#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace cuproof {

enum class PredOp : uint8_t { Gt = 1, Ge = 2, Lt = 3, Le = 4 };
enum class PredMetric : uint8_t {
  DurationNs = 1,
  BaselineRatio = 2,
  NanDetected = 3,
  LossSpike = 4,
  CollectiveStall = 5,
  GpuIdleGap = 6,
};

struct Predicate {
  uint32_t rule_id;
  PredOp op;
  PredMetric metric;
  uint16_t pad;
  uint64_t threshold_ns;
  double ratio;
  char name_glob[256];
};

struct PredicateTable {
  static constexpr uint32_t kMaxRules = 64;
  std::atomic<uint32_t> count;
  uint32_t warmup_steps;
  Predicate rules[kMaxRules];

  static bool glob_match(std::string_view pat, std::string_view s) {
    if (pat.size() == 1 && pat[0] == '*') return true;
    if (pat.empty()) return s.empty();
    if (pat.find_first_of("*?") == std::string_view::npos) return pat == s;
    if (pat.find('?') == std::string_view::npos) {
      size_t first = pat.find('*');
      if (first == pat.size() - 1) {
        return s.size() >= first && s.compare(0, first, pat.data(), first) == 0;
      }
      if (first == 0) {
        size_t second = pat.find('*', 1);
        if (second == std::string_view::npos) {
          size_t n = pat.size() - 1;
          return s.size() >= n && s.compare(s.size() - n, n, pat.data() + 1, n) == 0;
        }
        if (second == pat.size() - 1) {
          return s.find(pat.substr(1, second - 1)) != std::string_view::npos;
        }
      }
    }
    size_t pi = 0, si = 0, star = std::string_view::npos, match = 0;
    while (si < s.size()) {
      if (pi < pat.size() && (pat[pi] == '?' || pat[pi] == s[si])) {
        ++pi;
        ++si;
      } else if (pi < pat.size() && pat[pi] == '*') {
        star = pi++;
        match = si;
      } else if (star != std::string_view::npos) {
        pi = star + 1;
        si = ++match;
      } else {
        return false;
      }
    }
    while (pi < pat.size() && pat[pi] == '*') ++pi;
    return pi == pat.size();
  }
};

inline constexpr uint32_t kOomRuleId = 0xfffffffeu;

struct TriggerToken {
  uint64_t event_id;
  uint32_t rule_id;
  uint32_t name_id;
  uint64_t duration_ns;
  uint64_t baseline_p50_ns;
};

struct TriggerQueue {
  static constexpr uint32_t kCap = 1024, kMask = kCap - 1;
  alignas(64) std::atomic<uint64_t> head;
  std::atomic<uint64_t> dropped;
  std::atomic<uint32_t> push_lock;
  alignas(64) std::atomic<uint64_t> tail;
  TriggerToken items[kCap];

  bool push(const TriggerToken& t) {
    uint32_t exp = 0;
    while (!push_lock.compare_exchange_weak(exp, 1, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
      exp = 0;
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
    uint64_t h = head.load(std::memory_order_relaxed);
    if (h - tail.load(std::memory_order_acquire) >= kCap) {
      dropped.store(dropped.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
      push_lock.store(0, std::memory_order_release);
      return false;
    }
    items[h & kMask] = t;
    head.store(h + 1, std::memory_order_release);
    push_lock.store(0, std::memory_order_release);
    return true;
  }

  bool pop(TriggerToken& out) {
    uint64_t t = tail.load(std::memory_order_relaxed);
    if (t == head.load(std::memory_order_acquire)) return false;
    out = items[t & kMask];
    tail.store(t + 1, std::memory_order_release);
    return true;
  }
};

}
