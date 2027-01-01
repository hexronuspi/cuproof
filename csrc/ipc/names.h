#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string_view>
#include <unordered_set>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace cuproof {

struct NameTable {
  static constexpr uint32_t kMaxNames = 1 << 14, kMaxBytes = 8 << 20;
  std::atomic<uint32_t> count;
  std::atomic<uint32_t> overflow_count;
  uint32_t ends[kMaxNames];
  char chars[kMaxBytes];

  std::string_view get(uint32_t id) const {
    if (!id || id > count.load(std::memory_order_acquire)) return {};
    uint32_t begin = id > 1 ? ends[id - 2] : 0;
    return {chars + begin, ends[id - 1] - begin};
  }
};

class NameWriter {
  static constexpr uint32_t kCap = 1u << 15, kMask = kCap - 1u;

  static inline uint64_t pack(uint32_t id, uint32_t off, uint32_t len) {
    return static_cast<uint64_t>(id) | (static_cast<uint64_t>(off) << 16) |
           (static_cast<uint64_t>(len) << 40);
  }

  static inline uint64_t hash_sv(std::string_view s) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    size_t n = s.size();
    uint64_t h = n * 0x9e3779b97f4a7c15ull;
    while (n >= 8) {
      uint64_t v;
      std::memcpy(&v, p, 8);
      h = (h ^ v) * 0xbf58476d1ce4e5b9ull;
      p += 8;
      n -= 8;
    }
    uint64_t tail = 0;
    if (n) std::memcpy(&tail, p, n);
    h = (h ^ tail) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
  }

  struct alignas(64) HotSlot {
    uint64_t gen;
    const char* ptr;
    const char* dst;
    uint32_t len;
    uint32_t id;
    alignas(16) uint8_t bytes[16];
    uint32_t mask;
    uint32_t pad[3];
  };

  __attribute__((noinline)) static bool eq_cstr_long(const char* __restrict s,
                                                     const char* __restrict dst, uint32_t len) {
    for (uint32_t i = 0; i < len; ++i)
      if (__builtin_expect(s[i] != dst[i], 0)) return false;
    return s[len] == '\0';
  }

  static inline bool eq_cstr(const char* __restrict s, const HotSlot& hs) {
#if defined(__SSE2__) && !defined(__SANITIZE_ADDRESS__)
    uint32_t m = hs.mask;
    if (__builtin_expect(m != 0, 1)) {
      const void* vp = s;
      asm("" : "+r"(vp));
      __m128i a = _mm_loadu_si128(static_cast<const __m128i*>(vp));
      __m128i b = _mm_load_si128(reinterpret_cast<const __m128i*>(hs.bytes));
      uint32_t eq = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(a, b)));
      return ((~eq) & m) == 0;
    }
#endif
    return eq_cstr_long(s, hs.dst, hs.len);
  }

  static inline thread_local HotSlot tl_hot_[64]{};
  static inline std::atomic<uint64_t> next_gen_{1};

 public:
  explicit NameWriter(NameTable& table)
      : table_(table), gen_(next_gen_.fetch_add(1, std::memory_order_relaxed)), slots_(kCap) {}

  inline uint32_t intern_cstr(const char* s) {
    if (__builtin_expect(!s, 0)) return 0;
    uintptr_t p = reinterpret_cast<uintptr_t>(s);
    uint32_t hidx = static_cast<uint32_t>((p >> 3) ^ (p >> 9)) & 63u;
    HotSlot& hs = tl_hot_[hidx];
    uint32_t id = hs.id;
    if (__builtin_expect(hs.ptr == s && hs.gen == gen_ && eq_cstr(s, hs), 1)) return id;
    return intern_cstr_miss(s, hs);
  }

  inline uint32_t intern(std::string_view name) {
    return intern_hashed(name, hash_sv(name));
  }

 private:
  __attribute__((noinline)) uint32_t intern_cstr_miss(const char* s, HotSlot& hs) {
    uint32_t nlen = static_cast<uint32_t>(std::strlen(s));
    std::string_view sv(s, nlen);
    uint32_t off = 0;
    uint32_t id = intern_hashed_off(sv, hash_sv(sv), off);
    if (id) {
      hs.gen = gen_;
      hs.ptr = s;
      hs.dst = table_.chars + off;
      hs.len = nlen;
      hs.id = id;
      if (nlen <= 15u && (reinterpret_cast<uintptr_t>(s) & 4095u) <= 4080u) {
        std::memset(hs.bytes, 0, sizeof(hs.bytes));
        if (nlen) std::memcpy(hs.bytes, s, nlen);
        hs.mask = (1u << (nlen + 1u)) - 1u;
      } else {
        hs.mask = 0;
      }
    }
    return id;
  }

  inline uint32_t intern_hashed(std::string_view name, uint64_t h) {
    uint32_t dummy = 0;
    return intern_hashed_off(name, h, dummy);
  }

  inline uint32_t intern_hashed_off(std::string_view name, uint64_t h, uint32_t& out_off) {
    uint32_t idx = static_cast<uint32_t>(h) & kMask;
    uint32_t nlen = static_cast<uint32_t>(name.size());
    const char* __restrict chars = table_.chars;
    const char* __restrict ndata = name.data();
    for (;;) {
      uint64_t meta = slots_[idx].load(std::memory_order_acquire);
      if (__builtin_expect(!meta, 0)) break;
      uint32_t len = static_cast<uint32_t>(meta >> 40);
      uint32_t off = static_cast<uint32_t>((meta >> 16) & 0xffffffu);
      if (__builtin_expect(len == nlen && (nlen == 0 || std::memcmp(chars + off, ndata, nlen) == 0), 1)) {
        out_off = off;
        return static_cast<uint32_t>(meta & 0xffffu);
      }
      idx = (idx + 1u) & kMask;
    }
    return intern_slow(name, h, out_off);
  }

  __attribute__((noinline)) uint32_t intern_slow(std::string_view name, uint64_t h, uint32_t& out_off) {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t idx = static_cast<uint32_t>(h) & kMask;
    uint32_t nlen = static_cast<uint32_t>(name.size());
    for (;;) {
      uint64_t meta = slots_[idx].load(std::memory_order_relaxed);
      if (!meta) break;
      uint32_t len = static_cast<uint32_t>(meta >> 40);
      uint32_t off = static_cast<uint32_t>((meta >> 16) & 0xffffffu);
      if (len == nlen && (nlen == 0 || std::memcmp(table_.chars + off, name.data(), nlen) == 0)) {
        out_off = off;
        return static_cast<uint32_t>(meta & 0xffffu);
      }
      idx = (idx + 1u) & kMask;
    }
    if (count_ == NameTable::kMaxNames || name.size() > NameTable::kMaxBytes - used_) {
      if (overflow_hashes_.size() < 65536 && overflow_hashes_.insert(h).second)
        table_.overflow_count.fetch_add(1, std::memory_order_relaxed);
      return 0;
    }
    uint32_t off = used_;
    if (nlen) std::memcpy(table_.chars + off, name.data(), nlen);
    used_ += nlen;
    table_.ends[count_++] = used_;
    table_.count.store(count_, std::memory_order_release);
    slots_[idx].store(pack(count_, off, nlen), std::memory_order_release);
    out_off = off;
    return count_;
  }

  NameTable& table_;
  uint64_t gen_;
  std::mutex mu_;
  uint32_t count_ = 0, used_ = 0;
  std::vector<std::atomic<uint64_t>> slots_;
  std::unordered_set<uint64_t> overflow_hashes_;
};

}