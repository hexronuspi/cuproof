#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

#include "ipc/event.h"
#include "ipc/histogram.h"
#include "ipc/names.h"
#include "ipc/predicate_ir.h"

namespace cuproof {

enum class RingMode : uint32_t { FlightRecorder = 0, Record = 1 };
enum class ProducerState : uint32_t { Init = 0, Running = 1, Closed = 2 };
enum class CuptiStatus : uint32_t {
  NotLoaded = 0,
  Ok = 1,
  Conflict = 2,
  LoadFailed = 3,
  InitFailed = 4,
  UnsupportedVersion = 5,
};

struct EnvSnapshot {
  char gpu_name[96];
  char driver_version[32];
  uint32_t cuda_version;
  uint32_t device_count;
  uint32_t sm_clock_mhz;
  uint32_t mem_clock_mhz;
  uint64_t sm_clock_sum_mhz;
  uint64_t mem_clock_sum_mhz;
  uint32_t sm_clock_samples;
  uint32_t mem_clock_samples;
  uint32_t temp_c;
  uint32_t power_mw;
  uint32_t pcie_gen;
  uint32_t pcie_width;
  uint32_t seq;
  uint32_t pad;
  uint64_t ecc_errors;
  uint64_t throttle_reasons;
};

inline void copy_env_fields(EnvSnapshot& dst, const EnvSnapshot& src) {
  std::memcpy(&dst, &src, offsetof(EnvSnapshot, seq));
  dst.ecc_errors = src.ecc_errors;
  dst.throttle_reasons = src.throttle_reasons;
}

inline EnvSnapshot read_env_snapshot(EnvSnapshot& src) {
  EnvSnapshot out{};
  auto seq_ref = std::atomic_ref<uint32_t>(src.seq);
  for (int tries = 0; tries < 100000; ++tries) {
    uint32_t s1 = seq_ref.load(std::memory_order_acquire);
    if (s1 & 1u) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      continue;
    }
    copy_env_fields(out, src);
    std::atomic_thread_fence(std::memory_order_acquire);
    uint32_t s2 = seq_ref.load(std::memory_order_relaxed);
    if (s1 == s2) {
      out.gpu_name[sizeof(out.gpu_name) - 1] = '\0';
      out.driver_version[sizeof(out.driver_version) - 1] = '\0';
      return out;
    }
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
  }
  copy_env_fields(out, src);
  out.gpu_name[sizeof(out.gpu_name) - 1] = '\0';
  out.driver_version[sizeof(out.driver_version) - 1] = '\0';
  return out;
}

struct AllocSnapshot {
  uint64_t alloc_count;
  uint64_t free_count;
  uint64_t current_bytes;
  uint64_t peak_bytes;
  uint64_t steady_allocs;
  uint64_t pad;
};

struct alignas(64) CaptureCmd {
  std::atomic<uint32_t> seq;
  uint32_t timeout_launches;
  uint64_t min_duration_ns;
  uint64_t max_bytes;
  char name_glob[512];
  char raw_path[256];
};

struct alignas(64) RingHeader {
  std::atomic<uint64_t> magic;
  uint64_t capacity;
  uint32_t mode;
  std::atomic<uint32_t> producer_pid;
  uint32_t producer_ppid;
  std::atomic<uint32_t> state;
  std::atomic<uint32_t> cupti_status;
  std::atomic<uint32_t> multi_process_skipped;
  std::atomic<uint32_t> worker_restarted;
  uint32_t sample_pct;
  int32_t rank;
  std::atomic<uint32_t> capture_status;
  std::atomic<uint32_t> capture_ready;
  std::atomic<uint64_t> cupti_dropped;
  std::atomic<uint64_t> cupti_buffers_requested;
  std::atomic<uint64_t> cupti_buffers_completed;
  std::atomic<uint64_t> active_device_mask;
  std::atomic<uint64_t> cupti_cpu_ns;
  std::atomic<int64_t> cupti_minus_raw_ns;
  std::atomic<float> effective_sample_pct;
  std::atomic<uint32_t> budget_throttled_ms;
  alignas(64) std::atomic<uint64_t> reserved;
  std::atomic<uint64_t> head;
  alignas(64) std::atomic<uint64_t> tail;
  std::atomic<uint64_t> dropped;
  alignas(64) EnvSnapshot env;
  alignas(64) AllocSnapshot alloc_stats;
  alignas(64) CaptureCmd capture_cmd;
  alignas(64) PredicateTable predicates;
  alignas(64) TriggerQueue triggers;
  alignas(64) HistTable hists;
  alignas(64) NameTable names;
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(sizeof(RingHeader) % 64 == 0);

class SingleWriterRing {
  using Words = std::array<uint64_t, 8>;
  static constexpr uint64_t kMagic = 0x637570726f6f6604;

 public:
  static std::optional<SingleWriterRing> create(const char* name, uint64_t capacity,
                                                RingMode mode = RingMode::FlightRecorder) {
    if (!std::has_single_bit(capacity) || capacity < 64 ||
        capacity > (std::numeric_limits<uint64_t>::max() - sizeof(RingHeader)) / sizeof(EventRecord))
      return errno = EINVAL, std::nullopt;
    const char* sh = std::getenv("CUPROOF_SHM_SHARED");
    mode_t perm = (sh && sh[0] == '1') ? 0666 : 0600;
    int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, perm);
    if (fd < 0) return std::nullopt;
    if (perm != 0600) fchmod(fd, perm);
    int rc;
    do rc = posix_fallocate(fd, 0, bytes(capacity));
    while (rc == EINTR);
    RingHeader* h = rc ? nullptr : map(fd, bytes(capacity), false);
    if (!rc && !h) rc = errno;
    close(fd);
    if (!h) return shm_unlink(name), errno = rc, std::nullopt;
    h->capacity = capacity;
    h->mode = static_cast<uint32_t>(mode);
    h->producer_pid.store(0, std::memory_order_relaxed);
    h->state.store(static_cast<uint32_t>(ProducerState::Init), std::memory_order_relaxed);
    h->cupti_status.store(static_cast<uint32_t>(CuptiStatus::NotLoaded), std::memory_order_relaxed);
    h->magic.store(kMagic, std::memory_order_release);
    return SingleWriterRing(h, capacity);
  }

  static std::optional<SingleWriterRing> open(const char* name) {
    int fd = shm_open(name, O_RDWR, 0);
    if (fd < 0) return std::nullopt;
    struct stat st;
    uint64_t size = fstat(fd, &st) ? 0 : static_cast<uint64_t>(st.st_size);
    if (size <= sizeof(RingHeader)) return close(fd), errno = EAGAIN, std::nullopt;
    RingHeader* h = map(fd, size, false);
    close(fd);
    if (!h) return std::nullopt;
    uint64_t m = h->magic.load(std::memory_order_acquire);
    if (m == 0) return munmap(h, size), errno = EAGAIN, std::nullopt;
    uint64_t capacity = (size - sizeof(RingHeader)) / sizeof(EventRecord);
    if (m != kMagic || h->capacity != capacity || !std::has_single_bit(capacity) || bytes(capacity) != size)
      return munmap(h, size), errno = EPROTO, std::nullopt;
    return SingleWriterRing(h, capacity);
  }

  SingleWriterRing(SingleWriterRing&& o) noexcept
      : h_(std::exchange(o.h_, nullptr)),
        slots_(o.slots_),
        capacity_(o.capacity_),
        local_head_(o.local_head_),
        local_tail_(o.local_tail_),
        cached_head_(o.cached_head_) {}
  ~SingleWriterRing() {
    if (h_) munmap(h_, bytes(capacity_));
  }

  bool claim_producer(uint32_t pid) {
    uint32_t expected = 0;
    if (h_->producer_pid.compare_exchange_strong(expected, pid, std::memory_order_acq_rel)) {
      h_->state.store(static_cast<uint32_t>(ProducerState::Running), std::memory_order_release);
      return true;
    }
    return false;
  }

  class BatchWriter {
   public:
    BatchWriter(SingleWriterRing& ring, uint64_t max_n)
        : ring_(&ring),
          cur_(ring.local_head_),
          limit_(ring.local_head_ + (max_n < ring.capacity_ ? max_n : ring.capacity_)),
          slots_(ring.slots_),
          end_(ring.slots_ + ring.capacity_ * 8),
          ptr_(ring.slots_ + (ring.local_head_ & (ring.capacity_ - 1)) * 8),
          pid_hi_(static_cast<uint64_t>(ring.header().producer_pid.load(std::memory_order_relaxed))
                  << 32) {}

    inline uint64_t next_id() const { return cur_; }
    inline bool full() const { return cur_ == limit_; }

    inline void write_raw(uint64_t ts_ns, uint64_t corr_id, uint32_t name_id, uint32_t step_id,
                          uint32_t layer_id, uint32_t stream_id, uint32_t graph_id,
                          uint32_t graph_node_id, uint16_t device_id, EventKind kind,
                          uint32_t flags, uint32_t duration_ns) {
      ring_->h_->reserved.store(cur_ + 1, std::memory_order_relaxed);
#if defined(__x86_64__) || defined(__i386__)
      std::atomic_signal_fence(std::memory_order_release);
#else
      std::atomic_thread_fence(std::memory_order_release);
#endif
      uint64_t* __restrict p = ptr_;
      uint64_t w3 = static_cast<uint64_t>(name_id) | (static_cast<uint64_t>(step_id) << 32);
      uint64_t w4 = static_cast<uint64_t>(layer_id) | pid_hi_;
      uint64_t w5 = static_cast<uint64_t>(stream_id) | (static_cast<uint64_t>(graph_node_id) << 32);
      uint64_t w6 = static_cast<uint64_t>(graph_id) | (static_cast<uint64_t>(device_id) << 32) |
                    (static_cast<uint64_t>(static_cast<uint16_t>(kind)) << 48);
      uint64_t w7 = static_cast<uint64_t>(flags) | (static_cast<uint64_t>(duration_ns) << 32);
#if defined(__SSE2__)
      auto* __restrict vp = reinterpret_cast<__m128i*>(p);
      _mm_store_si128(vp + 0, _mm_set_epi64x(static_cast<long long>(ts_ns), static_cast<long long>(cur_)));
      _mm_store_si128(vp + 1, _mm_set_epi64x(static_cast<long long>(w3), static_cast<long long>(corr_id)));
      _mm_store_si128(vp + 2, _mm_set_epi64x(static_cast<long long>(w5), static_cast<long long>(w4)));
      _mm_store_si128(vp + 3, _mm_set_epi64x(static_cast<long long>(w7), static_cast<long long>(w6)));
#else
      std::atomic_ref(p[0]).store(cur_, std::memory_order_relaxed);
      std::atomic_ref(p[1]).store(ts_ns, std::memory_order_relaxed);
      std::atomic_ref(p[2]).store(corr_id, std::memory_order_relaxed);
      std::atomic_ref(p[3]).store(w3, std::memory_order_relaxed);
      std::atomic_ref(p[4]).store(w4, std::memory_order_relaxed);
      std::atomic_ref(p[5]).store(w5, std::memory_order_relaxed);
      std::atomic_ref(p[6]).store(w6, std::memory_order_relaxed);
      std::atomic_ref(p[7]).store(w7, std::memory_order_relaxed);
#endif
      ++cur_;
      p += 8;
      if (__builtin_expect(p == end_, 0)) p = slots_;
      ptr_ = p;
    }

    void commit() {
      ring_->local_head_ = cur_;
      ring_->h_->head.store(cur_, std::memory_order_release);
    }

   private:
    SingleWriterRing* ring_;
    uint64_t cur_, limit_;
    uint64_t* slots_;
    uint64_t* end_;
    uint64_t* ptr_;
    uint64_t pid_hi_;
  };

  BatchWriter begin_batch(uint64_t max_n) { return BatchWriter(*this, max_n); }

  void push(const EventRecord& e) {
    uint64_t i = local_head_;
    auto words = std::bit_cast<Words>(e);
    words[0] = i;
    uint64_t* slot = slot_at(i);
    h_->reserved.store(i + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (int w = 0; w < 8; ++w) std::atomic_ref(slot[w]).store(words[w], std::memory_order_relaxed);
    local_head_ = i + 1;
    h_->head.store(local_head_, std::memory_order_release);
  }

  void push_batch(std::span<const EventRecord> batch) {
    if (__builtin_expect(batch.empty(), 0)) return;
    uint64_t n = batch.size();
    uint64_t base = local_head_;
    const EventRecord* src = batch.data();
    uint64_t write_base = base;
    uint64_t write_n = n;
    if (__builtin_expect(write_n > capacity_, 0)) {
      uint64_t skip = write_n - capacity_;
      src += skip;
      write_base += skip;
      write_n = capacity_;
    }
    uint64_t mask = capacity_ - 1;
    h_->reserved.store(base + n, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    uint64_t idx = write_base & mask;
    uint64_t first = capacity_ - idx;
    if (first > write_n) first = write_n;
    write_contiguous(slots_ + idx * 8, src, first, write_base);
    if (write_n > first) write_contiguous(slots_, src + first, write_n - first, write_base + first);
    local_head_ = base + n;
    h_->head.store(local_head_, std::memory_order_release);
  }

  uint64_t pop_batch(EventRecord* out, uint64_t max_n) {
    if (!max_n) return 0;
    uint64_t i = local_tail_;
    if (i >= cached_head_) {
      cached_head_ = h_->head.load(std::memory_order_acquire);
      if (i >= cached_head_) return 0;
    }
    uint64_t avail = cached_head_ - i;
    if (avail > max_n) avail = max_n;
    if (avail > capacity_) avail = capacity_;
    uint64_t mask = capacity_ - 1;
    uint64_t idx = i & mask;
    uint64_t first = capacity_ - idx;
    if (first > avail) first = avail;
    read_contiguous(out, slots_ + idx * 8, first);
    if (avail > first) read_contiguous(out + first, slots_, avail - first);
    std::atomic_thread_fence(std::memory_order_acquire);
    uint64_t reserved = h_->reserved.load(std::memory_order_relaxed);
    if (__builtin_expect(reserved - i <= capacity_, 1)) {
      local_tail_ = i + avail;
      h_->tail.store(local_tail_, std::memory_order_relaxed);
      return avail;
    }
    uint64_t n = 0;
    while (n < max_n && pop(out[n])) ++n;
    return n;
  }

  bool pop(EventRecord& out) {
    uint64_t i = local_tail_;
    for (;;) {
      if (i >= cached_head_) {
        cached_head_ = h_->head.load(std::memory_order_acquire);
        if (i >= cached_head_) return false;
      }
      Words words;
      uint64_t* slot = slot_at(i);
      for (int w = 0; w < 8; ++w) words[w] = std::atomic_ref(slot[w]).load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      uint64_t reserved = h_->reserved.load(std::memory_order_relaxed);
      if (reserved - i <= capacity_) {
        out = std::bit_cast<EventRecord>(words);
        local_tail_ = i + 1;
        h_->tail.store(local_tail_, std::memory_order_relaxed);
        return true;
      }
      uint64_t skip = reserved - capacity_ - i;
      h_->dropped.store(h_->dropped.load(std::memory_order_relaxed) + skip, std::memory_order_relaxed);
      i = reserved - capacity_;
      local_tail_ = i;
      h_->tail.store(i, std::memory_order_relaxed);
      cached_head_ = h_->head.load(std::memory_order_acquire);
    }
  }

  uint64_t peek(uint64_t& cursor, uint64_t& lost, EventRecord* out, uint64_t max_n) const {
    const uint64_t head = h_->head.load(std::memory_order_acquire);
    const uint64_t begin = std::max(cursor, head > capacity_ ? head - capacity_ : 0);
    const uint64_t n = begin < head ? std::min(head - begin, max_n) : 0;
    const uint64_t idx = begin & (capacity_ - 1), first = std::min(n, capacity_ - idx);
    if (first) read_contiguous(out, slots_ + idx * 8, first);
    if (n > first) read_contiguous(out + first, slots_, n - first);
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t reserved = h_->reserved.load(std::memory_order_relaxed);
    const uint64_t stale = reserved > capacity_ + begin ? std::min(reserved - capacity_ - begin, n) : 0;
    if (__builtin_expect(stale != 0, 0)) std::move(out + stale, out + n, out);
    lost += begin - std::min(cursor, begin) + stale;
    cursor = begin + n;
    return n - stale;
  }

  void seek_to_window(uint64_t last_n) {
    uint64_t h = h_->head.load(std::memory_order_acquire);
    uint64_t max_keep = last_n < capacity_ ? last_n : capacity_;
    uint64_t target = h > max_keep ? h - max_keep : 0;
    if (target > local_tail_) {
      local_tail_ = target;
      h_->tail.store(local_tail_, std::memory_order_relaxed);
    }
    cached_head_ = h;
  }

  void mark_closed() {
    h_->state.store(static_cast<uint32_t>(ProducerState::Closed), std::memory_order_release);
  }

  bool is_closed() const {
    return h_->state.load(std::memory_order_acquire) == static_cast<uint32_t>(ProducerState::Closed);
  }

  uint64_t dropped() const { return h_->dropped.load(std::memory_order_relaxed); }
  uint64_t overwritten() const {
    uint64_t head = h_->head.load(std::memory_order_relaxed);
    return head > capacity_ ? head - capacity_ : 0;
  }
  RingHeader& header() { return *h_; }
  const RingHeader& header() const { return *h_; }
  NameTable& names() { return h_->names; }
  HistTable& hists() { return h_->hists; }
  PredicateTable& predicates() { return h_->predicates; }
  TriggerQueue& triggers() { return h_->triggers; }

 private:
  SingleWriterRing(RingHeader* h, uint64_t capacity)
      : h_(h),
        slots_(reinterpret_cast<uint64_t*>(h + 1)),
        capacity_(capacity),
        local_head_(h->head.load(std::memory_order_relaxed)),
        local_tail_(h->tail.load(std::memory_order_relaxed)),
        cached_head_(h->head.load(std::memory_order_relaxed)) {}

  static uint64_t bytes(uint64_t capacity) { return sizeof(RingHeader) + capacity * sizeof(EventRecord); }
  static RingHeader* map(int fd, uint64_t size, bool populate = false) {
    int flags = MAP_SHARED | (populate ? MAP_POPULATE : 0);
    void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, fd, 0);
    return p == MAP_FAILED ? nullptr : static_cast<RingHeader*>(p);
  }
  uint64_t* slot_at(uint64_t i) { return slots_ + (i & (capacity_ - 1)) * 8; }
#if defined(__x86_64__) && defined(__GNUC__)
  __attribute__((target("avx2"), noinline)) static void write_contiguous_avx2(
      uint64_t* __restrict dst, const EventRecord* __restrict src, uint64_t count,
      uint64_t id_base) {
    auto* __restrict d = reinterpret_cast<__m256i*>(dst);
    const auto* __restrict s = reinterpret_cast<const __m256i*>(src);
    for (uint64_t k = 0; k < count; ++k) {
      __m256i lo = _mm256_loadu_si256(s + k * 2 + 0);
      __m256i hi = _mm256_loadu_si256(s + k * 2 + 1);
      __m256i idv = _mm256_set1_epi64x(static_cast<long long>(id_base + k));
      lo = _mm256_blend_epi32(lo, idv, 0x03);
      _mm256_store_si256(d + k * 2 + 0, lo);
      _mm256_store_si256(d + k * 2 + 1, hi);
    }
  }
  __attribute__((target("avx2"), noinline)) static void read_contiguous_avx2(
      EventRecord* __restrict dst, uint64_t* __restrict src, uint64_t count) {
    auto* __restrict d = reinterpret_cast<__m256i*>(dst);
    const auto* __restrict s = reinterpret_cast<const __m256i*>(src);
    uint64_t k = 0;
    for (; k + 2 <= count; k += 2) {
      __m256i a0 = _mm256_load_si256(s + k * 2 + 0);
      __m256i a1 = _mm256_load_si256(s + k * 2 + 1);
      __m256i b0 = _mm256_load_si256(s + k * 2 + 2);
      __m256i b1 = _mm256_load_si256(s + k * 2 + 3);
      _mm256_storeu_si256(d + k * 2 + 0, a0);
      _mm256_storeu_si256(d + k * 2 + 1, a1);
      _mm256_storeu_si256(d + k * 2 + 2, b0);
      _mm256_storeu_si256(d + k * 2 + 3, b1);
    }
    for (; k < count; ++k) {
      _mm256_storeu_si256(d + k * 2 + 0, _mm256_load_si256(s + k * 2 + 0));
      _mm256_storeu_si256(d + k * 2 + 1, _mm256_load_si256(s + k * 2 + 1));
    }
  }
#endif

  static inline void write_contiguous(uint64_t* __restrict dst, const EventRecord* __restrict src,
                                      uint64_t count, uint64_t id_base) {
#if defined(__x86_64__) && defined(__GNUC__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (__builtin_expect(has_avx2 && count >= 4, 1)) {
      write_contiguous_avx2(dst, src, count, id_base);
      return;
    }
#endif
#if defined(__SSE2__)
    auto* __restrict d = reinterpret_cast<__m128i*>(dst);
    const auto* __restrict s = reinterpret_cast<const __m128i*>(src);
    for (uint64_t k = 0; k < count; ++k) {
      __m128i v0 = _mm_set_epi64x(static_cast<long long>(src[k].timestamp_ns),
                                  static_cast<long long>(id_base + k));
      _mm_store_si128(d + k * 4 + 0, v0);
      _mm_store_si128(d + k * 4 + 1, _mm_loadu_si128(s + k * 4 + 1));
      _mm_store_si128(d + k * 4 + 2, _mm_loadu_si128(s + k * 4 + 2));
      _mm_store_si128(d + k * 4 + 3, _mm_loadu_si128(s + k * 4 + 3));
    }
#else
    for (uint64_t k = 0; k < count; ++k) {
      auto words = std::bit_cast<Words>(src[k]);
      uint64_t* s = dst + k * 8;
      std::atomic_ref(s[0]).store(id_base + k, std::memory_order_relaxed);
      for (int w = 1; w < 8; ++w) std::atomic_ref(s[w]).store(words[w], std::memory_order_relaxed);
    }
#endif
  }
  static inline void read_contiguous(EventRecord* __restrict dst, uint64_t* __restrict src,
                                     uint64_t count) {
#if defined(__x86_64__) && defined(__GNUC__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (__builtin_expect(has_avx2 && count >= 4, 1)) {
      read_contiguous_avx2(dst, src, count);
      return;
    }
#endif
#if defined(__SSE2__)
    auto* __restrict d = reinterpret_cast<__m128i*>(dst);
    const auto* __restrict s = reinterpret_cast<const __m128i*>(src);
    for (uint64_t k = 0; k < count * 4; k += 4) {
      _mm_storeu_si128(d + k + 0, _mm_load_si128(s + k + 0));
      _mm_storeu_si128(d + k + 1, _mm_load_si128(s + k + 1));
      _mm_storeu_si128(d + k + 2, _mm_load_si128(s + k + 2));
      _mm_storeu_si128(d + k + 3, _mm_load_si128(s + k + 3));
    }
#else
    for (uint64_t k = 0; k < count; ++k) {
      Words words;
      uint64_t* s = src + k * 8;
      for (int w = 0; w < 8; ++w) words[w] = std::atomic_ref(s[w]).load(std::memory_order_relaxed);
      dst[k] = std::bit_cast<EventRecord>(words);
    }
#endif
  }

  RingHeader* h_;
  uint64_t* slots_;
  uint64_t capacity_;
  uint64_t local_head_;
  uint64_t local_tail_;
  uint64_t cached_head_;
};

}
