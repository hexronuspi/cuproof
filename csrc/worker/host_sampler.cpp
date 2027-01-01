#include "worker/host_sampler.h"

#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <vector>

#include "worker/symbols.h"
#ifdef CUPROOF_HAVE_BPF
#include <bpf/libbpf.h>

#include "bpf/host_stacks.h"
#include "host_stacks.skel.h"
#endif

namespace cuproof {

namespace {
constexpr size_t kPage = 4096, kDataPages = 32, kMaxDepth = 64;

int perf_open(perf_event_attr& a, pid_t pid, int cpu) {
  return static_cast<int>(syscall(SYS_perf_event_open, &a, pid, cpu, -1, PERF_FLAG_FD_CLOEXEC));
}

perf_event_attr clock_attr(uint32_t hz) {
  perf_event_attr a{};
  a.size = sizeof(a);
  a.type = PERF_TYPE_SOFTWARE;
  a.config = PERF_COUNT_SW_CPU_CLOCK;
  a.freq = 1;
  a.sample_freq = hz;
  return a;
}

void append_u64(std::string& out, uint64_t v) {
  char buf[24];
  auto [p, _] = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, static_cast<size_t>(p - buf));
}

void append_json(std::string& out, uint64_t ts, uint64_t dur, uint32_t tid, bool off_cpu, const uint64_t* ips, size_t n,
                 ProcessSymbols& syms) {
  if (!out.empty() && out.back() != '[') out.push_back(',');
  out.append("{\"ts_ns\":", 9);
  append_u64(out, ts);
  out.append(",\"dur_ns\":", 10);
  append_u64(out, dur);
  out.append(",\"tid\":", 7);
  append_u64(out, tid);
  out.append(off_cpu ? ",\"off_cpu\":true,\"stack\":[" : ",\"off_cpu\":false,\"stack\":[",
             off_cpu ? 25 : 26);
  bool first = true;
  while (n-- > 0) {
    if (!ips[n] || ips[n] >= PERF_CONTEXT_MAX) continue;
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    const std::string& nm = syms.name(ips[n]);
    for (char c : nm) {
      if (c == '"' || c == '\\') out.push_back('\\');
      if (static_cast<unsigned char>(c) >= 0x20) out.push_back(c);
    }
    out.push_back('"');
  }
  out.append("]}", 2);
}

class PerfSampler final : public HostSampler {
 public:
  PerfSampler(uint32_t pid, uint32_t hz)
      : period_ns_(1000000000ull / hz),
        page_sz_(static_cast<size_t>(std::max<long>(sysconf(_SC_PAGESIZE), 4096))),
        syms_(pid) {
    auto a = clock_attr(hz);
    a.sample_type = PERF_SAMPLE_TID | PERF_SAMPLE_TIME | PERF_SAMPLE_CALLCHAIN;
    a.sample_max_stack = kMaxDepth;
    a.exclude_kernel = 1;
    a.exclude_callchain_kernel = 1;
    a.inherit = 1;
    a.use_clockid = 1;
    a.clockid = CLOCK_MONOTONIC_RAW;
    a.watermark = 1;
    a.wakeup_watermark = static_cast<uint32_t>(page_sz_);
    std::error_code ec;
    for (const auto& t : std::filesystem::directory_iterator("/proc/" + std::to_string(pid) + "/task", ec)) {
      const pid_t tid = std::atoi(t.path().filename().c_str());
      const int fd = perf_open(a, tid, -1);
      if (fd < 0) {
        error = errno;
        if (errno == ESRCH) continue;
        return;
      }
      void* m = mmap(nullptr, (kDataPages + 1) * page_sz_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (m == MAP_FAILED) {
        error = errno;
        ::close(fd);
        return;
      }
      rings_.push_back({fd, static_cast<perf_event_mmap_page*>(m)});
    }
    error = rings_.empty() ? (error ? error : ESRCH) : 0;
  }
  ~PerfSampler() override {
    for (auto& r : rings_) {
      munmap(r.page, (kDataPages + 1) * page_sz_);
      ::close(r.fd);
    }
  }

  void drain(std::string& out, int64_t shift) override {
    bool refreshed = false;
    for (auto& r : rings_) {
      std::atomic_ref<__u64> head_ref(r.page->data_head), tail_ref(r.page->data_tail);
      const uint64_t head = head_ref.load(std::memory_order_acquire);
      uint64_t tail = tail_ref.load(std::memory_order_relaxed);
      if (tail >= head) continue;
      if (!refreshed) {
        syms_.refresh();
        refreshed = true;
      }
      const size_t data_off = r.page->data_offset ? static_cast<size_t>(r.page->data_offset) : page_sz_;
      const size_t data_sz = r.page->data_size ? static_cast<size_t>(r.page->data_size) : kDataPages * page_sz_;
      const char* data = reinterpret_cast<const char*>(r.page) + data_off;
      while (tail < head) {
        perf_event_header h;
        if (head - tail < sizeof(h)) break;
        copy(&h, data, data_sz, tail, sizeof(h));
        if (h.size < sizeof(h) || h.size > head - tail) break;
        if (h.type == PERF_RECORD_SAMPLE && h.size >= offsetof(Record, ips) && h.size <= sizeof(rec_)) {
          copy(&rec_, data, data_sz, tail, h.size);
          const uint64_t room = (h.size - offsetof(Record, ips)) / sizeof(uint64_t);
          append_json(out, rec_.time + static_cast<uint64_t>(shift), period_ns_, rec_.tid, false, rec_.ips,
                      std::min<uint64_t>(rec_.nr, room), syms_);
        }
        tail += h.size;
      }
      tail_ref.store(tail, std::memory_order_release);
    }
  }

 private:
  struct Ring {
    int fd;
    perf_event_mmap_page* page;
  };
  struct Record {
    perf_event_header h;
    uint32_t pid, tid;
    uint64_t time, nr, ips[kMaxDepth * 2];
  } rec_{};
  static void copy(void* dst, const char* data, size_t data_sz, uint64_t at, size_t n) {
    const size_t off = at & (data_sz - 1), first = std::min(n, data_sz - off);
    std::memcpy(dst, data + off, first);
    if (n > first) std::memcpy(static_cast<char*>(dst) + first, data, n - first);
  }
  uint64_t period_ns_;
  size_t page_sz_;
  std::vector<Ring> rings_;
  ProcessSymbols syms_;
};

#ifdef CUPROOF_HAVE_BPF
// #un-tested: needs CAP_BPF and CAP_PERFMON
class BpfSampler final : public HostSampler {
 public:
  BpfSampler(uint32_t pid, uint32_t hz) : syms_(pid), skel_(host_stacks_bpf__open()) {
    if (!skel_) {
      error = errno;
      return;
    }
    skel_->rodata->target_tgid = pid;
    skel_->rodata->sample_period_ns = 1000000000ull / hz;
    if (int rc = host_stacks_bpf__load(skel_); rc) {
      error = -rc;
      return;
    }
    skel_->links.on_switch = bpf_program__attach(skel_->progs.on_switch);
    if (!skel_->links.on_switch) {
      error = errno;
      return;
    }
    auto a = clock_attr(hz);
    for (int cpu = 0; cpu < libbpf_num_possible_cpus(); ++cpu) {
      const int fd = perf_open(a, -1, cpu);
      if (fd < 0 && errno == ENODEV) continue;
      bpf_link* l = fd < 0 ? nullptr : bpf_program__attach_perf_event(skel_->progs.on_sample, fd);
      if (!l) {
        error = errno;
        if (fd >= 0) ::close(fd);
        return;
      }
      links_.push_back(l);
    }
    rb_ = ring_buffer__new(bpf_map__fd(skel_->maps.events), on_event, this, nullptr);
    if (!rb_) error = errno;
  }
  ~BpfSampler() override {
    ring_buffer__free(rb_);
    for (auto* l : links_) bpf_link__destroy(l);
    host_stacks_bpf__destroy(skel_);
  }
  void drain(std::string& out, int64_t shift) override {
    timespec raw{}, mono{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &raw);
    clock_gettime(CLOCK_MONOTONIC, &mono);
    shift_ = shift + (raw.tv_sec - mono.tv_sec) * 1000000000ll + raw.tv_nsec - mono.tv_nsec;
    out_ = &out;
    syms_.refresh();
    ring_buffer__consume(rb_);
  }

 private:
  static int on_event(void* self, void* data, size_t) {
    auto* s = static_cast<BpfSampler*>(self);
    const auto* e = static_cast<const host_stack*>(data);
    static_assert(sizeof(e->ips[0]) == sizeof(uint64_t));
    append_json(*s->out_, e->end_ns - e->dur_ns + static_cast<uint64_t>(s->shift_), e->dur_ns, e->tid, e->off_cpu,
                reinterpret_cast<const uint64_t*>(e->ips), e->bytes > 0 ? static_cast<size_t>(e->bytes) / 8 : 0, s->syms_);
    return 0;
  }
  ProcessSymbols syms_;
  host_stacks_bpf* skel_;
  std::vector<bpf_link*> links_;
  ring_buffer* rb_ = nullptr;
  std::string* out_ = nullptr;
  int64_t shift_ = 0;
};
#endif
}

std::unique_ptr<HostSampler> open_host_sampler(uint32_t pid, uint32_t hz, bool ebpf, int& error) {
  if (!hz) return error = EINVAL, nullptr;
  std::unique_ptr<HostSampler> s;
#ifdef CUPROOF_HAVE_BPF
  if (ebpf) s = std::make_unique<BpfSampler>(pid, hz);
#else
  if (ebpf) return error = ENOTSUP, nullptr;
#endif
  if (!s) s = std::make_unique<PerfSampler>(pid, hz);
  error = s->error;
  return error ? nullptr : std::move(s);
}

}
