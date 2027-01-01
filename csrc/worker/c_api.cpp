#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "ipc/chacha20.h"
#include "ipc/ring.h"
#include "worker/bundle.h"
#include "worker/cplog.h"
#include "worker/demangle.h"
#include "worker/host_sampler.h"

namespace {
struct RingHandle {
  cuproof::SingleWriterRing ring;
  std::string spill_path;
  std::ofstream spill;
  uint64_t spilled_count = 0;
  std::vector<cuproof::EventRecord> buf;

  void append_event(const cuproof::EventRecord& e) {
    buf.push_back(e);
    if (buf.size() >= 4096) flush_buf();
  }

  void flush_buf() {
    if (buf.empty()) return;
    if (spill.is_open()) {
      spill.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(cuproof::EventRecord)));
      spill.flush();
      spilled_count += buf.size();
      buf.clear();
    }
  }
};
}

extern "C" {

void* cuproof_ring_create(const char* name, uint64_t capacity, uint32_t mode) {
  auto r = cuproof::SingleWriterRing::create(
      name, capacity, mode ? cuproof::RingMode::Record : cuproof::RingMode::FlightRecorder);
  if (!r) return nullptr;
  auto* h = new RingHandle{std::move(*r), {}, {}, 0, {}};
  h->buf.reserve(4096);
  return h;
}

void* cuproof_ring_open(const char* name) {
  auto r = cuproof::SingleWriterRing::open(name);
  if (!r) return nullptr;
  auto* h = new RingHandle{std::move(*r), {}, {}, 0, {}};
  h->buf.reserve(4096);
  return h;
}

void cuproof_ring_close(void* handle) {
  auto* h = static_cast<RingHandle*>(handle);
  if (h) {
    if (h->spill.is_open()) h->spill.close();
    if (!h->spill_path.empty()) std::remove(h->spill_path.c_str());
    delete h;
  }
}

int cuproof_ring_unlink(const char* name) { return shm_unlink(name); }

void cuproof_ring_mark_restarted(void* handle) {
  static_cast<RingHandle*>(handle)->ring.header().worker_restarted.fetch_add(1, std::memory_order_relaxed);
}

static void append_json_escaped(std::string& out, std::string_view sv) {
  const char* p = sv.data();
  const char* end = p + sv.size();
  const char* run = p;
  while (p < end) {
    unsigned char c = static_cast<unsigned char>(*p);
    if (__builtin_expect(c == '"' || c == '\\' || c < 0x20, 0)) {
      if (p > run) out.append(run, static_cast<size_t>(p - run));
      if (c == '"' || c == '\\') {
        out.push_back('\\');
        out.push_back(static_cast<char>(c));
      }
      run = ++p;
    } else {
      ++p;
    }
  }
  if (p > run) out.append(run, static_cast<size_t>(p - run));
}

char* cuproof_ring_live_summary_json(void* handle) {
  auto* h = static_cast<RingHandle*>(handle);
  const auto& rh = h->ring.header();
  std::string out;
  out.reserve(4096);
  char buf[1024];
  auto append_buf = [&](int n) {
    if (n > 0) out.append(buf, std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1));
  };
  uint64_t breq = rh.cupti_buffers_requested.load(std::memory_order_acquire);
  uint64_t bcomp = rh.cupti_buffers_completed.load(std::memory_order_acquire);
  uint64_t bmiss = breq > bcomp ? (breq - bcomp) : 0;
  float ep = cuproof::effective_pct(rh);
  double eff_pct = std::isfinite(ep) ? static_cast<double>(ep) : 100.0;
  uint64_t rhead = rh.head.load(std::memory_order_acquire);
  uint64_t rtail = rh.tail.load(std::memory_order_acquire);
  uint64_t rused = rhead > rtail ? std::min<uint64_t>(rhead - rtail, rh.capacity) : 0;
  double rfill = rh.capacity ? (100.0 * static_cast<double>(rused) / static_cast<double>(rh.capacity)) : 0.0;
  int n = std::snprintf(
      buf, sizeof(buf),
      "{\"mode\":%u,\"cupti_status\":%u,\"multi_process_skipped\":%u,\"unclean_exit\":%u,"
      "\"worker_restarted\":%u,\"sample_pct\":%u,\"capture_status\":%u,\"rank\":%d,"
      "\"hist_overflow_count\":%u,\"name_overflow_count\":%u,\"dropped_events\":%llu,"
      "\"overwritten_events\":%llu,\"cupti_dropped\":%llu,\"cupti_missing_buffers\":%llu,"
      "\"dropped_triggers\":%llu,\"event_count\":%llu,\"effective_sample_pct\":%.2f,\"budget_throttled_ms\":%u,"
      "\"collector\":{\"ring_capacity\":%llu,\"ring_fill_pct\":%.1f,\"cupti_cpu_ms\":%.2f,\"cupti_buffers_req\":%llu,"
      "\"cupti_buffers_comp\":%llu,\"active_device_mask\":%llu,\"clock_offset_ns\":%lld},\"env\":{\"gpu_name\":\"",
      rh.mode, rh.cupti_status.load(std::memory_order_acquire),
      rh.multi_process_skipped.load(std::memory_order_relaxed), h->ring.is_closed() ? 0u : 1u,
      rh.worker_restarted.load(std::memory_order_relaxed), rh.sample_pct ? rh.sample_pct : 100u,
      rh.capture_status.load(std::memory_order_acquire), rh.rank,
      rh.hists.overflow_count.load(std::memory_order_relaxed),
      rh.names.overflow_count.load(std::memory_order_relaxed),
      static_cast<unsigned long long>(h->ring.dropped()),
      static_cast<unsigned long long>(h->ring.overwritten()),
      static_cast<unsigned long long>(rh.cupti_dropped.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(bmiss),
      static_cast<unsigned long long>(rh.triggers.dropped.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(rhead),
      eff_pct, rh.budget_throttled_ms.load(std::memory_order_relaxed),
      static_cast<unsigned long long>(rh.capacity), rfill,
      static_cast<double>(rh.cupti_cpu_ns.load(std::memory_order_relaxed)) / 1e6,
      static_cast<unsigned long long>(breq), static_cast<unsigned long long>(bcomp),
      static_cast<unsigned long long>(rh.active_device_mask.load(std::memory_order_relaxed)),
      static_cast<long long>(rh.cupti_minus_raw_ns.load(std::memory_order_relaxed)));
  append_buf(n);
  auto env = cuproof::read_env_snapshot(const_cast<cuproof::EnvSnapshot&>(rh.env));
  append_json_escaped(out, env.gpu_name);
  out += "\",\"driver_version\":\"";
  append_json_escaped(out, env.driver_version);
  uint32_t sm_mean = env.sm_clock_samples ? static_cast<uint32_t>(env.sm_clock_sum_mhz / env.sm_clock_samples) : env.sm_clock_mhz;
  uint32_t mem_mean = env.mem_clock_samples ? static_cast<uint32_t>(env.mem_clock_sum_mhz / env.mem_clock_samples) : env.mem_clock_mhz;
  n = std::snprintf(
      buf, sizeof(buf),
      "\",\"cuda_version\":%u,\"device_count\":%u,\"sm_clock_mhz\":%u,\"sm_clock_mean_mhz\":%u,"
      "\"mem_clock_mhz\":%u,\"mem_clock_mean_mhz\":%u,\"temp_c\":%u,\"power_mw\":%u,"
      "\"pcie_gen\":%u,\"pcie_width\":%u,\"ecc_errors\":%llu,"
      "\"throttle_reasons\":%llu},\"alloc\":{\"alloc_count\":%llu,\"free_count\":%llu,"
      "\"current_bytes\":%llu,\"peak_bytes\":%llu,\"steady_allocs\":%llu},\"procs\":[{\"pid\":%u,\"ppid\":%u}],\"kernels\":{",
      env.cuda_version, env.device_count, env.sm_clock_mhz, sm_mean,
      env.mem_clock_mhz, mem_mean, env.temp_c, env.power_mw,
      env.pcie_gen, env.pcie_width,
      static_cast<unsigned long long>(env.ecc_errors),
      static_cast<unsigned long long>(env.throttle_reasons),
      static_cast<unsigned long long>(rh.alloc_stats.alloc_count),
      static_cast<unsigned long long>(rh.alloc_stats.free_count),
      static_cast<unsigned long long>(rh.alloc_stats.current_bytes),
      static_cast<unsigned long long>(rh.alloc_stats.peak_bytes),
      static_cast<unsigned long long>(rh.alloc_stats.steady_allocs),
      rh.producer_pid.load(std::memory_order_acquire), rh.producer_ppid);
  append_buf(n);
  uint32_t nnames = rh.names.count.load(std::memory_order_acquire);
  uint32_t hused = rh.hists.used.load(std::memory_order_acquire);
  if (hused > cuproof::HistTable::kMaxTracked) hused = cuproof::HistTable::kMaxTracked;
  auto app_u64 = [](std::string& s, uint64_t v) {
    char b[24];
    auto [p, _] = std::to_chars(b, b + sizeof(b), v);
    s.append(b, static_cast<size_t>(p - b));
  };
  bool first = true;
  for (uint32_t slot = 0; slot < hused; ++slot) {
    uint32_t id = rh.hists.name_ids[slot];
    const cuproof::KernelHist* kh = rh.hists.get_slot(slot);
    if (!id || id > nnames || !kh || kh->count == 0) continue;
    if (!first) out.push_back(',');
    first = false;
    uint32_t p50 = 0, p95 = 0, p99 = 0;
    kh->percentiles_50_95_99(p50, p95, p99);
    out.push_back('"');
    append_json_escaped(out, rh.names.get(id));
    out.append("\":{\"count\":", 11); app_u64(out, kh->count);
    out.append(",\"sum_ns\":", 10); app_u64(out, kh->sum_ns);
    out.append(",\"min_ns\":", 10); app_u64(out, kh->min_ns);
    out.append(",\"max_ns\":", 10); app_u64(out, kh->max_ns);
    out.append(",\"p50_ns\":", 10); app_u64(out, p50);
    out.append(",\"p95_ns\":", 10); app_u64(out, p95);
    out.append(",\"p99_ns\":", 10); app_u64(out, p99);
    cuproof::append_kernel_names(out, rh.names.get(id));
    cuproof::append_kernel_extra(out, *kh, &rh.hists.metas[slot]);
    out.push_back('}');
  }
  out += "}}";
  char* res = static_cast<char*>(std::malloc(out.size() + 1));
  if (res) std::memcpy(res, out.c_str(), out.size() + 1);
  return res;
}

int cuproof_package_raw_capture(const char* raw_path, const char* out_bundle, const char* key,
                                int redact) {
  std::ifstream f(raw_path, std::ios::binary | std::ios::ate);
  if (!f) return -1;
  std::streamoff sz = f.tellg();
  if (sz <= 0 || sz > (2ll << 30)) return -1;
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  f.read(reinterpret_cast<char*>(raw.data()), sz);
  if (!f) return -1;

  size_t off = 0, end = raw.size();
  if (raw.size() >= 32 && std::memcmp(raw.data(), "CPX2", 4) == 0) {
    uint8_t dk[32], otk[32], tag[16];
    if (!cuproof::ChaCha20::parse_key(std::getenv("CUPROOF_RAW_KEY"), dk)) return -1;
    cuproof::ChaCha20 cipher;
    cipher.init(dk, raw.data() + 4);
    cipher.poly1305_key(otk);
    cuproof::Poly1305 mac;
    mac.init(otk);
    size_t ct_len = raw.size() - 32;
    mac.update(raw.data() + 16, ct_len);
    mac.finish_aead(ct_len, tag);
    for (volatile uint8_t* p = dk; p < dk + 32; ++p) *p = 0;
    for (volatile uint8_t* p = otk; p < otk + 32; ++p) *p = 0;
    if (!cuproof::Poly1305::eq16(tag, raw.data() + 16 + ct_len)) return -1;
    cipher.xor_bytes(raw.data() + 16, raw.data() + 16, ct_len);
    off = 16;
    end = 16 + ct_len;
  } else if (raw.size() >= 16 && std::memcmp(raw.data(), "CPX1", 4) == 0) {
    return -1;
  }
  auto rd = [&](void* dst, size_t n) -> bool {
    if (n > end - off) return false;
    if (n) std::memcpy(dst, raw.data() + off, n);
    off += n;
    return true;
  };
  auto rd_str = [&](std::string& dst, size_t n) -> bool {
    if (n > end - off) return false;
    dst.assign(reinterpret_cast<const char*>(raw.data() + off), n);
    off += n;
    return true;
  };
  auto rd_vec = [&](std::vector<uint8_t>& dst, size_t n) -> bool {
    if (n > end - off) return false;
    dst.assign(raw.data() + off, raw.data() + off + n);
    off += n;
    return true;
  };

  cuproof::CapturedLaunch launch;
  uint32_t klen = 0, nbufs = 0, nparams = 0, nrelocs = 0;
  uint64_t plen = 0;
  uint8_t extra_flag = 0;
  if (!rd(launch.grid, sizeof(launch.grid)) || !rd(launch.block, sizeof(launch.block)) ||
      !rd(launch.cluster, sizeof(launch.cluster)) ||
      !rd(&launch.smem_bytes, sizeof(launch.smem_bytes)) || !rd(&extra_flag, sizeof(extra_flag)) ||
      !rd(&klen, sizeof(klen)) || klen > 4096)
    return -1;
  launch.is_extra_params = (extra_flag & 1) != 0;
  launch.is_cooperative = (extra_flag & 2) != 0;
  launch.is_graph = (extra_flag & 4) != 0;
  if (!rd_str(launch.kernel_name, klen) || !rd(&plen, sizeof(plen)) || plen > (1ull << 28))
    return -1;
  if (!rd_str(launch.ptx_or_cubin, plen) || !rd(&nbufs, sizeof(nbufs)) || nbufs > 1024)
    return -1;
  launch.buffers.reserve(nbufs);
  for (uint32_t i = 0; i < nbufs; ++i) {
    cuproof::CapturedBuffer cb;
    uint64_t dlen = 0, rlen = 0;
    if (!rd(&dlen, 8) || dlen > (1ull << 30) || !rd_vec(cb.data, dlen)) return -1;
    if (!rd(&rlen, 8) || rlen > (1ull << 30) || !rd_vec(cb.ref_data, rlen)) return -1;
    launch.buffers.push_back(std::move(cb));
  }
  if (!rd(&nparams, sizeof(nparams)) || nparams > 1024) return -1;
  launch.params.reserve(nparams);
  for (uint32_t i = 0; i < nparams; ++i) {
    uint64_t psz = 0;
    if (!rd(&psz, 8) || psz > (1ull << 20)) return -1;
    std::vector<uint8_t> pb;
    if (!rd_vec(pb, psz)) return -1;
    launch.params.push_back(std::move(pb));
  }
  if (!rd(&nrelocs, sizeof(nrelocs)) || nrelocs > 1024 ||
      nrelocs * sizeof(cuproof::ParamReloc) > end - off)
    return -1;
  launch.relocs.resize(nrelocs);
  if (!rd(launch.relocs.data(), nrelocs * sizeof(cuproof::ParamReloc))) return -1;
  if (end - off >= sizeof(uint32_t)) {
    uint32_t nattrs = 0;
    if (!rd(&nattrs, sizeof(nattrs)) || nattrs > 64 ||
        nattrs * sizeof(cuproof::LaunchAttr) > end - off)
      return -1;
    launch.launch_attrs.resize(nattrs);
    if (nattrs && !rd(launch.launch_attrs.data(), nattrs * sizeof(cuproof::LaunchAttr))) return -1;
  }
  if (end - off >= sizeof(uint32_t)) {
    uint32_t ntm = 0;
    if (!rd(&ntm, sizeof(ntm)) || ntm > 1024 ||
        ntm * sizeof(cuproof::TensorMapReloc) > end - off)
      return -1;
    launch.tensor_map_relocs.resize(ntm);
    if (ntm && !rd(launch.tensor_map_relocs.data(), ntm * sizeof(cuproof::TensorMapReloc)))
      return -1;
  }
  if (end - off >= sizeof(uint32_t)) {
    uint32_t nglobals = 0;
    if (!rd(&nglobals, sizeof(nglobals)) || nglobals > 1024) return -1;
    launch.globals.reserve(nglobals);
    for (uint32_t i = 0; i < nglobals; ++i) {
      cuproof::CapturedGlobal cg;
      uint32_t gnlen = 0;
      uint64_t gdlen = 0;
      if (!rd(&gnlen, sizeof(gnlen)) || gnlen > 4096 || !rd_str(cg.name, gnlen)) return -1;
      if (!rd(&gdlen, sizeof(gdlen)) || gdlen > (1ull << 28) || !rd_vec(cg.data, gdlen)) return -1;
      launch.globals.push_back(std::move(cg));
    }
  }
  if (end - off >= sizeof(uint32_t)) {
    uint32_t ngnodes = 0;
    if (!rd(&ngnodes, sizeof(ngnodes)) || ngnodes > 1024) return -1;
    launch.graph_nodes.reserve(ngnodes);
    for (uint32_t i = 0; i < ngnodes; ++i) {
      cuproof::GraphKernelNode gn;
      uint32_t nklen = 0, nnp = 0, nnr = 0, nntm = 0;
      uint64_t nplen = 0;
      uint8_t nex = 0;
      if (!rd(&nklen, sizeof(nklen)) || nklen > 4096 || !rd_str(gn.kernel_name, nklen)) return -1;
      if (!rd(&nplen, sizeof(nplen)) || nplen > (1ull << 28) || !rd_str(gn.ptx_or_cubin, nplen))
        return -1;
      if (!rd(gn.grid, sizeof(gn.grid)) || !rd(gn.block, sizeof(gn.block)) ||
          !rd(&gn.smem_bytes, sizeof(gn.smem_bytes)) || !rd(&nex, sizeof(nex)) ||
          !rd(&nnp, sizeof(nnp)) || nnp > 1024)
        return -1;
      gn.is_extra_params = nex != 0;
      gn.params.reserve(nnp);
      for (uint32_t pi = 0; pi < nnp; ++pi) {
        uint64_t psz = 0;
        if (!rd(&psz, 8) || psz > (1ull << 20)) return -1;
        std::vector<uint8_t> pb;
        if (!rd_vec(pb, psz)) return -1;
        gn.params.push_back(std::move(pb));
      }
      if (!rd(&nnr, sizeof(nnr)) || nnr > 1024 || nnr * sizeof(cuproof::ParamReloc) > end - off)
        return -1;
      gn.relocs.resize(nnr);
      if (nnr && !rd(gn.relocs.data(), nnr * sizeof(cuproof::ParamReloc))) return -1;
      if (!rd(&nntm, sizeof(nntm)) || nntm > 1024 ||
          nntm * sizeof(cuproof::TensorMapReloc) > end - off)
        return -1;
      gn.tensor_map_relocs.resize(nntm);
      if (nntm && !rd(gn.tensor_map_relocs.data(), nntm * sizeof(cuproof::TensorMapReloc)))
        return -1;
      uint32_t nnla = 0;
      if (!rd(&nnla, sizeof(nnla)) || nnla > 64 || nnla * sizeof(cuproof::LaunchAttr) > end - off)
        return -1;
      gn.launch_attrs.resize(nnla);
      if (nnla && !rd(gn.launch_attrs.data(), nnla * sizeof(cuproof::LaunchAttr))) return -1;
      launch.graph_nodes.push_back(std::move(gn));
    }
    uint32_t ngedges = 0;
    if (!rd(&ngedges, sizeof(ngedges)) || ngedges > 8192 ||
        ngedges * sizeof(cuproof::GraphEdge) > end - off)
      return -1;
    launch.graph_edges.resize(ngedges);
    if (ngedges && !rd(launch.graph_edges.data(), ngedges * sizeof(cuproof::GraphEdge))) return -1;
  }
  if (end - off >= 8) {
    uint32_t name_len = 0, nptx = 0;
    if (!rd(&launch.live_duration_ns, 8) || !rd(&launch.sm_arch, 4) || !rd(&name_len, 4) ||
        name_len > 256 || !rd_str(launch.gpu_name, name_len) || !rd(&nptx, 4) || nptx > 1024)
      return -1;
    for (uint32_t i = 0; i < nptx; ++i) {
      uint64_t n = 0;
      if (!rd(&n, 8) || n > end - off) return -1;
      launch.ptx_images.emplace_back();
      if (!rd_str(launch.ptx_images.back(), n)) return -1;
    }
  }
  std::vector<uint8_t>().swap(raw);
  cuproof::BundleOptions opts{key ? key : "", redact != 0};
  return cuproof::write_bundle(out_bundle, launch, opts) ? 0 : -1;
}

int cuproof_ring_set_spill(void* handle, const char* spill_path) {
  auto* h = static_cast<RingHandle*>(handle);
  bool append = h->ring.header().worker_restarted.load(std::memory_order_relaxed) > 0;
  int fd = ::open(spill_path, O_CREAT | (append ? O_RDWR : (O_TRUNC | O_WRONLY)), 0600);
  if (fd < 0) return -1;
  uint64_t existing_recs = 0;
  if (append) {
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
      uint64_t aligned = (static_cast<uint64_t>(st.st_size) / sizeof(cuproof::EventRecord)) *
                         sizeof(cuproof::EventRecord);
      if (aligned != static_cast<uint64_t>(st.st_size)) {
        if (::ftruncate(fd, static_cast<off_t>(aligned)) != 0) {}
      }
      existing_recs = aligned / sizeof(cuproof::EventRecord);
    }
    uint64_t ring_tail = h->ring.header().tail.load(std::memory_order_acquire);
    uint64_t prev_dropped = h->ring.header().dropped.load(std::memory_order_relaxed);
    if (ring_tail > existing_recs + prev_dropped) {
      h->ring.header().dropped.store(ring_tail - existing_recs, std::memory_order_relaxed);
    }
  }
  ::close(fd);
  h->spill_path = spill_path;
  h->spilled_count = existing_recs;
  h->spill.open(h->spill_path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
  return h->spill ? 0 : -1;
}

int cuproof_ring_stage_predicate(void* handle, uint32_t idx, uint32_t rule_id, uint8_t op,
                                 uint8_t metric, uint64_t threshold_ns, double ratio,
                                 const char* name_glob) {
  auto* h = static_cast<RingHandle*>(handle);
  auto& pt = h->ring.predicates();
  if (idx >= cuproof::PredicateTable::kMaxRules) return -1;
  auto& p = pt.rules[idx];
  p.rule_id = rule_id;
  p.op = static_cast<cuproof::PredOp>(op);
  p.metric = static_cast<cuproof::PredMetric>(metric);
  p.threshold_ns = threshold_ns;
  p.ratio = ratio;
  const char* pat = name_glob ? name_glob : "*";
  size_t n = std::strlen(pat);
  if (n >= sizeof(p.name_glob)) n = sizeof(p.name_glob) - 1;
  std::memcpy(p.name_glob, pat, n);
  p.name_glob[n] = '\0';
  return 0;
}

void cuproof_ring_publish_predicates(void* handle, uint32_t count, uint32_t warmup_steps) {
  auto& pt = static_cast<RingHandle*>(handle)->ring.predicates();
  pt.warmup_steps = warmup_steps;
  pt.count.store(count, std::memory_order_release);
}

uint64_t cuproof_ring_drain_record(void* handle, uint64_t max_events) {
  auto* h = static_cast<RingHandle*>(handle);
  uint64_t total = 0;
  while (total < max_events) {
    size_t old_sz = h->buf.size();
    uint64_t room = 4096 > old_sz ? (4096 - old_sz) : 4096;
    uint64_t want = max_events - total;
    if (want > room) want = room;
    h->buf.resize(old_sz + want);
    uint64_t got = h->ring.pop_batch(h->buf.data() + old_sz, want);
    h->buf.resize(old_sz + got);
    total += got;
    if (h->buf.size() >= 4096) h->flush_buf();
    if (got < want) break;
  }
  if (h->spill.is_open() && !h->buf.empty()) h->flush_buf();
  return total;
}

uint64_t cuproof_ring_flush_window(void* handle, uint64_t last_n) {
  auto* h = static_cast<RingHandle*>(handle);
  h->ring.seek_to_window(last_n);
  uint64_t n = 0;
  for (;;) {
    size_t old_sz = h->buf.size();
    h->buf.resize(old_sz + 4096);
    uint64_t got = h->ring.pop_batch(h->buf.data() + old_sz, 4096);
    h->buf.resize(old_sz + got);
    n += got;
    if (h->spill.is_open() && h->buf.size() >= 4096) h->flush_buf();
    if (got < 4096) break;
  }
  if (last_n > 0 && h->buf.size() > last_n) {
    size_t drop = h->buf.size() - static_cast<size_t>(last_n);
    h->buf.erase(h->buf.begin(), h->buf.begin() + static_cast<std::ptrdiff_t>(drop));
  }
  return n;
}

uint32_t cuproof_ring_peek_telemetry(void* handle, uint64_t* cursor, uint64_t* lost, cuproof::EventRecord* out,
                                     uint32_t max_n) {
  auto& ring = static_cast<RingHandle*>(handle)->ring;
  uint32_t kept = 0;
  while (kept < max_n) {
    const uint64_t before = *cursor;
    const uint64_t got = ring.peek(*cursor, *lost, out + kept, max_n - kept);
    if (*cursor == before) break;
    kept = static_cast<uint32_t>(std::remove_if(out + kept, out + kept + got,
                                                [](const auto& e) { return e.kind < cuproof::EventKind::Telemetry; }) -
                                 out);
  }
  return kept;
}

uint64_t cuproof_ring_head(void* handle) {
  return static_cast<RingHandle*>(handle)->ring.header().head.load(std::memory_order_acquire);
}

uint32_t cuproof_ring_name(void* handle, uint32_t id, char* buf, uint32_t len) {
  const std::string_view sv = static_cast<RingHandle*>(handle)->ring.names().get(id);
  const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(sv.size()), len);
  std::memcpy(buf, sv.data(), n);
  return n;
}

int cuproof_ring_pop_trigger(void* handle, cuproof::TriggerToken* out, char* name_buf,
                             uint32_t name_buf_len) {
  auto* h = static_cast<RingHandle*>(handle);
  if (!h->ring.triggers().pop(*out)) return 0;
  if (name_buf && name_buf_len > 0) {
    std::string_view sv = h->ring.names().get(out->name_id);
    size_t n = sv.size() < name_buf_len - 1 ? sv.size() : name_buf_len - 1;
    std::memcpy(name_buf, sv.data(), n);
    name_buf[n] = '\0';
  }
  return 1;
}

int cuproof_ring_is_closed(void* handle) {
  return static_cast<RingHandle*>(handle)->ring.is_closed() ? 1 : 0;
}

int cuproof_ring_take_capture_ready(void* handle) {
  return static_cast<RingHandle*>(handle)
             ->ring.header()
             .capture_ready.exchange(0, std::memory_order_acq_rel)
             ? 1
             : 0;
}

uint32_t cuproof_ring_capture_status(void* handle) {
  return static_cast<RingHandle*>(handle)
      ->ring.header()
      .capture_status.load(std::memory_order_acquire);
}

int cuproof_ring_arm_capture(void* handle, const char* name_glob, uint32_t timeout_launches,
                             uint64_t min_duration_ns, uint64_t max_bytes, const char* raw_path) {
  auto& rh = static_cast<RingHandle*>(handle)->ring.header();
  auto& cmd = rh.capture_cmd;
  cmd.timeout_launches = timeout_launches ? timeout_launches : 100000;
  cmd.min_duration_ns = min_duration_ns;
  cmd.max_bytes = max_bytes ? max_bytes : (256ull << 20);
  const char* g = name_glob ? name_glob : "*";
  size_t gn = std::strlen(g);
  if (gn >= sizeof(cmd.name_glob)) gn = sizeof(cmd.name_glob) - 1;
  std::memcpy(cmd.name_glob, g, gn);
  cmd.name_glob[gn] = '\0';
  const char* rp = raw_path ? raw_path : "";
  size_t rn = std::strlen(rp);
  if (rn >= sizeof(cmd.raw_path)) rn = sizeof(cmd.raw_path) - 1;
  std::memcpy(cmd.raw_path, rp, rn);
  cmd.raw_path[rn] = '\0';
  rh.capture_ready.store(0, std::memory_order_relaxed);
  rh.capture_status.store(1, std::memory_order_release);
  cmd.seq.fetch_add(1, std::memory_order_release);
  return 0;
}

int cuproof_ring_write_cplog(void* handle, const char* path, uint64_t window_if_flight) {
  auto* h = static_cast<RingHandle*>(handle);
  if (h->ring.header().mode == static_cast<uint32_t>(cuproof::RingMode::FlightRecorder) &&
      window_if_flight > 0) {
    cuproof_ring_flush_window(handle, window_if_flight);
  }
  if (h->spill.is_open()) {
    h->flush_buf();
    h->spill.close();
    bool ok = cuproof::write_cplog_from_spill(path, h->ring, h->spill_path, h->spilled_count);
    std::remove(h->spill_path.c_str());
    h->spill_path.clear();
    return ok ? 0 : -1;
  }
  return cuproof::write_cplog(path, h->ring, h->buf) ? 0 : -1;
}

int cuproof_ring_snapshot_cplog(void* handle, const char* path, uint64_t window_if_flight) {
  auto* h = static_cast<RingHandle*>(handle);
  if (h->ring.header().mode == static_cast<uint32_t>(cuproof::RingMode::FlightRecorder) &&
      window_if_flight > 0) {
    cuproof_ring_flush_window(handle, window_if_flight);
  }
  if (h->spill.is_open()) {
    h->flush_buf();
    h->spill.flush();
    return cuproof::write_cplog_from_spill(path, h->ring, h->spill_path, h->spilled_count) ? 0 : -1;
  }
  return cuproof::write_cplog(path, h->ring, h->buf) ? 0 : -1;
}

int cuproof_merge_cplogs(const char** paths, int count, const char* out_path) {
  if (!paths || count <= 0 || !out_path) return -1;
  std::vector<std::string> v;
  v.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i)
    if (paths[i]) v.emplace_back(paths[i]);
  return cuproof::merge_cplogs(v, out_path) ? 0 : -1;
}

char* cuproof_cplog_summary_json(const char* path) {
  try {
    cuproof::CplogData data;
    if (!cuproof::read_cplog_meta(path, data)) return nullptr;
    std::string js = cuproof::cplog_summary_json(data);
    char* out = static_cast<char*>(std::malloc(js.size() + 1));
    if (out) std::memcpy(out, js.c_str(), js.size() + 1);
    return out;
  } catch (...) {
    return nullptr;
  }
}

int cuproof_cplog_export_perfetto(const char* cplog_path, const char* out_path) {
  try {
    return cuproof::export_perfetto_json_file(cplog_path, out_path) ? 0 : -1;
  } catch (...) {
    return -1;
  }
}

struct RawJsonBuf {
  char* data = nullptr;
  size_t len = 0;
  size_t cap = 0;
  ~RawJsonBuf() { std::free(data); }
  bool reserve(size_t want) {
    if (want <= cap) return true;
    size_t ncap = cap ? cap : want;
    while (ncap < want) ncap += ncap / 2 + 4096;
    char* p = static_cast<char*>(std::realloc(data, ncap));
    if (!p) return false;
    data = p;
    cap = ncap;
    return true;
  }
  inline void append_unchecked(const char* s, size_t n) {
    std::memcpy(data + len, s, n);
    len += n;
  }
  inline void append_sv_unchecked(std::string_view sv) {
    if (!sv.empty()) {
      std::memcpy(data + len, sv.data(), sv.size());
      len += sv.size();
    }
  }
  inline void append_u64_unchecked(uint64_t v) {
    auto [p, _] = std::to_chars(data + len, data + cap, v);
    len = static_cast<size_t>(p - data);
  }
  char* release() {
    if (!reserve(len + 1)) return nullptr;
    data[len] = '\0';
    char* r = data;
    data = nullptr;
    len = cap = 0;
    return r;
  }
};

char* cuproof_cplog_events_json(const char* path) {
  try {
    cuproof::CplogEventCursor cur;
    if (!cur.open(path)) return nullptr;
    const auto& data = cur.meta;
    std::vector<std::string> esc;
    esc.reserve(data.names.size());
    for (const auto& nm : data.names) {
      std::string s;
      s.reserve(nm.size() + 2);
      append_json_escaped(s, nm);
      esc.push_back(std::move(s));
    }
    std::unordered_map<uint32_t, uint32_t> ppid_map;
    if (data.procs.size() > 1) {
      ppid_map.reserve(data.procs.size());
      for (const auto& pe : data.procs) ppid_map[pe.pid] = pe.ppid;
    }
    uint32_t single_pid = data.procs.size() == 1 ? data.procs[0].pid : 0;
    uint32_t single_ppid = data.procs.size() == 1 ? data.procs[0].ppid : 0;
    uint32_t last_pid = 0, last_ppid = 0;
    uint64_t nev = data.header.event_count;
    if (nev > (std::numeric_limits<size_t>::max() - 16) / 288) return nullptr;
    RawJsonBuf out;
    if (!out.reserve(std::min<size_t>(static_cast<size_t>(nev) * 288 + 16, 64u << 20))) return nullptr;
    auto put_str = [](char*& p, const char* s, size_t n) {
      std::memcpy(p, s, n);
      p += n;
    };
    auto put_u64 = [](char*& p, uint64_t v) {
      p = std::to_chars(p, p + 24, v).ptr;
    };
    out.append_unchecked("[", 1);
    std::vector<cuproof::EventRecord> batch(16384);
    uint64_t seen = 0;
    bool first = true;
    while (seen < nev) {
      size_t want = (nev - seen) < 16384 ? static_cast<size_t>(nev - seen) : 16384;
      size_t got = cur.next_batch(batch.data(), want);
      if (got == 0) return nullptr;
      seen += got;
      for (size_t i = 0; i < got; ++i) {
        const auto& e = batch[i];
        uint32_t ppid = 0;
        if (e.pid) {
          if (e.pid == last_pid) {
            ppid = last_ppid;
          } else if (e.pid == single_pid) {
            ppid = single_ppid;
            last_pid = e.pid;
            last_ppid = ppid;
          } else if (!ppid_map.empty()) {
            auto it = ppid_map.find(e.pid);
            ppid = it != ppid_map.end() ? it->second : 0;
            last_pid = e.pid;
            last_ppid = ppid;
          }
        }
        std::string_view kn = (e.name_id > 0 && e.name_id <= esc.size())
                                  ? std::string_view(esc[e.name_id - 1])
                                  : std::string_view("unknown");
        std::string_view ly = (e.node_id > 0 && e.node_id <= esc.size())
                                  ? std::string_view(esc[e.node_id - 1])
                                  : std::string_view("");
        std::string_view cm = (e.graph_id == 0 && e.graph_node_id > 0 && e.graph_node_id <= esc.size())
                                  ? std::string_view(esc[e.graph_node_id - 1])
                                  : std::string_view("");
        if (!out.reserve(out.len + 420 + kn.size() + ly.size() + cm.size())) return nullptr;
        char* p = out.data + out.len;
        if (!first) *p++ = ',';
        first = false;
        put_str(p, "{\"event_id\":", 12); put_u64(p, e.event_id);
        put_str(p, ",\"timestamp_ns\":", 16); put_u64(p, e.timestamp_ns);
        put_str(p, ",\"correlation_id\":", 18); put_u64(p, e.correlation_id);
        put_str(p, ",\"duration_ns\":", 15); put_u64(p, e.duration_ns);
        put_str(p, ",\"step\":", 8); put_u64(p, e.payload_index);
        put_str(p, ",\"stream_id\":", 13); put_u64(p, e.stream_id);
        put_str(p, ",\"device_id\":", 13); put_u64(p, e.device_id);
        put_str(p, ",\"pid\":", 7); put_u64(p, e.pid);
        put_str(p, ",\"ppid\":", 8); put_u64(p, ppid);
        put_str(p, ",\"flags\":", 9); put_u64(p, e.flags);
        put_str(p, ",\"graph_id\":", 12); put_u64(p, e.graph_id);
        put_str(p, ",\"graph_node_id\":", 17); put_u64(p, e.graph_id ? e.graph_node_id : 0);
        put_str(p, ",\"kind\":", 8); put_u64(p, static_cast<uint16_t>(e.kind));
        put_str(p, ",\"kernel\":\"", 11); if (!kn.empty()) put_str(p, kn.data(), kn.size());
        put_str(p, "\",\"layer\":\"", 11); if (!ly.empty()) put_str(p, ly.data(), ly.size());
        put_str(p, "\",\"comm_id\":\"", 13); if (!cm.empty()) put_str(p, cm.data(), cm.size());
        put_str(p, "\"}", 2);
        out.len = static_cast<size_t>(p - out.data);
      }
    }
    if (!out.reserve(out.len + 2)) return nullptr;
    out.append_unchecked("]", 1);
    return out.release();
  } catch (...) {
    return nullptr;
  }
}

int64_t cuproof_ring_clock_shift(void* handle) {
  return static_cast<RingHandle*>(handle)->ring.header().cupti_minus_raw_ns.load(std::memory_order_acquire);
}

void* cuproof_host_sampler_open(uint32_t pid, uint32_t hz, int ebpf, int* error) {
  return cuproof::open_host_sampler(pid, hz, ebpf != 0, *error).release();
}

char* cuproof_host_sampler_drain(void* sampler, int64_t clock_shift_ns) {
  std::string out;
  out.reserve(4096);
  out.push_back('[');
  static_cast<cuproof::HostSampler*>(sampler)->drain(out, clock_shift_ns);
  out.push_back(']');
  char* res = static_cast<char*>(std::malloc(out.size() + 1));
  if (res) std::memcpy(res, out.data(), out.size() + 1);
  return res;
}

void cuproof_host_sampler_close(void* sampler) { delete static_cast<cuproof::HostSampler*>(sampler); }

void cuproof_free_str(char* p) { std::free(p); }

const char* cuproof_display_name(const char* symbol) { return cuproof::symbol_name(symbol).display.c_str(); }

uint8_t* cuproof_bundle_binary(const char* path, const char* key, size_t* size) {
  try {
    cuproof::CapturedLaunch launch;
    uint32_t flags = 0;
    if (!cuproof::read_bundle(path, launch, flags, key ? key : "")) return nullptr;
    auto* out = static_cast<uint8_t*>(std::malloc(launch.ptx_or_cubin.size() + 1));
    if (!out) return nullptr;
    std::memcpy(out, launch.ptx_or_cubin.data(), launch.ptx_or_cubin.size());
    *size = launch.ptx_or_cubin.size();
    return out;
  } catch (...) {
    return nullptr;
  }
}

struct CplogStreamHandle {
  cuproof::CplogEventCursor cur;
  std::unordered_map<uint32_t, uint32_t> ppid_map;
  uint32_t single_pid = 0, single_ppid = 0, last_pid = 0, last_ppid = 0;
  std::vector<cuproof::EventRecord> ev_buf;
};

void* cuproof_cplog_stream_open(const char* path, uint8_t** names_buf, size_t* names_size,
                                uint64_t* total_events) {
  try {
    auto* sh = new CplogStreamHandle();
    if (!sh->cur.open(path)) {
      delete sh;
      return nullptr;
    }
    const auto& data = sh->cur.meta;
    if (data.procs.size() > 1) {
      sh->ppid_map.reserve(data.procs.size());
      for (const auto& pe : data.procs) sh->ppid_map[pe.pid] = pe.ppid;
    } else if (data.procs.size() == 1) {
      sh->single_pid = data.procs[0].pid;
      sh->single_ppid = data.procs[0].ppid;
    }
    size_t nb = 4;
    for (const auto& nm : data.names) nb += 4 + nm.size();
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(nb));
    if (!buf) {
      delete sh;
      return nullptr;
    }
    uint8_t* p = buf;
    uint32_t nnames = static_cast<uint32_t>(data.names.size());
    std::memcpy(p, &nnames, 4);
    p += 4;
    for (const auto& nm : data.names) {
      uint32_t len = static_cast<uint32_t>(nm.size());
      std::memcpy(p, &len, 4);
      p += 4;
      if (len) {
        std::memcpy(p, nm.data(), len);
        p += len;
      }
    }
    if (names_buf) *names_buf = buf;
    else std::free(buf);
    if (names_size) *names_size = nb;
    if (total_events) *total_events = data.header.event_count;
    return sh;
  } catch (...) {
    return nullptr;
  }
}

size_t cuproof_cplog_stream_next(void* handle, uint8_t* out_buf, size_t max_records) {
  auto* sh = static_cast<CplogStreamHandle*>(handle);
  if (!sh || !out_buf || !max_records) return 0;
  sh->ev_buf.resize(max_records);
  size_t got = sh->cur.next_batch(sh->ev_buf.data(), max_records);
  uint32_t nnames = static_cast<uint32_t>(sh->cur.meta.names.size());
  uint8_t* p = out_buf;
  for (size_t i = 0; i < got; ++i) {
    const auto& e = sh->ev_buf[i];
    uint32_t ppid = 0;
    if (e.pid) {
      if (e.pid == sh->last_pid) {
        ppid = sh->last_ppid;
      } else if (e.pid == sh->single_pid) {
        ppid = sh->single_ppid;
        sh->last_pid = e.pid;
        sh->last_ppid = ppid;
      } else if (!sh->ppid_map.empty()) {
        auto it = sh->ppid_map.find(e.pid);
        ppid = it != sh->ppid_map.end() ? it->second : 0;
        sh->last_pid = e.pid;
        sh->last_ppid = ppid;
      }
    }
    uint32_t nid = (e.name_id > 0 && e.name_id <= nnames) ? e.name_id : 0;
    uint32_t lid = (e.node_id > 0 && e.node_id <= nnames) ? e.node_id : 0;
    uint32_t cid = (e.graph_id == 0 && e.graph_node_id > 0 && e.graph_node_id <= nnames)
                       ? e.graph_node_id
                       : 0;
    uint32_t gnode = e.graph_id ? e.graph_node_id : 0;
    struct __attribute__((packed)) Rec {
      uint64_t event_id, timestamp_ns, correlation_id;
      uint32_t duration_ns, step, stream_id, device_id, pid, ppid, flags, nid, lid, cid,
          graph_id, graph_node_id, kind;
    } rec{e.event_id, e.timestamp_ns, e.correlation_id, e.duration_ns, e.payload_index,
          e.stream_id, e.device_id, e.pid, ppid, e.flags, nid, lid, cid, e.graph_id, gnode,
          static_cast<uint32_t>(e.kind)};
    std::memcpy(p, &rec, 76);
    p += 76;
  }
  return got;
}

void cuproof_cplog_stream_close(void* handle) { delete static_cast<CplogStreamHandle*>(handle); }

uint8_t* cuproof_cplog_events_bin(const char* path, size_t* out_size) {
  try {
    cuproof::CplogEventCursor cur;
    if (!cur.open(path)) return nullptr;
    const auto& data = cur.meta;
    size_t names_bytes = 0;
    for (const auto& nm : data.names) names_bytes += 4 + nm.size();
    uint64_t nev = data.header.event_count;
    if (names_bytes > std::numeric_limits<size_t>::max() - 16 ||
        nev > (std::numeric_limits<size_t>::max() - 16 - names_bytes) / 76)
      return nullptr;
    size_t total = 16 + names_bytes + static_cast<size_t>(nev) * 76;
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(total));
    if (!buf) return nullptr;
    uint8_t* p = buf;
    uint32_t nnames = static_cast<uint32_t>(data.names.size());
    uint32_t zero = 0;
    std::memcpy(p, &nnames, 4);
    p += 4;
    std::memcpy(p, &zero, 4);
    p += 4;
    std::memcpy(p, &nev, 8);
    p += 8;
    for (const auto& nm : data.names) {
      uint32_t len = static_cast<uint32_t>(nm.size());
      std::memcpy(p, &len, 4);
      p += 4;
      if (len) {
        std::memcpy(p, nm.data(), len);
        p += len;
      }
    }
    std::unordered_map<uint32_t, uint32_t> ppid_map;
    if (data.procs.size() > 1) {
      ppid_map.reserve(data.procs.size());
      for (const auto& pe : data.procs) ppid_map[pe.pid] = pe.ppid;
    }
    uint32_t single_pid = data.procs.size() == 1 ? data.procs[0].pid : 0;
    uint32_t single_ppid = data.procs.size() == 1 ? data.procs[0].ppid : 0;
    uint32_t last_pid = 0, last_ppid = 0;
    std::vector<cuproof::EventRecord> batch(16384);
    uint64_t seen = 0;
    while (seen < nev) {
      size_t want = (nev - seen) < 16384 ? static_cast<size_t>(nev - seen) : 16384;
      size_t got = cur.next_batch(batch.data(), want);
      if (got == 0) {
        std::free(buf);
        return nullptr;
      }
      seen += got;
      for (size_t i = 0; i < got; ++i) {
        const auto& e = batch[i];
        uint32_t ppid = 0;
        if (e.pid) {
          if (e.pid == last_pid) {
            ppid = last_ppid;
          } else if (e.pid == single_pid) {
            ppid = single_ppid;
            last_pid = e.pid;
            last_ppid = ppid;
          } else if (!ppid_map.empty()) {
            auto it = ppid_map.find(e.pid);
            ppid = it != ppid_map.end() ? it->second : 0;
            last_pid = e.pid;
            last_ppid = ppid;
          }
        }
        uint32_t nid = (e.name_id > 0 && e.name_id <= nnames) ? e.name_id : 0;
        uint32_t lid = (e.node_id > 0 && e.node_id <= nnames) ? e.node_id : 0;
        uint32_t cid = (e.graph_id == 0 && e.graph_node_id > 0 && e.graph_node_id <= nnames)
                           ? e.graph_node_id
                           : 0;
        uint32_t gnode = e.graph_id ? e.graph_node_id : 0;
        struct __attribute__((packed)) Rec {
          uint64_t event_id, timestamp_ns, correlation_id;
          uint32_t duration_ns, step, stream_id, device_id, pid, ppid, flags, nid, lid, cid,
              graph_id, graph_node_id, kind;
        } rec{e.event_id, e.timestamp_ns, e.correlation_id, e.duration_ns, e.payload_index,
              e.stream_id, e.device_id, e.pid, ppid, e.flags, nid, lid, cid, e.graph_id, gnode,
              static_cast<uint32_t>(e.kind)};
        std::memcpy(p, &rec, 76);
        p += 76;
      }
    }
    if (out_size) *out_size = total;
    return buf;
  } catch (...) {
    return nullptr;
  }
}

}
