#include "worker/cplog.h"
#include "worker/demangle.h"
#include "worker/seal.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_map>

namespace cuproof {

namespace {
constexpr uint64_t kCplogMagic = 0x63706c6f67000002ull;

struct EnvSnapshotV7 {
  char gpu_name[96];
  char driver_version[32];
  uint32_t cuda_version;
  uint32_t device_count;
  uint32_t sm_clock_mhz;
  uint32_t mem_clock_mhz;
  uint64_t sm_clock_sum_mhz;
  uint64_t mem_clock_sum_mhz;
  uint32_t clock_samples;
  uint32_t temp_c;
  uint32_t power_mw;
  uint32_t pcie_gen;
  uint32_t pcie_width;
  uint32_t pad;
  uint64_t ecc_errors;
  uint64_t throttle_reasons;
};

struct CplogHeaderV7 {
  uint64_t magic;
  uint32_t version;
  uint32_t mode;
  uint32_t cupti_status;
  uint32_t multi_process_skipped;
  uint32_t unclean_exit;
  uint32_t worker_restarted;
  uint32_t sample_pct;
  uint32_t capture_status;
  int32_t rank;
  uint32_t hist_overflow_count;
  uint32_t proc_count;
  uint64_t dropped_events;
  uint64_t overwritten_events;
  uint64_t cupti_dropped;
  uint64_t cupti_missing_buffers;
  uint64_t dropped_triggers;
  uint32_t name_count;
  uint32_t hist_count;
  uint64_t event_count;
  EnvSnapshotV7 env;
  AllocSnapshot alloc;
};

struct CplogHeaderV8 {
  uint64_t magic;
  uint32_t version;
  uint32_t mode;
  uint32_t cupti_status;
  uint32_t multi_process_skipped;
  uint32_t unclean_exit;
  uint32_t worker_restarted;
  uint32_t sample_pct;
  uint32_t capture_status;
  int32_t rank;
  uint32_t hist_overflow_count;
  uint32_t proc_count;
  uint64_t dropped_events;
  uint64_t overwritten_events;
  uint64_t cupti_dropped;
  uint64_t cupti_missing_buffers;
  uint64_t dropped_triggers;
  uint32_t name_count;
  uint32_t hist_count;
  uint64_t event_count;
  EnvSnapshot env;
  AllocSnapshot alloc;
};

inline void append_json_escaped(std::string& out, std::string_view s) {
  const char* p = s.data();
  const char* end = p + s.size();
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

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  append_json_escaped(out, s);
  return out;
}

std::string symbols_json(const std::vector<std::string>& names) {
  std::string out;
  out.reserve(names.size() * 64 + 32);
  out += "],\"otherData\":{";
  bool first = true;
  for (const auto& nm : names) {
    const auto& n = symbol_name(nm);
    if (n.display == nm) continue;
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    append_json_escaped(out, nm);
    out.append("\":\"", 3);
    append_json_escaped(out, n.display);
    out.push_back('"');
  }
  out += "}}\n";
  return out;
}

bool write_cplog_prefix(std::ofstream& f, const SingleWriterRing& ring, uint64_t event_count) {
  const auto& rh = ring.header();
  uint32_t nnames = rh.names.count.load(std::memory_order_acquire);
  std::vector<CplogHistEntry> active_hists;
  std::vector<KernelMeta> active_metas;
  uint32_t hused = rh.hists.used.load(std::memory_order_acquire);
  if (hused > HistTable::kMaxTracked) hused = HistTable::kMaxTracked;
  active_hists.reserve(hused);
  active_metas.reserve(hused);
  for (uint32_t slot = 0; slot < hused; ++slot) {
    uint32_t nid = rh.hists.name_ids[slot];
    const KernelHist* kh = rh.hists.get_slot(slot);
    if (nid > 0 && nid <= nnames && kh && kh->count > 0) {
      active_hists.push_back({nid, 0, *kh});
      active_metas.push_back(rh.hists.metas[slot]);
    }
  }
  CplogHeader hdr{};
  hdr.magic = kCplogMagic;
  hdr.version = kCplogVersion;
  hdr.mode = rh.mode;
  hdr.cupti_status = rh.cupti_status.load(std::memory_order_acquire);
  hdr.multi_process_skipped = rh.multi_process_skipped.load(std::memory_order_relaxed);
  hdr.unclean_exit = ring.is_closed() ? 0u : 1u;
  hdr.worker_restarted = rh.worker_restarted.load(std::memory_order_relaxed);
  hdr.sample_pct = rh.sample_pct ? rh.sample_pct : 100u;
  hdr.capture_status = rh.capture_status.load(std::memory_order_acquire);
  hdr.rank = rh.rank;
  uint32_t prod_pid = rh.producer_pid.load(std::memory_order_acquire);
  hdr.hist_overflow_count = rh.hists.overflow_count.load(std::memory_order_relaxed);
  hdr.name_overflow_count = rh.names.overflow_count.load(std::memory_order_relaxed);
  hdr.proc_count = prod_pid ? 1u : 0u;
  hdr.dropped_events = ring.dropped();
  hdr.overwritten_events = ring.overwritten();
  hdr.cupti_dropped = rh.cupti_dropped.load(std::memory_order_relaxed);
  uint64_t breq = rh.cupti_buffers_requested.load(std::memory_order_acquire);
  uint64_t bcomp = rh.cupti_buffers_completed.load(std::memory_order_acquire);
  hdr.cupti_missing_buffers = breq > bcomp ? (breq - bcomp) : 0;
  hdr.dropped_triggers = rh.triggers.dropped.load(std::memory_order_relaxed);
  hdr.name_count = nnames;
  hdr.hist_count = static_cast<uint32_t>(active_hists.size());
  hdr.event_count = event_count;
  hdr.env = read_env_snapshot(const_cast<EnvSnapshot&>(rh.env));
  hdr.alloc = rh.alloc_stats;
  hdr.effective_sample_pct = effective_pct(rh);
  hdr.budget_throttled_ms = rh.budget_throttled_ms.load(std::memory_order_relaxed);
  hdr.cupti_cpu_ns = rh.cupti_cpu_ns.load(std::memory_order_relaxed);
  hdr.cupti_buffers_requested = breq;
  hdr.cupti_buffers_completed = bcomp;
  hdr.active_device_mask = rh.active_device_mask.load(std::memory_order_relaxed);
  hdr.ring_capacity = rh.capacity;
  hdr.clock_offset_ns = rh.cupti_minus_raw_ns.load(std::memory_order_relaxed);

  f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  for (uint32_t id = 1; id <= nnames; ++id) {
    std::string_view sv = rh.names.get(id);
    uint32_t len = static_cast<uint32_t>(sv.size());
    f.write(reinterpret_cast<const char*>(&len), sizeof(len));
    if (len) f.write(sv.data(), len);
  }
  if (!active_hists.empty())
    f.write(reinterpret_cast<const char*>(active_hists.data()),
            active_hists.size() * sizeof(CplogHistEntry));
  if (prod_pid) {
    CplogProcEntry pe{prod_pid, rh.producer_ppid};
    f.write(reinterpret_cast<const char*>(&pe), sizeof(pe));
  }
  if (!active_metas.empty())
    f.write(reinterpret_cast<const char*>(active_metas.data()),
            active_metas.size() * sizeof(KernelMeta));
  return static_cast<bool>(f);
}
inline void append_u64(std::string& out, uint64_t v) {
  char buf[24];
  auto [p, _] = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, static_cast<size_t>(p - buf));
}

inline void append_ns_us(std::string& out, uint64_t ns) {
  append_u64(out, ns / 1000);
  uint32_t rem = static_cast<uint32_t>(ns % 1000);
  char frac[4] = {'.', static_cast<char>('0' + rem / 100), static_cast<char>('0' + (rem / 10) % 10),
                  static_cast<char>('0' + rem % 10)};
  out.append(frac, 4);
}

constexpr char kDig2[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

inline void put_u64_fast(char*& dst, uint64_t v) {
  if (__builtin_expect(v < 10, 1)) {
    *dst++ = static_cast<char>('0' + v);
    return;
  }
  if (__builtin_expect(v < 100, 1)) {
    std::memcpy(dst, kDig2 + v * 2, 2);
    dst += 2;
    return;
  }
  dst = std::to_chars(dst, dst + 24, v).ptr;
}

inline void put_us_fast(char*& dst, uint64_t ns) {
  static const struct FracTable {
    char d[1000][4];
    FracTable() {
      for (int i = 0; i < 1000; ++i) {
        d[i][0] = '.';
        d[i][1] = static_cast<char>('0' + i / 100);
        d[i][2] = static_cast<char>('0' + (i / 10) % 10);
        d[i][3] = static_cast<char>('0' + i % 10);
      }
    }
  } kFrac;
  put_u64_fast(dst, ns / 1000);
  std::memcpy(dst, kFrac.d[ns % 1000], 4);
  dst += 4;
}

inline bool write_all_fd(int fd, const void* p, size_t n) {
  const char* b = static_cast<const char*>(p);
  while (n > 0) {
    ssize_t w = ::write(fd, b, n);
    if (w <= 0) return false;
    b += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

struct ZlibEventWriter {
  std::ofstream& out;
  z_stream zs{};
  bool active = false;
  uint64_t telemetry = 0;
  uint8_t obuf[262144];

  explicit ZlibEventWriter(std::ofstream& f) : out(f) {
    active = (deflateInit2(&zs, 1, Z_DEFLATED, 15, 9, Z_DEFAULT_STRATEGY) == Z_OK);
  }
  ~ZlibEventWriter() {
    if (active) deflateEnd(&zs);
  }
  bool write(const EventRecord* data, size_t count) {
    if (!active) return false;
    size_t off = 0;
    while (off < count) {
      size_t chunk = std::min<size_t>(4096, count - off);
      const EventRecord* p = data + off;
      for (size_t i = 0; i < chunk; ++i) telemetry += (p[i].kind >= EventKind::Telemetry);
      zs.next_in = reinterpret_cast<Bytef*>(const_cast<EventRecord*>(p));
      zs.avail_in = static_cast<uInt>(chunk * sizeof(EventRecord));
      while (zs.avail_in > 0) {
        zs.next_out = obuf;
        zs.avail_out = sizeof(obuf);
        if (deflate(&zs, Z_NO_FLUSH) == Z_STREAM_ERROR) return false;
        size_t have = sizeof(obuf) - zs.avail_out;
        if (have && !out.write(reinterpret_cast<const char*>(obuf), static_cast<std::streamsize>(have)))
          return false;
      }
      off += chunk;
    }
    return true;
  }
  bool finish() {
    if (!active) return false;
    zs.next_in = nullptr;
    zs.avail_in = 0;
    for (;;) {
      zs.next_out = obuf;
      zs.avail_out = sizeof(obuf);
      int rc = deflate(&zs, Z_FINISH);
      if (rc == Z_STREAM_ERROR) return false;
      size_t have = sizeof(obuf) - zs.avail_out;
      if (have && !out.write(reinterpret_cast<const char*>(obuf), static_cast<std::streamsize>(have)))
        return false;
      if (rc == Z_STREAM_END) break;
    }
    deflateEnd(&zs);
    active = false;
    out.seekp(offsetof(CplogHeader, telemetry_count));
    out.write(reinterpret_cast<const char*>(&telemetry), sizeof(telemetry));
    out.seekp(0, std::ios::end);
    return static_cast<bool>(out);
  }
};

struct EventStreamReader {
  std::ifstream f;
  bool compressed = false;
  uint64_t remaining = 0;
  int32_t rank = -1;
  z_stream zs{};
  bool z_init = false;
  uint8_t inbuf[131072];
  std::vector<EventRecord> buf;
  size_t pos = 0;
  size_t len = 0;

  ~EventStreamReader() {
    if (z_init) inflateEnd(&zs);
  }
  bool open(const std::string& path, uint64_t offset, uint64_t count, bool comp, int32_t rk = -1) {
    remaining = count;
    compressed = comp;
    rank = rk;
    pos = len = 0;
    if (remaining == 0) return true;
    f.open(path, std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (compressed) {
      if (inflateInit(&zs) != Z_OK) return false;
      z_init = true;
    }
    return true;
  }
  bool read_into(EventRecord* dst_ev, size_t want) {
    size_t need_bytes = want * sizeof(EventRecord);
    if (!compressed) {
      f.read(reinterpret_cast<char*>(dst_ev), static_cast<std::streamsize>(need_bytes));
      return static_cast<bool>(f);
    }
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_ev);
    size_t got = 0;
    while (got < need_bytes) {
      if (zs.avail_in == 0) {
        f.read(reinterpret_cast<char*>(inbuf), sizeof(inbuf));
        std::streamsize n = f.gcount();
        if (n <= 0) return false;
        zs.next_in = inbuf;
        zs.avail_in = static_cast<uInt>(n);
      }
      zs.next_out = dst + got;
      size_t chunk = need_bytes - got;
      zs.avail_out = chunk > 0x40000000u ? 0x40000000u : static_cast<uInt>(chunk);
      uInt before = zs.avail_out;
      int rc = inflate(&zs, Z_NO_FLUSH);
      if (rc != Z_OK && rc != Z_STREAM_END) return false;
      got += before - zs.avail_out;
      if (rc == Z_STREAM_END && got < need_bytes) return false;
    }
    return true;
  }
  bool refill() {
    if (remaining == 0) return false;
    size_t want = remaining < 4096 ? static_cast<size_t>(remaining) : 4096;
    buf.resize(want);
    if (!read_into(buf.data(), want)) return false;
    remaining -= want;
    pos = 0;
    len = want;
    return true;
  }
  bool next(EventRecord& e) {
    if (pos >= len && !refill()) return false;
    e = buf[pos++];
    return true;
  }
  size_t next_batch(EventRecord* out, size_t max_n) {
    size_t total = 0;
    if (pos < len) {
      size_t take = std::min(max_n, len - pos);
      std::memcpy(out, buf.data() + pos, take * sizeof(EventRecord));
      pos += take;
      total += take;
    }
    if (total < max_n && remaining > 0) {
      size_t want = std::min<size_t>(max_n - total, static_cast<size_t>(remaining));
      if (!read_into(out + total, want)) return total;
      remaining -= want;
      total += want;
    }
    return total;
  }
};
}

float effective_pct(const RingHeader& rh) {
  const float budget = rh.effective_sample_pct.load(std::memory_order_relaxed);
  return budget > 0 ? budget : static_cast<float>(rh.sample_pct ? rh.sample_pct : 100u);
}

bool write_cplog(const std::string& path, const SingleWriterRing& ring,
                 std::span<const EventRecord> events) {
  std::vector<char> io_buf(262144);
  std::ofstream f;
  f.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
  f.open(path, std::ios::binary | std::ios::trunc);
  if (!f || !write_cplog_prefix(f, ring, events.size())) return false;
  if (!events.empty()) {
    ZlibEventWriter zw(f);
    if (!zw.write(events.data(), events.size()) || !zw.finish()) return false;
  }
  f.flush();
  bool ok = static_cast<bool>(f);
  f.close();
  return ok && seal_log(path);
}

bool write_cplog_from_spill(const std::string& path, const SingleWriterRing& ring,
                            const std::string& spill_path, uint64_t event_count) {
  std::vector<char> io_buf(262144);
  std::ofstream f;
  f.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
  f.open(path, std::ios::binary | std::ios::trunc);
  if (!f || !write_cplog_prefix(f, ring, event_count)) return false;
  if (event_count > 0) {
    std::ifstream in(spill_path, std::ios::binary);
    if (!in) return false;
    ZlibEventWriter zw(f);
    std::vector<EventRecord> buf(4096);
    uint64_t remaining = event_count;
    while (remaining > 0) {
      size_t chunk = remaining < buf.size() ? static_cast<size_t>(remaining) : buf.size();
      in.read(reinterpret_cast<char*>(buf.data()),
              static_cast<std::streamsize>(chunk * sizeof(EventRecord)));
      if (!in || !zw.write(buf.data(), chunk)) return false;
      remaining -= chunk;
    }
    if (!zw.finish()) return false;
  }
  f.flush();
  bool ok = static_cast<bool>(f);
  f.close();
  return ok && seal_log(path);
}

bool write_cplog_data(const std::string& path, const CplogData& data) {
  std::vector<char> io_buf(262144);
  std::ofstream f;
  f.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
  f.open(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  CplogHeader hdr = data.header;
  hdr.magic = kCplogMagic;
  hdr.version = kCplogVersion;
  hdr.name_count = static_cast<uint32_t>(data.names.size());
  hdr.hist_count = static_cast<uint32_t>(data.hists.size());
  hdr.proc_count = static_cast<uint32_t>(data.procs.size());
  hdr.event_count = data.events.size();
  f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  for (const auto& s : data.names) {
    uint32_t len = static_cast<uint32_t>(s.size());
    f.write(reinterpret_cast<const char*>(&len), sizeof(len));
    if (len) f.write(s.data(), static_cast<std::streamsize>(len));
  }
  if (!data.hists.empty())
    f.write(reinterpret_cast<const char*>(data.hists.data()),
            static_cast<std::streamsize>(data.hists.size() * sizeof(CplogHistEntry)));
  if (!data.procs.empty())
    f.write(reinterpret_cast<const char*>(data.procs.data()),
            static_cast<std::streamsize>(data.procs.size() * sizeof(CplogProcEntry)));
  if (!data.hists.empty()) {
    std::vector<KernelMeta> metas = data.metas;
    metas.resize(data.hists.size());
    f.write(reinterpret_cast<const char*>(metas.data()),
            static_cast<std::streamsize>(metas.size() * sizeof(KernelMeta)));
  }
  if (!data.events.empty()) {
    ZlibEventWriter zw(f);
    if (!zw.write(data.events.data(), data.events.size()) || !zw.finish()) return false;
  }
  f.flush();
  bool ok = static_cast<bool>(f);
  f.close();
  return ok && seal_log(path);
}

bool merge_cplogs(const std::vector<std::string>& paths, const std::string& out_path) {
  if (paths.empty()) return false;
  CplogData merged{};
  std::unordered_map<std::string, uint32_t> name_map;
  std::unordered_map<uint32_t, size_t> hist_idx;
  std::unordered_map<uint32_t, uint32_t> proc_map;
  bool has_first = false;
  uint64_t total_events = 0;

  std::vector<CplogData> logs(paths.size());
  std::vector<uint64_t> ev_offsets(paths.size(), 0);
  std::unordered_map<int32_t, int> rank_seen;
  bool distinct_ranks = paths.size() > 1;
  size_t est_names = 0, est_hists = 0;
  for (size_t i = 0; i < paths.size(); ++i) {
    if (!read_cplog_meta(paths[i], logs[i], &ev_offsets[i])) return false;
    est_names = std::max(est_names, logs[i].names.size());
    est_hists = std::max(est_hists, logs[i].hists.size());
    if (logs[i].header.rank < 0 || ++rank_seen[logs[i].header.rank] > 1) distinct_ranks = false;
  }
  name_map.reserve(est_names * 2 + 16);
  merged.names.reserve(est_names + 16);
  hist_idx.reserve(est_hists * 2 + 16);
  merged.hists.reserve(est_hists + 16);

  std::vector<std::vector<uint32_t>> remaps(logs.size());
  for (size_t li = 0; li < logs.size(); ++li) {
    auto& cur = logs[li];
    if (!has_first) {
      merged.header = cur.header;
      has_first = true;
    } else {
      if (merged.header.cupti_status == 1 && cur.header.cupti_status != 1)
        merged.header.cupti_status = cur.header.cupti_status;
      merged.header.multi_process_skipped += cur.header.multi_process_skipped;
      merged.header.unclean_exit += cur.header.unclean_exit;
      merged.header.worker_restarted += cur.header.worker_restarted;
      merged.header.hist_overflow_count += cur.header.hist_overflow_count;
      merged.header.name_overflow_count += cur.header.name_overflow_count;
      merged.header.dropped_events += cur.header.dropped_events;
      merged.header.overwritten_events += cur.header.overwritten_events;
      merged.header.cupti_dropped += cur.header.cupti_dropped;
      merged.header.cupti_missing_buffers += cur.header.cupti_missing_buffers;
      merged.header.dropped_triggers += cur.header.dropped_triggers;
      merged.header.effective_sample_pct = std::min(merged.header.effective_sample_pct, cur.header.effective_sample_pct);
      merged.header.budget_throttled_ms += cur.header.budget_throttled_ms;
      merged.header.cupti_cpu_ns += cur.header.cupti_cpu_ns;
      merged.header.cupti_buffers_requested += cur.header.cupti_buffers_requested;
      merged.header.cupti_buffers_completed += cur.header.cupti_buffers_completed;
      merged.header.active_device_mask |= cur.header.active_device_mask;
      merged.header.alloc.alloc_count += cur.header.alloc.alloc_count;
      merged.header.alloc.free_count += cur.header.alloc.free_count;
      merged.header.alloc.current_bytes += cur.header.alloc.current_bytes;
      merged.header.alloc.peak_bytes += cur.header.alloc.peak_bytes;
      merged.header.alloc.steady_allocs += cur.header.alloc.steady_allocs;
      if (merged.header.env.gpu_name[0] == '\0' && cur.header.env.gpu_name[0] != '\0')
        merged.header.env = cur.header.env;
      else {
        auto& me = merged.header.env;
        const auto& ce = cur.header.env;
        if (ce.temp_c > me.temp_c) me.temp_c = ce.temp_c;
        if (ce.power_mw > me.power_mw) me.power_mw = ce.power_mw;
        if (ce.pcie_gen > 0 && (me.pcie_gen == 0 || ce.pcie_gen < me.pcie_gen)) me.pcie_gen = ce.pcie_gen;
        if (ce.pcie_width > 0 && (me.pcie_width == 0 || ce.pcie_width < me.pcie_width)) me.pcie_width = ce.pcie_width;
        me.ecc_errors += ce.ecc_errors;
        me.throttle_reasons |= ce.throttle_reasons;
        me.sm_clock_sum_mhz += ce.sm_clock_sum_mhz;
        me.mem_clock_sum_mhz += ce.mem_clock_sum_mhz;
        me.sm_clock_samples += ce.sm_clock_samples;
        me.mem_clock_samples += ce.mem_clock_samples;
        if (me.sm_clock_samples > 0)
          me.sm_clock_mhz = static_cast<uint32_t>(me.sm_clock_sum_mhz / me.sm_clock_samples);
        if (me.mem_clock_samples > 0)
          me.mem_clock_mhz = static_cast<uint32_t>(me.mem_clock_sum_mhz / me.mem_clock_samples);
      }
    }
    auto& remap = remaps[li];
    remap.assign(cur.names.size() + 1, 0);
    for (size_t i = 0; i < cur.names.size(); ++i) {
      auto [it, ins] = name_map.try_emplace(cur.names[i], static_cast<uint32_t>(merged.names.size() + 1));
      if (ins) merged.names.push_back(cur.names[i]);
      remap[i + 1] = it->second;
    }
    for (size_t hi = 0; hi < cur.hists.size(); ++hi) {
      const auto& he = cur.hists[hi];
      if (he.name_id == 0 || he.name_id > cur.names.size() || he.hist.count == 0) continue;
      uint32_t nid = remap[he.name_id];
      const KernelMeta km = hi < cur.metas.size() ? cur.metas[hi] : KernelMeta{};
      auto [it, ins] = hist_idx.try_emplace(nid, merged.hists.size());
      if (ins) {
        merged.hists.push_back({nid, 0, he.hist});
        merged.metas.push_back(km);
      } else {
        merged.hists[it->second].hist.merge(he.hist);
        merged.metas[it->second].merge(km);
      }
    }
    for (const auto& pe : cur.procs) {
      if (pe.pid && proc_map.try_emplace(pe.pid, pe.ppid).second) merged.procs.push_back(pe);
    }
    total_events += cur.header.event_count;
  }
  if (!has_first) return false;

  std::vector<char> io_buf(262144);
  std::ofstream out;
  out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
  out.open(out_path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  CplogHeader hdr = merged.header;
  hdr.magic = kCplogMagic;
  hdr.version = kCplogVersion;
  hdr.name_count = static_cast<uint32_t>(merged.names.size());
  hdr.hist_count = static_cast<uint32_t>(merged.hists.size());
  hdr.proc_count = static_cast<uint32_t>(merged.procs.size());
  hdr.event_count = total_events;
  out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  for (const auto& s : merged.names) {
    uint32_t len = static_cast<uint32_t>(s.size());
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    if (len) out.write(s.data(), static_cast<std::streamsize>(len));
  }
  if (!merged.hists.empty())
    out.write(reinterpret_cast<const char*>(merged.hists.data()),
              static_cast<std::streamsize>(merged.hists.size() * sizeof(CplogHistEntry)));
  if (!merged.procs.empty())
    out.write(reinterpret_cast<const char*>(merged.procs.data()),
              static_cast<std::streamsize>(merged.procs.size() * sizeof(CplogProcEntry)));
  if (!merged.hists.empty()) {
    merged.metas.resize(merged.hists.size());
    out.write(reinterpret_cast<const char*>(merged.metas.data()),
              static_cast<std::streamsize>(merged.metas.size() * sizeof(KernelMeta)));
  }

  std::vector<EventStreamReader> readers(paths.size());
  std::vector<EventRecord> cur_ev(paths.size());
  std::vector<bool> has_ev(paths.size(), false);
  for (size_t i = 0; i < paths.size(); ++i) {
    if (logs[i].header.event_count > 0) {
      if (!readers[i].open(paths[i], ev_offsets[i], logs[i].header.event_count,
                           logs[i].header.version >= 9, logs[i].header.rank))
        return false;
      has_ev[i] = readers[i].next(cur_ev[i]);
    }
  }

  if (total_events > 0) {
    ZlibEventWriter zw(out);
    std::vector<EventRecord> wbuf;
    wbuf.reserve(4096);
    uint64_t next_id = 0;
    auto emit = [&](size_t idx, const EventRecord& src) -> bool {
      EventRecord e = src;
      const auto& remap = remaps[idx];
      if (e.name_id > 0 && e.name_id < remap.size()) e.name_id = remap[e.name_id];
      if (e.node_id > 0 && e.node_id < remap.size()) e.node_id = remap[e.node_id];
      if (e.kind < EventKind::Telemetry && !e.graph_id && e.graph_node_id < remap.size())
        e.graph_node_id = remap[e.graph_node_id];
      if (distinct_ranks) e.device_id = static_cast<uint16_t>(readers[idx].rank);
      e.event_id = next_id++;
      wbuf.push_back(e);
      if (wbuf.size() >= 4096) {
        if (!zw.write(wbuf.data(), wbuf.size())) return false;
        wbuf.clear();
      }
      return true;
    };
    if (paths.size() == 2) {
      while (has_ev[0] || has_ev[1]) {
        size_t pick = (!has_ev[1] || (has_ev[0] && cur_ev[0].timestamp_ns <= cur_ev[1].timestamp_ns)) ? 0 : 1;
        if (!emit(pick, cur_ev[pick])) return false;
        has_ev[pick] = readers[pick].next(cur_ev[pick]);
      }
    } else {
      struct HeapItem {
        uint64_t ts;
        uint32_t idx;
        bool operator>(const HeapItem& o) const { return ts > o.ts; }
      };
      std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
      for (size_t i = 0; i < paths.size(); ++i)
        if (has_ev[i]) pq.push({cur_ev[i].timestamp_ns, static_cast<uint32_t>(i)});
      while (!pq.empty()) {
        uint32_t idx = pq.top().idx;
        pq.pop();
        if (!emit(idx, cur_ev[idx])) return false;
        if (readers[idx].next(cur_ev[idx])) pq.push({cur_ev[idx].timestamp_ns, idx});
      }
    }
    if (next_id != total_events) return false;
    if (!wbuf.empty() && !zw.write(wbuf.data(), wbuf.size())) return false;
    if (!zw.finish()) return false;
  }
  out.flush();
  bool ok = static_cast<bool>(out);
  out.close();
  return ok && seal_log(out_path);
}

bool read_cplog_meta(const std::string& path, CplogData& out, uint64_t* events_offset) {
  std::vector<char> io_buf(65536);
  std::ifstream f;
  f.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
  f.open(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  std::streamoff fsz_off = f.tellg();
  if (fsz_off < static_cast<std::streamoff>(sizeof(CplogHeaderV7))) return false;
  uint64_t fsz = static_cast<uint64_t>(fsz_off);
  f.seekg(0, std::ios::beg);

  uint64_t magic = 0;
  uint32_t ver = 0;
  f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  f.read(reinterpret_cast<char*>(&ver), sizeof(ver));
  if (!f || magic != kCplogMagic || !check_seal(path, out.signer)) return false;
  f.seekg(0, std::ios::beg);

  uint64_t hdr_size = 0;
  if (ver == kCplogVersion) {
    if (fsz < sizeof(CplogHeader)) return false;
    f.read(reinterpret_cast<char*>(&out.header), sizeof(out.header));
    hdr_size = sizeof(CplogHeader);
  } else if (ver == 11) {
    constexpr size_t kV11Sz = offsetof(CplogHeader, cupti_cpu_ns);
    if (fsz < kV11Sz) return false;
    out.header = {};
    f.read(reinterpret_cast<char*>(&out.header), kV11Sz);
    hdr_size = kV11Sz;
  } else if (ver == 10) {
    out.header = {};
    f.read(reinterpret_cast<char*>(&out.header), offsetof(CplogHeader, effective_sample_pct));
    hdr_size = offsetof(CplogHeader, effective_sample_pct);
  } else if (ver == 8 || ver == 9) {
    if (fsz < sizeof(CplogHeaderV8)) return false;
    CplogHeaderV8 v8{};
    f.read(reinterpret_cast<char*>(&v8), sizeof(v8));
    if (!f) return false;
    out.header = {};
    out.header.magic = v8.magic;
    out.header.version = v8.version;
    out.header.mode = v8.mode;
    out.header.cupti_status = v8.cupti_status;
    out.header.multi_process_skipped = v8.multi_process_skipped;
    out.header.unclean_exit = v8.unclean_exit;
    out.header.worker_restarted = v8.worker_restarted;
    out.header.sample_pct = v8.sample_pct;
    out.header.capture_status = v8.capture_status;
    out.header.rank = v8.rank;
    out.header.hist_overflow_count = v8.hist_overflow_count;
    out.header.proc_count = v8.proc_count;
    out.header.dropped_events = v8.dropped_events;
    out.header.overwritten_events = v8.overwritten_events;
    out.header.cupti_dropped = v8.cupti_dropped;
    out.header.cupti_missing_buffers = v8.cupti_missing_buffers;
    out.header.dropped_triggers = v8.dropped_triggers;
    out.header.name_count = v8.name_count;
    out.header.hist_count = v8.hist_count;
    out.header.event_count = v8.event_count;
    out.header.env = v8.env;
    out.header.alloc = v8.alloc;
    hdr_size = sizeof(CplogHeaderV8);
  } else if (ver == 7) {
    CplogHeaderV7 v7{};
    f.read(reinterpret_cast<char*>(&v7), sizeof(v7));
    if (!f) return false;
    out.header = {};
    out.header.magic = v7.magic;
    out.header.version = v7.version;
    out.header.mode = v7.mode;
    out.header.cupti_status = v7.cupti_status;
    out.header.multi_process_skipped = v7.multi_process_skipped;
    out.header.unclean_exit = v7.unclean_exit;
    out.header.worker_restarted = v7.worker_restarted;
    out.header.sample_pct = v7.sample_pct;
    out.header.capture_status = v7.capture_status;
    out.header.rank = v7.rank;
    out.header.hist_overflow_count = v7.hist_overflow_count;
    out.header.proc_count = v7.proc_count;
    out.header.dropped_events = v7.dropped_events;
    out.header.overwritten_events = v7.overwritten_events;
    out.header.cupti_dropped = v7.cupti_dropped;
    out.header.cupti_missing_buffers = v7.cupti_missing_buffers;
    out.header.dropped_triggers = v7.dropped_triggers;
    out.header.name_count = v7.name_count;
    out.header.hist_count = v7.hist_count;
    out.header.event_count = v7.event_count;
    std::memcpy(out.header.env.gpu_name, v7.env.gpu_name, sizeof(v7.env.gpu_name));
    std::memcpy(out.header.env.driver_version, v7.env.driver_version, sizeof(v7.env.driver_version));
    out.header.env.cuda_version = v7.env.cuda_version;
    out.header.env.device_count = v7.env.device_count;
    out.header.env.sm_clock_mhz = v7.env.sm_clock_mhz;
    out.header.env.mem_clock_mhz = v7.env.mem_clock_mhz;
    out.header.env.sm_clock_sum_mhz = v7.env.sm_clock_sum_mhz;
    out.header.env.mem_clock_sum_mhz = v7.env.mem_clock_sum_mhz;
    out.header.env.sm_clock_samples = v7.env.clock_samples;
    out.header.env.mem_clock_samples = v7.env.clock_samples;
    out.header.env.temp_c = v7.env.temp_c;
    out.header.env.power_mw = v7.env.power_mw;
    out.header.env.pcie_gen = v7.env.pcie_gen;
    out.header.env.pcie_width = v7.env.pcie_width;
    out.header.env.ecc_errors = v7.env.ecc_errors;
    out.header.env.throttle_reasons = v7.env.throttle_reasons;
    out.header.alloc = v7.alloc;
    hdr_size = sizeof(CplogHeaderV7);
  } else {
    std::fprintf(stderr, "error: %s uses log format %u but this cuproof reads formats 7-%u; record it again\n",
                 path.c_str(), ver, kCplogVersion);
    return false;
  }
  if (!f) return false;
  out.header.env.gpu_name[sizeof(out.header.env.gpu_name) - 1] = '\0';
  out.header.env.driver_version[sizeof(out.header.env.driver_version) - 1] = '\0';
  if (ver < 11) out.header.effective_sample_pct = static_cast<float>(out.header.sample_pct);
  uint64_t rem = fsz - hdr_size;
  if (out.header.name_count > 1000000u || out.header.hist_count > 1000000u ||
      out.header.proc_count > 1000000u || out.header.event_count > 100000000ull ||
      out.header.telemetry_count > out.header.event_count)
    return false;
  if (out.header.name_count * sizeof(uint32_t) > rem) return false;

  out.names.clear();
  out.names.reserve(out.header.name_count);
  for (uint32_t i = 0; i < out.header.name_count; ++i) {
    if (rem < sizeof(uint32_t)) return false;
    uint32_t len = 0;
    f.read(reinterpret_cast<char*>(&len), sizeof(len));
    rem -= sizeof(uint32_t);
    if (!f || len > 65536u || len > rem) return false;
    std::string s(len, '\0');
    if (len) f.read(s.data(), len);
    rem -= len;
    if (!f) return false;
    out.names.push_back(std::move(s));
  }
  uint64_t hist_bytes = static_cast<uint64_t>(out.header.hist_count) * sizeof(CplogHistEntry);
  if (hist_bytes > rem) return false;
  out.hists.resize(out.header.hist_count);
  if (hist_bytes) f.read(reinterpret_cast<char*>(out.hists.data()), static_cast<std::streamsize>(hist_bytes));
  rem -= hist_bytes;
  if (!f) return false;

  uint64_t proc_bytes = static_cast<uint64_t>(out.header.proc_count) * sizeof(CplogProcEntry);
  if (proc_bytes > rem) return false;
  out.procs.resize(out.header.proc_count);
  if (proc_bytes) f.read(reinterpret_cast<char*>(out.procs.data()), static_cast<std::streamsize>(proc_bytes));
  rem -= proc_bytes;
  if (!f) return false;

  out.metas.clear();
  if (ver >= 12 && out.header.hist_count > 0) {
    uint64_t meta_bytes = static_cast<uint64_t>(out.header.hist_count) * sizeof(KernelMeta);
    if (meta_bytes > rem) return false;
    out.metas.resize(out.header.hist_count);
    f.read(reinterpret_cast<char*>(out.metas.data()), static_cast<std::streamsize>(meta_bytes));
    rem -= meta_bytes;
    if (!f) return false;
  }

  if (ver < 9 && out.header.event_count > rem / sizeof(EventRecord)) return false;
  if (events_offset) *events_offset = static_cast<uint64_t>(f.tellg());
  return true;
}

CplogEventCursor::~CplogEventCursor() {
  delete static_cast<EventStreamReader*>(impl);
}

bool CplogEventCursor::open(const std::string& path) {
  delete static_cast<EventStreamReader*>(impl);
  impl = nullptr;
  uint64_t ev_off = 0;
  if (!read_cplog_meta(path, meta, &ev_off)) return false;
  auto* sr = new EventStreamReader();
  if (!sr->open(path, ev_off, meta.header.event_count, meta.header.version >= 9)) {
    delete sr;
    return false;
  }
  impl = sr;
  return true;
}

size_t CplogEventCursor::next_batch(EventRecord* out, size_t max_n) {
  auto* sr = static_cast<EventStreamReader*>(impl);
  return sr ? sr->next_batch(out, max_n) : 0;
}

bool read_cplog(const std::string& path, CplogData& out) {
  uint64_t ev_off = 0;
  if (!read_cplog_meta(path, out, &ev_off)) return false;
  out.events.clear();
  if (out.header.event_count == 0) return true;
  EventStreamReader sr;
  if (!sr.open(path, ev_off, out.header.event_count, out.header.version >= 9)) return false;
  out.events.resize(out.header.event_count);
  if (!sr.read_into(out.events.data(), static_cast<size_t>(out.header.event_count))) {
    out.events.clear();
    return false;
  }
  return true;
}

bool export_perfetto_json_file(const std::string& cplog_path, const std::string& out_path) {
  CplogData meta;
  uint64_t ev_off = 0;
  if (!read_cplog_meta(cplog_path, meta, &ev_off)) return false;
  if (meta.header.event_count <= 262144) {
    EventStreamReader sr;
    if (!sr.open(cplog_path, ev_off, meta.header.event_count, meta.header.version >= 9)) return false;
    meta.events.resize(meta.header.event_count);
    if (meta.header.event_count && !sr.read_into(meta.events.data(), static_cast<size_t>(meta.header.event_count)))
      return false;
    return export_perfetto_json(meta, out_path);
  }
  int fd = ::open(out_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0) return false;
  std::vector<std::string> k_prefix, l_mid;
  k_prefix.reserve(meta.names.size() + 1);
  l_mid.reserve(meta.names.size() + 1);
  k_prefix.emplace_back("{\"name\":\"unknown\",\"cat\":\"kernel\",\"ph\":\"X\",\"ts\":");
  l_mid.emplace_back(",\"layer\":\"\",\"graph\":");
  for (const auto& nm : meta.names) {
    std::string e = json_escape(symbol_name(nm).display);
    k_prefix.push_back("{\"name\":\"" + e + "\",\"cat\":\"kernel\",\"ph\":\"X\",\"ts\":");
    l_mid.push_back(",\"layer\":\"" + e + "\",\"graph\":");
  }

  EventStreamReader scan, sr;
  const bool comp = meta.header.version >= 9;
  if (!scan.open(cplog_path, ev_off, meta.header.event_count, comp) ||
      !sr.open(cplog_path, ev_off, meta.header.event_count, comp)) {
    ::close(fd);
    return false;
  }
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  std::vector<EventRecord> batch(16384);
  for (;;) {
    size_t got = scan.next_batch(batch.data(), batch.size());
    if (!got) break;
    for (size_t i = 0; i < got; ++i)
      if (batch[i].kind < EventKind::Telemetry && batch[i].timestamp_ns < min_ts)
        min_ts = batch[i].timestamp_ns;
  }
  if (scan.remaining) {
    ::close(fd);
    return false;
  }
  size_t buf_sz = 262144;
  std::unique_ptr<char[]> buf(new char[buf_sz]);
  char* base = buf.get();
  char* p = base;
  auto put_s = [](char*& dst, const char* s, size_t n) {
    std::memcpy(dst, s, n);
    dst += n;
  };
  put_s(p, "{\"traceEvents\":[", 16);
  bool first = true;
  bool ok = true;
  const size_t nnames = meta.names.size();
  for (;;) {
    size_t got = sr.next_batch(batch.data(), batch.size());
    if (!got) break;
    for (size_t i = 0; i < got; ++i) {
      const auto& e = batch[i];
      if (e.kind >= EventKind::Telemetry) continue;
      const std::string& kp = k_prefix[e.name_id <= nnames ? e.name_id : 0];
      const std::string& lm = l_mid[e.node_id <= nnames ? e.node_id : 0];
      size_t need = 224 + kp.size() + lm.size();
      if (__builtin_expect(static_cast<size_t>(p - base) + need >= buf_sz, 0)) {
        if (!write_all_fd(fd, base, static_cast<size_t>(p - base))) { ok = false; break; }
        p = base;
        if (need >= buf_sz) {
          buf_sz = need + 4096;
          buf.reset(new char[buf_sz]);
          base = buf.get();
          p = base;
        }
      }
      if (!first) *p++ = ',';
      first = false;
      uint64_t rel_ns = e.timestamp_ns >= min_ts ? (e.timestamp_ns - min_ts) : 0;
      put_s(p, kp.data(), kp.size());
      put_us_fast(p, rel_ns);
      put_s(p, ",\"dur\":", 7);
      put_us_fast(p, e.duration_ns);
      put_s(p, ",\"pid\":", 7);
      put_u64_fast(p, e.device_id);
      put_s(p, ",\"tid\":", 7);
      put_u64_fast(p, e.stream_id);
      put_s(p, ",\"args\":{\"corr\":", 16);
      put_u64_fast(p, e.correlation_id);
      put_s(p, ",\"step\":", 8);
      put_u64_fast(p, e.payload_index);
      put_s(p, lm.data(), lm.size());
      put_u64_fast(p, e.graph_id);
      put_s(p, ",\"flags\":", 9);
      put_u64_fast(p, e.flags);
      put_s(p, "}}", 2);
    }
    if (!ok) break;
  }
  if (ok) ok = write_all_fd(fd, base, static_cast<size_t>(p - base));
  std::string tail = symbols_json(meta.names);
  if (ok) ok = write_all_fd(fd, tail.data(), tail.size());
  ::close(fd);
  return ok;
}

bool export_perfetto_json(const CplogData& log, const std::string& path) {
  int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0) return false;
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const auto& e : log.events)
    if (e.kind < EventKind::Telemetry && e.timestamp_ns < min_ts) min_ts = e.timestamp_ns;
  if (log.events.empty()) min_ts = 0;

  std::vector<std::string> k_prefix, l_mid;
  k_prefix.reserve(log.names.size() + 1);
  l_mid.reserve(log.names.size() + 1);
  k_prefix.emplace_back("{\"name\":\"unknown\",\"cat\":\"kernel\",\"ph\":\"X\",\"ts\":");
  l_mid.emplace_back(",\"layer\":\"\",\"graph\":");
  for (const auto& nm : log.names) {
    std::string e = json_escape(symbol_name(nm).display);
    k_prefix.push_back("{\"name\":\"" + e + "\",\"cat\":\"kernel\",\"ph\":\"X\",\"ts\":");
    l_mid.push_back(",\"layer\":\"" + e + "\",\"graph\":");
  }

  size_t buf_sz = 262144;
  std::unique_ptr<char[]> buf(new char[buf_sz]);
  char* base = buf.get();
  char* p = base;
  auto put_s = [](char*& dst, const char* s, size_t n) {
    std::memcpy(dst, s, n);
    dst += n;
  };
  put_s(p, "{\"traceEvents\":[", 16);
  bool first = true;
  bool ok = true;
  const size_t nnames = log.names.size();
  for (const auto& e : log.events) {
    if (e.kind >= EventKind::Telemetry) continue;
    const std::string& kp = k_prefix[e.name_id <= nnames ? e.name_id : 0];
    const std::string& lm = l_mid[e.node_id <= nnames ? e.node_id : 0];
    size_t need = 224 + kp.size() + lm.size();
    if (__builtin_expect(static_cast<size_t>(p - base) + need >= buf_sz, 0)) {
      if (!write_all_fd(fd, base, static_cast<size_t>(p - base))) { ok = false; break; }
      p = base;
      if (need >= buf_sz) {
        buf_sz = need + 4096;
        buf.reset(new char[buf_sz]);
        base = buf.get();
        p = base;
      }
    }
    if (!first) *p++ = ',';
    first = false;
    uint64_t rel_ns = e.timestamp_ns >= min_ts ? (e.timestamp_ns - min_ts) : 0;
    put_s(p, kp.data(), kp.size());
    put_us_fast(p, rel_ns);
    put_s(p, ",\"dur\":", 7);
    put_us_fast(p, e.duration_ns);
    put_s(p, ",\"pid\":", 7);
    put_u64_fast(p, e.device_id);
    put_s(p, ",\"tid\":", 7);
    put_u64_fast(p, e.stream_id);
    put_s(p, ",\"args\":{\"corr\":", 16);
    put_u64_fast(p, e.correlation_id);
    put_s(p, ",\"step\":", 8);
    put_u64_fast(p, e.payload_index);
    put_s(p, lm.data(), lm.size());
    put_u64_fast(p, e.graph_id);
    put_s(p, ",\"flags\":", 9);
    put_u64_fast(p, e.flags);
    put_s(p, "}}", 2);
  }
  if (ok) ok = write_all_fd(fd, base, static_cast<size_t>(p - base));
  std::string tail = symbols_json(log.names);
  if (ok) ok = write_all_fd(fd, tail.data(), tail.size());
  ::close(fd);
  return ok;
}

void append_kernel_names(std::string& out, std::string_view symbol) {
  const auto& n = symbol_name(symbol);
  out.append(",\"display\":\"", 12);
  append_json_escaped(out, n.display);
  out.append("\",\"demangled\":\"", 15);
  append_json_escaped(out, n.full);
  out.push_back('"');
}

void append_kernel_extra(std::string& out, const KernelHist& kh, const KernelMeta* km) {
  if (km && (km->block_x || km->queue_count || km->graph_count || km->flags_mask)) {
    char b[256];
    uint64_t qavg = km->queue_count ? (km->queue_sum_ns / km->queue_count) : 0;
    double gpct = kh.count ? (100.0 * static_cast<double>(km->graph_count) / static_cast<double>(kh.count)) : 0.0;
    int n = std::snprintf(
        b, sizeof(b),
        ",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"regs\":%u,\"smem_b\":%u,"
        "\"occ_pct\":%u,\"queue_avg_ns\":%llu,\"graph_pct\":%.1f,\"flags_mask\":%u",
        km->grid_x, km->grid_y, km->grid_z, km->block_x, km->block_y, km->block_z,
        km->regs, km->smem_bytes, km->est_occupancy_pct(),
        static_cast<unsigned long long>(qavg), gpct, km->flags_mask);
    if (n > 0) out.append(b, std::min<size_t>(static_cast<size_t>(n), sizeof(b) - 1));
  }
  out.append(",\"hist\":[", 9);
  if (kh.count > 0 && kh.max_ns >= kh.min_ns) {
    uint32_t lo = KernelHist::bucket_of(kh.min_ns), hi = KernelHist::bucket_of(kh.max_ns);
    uint32_t span = hi >= lo ? (hi - lo + 1) : 1;
    uint32_t bins = std::min<uint32_t>(28, span);
    uint32_t step = (span + bins - 1) / bins;
    bool first_b = true;
    for (uint32_t i = lo; i <= hi; i += step) {
      uint64_t cnt = 0;
      uint32_t end = std::min<uint32_t>(hi + 1, i + step);
      for (uint32_t j = i; j < end; ++j) cnt += kh.buckets[j];
      if (!first_b) out.push_back(',');
      first_b = false;
      out.push_back('[');
      append_u64(out, KernelHist::bucket_lo(i));
      out.push_back(',');
      append_u64(out, cnt);
      out.push_back(']');
    }
  }
  out.push_back(']');
}

std::string cplog_summary_json(const CplogData& log) {
  const auto& h = log.header;
  std::string out = "{\"signer\":\"" + log.signer + "\",";
  out.reserve(1536 + log.hists.size() * 260);
  char buf[1024];
  auto append_buf = [&](int n) {
    if (n > 0) out.append(buf, std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1));
  };
  double eff_pct = std::isfinite(h.effective_sample_pct) ? static_cast<double>(h.effective_sample_pct) : 100.0;
  uint64_t k_ev = h.event_count >= h.telemetry_count ? (h.event_count - h.telemetry_count) : 0;
  int n = std::snprintf(
      buf, sizeof(buf),
      "\"mode\":%u,\"cupti_status\":%u,\"multi_process_skipped\":%u,\"unclean_exit\":%u,"
      "\"worker_restarted\":%u,\"sample_pct\":%u,\"capture_status\":%u,\"rank\":%d,"
      "\"hist_overflow_count\":%u,\"name_overflow_count\":%u,\"dropped_events\":%llu,"
      "\"overwritten_events\":%llu,\"cupti_dropped\":%llu,\"cupti_missing_buffers\":%llu,"
      "\"dropped_triggers\":%llu,\"event_count\":%llu,\"total_records\":%llu,\"effective_sample_pct\":%.2f,\"budget_throttled_ms\":%u,"
      "\"collector\":{\"ring_capacity\":%llu,\"cupti_cpu_ms\":%.2f,\"cupti_buffers_req\":%llu,"
      "\"cupti_buffers_comp\":%llu,\"active_device_mask\":%llu,\"clock_offset_ns\":%lld},\"env\":{\"gpu_name\":\"",
      h.mode, h.cupti_status, h.multi_process_skipped, h.unclean_exit, h.worker_restarted,
      h.sample_pct, h.capture_status, h.rank, h.hist_overflow_count, h.name_overflow_count,
      static_cast<unsigned long long>(h.dropped_events),
      static_cast<unsigned long long>(h.overwritten_events),
      static_cast<unsigned long long>(h.cupti_dropped),
      static_cast<unsigned long long>(h.cupti_missing_buffers),
      static_cast<unsigned long long>(h.dropped_triggers),
      static_cast<unsigned long long>(k_ev), static_cast<unsigned long long>(h.event_count), eff_pct,
      h.budget_throttled_ms,
      static_cast<unsigned long long>(h.ring_capacity),
      static_cast<double>(h.cupti_cpu_ns) / 1e6,
      static_cast<unsigned long long>(h.cupti_buffers_requested),
      static_cast<unsigned long long>(h.cupti_buffers_completed),
      static_cast<unsigned long long>(h.active_device_mask),
      static_cast<long long>(h.clock_offset_ns));
  append_buf(n);
  append_json_escaped(out, h.env.gpu_name);
  out.append("\",\"driver_version\":\"", 20);
  append_json_escaped(out, h.env.driver_version);
  uint32_t sm_mean = h.env.sm_clock_samples ? static_cast<uint32_t>(h.env.sm_clock_sum_mhz / h.env.sm_clock_samples) : h.env.sm_clock_mhz;
  uint32_t mem_mean = h.env.mem_clock_samples ? static_cast<uint32_t>(h.env.mem_clock_sum_mhz / h.env.mem_clock_samples) : h.env.mem_clock_mhz;
  n = std::snprintf(
      buf, sizeof(buf),
      "\",\"cuda_version\":%u,\"device_count\":%u,\"sm_clock_mhz\":%u,\"sm_clock_mean_mhz\":%u,"
      "\"mem_clock_mhz\":%u,\"mem_clock_mean_mhz\":%u,\"temp_c\":%u,\"power_mw\":%u,"
      "\"pcie_gen\":%u,\"pcie_width\":%u,\"ecc_errors\":%llu,"
      "\"throttle_reasons\":%llu},\"alloc\":{\"alloc_count\":%llu,\"free_count\":%llu,"
      "\"current_bytes\":%llu,\"peak_bytes\":%llu,\"steady_allocs\":%llu},\"kernels\":{",
      h.env.cuda_version, h.env.device_count, h.env.sm_clock_mhz, sm_mean,
      h.env.mem_clock_mhz, mem_mean, h.env.temp_c, h.env.power_mw,
      h.env.pcie_gen, h.env.pcie_width,
      static_cast<unsigned long long>(h.env.ecc_errors),
      static_cast<unsigned long long>(h.env.throttle_reasons),
      static_cast<unsigned long long>(h.alloc.alloc_count),
      static_cast<unsigned long long>(h.alloc.free_count),
      static_cast<unsigned long long>(h.alloc.current_bytes),
      static_cast<unsigned long long>(h.alloc.peak_bytes),
      static_cast<unsigned long long>(h.alloc.steady_allocs));
  append_buf(n);
  bool first = true;
  for (size_t hi = 0; hi < log.hists.size(); ++hi) {
    const auto& entry = log.hists[hi];
    if (entry.name_id == 0 || entry.name_id > log.names.size()) continue;
    if (!first) out.push_back(',');
    first = false;
    const auto& kh = entry.hist;
    uint32_t p50 = 0, p95 = 0, p99 = 0;
    kh.percentiles_50_95_99(p50, p95, p99);
    out.push_back('"');
    append_json_escaped(out, log.names[entry.name_id - 1]);
    out.append("\":{\"count\":", 11); append_u64(out, kh.count);
    out.append(",\"sum_ns\":", 10); append_u64(out, kh.sum_ns);
    out.append(",\"min_ns\":", 10); append_u64(out, kh.min_ns);
    out.append(",\"max_ns\":", 10); append_u64(out, kh.max_ns);
    out.append(",\"p50_ns\":", 10); append_u64(out, p50);
    out.append(",\"p95_ns\":", 10); append_u64(out, p95);
    out.append(",\"p99_ns\":", 10); append_u64(out, p99);
    append_kernel_names(out, log.names[entry.name_id - 1]);
    append_kernel_extra(out, kh, hi < log.metas.size() ? &log.metas[hi] : nullptr);
    out.push_back('}');
  }
  out += "},\"procs\":[";
  for (size_t i = 0; i < log.procs.size(); ++i) {
    n = std::snprintf(buf, sizeof(buf), "%s{\"pid\":%u,\"ppid\":%u}", i ? "," : "",
                      log.procs[i].pid, log.procs[i].ppid);
    out.append(buf, static_cast<size_t>(n));
  }
  out += "]}";
  return out;
}

}
