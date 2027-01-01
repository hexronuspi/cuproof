#include <sys/mman.h>
#include "worker/symbols.h"
#include <cstring>
#include <cstddef>
#include <zlib.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "inject/allocator.h"
#include "inject/capture.h"
#include "inject/vm.h"
#include "worker/bundle.h"
#include "worker/cplog.h"

using namespace cuproof;

static std::string tag(const char* s) { return "/cuproof-edge-" + std::string(s) + std::to_string(getpid()); }

static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

static void ring_open_and_create() {
  for (uint64_t cap : {0, 1, 32, 63, 65, 100}) assert(!SingleWriterRing::create(tag("bad").c_str(), cap));
  assert(!SingleWriterRing::open(tag("missing").c_str()));
  auto name = tag("dup");
  auto ring = SingleWriterRing::create(name.c_str(), 64);
  assert(ring && !SingleWriterRing::create(name.c_str(), 64) && SingleWriterRing::open(name.c_str()));
  EventRecord e;
  assert(!ring->pop(e));
  ring->header().magic.store(1);
  assert(!SingleWriterRing::open(name.c_str()));
  shm_unlink(name.c_str());
}

static void histogram() {
  constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
  for (uint32_t ns : {0u, 1u, 63u, 64u, 65u, 127u, 128u, 1u << 31, kMax}) {
    uint32_t b = KernelHist::bucket_of(ns);
    assert(b < KernelHist::kBuckets && KernelHist::bucket_lo(b) <= ns);
    assert(ns - KernelHist::bucket_lo(b) < KernelHist::bucket_width(b));
  }
  KernelHist h{};
  assert(h.percentile(0.5) == 0);
  std::mt19937 rng(7);
  std::lognormal_distribution<double> dist(10.0, 1.5);
  std::vector<uint32_t> v(100000);
  for (auto& x : v) h.record(x = static_cast<uint32_t>(dist(rng)));
  std::sort(v.begin(), v.end());
  for (double p : {0.0, 0.5, 0.95, 0.99, 1.0}) {
    double exact = v[static_cast<size_t>(p * (v.size() - 1))];
    assert(std::abs(h.percentile(p) - exact) <= exact * 0.02 + 1);
  }
}

static void globs() {
  auto m = PredicateTable::glob_match;
  assert(m("*", "") && m("", "") && !m("", "a") && m("a*b*c", "aXXbYYc") && !m("a*b*c", "aXXbYY"));
  assert(m("?", "a") && !m("?", "") && m("**a**", "bab") && m("*aab", "aaaaab") && !m("A", "a"));
}

static void names_and_predicates() {
  auto name = tag("vm");
  auto ring = SingleWriterRing::create(name.c_str(), 64);
  NameWriter names(ring->names());
  std::string dup = "same";
  assert(names.intern_cstr("same") == names.intern_cstr(dup.c_str()) && names.intern_cstr(nullptr) == 0);

  auto& pt = ring->predicates();
  const PredOp ops[] = {PredOp::Gt, PredOp::Ge, PredOp::Lt, PredOp::Le};
  for (uint32_t i = 0; i < 4; ++i) pt.rules[i] = {i + 1, ops[i], PredMetric::DurationNs, 0, 100, 0.0, "k*"};
  pt.rules[4] = {5, PredOp::Ge, PredMetric::GpuIdleGap, 0, 1, 0.0, "*"};
  pt.rules[5] = {6, PredOp::Ge, PredMetric::CollectiveStall, 0, 1, 0.0, "*"};
  pt.count.store(6);
  FastPathVM vm(*ring);
  vm.sync_rules(6);
  auto fired = [&](uint32_t id, uint32_t dur) {
    vm.eval_fast(0, id, dur, 6, 0);
    std::vector<uint32_t> out;
    for (TriggerToken t; ring->triggers().pop(t);) out.push_back(t.rule_id);
    return out;
  };
  using V = std::vector<uint32_t>;
  for (uint32_t i = 0; i < 2100; ++i) names.intern("f" + std::to_string(i));
  for (uint32_t id : {names.intern("k_cached"), names.intern("k")}) {
    for (int rep = 0; rep < 2; ++rep)
      assert(fired(id, 99) == V({3, 4}) && fired(id, 100) == V({2, 4}) && fired(id, 101) == V({1, 2}));
  }
  assert(fired(0, 500).empty() && fired(names.intern("other"), 500).empty());

  while (names.intern(std::to_string(ring->names().count.load()))) {}
  assert(ring->names().count.load() == NameTable::kMaxNames && names.intern("same"));
  assert(ring->names().get(ring->names().count.load() + 1).empty());
  shm_unlink(name.c_str());
}

static void trigger_queue() {
  static TriggerQueue q{};
  constexpr uint64_t kPer = 50000;
  std::vector<std::thread> ts;
  std::atomic<int> live{4};
  for (uint32_t t = 0; t < 4; ++t)
    ts.emplace_back([&, t] {
      for (uint64_t i = 0; i < kPer; ++i) q.push({i, t, 0, 0, 0});
      --live;
    });
  uint64_t got = 0, next[4]{};
  for (TriggerToken t;;) {
    bool done = live.load() == 0;
    if (q.pop(t)) {
      assert(t.rule_id < 4 && t.event_id >= next[t.rule_id]);
      next[t.rule_id] = t.event_id + 1;
      ++got;
    } else if (done) {
      break;
    }
  }
  for (auto& t : ts) t.join();
  assert(got + q.dropped.load() == 4 * kPer);
}

static void allocations() {
  AllocSnapshot s{};
  AllocMap a;
  a.attach(&s);
  a.on_alloc(0, 8);
  a.on_alloc(0x100, 0);
  a.on_free(0x100);
  a.on_alloc(0x1000, 16);
  a.on_alloc(0x1010, 16, true);
  assert(a.lookup(0x100f)->first == 0x1000 && a.lookup(0x1010)->first == 0x1010);
  assert(!a.lookup(0xfff) && !a.lookup(0x1020) && !a.lookup(0));
  a.on_alloc(0x1000, 8);
  assert(s.current_bytes == 24 && s.peak_bytes == 32 && s.steady_allocs == 1);
  a.on_free(0x1000);
  a.on_free(0x1000);
  assert(s.free_count == 1 && s.current_bytes == 16 && a.count() == 1);
}

static void capture_states() {
  AllocMap a;
  a.on_alloc(0x10000000, 64);
  uint32_t d[3]{1, 1, 1};
  uint64_t p = 0x10000000;
  std::vector<uint8_t> ptr(reinterpret_cast<uint8_t*>(&p), reinterpret_cast<uint8_t*>(&p) + 8);
  std::vector<std::vector<uint8_t>> params{ptr, {1, 2, 3}, {}};
  auto good = [](void* dst, uint64_t, uint64_t n) { return std::memset(dst, 0, n) != nullptr; };
  auto bad = [](void*, uint64_t, uint64_t) { return false; };
  ArmedCapture c;
  assert(!c.on_pre_launch("k", d, d, 0, params, a, good));
  c.arm("k", 2, 64);
  assert(!c.on_pre_launch("x", d, d, 0, params, a, good) && c.status() == CaptureStatus::Armed);
  assert(!c.on_pre_launch("x", d, d, 0, params, a, good) && c.status() == CaptureStatus::Timeout);
  c.arm("k", 2, 63);
  assert(!c.on_pre_launch("k", d, d, 0, params, a, good) && c.status() == CaptureStatus::TooLarge);
  c.arm("k", 2, 64);
  assert(!c.on_pre_launch("k", d, d, 0, params, a, bad) && c.status() == CaptureStatus::NotReproduced);
  c.arm("k", 2, 64);
  assert(c.on_pre_launch("k", d, d, 0, params, a, good) && c.launch().relocs.size() == 1);
  c.rearm_after_fast_match();
  assert(c.status() == CaptureStatus::Armed && c.on_pre_launch("k", d, d, 0, params, a, good));
  c.rearm_after_fast_match();
  assert(c.status() == CaptureStatus::NotReproduced);
}

static void bundles() {
  std::string path = "/tmp" + tag("b");
  CapturedLaunch l, out;
  l.kernel_name = "k";
  l.ptx_or_cubin = "code";
  l.buffers.resize(2);
  l.buffers[1].data.assign(1000, 7);
  l.params = {std::vector<uint8_t>(8, 0)};
  l.relocs = {{0, 0, 1, 0, 1000}};
  uint32_t flags = 0;
  assert(!write_bundle("/nonexistent/x", l));
  assert(write_bundle(path, l, {"key", true}) && !read_bundle(path, out, flags) && read_bundle(path, out, flags, "key"));
  assert(flags == (kBundleEncrypted | kBundleRedacted) && out.buffers[1].data != l.buffers[1].data);
  assert(write_bundle(path, l) && read_bundle(path, out, flags) && out.buffers[1].data == l.buffers[1].data);
  std::ifstream f(path, std::ios::binary);
  std::string good((std::istreambuf_iterator<char>(f)), {});
  auto reads = [&](const std::string& s) {
    std::ofstream(path, std::ios::binary | std::ios::trunc).write(s.data(), static_cast<std::streamsize>(s.size()));
    return read_bundle(path, out, flags);
  };
  for (size_t n = 0; n < good.size(); ++n) assert(!reads(good.substr(0, n)));
  for (size_t i = 0; i < good.size(); ++i) {
    std::string s = good;
    s[i] = static_cast<char>(~s[i]);
    reads(s);
  }
  l.relocs = {{0, 1, 1, 0, 0}};
  assert(write_bundle(path, l) && !read_bundle(path, out, flags));
  std::remove(path.c_str());
}

static void old_bundle_formats() {
  std::string path = "/tmp" + tag("old");
  CapturedLaunch l, out;
  l.is_graph = true;
  l.graph_nodes.resize(1);
  l.graph_nodes[0].kernel_name = "node";
  l.graph_nodes[0].params = {std::vector<uint8_t>(4, 9)};
  uint32_t flags = 0;
  assert(write_bundle(path, l));
  std::ifstream f(path, std::ios::binary);
  std::string s((std::istreambuf_iterator<char>(f)), {});
  constexpr size_t kVersionAt = 8, kRawLenAt = 80, kStoredLenAt = 88, kHeader = 144;
  uint64_t raw_len = 0;
  std::memcpy(&raw_len, s.data() + kRawLenAt, 8);
  std::vector<uint8_t> raw(raw_len), packed(compressBound(raw_len));
  uLongf n = raw_len;
  assert(uncompress(raw.data(), &n, reinterpret_cast<const Bytef*>(s.data() + kHeader), s.size() - kHeader) == Z_OK);
  raw_len -= 8;
  uLongf packed_len = packed.size();
  assert(compress(packed.data(), &packed_len, raw.data(), raw_len) == Z_OK);
  uint64_t stored = packed_len;
  auto save = [&](uint32_t version) {
    std::string h = s.substr(0, kHeader);
    std::memcpy(h.data() + kVersionAt, &version, 4);
    std::memcpy(h.data() + kRawLenAt, &raw_len, 8);
    std::memcpy(h.data() + kStoredLenAt, &stored, 8);
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o << h;
    o.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(stored));
  };
  save(3);
  assert(read_bundle(path, out, flags) && out.graph_nodes.size() == 1);
  assert(out.graph_nodes[0].kernel_name == "node" && out.graph_nodes[0].params == l.graph_nodes[0].params);
  save(2);
  assert(!read_bundle(path, out, flags));
  save(5);
  assert(!read_bundle(path, out, flags));
  std::remove(path.c_str());
}

static void cplog_merge_edges() {
  KernelHist h1{}, h2{}, hempty{};
  h1.record(100);
  h1.record(200);
  h2.record(50);
  h2.record(500);
  h1.merge(hempty);
  assert(h1.count == 2 && h1.min_ns == 100 && h1.max_ns == 200);
  h1.merge(h2);
  assert(h1.count == 4 && h1.min_ns == 50 && h1.max_ns == 500 && h1.sum_ns == 850);

  std::string p_ok = "/tmp/cuproof_me_ok_" + std::to_string(getpid()) + ".cplog";
  std::string p_bad = "/tmp/cuproof_me_bad_" + std::to_string(getpid()) + ".cplog";
  std::string p_out = "/tmp/cuproof_me_out_" + std::to_string(getpid()) + ".cplog";
  CplogData d_ok{}, d_bad{};
  d_ok.header.cupti_status = 1;
  d_ok.header.rank = 0;
  d_ok.header.multi_process_skipped = 1;
  d_ok.header.env.temp_c = 60;
  d_ok.header.env.throttle_reasons = 0x1;
  d_ok.names = {"ncclAllReduce"};
  d_ok.hists.push_back({1, 0, {}});
  d_ok.hists[0].hist.record(1000000);
  EventRecord e0{};
  e0.timestamp_ns = 200;
  e0.name_id = 1;
  e0.device_id = 0;
  e0.duration_ns = 1000000;
  d_ok.events.push_back(e0);

  d_bad = d_ok;
  d_bad.header.cupti_status = 2;
  d_bad.header.rank = 9;
  d_bad.header.multi_process_skipped = 2;
  d_bad.header.env.temp_c = 88;
  d_bad.header.env.throttle_reasons = 0x4;
  d_bad.events[0].timestamp_ns = 100;
  d_bad.events[0].device_id = 1;
  d_bad.events[0].duration_ns = 9000000;
  d_ok.events[0].device_id = 1;
  assert(write_cplog_data(p_ok, d_ok) && write_cplog_data(p_bad, d_bad));

  assert(!merge_cplogs({p_ok, "/tmp/cuproof_nonexistent_xyz.cplog"}, p_out));

  for (const auto& pair : std::vector<std::vector<std::string>>{{p_bad, p_ok}, {p_ok, p_bad}}) {
    assert(merge_cplogs(pair, p_out));
    CplogData m{};
    assert(read_cplog(p_out, m));
    assert(m.header.cupti_status == 2);
    assert(m.header.multi_process_skipped == 3);
    assert(m.header.env.temp_c == 88 && m.header.env.throttle_reasons == 0x5);
    assert(m.events.size() == 2);
    assert(m.events[0].timestamp_ns == 100 && m.events[0].device_id == 9);
    assert(m.events[1].timestamp_ns == 200 && m.events[1].device_id == 0);
    assert(m.hists.size() == 1 && m.hists[0].hist.count == 2);
  }
  std::remove(p_ok.c_str());
  std::remove(p_bad.c_str());
  std::remove(p_out.c_str());
}

__attribute__((noinline)) void symbol_probe(int) { asm volatile(""); }

static void process_symbols() {
  const uint32_t pid = static_cast<uint32_t>(getpid());
  const std::string map = "/tmp/perf-" + std::to_string(pid) + ".map";
  void* jit = mmap(nullptr, 4096, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  const auto at = reinterpret_cast<uint64_t>(jit);
  char line[96];
  std::snprintf(line, sizeof(line), "%lx 40 py::Loader.__next__:/a.py\n", static_cast<unsigned long>(at + 16));
  std::ofstream(map) << line;
  ProcessSymbols s(pid);
  s.refresh();
  assert(s.name(reinterpret_cast<uint64_t>(&symbol_probe) + 1) == "symbol_probe");
  assert(s.name(reinterpret_cast<uint64_t>(&std::snprintf)).find("printf") != std::string::npos);
  assert(s.name(at + 20) == "Loader.__next__" && s.name(at + 200) == "[unknown]" && s.name(1) == "[unknown]");
  std::remove(map.c_str());
  munmap(jit, 4096);
}

static void previous_log_format() {
  const std::string p = "/tmp/cuproof-prev-" + std::to_string(getpid()) + ".cplog";
  CplogData d;
  d.header.sample_pct = 40;
  d.header.effective_sample_pct = 12.5f;
  d.header.budget_throttled_ms = 700;
  d.names = {"k"};
  assert(write_cplog_data(p, d));
  CplogData now, old;
  assert(read_cplog_meta(p, now) && now.header.effective_sample_pct == 12.5f && now.header.budget_throttled_ms == 700);
  std::string raw = slurp(p);
  raw.erase(offsetof(CplogHeader, effective_sample_pct), sizeof(CplogHeader) - offsetof(CplogHeader, effective_sample_pct));
  const uint32_t ten = 10;
  std::memcpy(raw.data() + 8, &ten, 4);
  std::ofstream(p, std::ios::binary) << raw;
  assert(!read_cplog_meta(p, old));
  raw.resize(raw.size() - 104);
  std::ofstream(p, std::ios::binary) << raw;
  assert(read_cplog_meta(p, old) && old.names == d.names);
  assert(old.header.effective_sample_pct == 40.0f && old.header.budget_throttled_ms == 0);
  std::remove(p.c_str());
}

int main() {
  process_symbols();
  previous_log_format();
  ring_open_and_create();
  histogram();
  globs();
  names_and_predicates();
  trigger_queue();
  allocations();
  capture_states();
  bundles();
  old_bundle_formats();
  cplog_merge_edges();
}
