#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "inject/vm.h"
#include "ipc/ring.h"
#include "worker/cplog.h"

using namespace cuproof;

int main() {
  std::string shm = "/cuproof-ipc-test-" + std::to_string(getpid());
  auto ring = SingleWriterRing::create(shm.c_str(), 1024, RingMode::FlightRecorder);
  assert(ring);
  ring->header().cupti_status.store(static_cast<uint32_t>(CuptiStatus::Ok));

  auto& pt = ring->predicates();
  pt.warmup_steps = 20;
  pt.rules[0] = {1, PredOp::Gt, PredMetric::BaselineRatio, 0, 0, 1.5, "flash_*"};
  pt.count.store(1, std::memory_order_release);

  NameWriter names(ring->names());
  FastPathVM vm(*ring);
  const char* kname = "flash_attn_fwd";
  std::vector<EventRecord> batch;
  uint64_t epoch_ns = 1735280000000000000ull;
  for (uint32_t i = 0; i < 40; ++i) {
    EventRecord e{};
    e.timestamp_ns = epoch_ns + 1500ull * i;
    e.name_id = names.intern_cstr(kname);
    e.kind = EventKind::Kernel;
    e.duration_ns = (i == 35) ? 50000u : 10000u;
    batch.push_back(e);
  }
  vm.process_batch(batch);
  ring->push_batch(batch);
  ring->mark_closed();

  const KernelHist* kh = ring->hists().get(batch[0].name_id);
  assert(kh && kh->count == 40);
  uint32_t p50 = kh->percentile(0.5);
  assert(p50 >= 9900 && p50 <= 10100);

  TriggerToken tok{};
  assert(ring->triggers().pop(tok));
  assert(tok.rule_id == 1 && tok.duration_ns == 50000u);

  uint32_t gemm_id = names.intern_cstr("gemm_bf16");
  EventRecord g1{};
  g1.name_id = gemm_id;
  g1.duration_ns = 9000;
  vm.process_batch(std::span<EventRecord>(&g1, 1));
  assert(!ring->triggers().pop(tok));
  pt.rules[1] = {2, PredOp::Gt, PredMetric::DurationNs, 0, 5000, 0.0, "gemm_*"};
  pt.count.store(2, std::memory_order_release);
  vm.process_batch(std::span<EventRecord>(&g1, 1));
  assert(ring->triggers().pop(tok) && tok.rule_id == 2);

  std::string log_path = "/tmp/cuproof_test_" + std::to_string(getpid()) + ".cplog";
  std::string pf_path = "/tmp/cuproof_test_" + std::to_string(getpid()) + ".json";
  assert(write_cplog(log_path, *ring, batch));

  CplogData loaded;
  assert(read_cplog(log_path, loaded));
  assert(loaded.hists.size() == 2 && loaded.events.size() == 40);
  assert(export_perfetto_json(loaded, pf_path));

  std::ifstream pf(pf_path);
  std::ostringstream pfs;
  pfs << pf.rdbuf();
  std::string pf_text = pfs.str();
  assert(pf_text.find("\"name\":\"flash_attn_fwd\"") != std::string::npos);
  assert(pf_text.find("\"ts\":0.000") != std::string::npos);
  assert(pf_text.find("\"ts\":1.500") != std::string::npos);
  assert(pf_text.find("\"ts\":3.000") != std::string::npos);

  std::string js = cplog_summary_json(loaded);
  assert(js.find("\"cupti_status\":1") != std::string::npos);

  std::remove(log_path.c_str());
  std::remove(pf_path.c_str());
  shm_unlink(shm.c_str());
}
