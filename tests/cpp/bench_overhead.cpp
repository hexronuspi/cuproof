#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <string>

#include "inject/vm.h"
#include "ipc/ring.h"

using namespace cuproof;

int main() {
  std::string shm = "/cuproof-bench-" + std::to_string(getpid());
  auto ring = SingleWriterRing::create(shm.c_str(), 1 << 16, RingMode::FlightRecorder);
  if (!ring) return 1;

  auto& pt = ring->predicates();
  pt.warmup_steps = 20;
  pt.rules[0] = {1, PredOp::Gt, PredMetric::BaselineRatio, 0, 0, 1.5, "flash_*"};
  pt.count.store(1, std::memory_order_release);

  NameWriter names(ring->names());
  FastPathVM vm(*ring);
  const char* k[4] = {"flash_attn_fwd", "gemm_bf16_nt", "rms_norm_f32", "rope_apply"};
  constexpr uint32_t kBatch = 256, kIters = 4000;
  uint32_t nrules = pt.count.load(std::memory_order_acquire);
  uint32_t warmup = pt.warmup_steps;

  auto t0 = std::chrono::steady_clock::now();
  for (uint32_t it = 0; it < kIters; ++it) {
    auto bw = ring->begin_batch(kBatch);
    for (uint32_t i = 0; i < kBatch; ++i) {
      uint32_t nid = names.intern_cstr(k[i & 3]);
      uint32_t dur = 10000 + (i & 255);
      uint32_t flags = vm.eval_fast(bw.next_id(), nid, dur, nrules, warmup);
      bw.write_raw((static_cast<uint64_t>(it) * kBatch + i) * 1000, 0, nid, 0, 0, 0, 0, 0, 0,
                   EventKind::Kernel, flags, dur);
    }
    bw.commit();
  }
  auto t1 = std::chrono::steady_clock::now();
  double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  double per_kernel = ns / static_cast<double>(kBatch * kIters);
  std::printf("cuproof_fast_path_ns_per_kernel=%.2f\n", per_kernel);
  shm_unlink(shm.c_str());
  return per_kernel <= 100.0 ? 0 : 2;
}
