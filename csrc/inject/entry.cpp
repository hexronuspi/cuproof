#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "inject/cupti_adapter.h"
#include "inject/nvml_poller.h"
#include "inject/vm.h"
#include "ipc/ring.h"

namespace {
struct Runtime {
  uint32_t owner_pid = 0;
  std::optional<cuproof::SingleWriterRing> ring;
  std::unique_ptr<cuproof::FastPathVM> vm;
  std::unique_ptr<cuproof::NvmlPoller> nvml;
  std::unique_ptr<cuproof::CuptiAdapter> cupti;
};

Runtime* g_rt = nullptr;

void shutdown() {
  if (!g_rt || static_cast<uint32_t>(getpid()) != g_rt->owner_pid) return;
  if (g_rt->cupti) g_rt->cupti->flush_and_stop();
  if (g_rt->nvml) g_rt->nvml->stop();
  if (g_rt->ring) g_rt->ring->mark_closed();
}
}

extern "C" __attribute__((visibility("default"))) int InitializeInjection(void) {
  if (g_rt) return 1;
  const char* shm = std::getenv("CUPROOF_SHM");
  if (!shm || !shm[0]) return 1;

  auto open_ring = [&]() -> std::optional<cuproof::SingleWriterRing> {
    const char* create_flag = std::getenv("CUPROOF_SHM_CREATE");
    if (create_flag && std::strcmp(create_flag, "1") == 0) {
      uint64_t cap = 1ull << 16;
      if (const char* cs = std::getenv("CUPROOF_CAPACITY")) cap = std::strtoull(cs, nullptr, 10);
      const char* ms = std::getenv("CUPROOF_MODE");
      auto mode = (ms && std::strcmp(ms, "record") == 0) ? cuproof::RingMode::Record
                                                         : cuproof::RingMode::FlightRecorder;
      return cuproof::SingleWriterRing::create(shm, cap, mode);
    }
    return cuproof::SingleWriterRing::open(shm);
  };
  auto ring = open_ring();
  if (!ring) return 1;
  uint32_t pid = static_cast<uint32_t>(getpid());
  std::optional<cuproof::SingleWriterRing> active;
  if (ring->claim_producer(pid)) {
    active.emplace(std::move(*ring));
  } else {
    const char* mp = std::getenv("CUPROOF_MULTI_PROC");
    if (mp && std::strcmp(mp, "1") == 0) {
      std::string sub_shm = std::string(shm) + "-p" + std::to_string(pid);
      uint64_t cap = ring->header().capacity;
      auto mode = ring->header().mode ? cuproof::RingMode::Record : cuproof::RingMode::FlightRecorder;
      auto sub = cuproof::SingleWriterRing::create(sub_shm.c_str(), cap, mode);
      if (!sub || !sub->claim_producer(pid)) {
        ring->header().multi_process_skipped.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "cuproof: failed to create shm %s (errno=%d; check /dev/shm size)\n",
                     sub_shm.c_str(), errno);
        return 1;
      }
      active.emplace(std::move(*sub));
    } else {
      auto* sec = new cuproof::SingleWriterRing(std::move(*ring));
      cuproof::CuptiAdapter::watch_secondary_launches(*sec);
      return 1;
    }
  }

  auto rt = std::make_unique<Runtime>(Runtime{pid, std::move(active), nullptr, nullptr, nullptr});
  rt->ring->header().producer_ppid = static_cast<uint32_t>(getppid());
  rt->ring->header().rank = -1;
  for (const char* k : {"RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"}) {
    if (const char* v = std::getenv(k); v && v[0]) {
      rt->ring->header().rank = std::atoi(v);
      break;
    }
  }
  rt->vm = std::make_unique<cuproof::FastPathVM>(*rt->ring);
  rt->nvml = std::make_unique<cuproof::NvmlPoller>(rt->ring->header().env,
                                                   &rt->ring->header().active_device_mask);
  rt->nvml->start();
  uint32_t sample_pct = 100;
  if (const char* sp = std::getenv("CUPROOF_SAMPLE_PCT"))
    sample_pct = static_cast<uint32_t>(std::strtoul(sp, nullptr, 10));
  rt->cupti = std::make_unique<cuproof::CuptiAdapter>(*rt->ring, *rt->vm);
  rt->cupti->start(sample_pct);
  g_rt = rt.release();
  std::atexit(shutdown);
  return 1;
}
