#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>

#include "inject/pm_sampler.h"
#include "inject/vm.h"
#include "ipc/ring.h"

namespace cuproof {

class CuptiAdapter {
 public:
  CuptiAdapter(SingleWriterRing& ring, FastPathVM& vm);
  ~CuptiAdapter();
  bool start(uint32_t sample_pct = 100);
  void flush_and_stop();
  static void watch_secondary_launches(SingleWriterRing& ring);

 private:
  SingleWriterRing& ring_;
  FastPathVM& vm_;
  NameWriter names_;
  void* lib_ = nullptr;
  bool active_ = false;
  std::atomic<bool> sampling_{false};
  std::atomic<bool> watchdog_running_{false};
  std::mutex mu_;
  void anchor_clock();
  void run_budget(double max_pct, double cupti_ns);
  std::thread sampler_;
  std::thread watchdog_;
  PmSampler pm_;
};

}
