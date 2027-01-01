#pragma once
#include <atomic>
#include <thread>
#include <vector>

#include "ipc/ring.h"

namespace cuproof {

class NvmlPoller {
 public:
  NvmlPoller(EnvSnapshot& env, std::atomic<uint64_t>* active_mask = nullptr);
  ~NvmlPoller();
  void start(uint32_t interval_ms = 200);
  void stop();

 private:
  void sample();
  EnvSnapshot& env_;
  std::atomic<uint64_t>* active_mask_ = nullptr;
  void* lib_ = nullptr;
  void* fn_clk_ = nullptr;
  void* fn_tmp_ = nullptr;
  void* fn_pwr_ = nullptr;
  void* fn_gen_ = nullptr;
  void* fn_wid_ = nullptr;
  void* fn_ecc_ = nullptr;
  void* fn_thr_ = nullptr;
  std::vector<void*> devs_;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

}
