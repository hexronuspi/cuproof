#pragma once
#include <atomic>
#include <cstdint>
#include <thread>

namespace cuproof {

class PmSampler {
 public:
  void start(void* cupti, uint32_t hz);
  void stop();

 private:
  std::atomic<bool> running_{false};
  std::thread thread_;
};

}
