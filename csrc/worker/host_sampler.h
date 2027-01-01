#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace cuproof {

struct HostSampler {
  virtual ~HostSampler() = default;
  virtual void drain(std::string& out, int64_t clock_shift_ns) = 0;
  int error = 0;
};

std::unique_ptr<HostSampler> open_host_sampler(uint32_t pid, uint32_t hz, bool ebpf, int& error);

}
