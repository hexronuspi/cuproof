#include "inject/nvml_poller.h"

#include <dlfcn.h>

#include <chrono>
#include <cstring>
#include <string>

namespace cuproof {

namespace {
using NvmlRet = int;
using NvmlDev = void*;
using FnInit = NvmlRet (*)();
using FnShut = NvmlRet (*)();
using FnCount = NvmlRet (*)(unsigned int*);
using FnGetDev = NvmlRet (*)(unsigned int, NvmlDev*);
using FnGetDevUuid = NvmlRet (*)(const char*, NvmlDev*);
using FnName = NvmlRet (*)(NvmlDev, char*, unsigned int);
using FnDriver = NvmlRet (*)(char*, unsigned int);
using FnCudaVer = NvmlRet (*)(int*);
using FnClock = NvmlRet (*)(NvmlDev, int, unsigned int*);
using FnTemp = NvmlRet (*)(NvmlDev, int, unsigned int*);
using FnPower = NvmlRet (*)(NvmlDev, unsigned int*);
using FnPcie = NvmlRet (*)(NvmlDev, unsigned int*);
using FnEcc = NvmlRet (*)(NvmlDev, int, int, unsigned long long*);
using FnThrottle = NvmlRet (*)(NvmlDev, unsigned long long*);
}

NvmlPoller::NvmlPoller(EnvSnapshot& env, std::atomic<uint64_t>* active_mask)
    : env_(env), active_mask_(active_mask) {
  lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) return;
  auto init = reinterpret_cast<FnInit>(dlsym(lib_, "nvmlInit_v2"));
  auto get_cnt = reinterpret_cast<FnCount>(dlsym(lib_, "nvmlDeviceGetCount_v2"));
  auto get_dev = reinterpret_cast<FnGetDev>(dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
  auto get_uuid = reinterpret_cast<FnGetDevUuid>(dlsym(lib_, "nvmlDeviceGetHandleByUUID"));
  unsigned int cnt = 0;
  if (!init || !get_cnt || !get_dev || init() != 0 || get_cnt(&cnt) != 0 || cnt == 0) {
    dlclose(lib_);
    lib_ = nullptr;
    return;
  }
  if (cnt > 16) cnt = 16;
  const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
  if (vis && vis[0]) {
    const char* p = vis;
    while (*p) {
      while (*p == ' ' || *p == '\t') ++p;
      const char* comma = std::strchr(p, ',');
      size_t len = comma ? static_cast<size_t>(comma - p) : std::strlen(p);
      while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t')) --len;
      if (len > 0) {
        NvmlDev d = nullptr;
        if (len >= 4 && (std::memcmp(p, "GPU-", 4) == 0 || std::memcmp(p, "MIG-", 4) == 0)) {
          if (get_uuid) {
            std::string uuid(p, len);
            if (get_uuid(uuid.c_str(), &d) == 0 && d) devs_.push_back(d);
          }
        } else {
          char* end = nullptr;
          unsigned long idx = std::strtoul(p, &end, 10);
          if (end == p + len && idx < cnt && get_dev(static_cast<unsigned int>(idx), &d) == 0 && d)
            devs_.push_back(d);
        }
      }
      if (!comma) break;
      p = comma + 1;
    }
  }
  if (devs_.empty()) {
    for (unsigned int i = 0; i < cnt; ++i) {
      NvmlDev d = nullptr;
      if (get_dev(i, &d) == 0 && d) devs_.push_back(d);
    }
  }
  if (devs_.empty()) {
    dlclose(lib_);
    lib_ = nullptr;
    return;
  }
  EnvSnapshot init_env{};
  init_env.device_count = static_cast<uint32_t>(devs_.size());
  if (auto f = reinterpret_cast<FnName>(dlsym(lib_, "nvmlDeviceGetName")))
    f(devs_[0], init_env.gpu_name, sizeof(init_env.gpu_name));
  if (auto f = reinterpret_cast<FnDriver>(dlsym(lib_, "nvmlSystemGetDriverVersion")))
    f(init_env.driver_version, sizeof(init_env.driver_version));
  if (auto f = reinterpret_cast<FnCudaVer>(dlsym(lib_, "nvmlSystemGetCudaDriverVersion_v2"))) {
    int v = 0;
    if (f(&v) == 0) init_env.cuda_version = static_cast<uint32_t>(v);
  }
  init_env.gpu_name[sizeof(init_env.gpu_name) - 1] = '\0';
  init_env.driver_version[sizeof(init_env.driver_version) - 1] = '\0';
  auto seq_ref = std::atomic_ref<uint32_t>(env_.seq);
  uint32_t s = seq_ref.load(std::memory_order_relaxed);
  seq_ref.store(s + 1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_release);
  copy_env_fields(env_, init_env);
  seq_ref.store(s + 2, std::memory_order_release);
  fn_clk_ = dlsym(lib_, "nvmlDeviceGetClockInfo");
  fn_tmp_ = dlsym(lib_, "nvmlDeviceGetTemperature");
  fn_pwr_ = dlsym(lib_, "nvmlDeviceGetPowerUsage");
  fn_gen_ = dlsym(lib_, "nvmlDeviceGetCurrPcieLinkGeneration");
  fn_wid_ = dlsym(lib_, "nvmlDeviceGetCurrPcieLinkWidth");
  fn_ecc_ = dlsym(lib_, "nvmlDeviceGetTotalEccErrors");
  fn_thr_ = dlsym(lib_, "nvmlDeviceGetCurrentClocksEventReasons");
  sample();
}

NvmlPoller::~NvmlPoller() {
  stop();
  if (lib_) {
    if (auto shut = reinterpret_cast<FnShut>(dlsym(lib_, "nvmlShutdown"))) shut();
    dlclose(lib_);
  }
}

void NvmlPoller::sample() {
  if (!lib_ || devs_.empty()) return;
  auto fn_clk = reinterpret_cast<FnClock>(fn_clk_);
  auto fn_tmp = reinterpret_cast<FnTemp>(fn_tmp_);
  auto fn_pwr = reinterpret_cast<FnPower>(fn_pwr_);
  auto fn_gen = reinterpret_cast<FnPcie>(fn_gen_);
  auto fn_wid = reinterpret_cast<FnPcie>(fn_wid_);
  auto fn_ecc = reinterpret_cast<FnEcc>(fn_ecc_);
  auto fn_thr = reinterpret_cast<FnThrottle>(fn_thr_);

  uint64_t mask = active_mask_ ? active_mask_->load(std::memory_order_relaxed) : 0;
  if (mask == 0) mask = 1ull;
  EnvSnapshot tmp{};
  copy_env_fields(tmp, env_);
  uint64_t ecc_sum = 0;
  for (size_t idx = 0; idx < devs_.size(); ++idx) {
    if (idx < 64 && !(mask & (1ull << idx))) continue;
    void* dev = devs_[idx];
    unsigned int u = 0;
    unsigned long long ull = 0;
    if (fn_clk) {
      if (fn_clk(dev, 1, &u) == 0 && u > 0) {
        tmp.sm_clock_sum_mhz += u;
        tmp.sm_clock_samples += 1;
        tmp.sm_clock_mhz = static_cast<uint32_t>(tmp.sm_clock_sum_mhz / tmp.sm_clock_samples);
      }
      if (fn_clk(dev, 2, &u) == 0 && u > 0) {
        tmp.mem_clock_sum_mhz += u;
        tmp.mem_clock_samples += 1;
        tmp.mem_clock_mhz = static_cast<uint32_t>(tmp.mem_clock_sum_mhz / tmp.mem_clock_samples);
      }
    }
    if (fn_tmp && fn_tmp(dev, 0, &u) == 0 && u > tmp.temp_c) tmp.temp_c = u;
    if (fn_pwr && fn_pwr(dev, &u) == 0 && u > tmp.power_mw) tmp.power_mw = u;
    if (fn_gen && fn_gen(dev, &u) == 0 && (tmp.pcie_gen == 0 || u < tmp.pcie_gen)) tmp.pcie_gen = u;
    if (fn_wid && fn_wid(dev, &u) == 0 && (tmp.pcie_width == 0 || u < tmp.pcie_width)) tmp.pcie_width = u;
    if (fn_ecc && fn_ecc(dev, 1, 0, &ull) == 0) ecc_sum += static_cast<uint64_t>(ull);
    if (fn_thr && fn_thr(dev, &ull) == 0) tmp.throttle_reasons |= static_cast<uint64_t>(ull);
  }
  tmp.ecc_errors = ecc_sum;
  auto seq_ref = std::atomic_ref<uint32_t>(env_.seq);
  uint32_t s = seq_ref.load(std::memory_order_relaxed);
  seq_ref.store(s + 1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_release);
  copy_env_fields(env_, tmp);
  seq_ref.store(s + 2, std::memory_order_release);
}

void NvmlPoller::start(uint32_t interval_ms) {
  if (!lib_ || devs_.empty() || running_.exchange(true)) return;
  thread_ = std::thread([this, interval_ms]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    while (running_.load(std::memory_order_relaxed)) {
      sample();
      std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }
  });
}

void NvmlPoller::stop() {
  if (running_.exchange(false) && thread_.joinable()) thread_.join();
  sample();
}

}
