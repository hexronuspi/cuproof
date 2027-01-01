#include "inject/pm_sampler.h"

#include <cuda.h>
#include <cupti.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "ipc/event.h"

#if __has_include(<cupti_pmsampling.h>)
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>
#define CUPROOF_HAVE_PM 1
#endif

extern "C" void cuproof_inject_events(uint16_t kind, const char* name, const cuproof::InjectedEvent* ev, uint32_t n);

namespace cuproof {
namespace {

void emit(const std::string& name, const std::vector<InjectedEvent>& ev) {
  cuproof_inject_events(static_cast<uint16_t>(EventKind::Telemetry), name.c_str(), ev.data(),
                        static_cast<uint32_t>(ev.size()));
}

bool check(CUptiResult r, const char* stage, uint32_t device) {
  if (r != CUPTI_SUCCESS)
    emit(std::string("pm:error:") + stage, {{0, 0, 0, 0, device, static_cast<uint32_t>(r)}});
  return r == CUPTI_SUCCESS;
}

#ifdef CUPROOF_HAVE_PM
#define CUPROOF_PM_API(X)                 \
  X(cuptiProfilerInitialize)              \
  X(cuptiDeviceGetChipName)               \
  X(cuptiProfilerHostInitialize)          \
  X(cuptiProfilerHostDeinitialize)        \
  X(cuptiProfilerHostConfigAddMetrics)    \
  X(cuptiProfilerHostGetConfigImageSize)  \
  X(cuptiProfilerHostGetConfigImage)      \
  X(cuptiProfilerHostGetNumOfPasses)      \
  X(cuptiProfilerHostEvaluateToGpuValues) \
  X(cuptiPmSamplingGetCounterAvailability) \
  X(cuptiPmSamplingEnable)                \
  X(cuptiPmSamplingDisable)               \
  X(cuptiPmSamplingSetConfig)             \
  X(cuptiPmSamplingStart)                 \
  X(cuptiPmSamplingStop)                  \
  X(cuptiPmSamplingDecodeData)            \
  X(cuptiPmSamplingGetCounterDataSize)    \
  X(cuptiPmSamplingCounterDataImageInitialize) \
  X(cuptiPmSamplingGetCounterDataInfo)    \
  X(cuptiPmSamplingCounterDataGetSampleInfo)

struct Api {
#define X(fn) decltype(&::fn) fn = nullptr;
  CUPROOF_PM_API(X)
#undef X
  bool load(void* lib) {
#define X(name) \
  if (!(name = reinterpret_cast<decltype(name)>(dlsym(lib, #name)))) return false;
    CUPROOF_PM_API(X)
#undef X
    return true;
  }
} api;

#define PM_PARAMS(type, var) \
  type##_Params var{};       \
  var.structSize = type##_Params_STRUCT_SIZE

#define PCT ".avg.pct_of_peak_sustained_elapsed"
const std::vector<std::vector<const char*>> kMetrics = {
    {"TriageCompute.sm__throughput" PCT, "TriageAC.sm__throughput" PCT, "sm__inst_executed_realtime" PCT},
    {"dram__throughput" PCT},
    {"sm__pipe_tensor_cycles_active_realtime" PCT, "sm__pipe_tensor_cycles_active" PCT},
    {"lts__average_t_sector_hit_rate_realtime.pct"},
    {"SM_C.TriageCompute.smsp__warps_issue_stalled_long_scoreboard.avg"},
};
constexpr size_t kHwBufferBytes = 64u << 20;
constexpr double kSysclkGhz = 1.41;

struct Session {
  uint32_t device = 0;
  CUpti_Profiler_Host_Object* host = nullptr;
  CUpti_PmSampling_Object* pm = nullptr;
  std::string chip;
  std::vector<const char*> metrics;
  std::vector<std::string> short_names;
  std::vector<std::vector<InjectedEvent>> rows;
  std::vector<double> values;
  std::vector<uint8_t> availability, config, image;
  bool overflowed = false;

  void close_host() {
    PM_PARAMS(CUpti_Profiler_Host_Deinitialize, d);
    d.pHostObject = host;
    if (host) api.cuptiProfilerHostDeinitialize(&d);
    host = nullptr;
  }

  bool configure(std::vector<const char*>& names) {
    close_host();
    PM_PARAMS(CUpti_Profiler_Host_Initialize, h);
    h.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    h.pChipName = chip.c_str();
    h.pCounterAvailabilityImage = availability.data();
    if (api.cuptiProfilerHostInitialize(&h) != CUPTI_SUCCESS) return false;
    host = h.pHostObject;
    PM_PARAMS(CUpti_Profiler_Host_ConfigAddMetrics, add);
    add.pHostObject = host;
    add.ppMetricNames = names.data();
    add.numMetrics = names.size();
    if (api.cuptiProfilerHostConfigAddMetrics(&add) != CUPTI_SUCCESS) return false;
    PM_PARAMS(CUpti_Profiler_Host_GetConfigImageSize, size);
    size.pHostObject = host;
    if (api.cuptiProfilerHostGetConfigImageSize(&size) != CUPTI_SUCCESS) return false;
    config.resize(size.configImageSize);
    PM_PARAMS(CUpti_Profiler_Host_GetConfigImage, get);
    get.pHostObject = host;
    get.pConfigImage = config.data();
    get.configImageSize = config.size();
    if (api.cuptiProfilerHostGetConfigImage(&get) != CUPTI_SUCCESS) return false;
    PM_PARAMS(CUpti_Profiler_Host_GetNumOfPasses, passes);
    passes.pConfigImage = config.data();
    passes.configImageSize = config.size();
    return api.cuptiProfilerHostGetNumOfPasses(&passes) == CUPTI_SUCCESS && passes.numOfPasses == 1;
  }

  bool pick_metrics() {
    for (const auto& options : kMetrics)
      for (const char* name : options) {
        metrics.push_back(name);
        if (configure(metrics)) break;
        metrics.pop_back();
      }
    return !metrics.empty() && configure(metrics);
  }

  CUptiResult reset_image() {
    PM_PARAMS(CUpti_PmSampling_CounterDataImage_Initialize, init);
    init.pPmSamplingObject = pm;
    init.counterDataSize = image.size();
    init.pCounterData = image.data();
    return api.cuptiPmSamplingCounterDataImageInitialize(&init);
  }

  bool open(uint32_t hz) {
    PM_PARAMS(CUpti_Device_GetChipName, name);
    name.deviceIndex = device;
    if (!check(api.cuptiDeviceGetChipName(&name), "chip_name", device)) return false;
    chip = name.pChipName;
    PM_PARAMS(CUpti_PmSampling_GetCounterAvailability, avail);
    avail.deviceIndex = device;
    if (!check(api.cuptiPmSamplingGetCounterAvailability(&avail), "availability", device)) return false;
    availability.resize(avail.counterAvailabilityImageSize);
    avail.pCounterAvailabilityImage = availability.data();
    if (!check(api.cuptiPmSamplingGetCounterAvailability(&avail), "availability", device)) return false;
    if (!pick_metrics()) return check(CUPTI_ERROR_INVALID_METRIC_NAME, "metrics", device);
    PM_PARAMS(CUpti_PmSampling_Enable, en);
    en.deviceIndex = device;
    if (!check(api.cuptiPmSamplingEnable(&en), "enable", device)) return false;
    pm = en.pPmSamplingObject;
    const bool sysclk = chip == "GA100" || chip.starts_with("TU");
    PM_PARAMS(CUpti_PmSampling_SetConfig, set);
    set.pPmSamplingObject = pm;
    set.configSize = config.size();
    set.pConfig = config.data();
    set.hardwareBufferSize = kHwBufferBytes;
    set.samplingInterval = static_cast<uint64_t>(1e9 / hz * (sysclk ? kSysclkGhz : 1.0));
    set.triggerMode = sysclk ? CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL
                             : CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    if (!check(api.cuptiPmSamplingSetConfig(&set), "set_config", device)) return false;
    PM_PARAMS(CUpti_PmSampling_GetCounterDataSize, size);
    size.pPmSamplingObject = pm;
    size.pMetricNames = metrics.data();
    size.numMetrics = metrics.size();
    size.maxSamples = hz;
    if (!check(api.cuptiPmSamplingGetCounterDataSize(&size), "data_size", device)) return false;
    image.resize(size.counterDataSize);
    if (!check(reset_image(), "data_init", device)) return false;
    short_names.clear();
    short_names.reserve(metrics.size());
    for (const char* m : metrics) {
      std::string_view full(m);
      const size_t unit = full.find("__"), from = full.rfind('.', unit);
      const size_t begin = from == std::string_view::npos ? 0 : from + 1;
      const size_t end = full.find('.', unit);
      short_names.push_back("pm:" + std::string(full.substr(begin, end == std::string_view::npos ? end : end - begin)));
    }
    rows.assign(metrics.size(), {});
    values.assign(metrics.size(), 0.0);
    PM_PARAMS(CUpti_PmSampling_Start, st);
    st.pPmSamplingObject = pm;
    return check(api.cuptiPmSamplingStart(&st), "start", device);
  }

  bool drain() {
    PM_PARAMS(CUpti_PmSampling_DecodeData, dec);
    dec.pPmSamplingObject = pm;
    dec.pCounterDataImage = image.data();
    dec.counterDataImageSize = image.size();
    if (!check(api.cuptiPmSamplingDecodeData(&dec), "decode", device)) return false;
    if (dec.overflow && !overflowed) overflowed = !check(CUPTI_ERROR_OUT_OF_MEMORY, "overflow", device);
    PM_PARAMS(CUpti_PmSampling_GetCounterDataInfo, info);
    info.pCounterDataImage = image.data();
    info.counterDataImageSize = image.size();
    if (!check(api.cuptiPmSamplingGetCounterDataInfo(&info), "data_info", device)) return false;
    for (auto& r : rows) r.clear();
    for (size_t i = 0; i < info.numCompletedSamples; ++i) {
      PM_PARAMS(CUpti_PmSampling_CounterData_GetSampleInfo, when);
      when.pPmSamplingObject = pm;
      when.pCounterDataImage = image.data();
      when.counterDataImageSize = image.size();
      when.sampleIndex = i;
      PM_PARAMS(CUpti_Profiler_Host_EvaluateToGpuValues, eval);
      eval.pHostObject = host;
      eval.pCounterDataImage = image.data();
      eval.counterDataImageSize = image.size();
      eval.rangeIndex = i;
      eval.ppMetricNames = metrics.data();
      eval.numMetrics = metrics.size();
      eval.pMetricValues = values.data();
      if (!check(api.cuptiPmSamplingCounterDataGetSampleInfo(&when), "sample_info", device) ||
          !check(api.cuptiProfilerHostEvaluateToGpuValues(&eval), "evaluate", device))
        return false;
      for (size_t m = 0; m < values.size(); ++m)
        if (std::isfinite(values[m]))
          rows[m].push_back({when.startTimestamp, when.endTimestamp, 0, 0, device,
                             static_cast<uint32_t>(std::clamp(values[m], 0.0, 4e6) * 1000.0)});
    }
    for (size_t m = 0; m < metrics.size(); ++m) {
      if (!rows[m].empty()) emit(short_names[m], rows[m]);
    }
    return check(reset_image(), "data_init", device);
  }

  void close(bool started) {
    PM_PARAMS(CUpti_PmSampling_Stop, st);
    st.pPmSamplingObject = pm;
    if (started && check(api.cuptiPmSamplingStop(&st), "stop", device)) drain();
    PM_PARAMS(CUpti_PmSampling_Disable, off);
    off.pPmSamplingObject = pm;
    if (pm) api.cuptiPmSamplingDisable(&off);
    close_host();
  }
};

PmSampler* g_sampler = nullptr;
pid_t g_owner = 0;

void stop_at_exit() {
  if (getpid() == g_owner) g_sampler->stop();
}

void preload_nvperf(void* cupti) {
  Dl_info info{};
  if (dladdr(dlsym(cupti, "cuptiGetVersion"), &info))
    dlopen((std::filesystem::path(info.dli_fname).parent_path() / "libnvperf_host.so").c_str(), RTLD_NOW);
}

//#un-tested: sampling itself on SM75, SM80, SM86, SM89, SM90, SM100 and SM120
void sample(void* cupti, uint32_t hz, const std::atomic<bool>& running) {
  using namespace std::chrono_literals;
  if (!api.load(cupti)) return void(check(CUPTI_ERROR_NOT_SUPPORTED, "cupti_too_old", 0));
  auto count = reinterpret_cast<decltype(&cuDeviceGetCount)>(dlsym(dlopen("libcuda.so.1", RTLD_LAZY), "cuDeviceGetCount"));
  int devices = 0;
  while (running && count && count(&devices) != CUDA_SUCCESS) std::this_thread::sleep_for(1ms);
  PM_PARAMS(CUpti_Profiler_Initialize, init);
  if (!running || !check(api.cuptiProfilerInitialize(&init), "initialize", 0)) return;
  std::vector<Session> sessions;
  for (int d = 0; d < devices; ++d) {
    Session s;
    s.device = static_cast<uint32_t>(d);
    if (s.open(hz)) sessions.push_back(std::move(s));
    else s.close(false);
  }
  std::atexit(stop_at_exit);
  while (running && !sessions.empty()) {
    for (int t = 0; running && t < 20; ++t) std::this_thread::sleep_for(5ms);
    std::erase_if(sessions, [](Session& s) {
      const bool failed = !s.drain();
      if (failed) s.close(false);
      return failed;
    });
  }
  for (auto& s : sessions) s.close(true);
}
#else
PmSampler* g_sampler = nullptr;
pid_t g_owner = 0;
void preload_nvperf(void*) {}
void sample(void*, uint32_t, const std::atomic<bool>&) { check(CUPTI_ERROR_NOT_SUPPORTED, "cupti_too_old", 0); }
#endif

}

void PmSampler::start(void* cupti, uint32_t hz) {
  g_sampler = this;
  g_owner = getpid();
  preload_nvperf(cupti);
  running_ = true;
  thread_ = std::thread([this, cupti, hz] { sample(cupti, hz, running_); });
}

void PmSampler::stop() {
  running_ = false;
  if (thread_.joinable()) thread_.join();
}

}
