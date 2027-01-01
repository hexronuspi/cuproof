#include "ipc/fatbin.h"
#include "inject/allocator.h"
#include "inject/budget.h"
#include "inject/capture.h"
#include "inject/cupti_adapter.h"
#include "ipc/chacha20.h"

#include <cupti.h>
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cuproof {

namespace {
#if CUPTI_API_VERSION >= 130000
using ActivityKernelRec = CUpti_ActivityKernel11;
using ActivityMemcpyRec = CUpti_ActivityMemcpy6;
using ActivityMemsetRec = CUpti_ActivityMemset4;
using ActivitySyncRec = CUpti_ActivitySynchronization2;
constexpr uint32_t kMinCuptiApiVer = 130000;
constexpr const char* kPrimaryCuptiLib = "libcupti.so.13";
#else
// #un-tested: CUDA 12.x
using ActivityKernelRec = CUpti_ActivityKernel9;
using ActivityMemcpyRec = CUpti_ActivityMemcpy5;
using ActivityMemsetRec = CUpti_ActivityMemset4;
using ActivitySyncRec = CUpti_ActivitySynchronization;
constexpr uint32_t kMinCuptiApiVer = 20;
constexpr const char* kPrimaryCuptiLib = "libcupti.so.12";
#endif

using FnVersion = CUptiResult (*)(uint32_t*);
using FnEnable = CUptiResult (*)(CUpti_ActivityKind);
using FnDisable = CUptiResult (*)(CUpti_ActivityKind);
using FnRegCb = CUptiResult (*)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
using FnNextRec = CUptiResult (*)(uint8_t*, size_t, CUpti_Activity**);
using FnFlush = CUptiResult (*)(uint32_t);
using FnDropped = CUptiResult (*)(CUcontext, uint32_t, size_t*);
using FnSubscribe = CUptiResult (*)(CUpti_SubscriberHandle*, CUpti_CallbackFunc, void*);
using FnUnsubscribe = CUptiResult (*)(CUpti_SubscriberHandle);
using FnEnableCb = CUptiResult (*)(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId);
using FnGraphNodeId = CUptiResult (*)(CUgraphNode, uint64_t*);

struct CorrTag {
  std::atomic<uint32_t> corr_id{0};
  std::atomic<uint32_t> step{0};
  std::atomic<uint32_t> layer_id{0};
  std::atomic<uint32_t> comm_id{0};
};

static constexpr uint32_t kCorrCap = 262144, kCorrMask = kCorrCap - 1;
static constexpr size_t kMaxCubinBytes = 128ull << 20;
static constexpr uint64_t kBudgetWindowNs = 100'000'000;
static constexpr uint64_t kMaxPendingBufs = 16;
static constexpr uint32_t kAnchorTicks = 100;
static constexpr double kDefaultCuptiNs = 600.0;
static constexpr uint64_t kMinHangNs = 500'000'000;

thread_local uint32_t tl_step = 0;
thread_local uint32_t tl_layer_id = 0;
thread_local uint32_t tl_comm_id = 0;
thread_local bool tl_in_internal_op = false;
thread_local uint64_t tl_tmap_replace_old_hash = 0;

inline uint64_t now_mono_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

std::atomic<uint64_t>* g_cpu_ns = nullptr;

struct CpuTimer {
  uint64_t t0;
  CpuTimer() : t0(g_cpu_ns ? now_mono_ns() : 0) {}
  ~CpuTimer() {
    if (t0) g_cpu_ns->fetch_add(now_mono_ns() - t0, std::memory_order_relaxed);
  }
};

struct InternalOpGuard {
  bool prev;
  InternalOpGuard() : prev(tl_in_internal_op) { tl_in_internal_op = true; }
  ~InternalOpGuard() { tl_in_internal_op = prev; }
};

inline uint64_t fnv1a_64(const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct AdapterCtx {
  SingleWriterRing* ring = nullptr;
  FastPathVM* vm = nullptr;
  NameWriter* names = nullptr;
  FnNextRec next_rec = nullptr;
  FnFlush flush = nullptr;
  FnDropped num_dropped = nullptr;
  FnEnable enable = nullptr;
  FnDisable disable = nullptr;
  FnUnsubscribe unsubscribe = nullptr;
  FnEnableCb enable_cb = nullptr;
  FnGraphNodeId get_graph_node_id = nullptr;
  CUpti_SubscriberHandle sub = nullptr;
  std::atomic<bool> launch_cbs_enabled{false};
  AllocMap allocs;
  TensorMapRegistry tensor_maps;
  GlobalRegistry globals;
  GraphRegistry graphs;
  std::mutex capture_mu;
  ArmedCapture capture;
  std::string capture_raw_path;
  std::atomic<uint32_t> pending_ref_corr{0};
  std::atomic<uint32_t> pending_cap_corr{0};
  std::atomic<uint64_t> pending_cap_cupti_ns{0};
  uint64_t capture_start_ns = 0;
  uint64_t capture_min_dur_ns = 0;
  CUstream capture_stream = nullptr;
  std::atomic<uint32_t> last_cap_seq{0};
  std::atomic<bool> capture_hooks_enabled{false};
  uint32_t cached_aux_nrules = 0;
  bool has_idle_or_stall_rules = false;
  uint64_t last_kernel_end_ns[64]{};
  std::atomic<uint64_t> last_activity_mono_ns{0};
  std::atomic<uint64_t> total_kernels{0};
  std::atomic<uint32_t> max_step{0};
  float last_loss = -1.0f;
  std::mutex cubin_mu;
  struct CubinEntry {
    uint64_t hash;
    std::string data;
  };
  std::deque<CubinEntry> cubins;
  size_t cubin_bytes = 0;
  std::unordered_map<uint64_t, size_t> cubin_hashes;
  std::unordered_map<std::string, size_t> sym_to_cubin;
  struct ModuleImage {
    const void* wrapper;
    std::string ptx;
  };
  std::unordered_map<uintptr_t, ModuleImage> images;
  std::unordered_map<std::string, uintptr_t> sym_to_image;
  std::mutex graph_tag_mu;
  std::unordered_map<uint64_t, uint32_t> graph_node_layers;
  std::atomic<bool> tag_hooks_enabled{false};
  std::atomic<CorrTag*> corr_tags{nullptr};
  std::mutex corr_tags_mu;
  CorrTag* ensure_corr_tags() {
    CorrTag* p = corr_tags.load(std::memory_order_acquire);
    if (__builtin_expect(p != nullptr, 1)) return p;
    std::lock_guard<std::mutex> lk(corr_tags_mu);
    p = corr_tags.load(std::memory_order_relaxed);
    if (!p) {
      p = new CorrTag[kCorrCap]();
      corr_tags.store(p, std::memory_order_release);
    }
    return p;
  }
  std::mutex discovered_mods_mu;
  std::unordered_set<uintptr_t> discovered_mods;
  using FnFuncName = CUresult (*)(const char**, CUfunction);
  using FnFuncModule = CUresult (*)(CUmodule*, CUfunction);
  using FnKernelName = CUresult (*)(const char**, CUkernel);
  using FnKernelGetFunc = CUresult (*)(CUfunction*, CUkernel);
  using FnFuncParamInfo = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
  using FnKernelParamInfo = CUresult (*)(CUkernel, size_t, size_t*, size_t*);
  using FnModGetGlobal = CUresult (*)(CUdeviceptr*, size_t*, CUmodule, const char*);
  using FnLibGetGlobal = CUresult (*)(CUdeviceptr*, size_t*, CUlibrary, const char*);
  using FnGraphNodeGetParams = CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
  using FnGraphNodeGetAttr = CUresult (*)(CUgraphNode, CUkernelNodeAttrID, CUkernelNodeAttrValue*);
  using FnGraphMemsetGetParams = CUresult (*)(CUgraphNode, CUDA_MEMSET_NODE_PARAMS*);
  using FnGraphGetNodes = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
  using FnGraphGetEdges = CUresult (*)(CUgraph, CUgraphNode*, CUgraphNode*, size_t*);
  using FnGraphNodeGetType = CUresult (*)(CUgraphNode, CUgraphNodeType*);
  using FnGraphChildGraphGet = CUresult (*)(CUgraphNode, CUgraph*);
  using FnStreamIsCapturing = CUresult (*)(CUstream, CUstreamCaptureStatus*);
  using FnDtoH = CUresult (*)(void*, CUdeviceptr, size_t);
  using FnMemcpy = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
  using FnCtxSync = CUresult (*)();
  using FnStreamSync = CUresult (*)(CUstream);
  FnFuncName fn_func_name = nullptr;
  FnFuncModule fn_func_module = nullptr;
  FnKernelName fn_kernel_name = nullptr;
  FnKernelGetFunc fn_kernel_get_func = nullptr;
  FnFuncParamInfo fn_func_param_info = nullptr;
  FnKernelParamInfo fn_kernel_param_info = nullptr;
  FnModGetGlobal fn_mod_get_global = nullptr;
  FnLibGetGlobal fn_lib_get_global = nullptr;
  FnGraphNodeGetParams fn_graph_node_get_params = nullptr;
  FnGraphNodeGetAttr fn_graph_node_get_attr = nullptr;
  FnGraphMemsetGetParams fn_graph_memset_get_params = nullptr;
  FnGraphGetNodes fn_graph_get_nodes = nullptr;
  FnGraphGetEdges fn_graph_get_edges = nullptr;
  FnGraphNodeGetType fn_graph_node_get_type = nullptr;
  FnGraphChildGraphGet fn_graph_child_graph_get = nullptr;
  FnStreamIsCapturing fn_stream_is_capturing = nullptr;
  FnDtoH fn_dtoh = nullptr;
  FnMemcpy fn_memcpy = nullptr;
  CUresult (*fn_mem_info)(size_t*, size_t*) = nullptr;
  FnCtxSync fn_ctx_sync = nullptr;
  FnStreamSync fn_stream_sync = nullptr;
  static constexpr size_t kBufSize = 256 * 1024;
  static constexpr size_t kPoolCap = 8;
  std::atomic<uint8_t*> pool[kPoolCap]{};
};

AdapterCtx g_ctx;

void set_launch_callbacks(bool on) {
  if (!g_ctx.enable_cb || !g_ctx.sub) return;
  if (g_ctx.launch_cbs_enabled.exchange(on, std::memory_order_acq_rel) == on) return;
  static constexpr CUpti_CallbackId kIds[] = {
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunchWithArguments,
  };
  for (CUpti_CallbackId id : kIds) g_ctx.enable_cb(on, g_ctx.sub, CUPTI_CB_DOMAIN_DRIVER_API, id);
  if (!on) return;
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED);
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE,
                  CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED);
}

void flush_records(uint64_t max_pending) {
  const auto& h = g_ctx.ring->header();
  g_ctx.flush(0);
  const uint64_t done = h.cupti_buffers_completed.load(std::memory_order_acquire);
  if (h.cupti_buffers_requested.load(std::memory_order_acquire) > done + max_pending)
    g_ctx.flush(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
}

void enable_launch_callbacks() { set_launch_callbacks(true); }

void CUPTIAPI on_buffer_request(uint8_t** buffer, size_t* size, size_t* max_records) {
  CpuTimer timer;
  for (auto& slot : g_ctx.pool) {
    uint8_t* p = slot.exchange(nullptr, std::memory_order_acq_rel);
    if (p) {
      *buffer = p;
      *size = AdapterCtx::kBufSize;
      *max_records = 0;
      if (g_ctx.ring)
        g_ctx.ring->header().cupti_buffers_requested.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  *buffer = static_cast<uint8_t*>(std::aligned_alloc(64, AdapterCtx::kBufSize));
  *size = *buffer ? AdapterCtx::kBufSize : 0;
  *max_records = 0;
  if (*buffer && g_ctx.ring)
    g_ctx.ring->header().cupti_buffers_requested.fetch_add(1, std::memory_order_relaxed);
}

void enable_state_callbacks() {
  if (!g_ctx.enable_cb || !g_ctx.sub) return;
  static constexpr CUpti_CallbackId kStateIds[] = {
      CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemCreate,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemMap,
      CUPTI_DRIVER_TRACE_CBID_cuMemUnmap,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged,
      CUPTI_DRIVER_TRACE_CBID_cuMemHostAlloc,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemFreeHost,
      CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemHostUnregister,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary,
      CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,
      CUPTI_DRIVER_TRACE_CBID_cuModuleUnload,
      CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal,
      CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpy,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode,
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphMemsetNodeSetParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemsetNodeSetParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddChildGraphNode,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetEnabled,
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddDependencies,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy,
#if CUDA_VERSION >= 12000
      CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData,
      CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload,
      CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal,
      CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeTiled,
      CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeIm2col,
      CUPTI_DRIVER_TRACE_CBID_cuTensorMapReplaceAddress,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz,
#endif
#if CUDA_VERSION >= 12030
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode,
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams,
      CUPTI_DRIVER_TRACE_CBID_cuGraphAddDependencies_v2,
#endif
  };
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED);
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED);
  g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_RESOURCE,
                  CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED);
  for (CUpti_CallbackId id : kStateIds)
    g_ctx.enable_cb(1, g_ctx.sub, CUPTI_CB_DOMAIN_DRIVER_API, id);
}

void resolve_driver_syms() {
  if (g_ctx.fn_func_name) return;
  void* cu = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!cu) return;
  g_ctx.fn_func_name = reinterpret_cast<AdapterCtx::FnFuncName>(dlsym(cu, "cuFuncGetName"));
  g_ctx.fn_func_module = reinterpret_cast<AdapterCtx::FnFuncModule>(dlsym(cu, "cuFuncGetModule"));
  g_ctx.fn_kernel_name = reinterpret_cast<AdapterCtx::FnKernelName>(dlsym(cu, "cuKernelGetName"));
  g_ctx.fn_kernel_get_func =
      reinterpret_cast<AdapterCtx::FnKernelGetFunc>(dlsym(cu, "cuKernelGetFunction"));
  g_ctx.fn_func_param_info =
      reinterpret_cast<AdapterCtx::FnFuncParamInfo>(dlsym(cu, "cuFuncGetParamInfo"));
  g_ctx.fn_kernel_param_info =
      reinterpret_cast<AdapterCtx::FnKernelParamInfo>(dlsym(cu, "cuKernelGetParamInfo"));
  g_ctx.fn_mod_get_global =
      reinterpret_cast<AdapterCtx::FnModGetGlobal>(dlsym(cu, "cuModuleGetGlobal_v2"));
  g_ctx.fn_lib_get_global =
      reinterpret_cast<AdapterCtx::FnLibGetGlobal>(dlsym(cu, "cuLibraryGetGlobal"));
  g_ctx.fn_graph_node_get_params =
      reinterpret_cast<AdapterCtx::FnGraphNodeGetParams>(dlsym(cu, "cuGraphKernelNodeGetParams_v2"));
  if (!g_ctx.fn_graph_node_get_params) {
    g_ctx.fn_graph_node_get_params =
        reinterpret_cast<AdapterCtx::FnGraphNodeGetParams>(dlsym(cu, "cuGraphKernelNodeGetParams"));
  }
  g_ctx.fn_graph_node_get_attr = reinterpret_cast<AdapterCtx::FnGraphNodeGetAttr>(
      dlsym(cu, "cuGraphKernelNodeGetAttribute"));
  g_ctx.fn_graph_memset_get_params = reinterpret_cast<AdapterCtx::FnGraphMemsetGetParams>(
      dlsym(cu, "cuGraphMemsetNodeGetParams"));
  g_ctx.fn_graph_get_nodes =
      reinterpret_cast<AdapterCtx::FnGraphGetNodes>(dlsym(cu, "cuGraphGetNodes"));
  g_ctx.fn_graph_get_edges =
      reinterpret_cast<AdapterCtx::FnGraphGetEdges>(dlsym(cu, "cuGraphGetEdges"));
  g_ctx.fn_graph_node_get_type =
      reinterpret_cast<AdapterCtx::FnGraphNodeGetType>(dlsym(cu, "cuGraphNodeGetType"));
  g_ctx.fn_graph_child_graph_get =
      reinterpret_cast<AdapterCtx::FnGraphChildGraphGet>(dlsym(cu, "cuGraphChildGraphNodeGetGraph"));
  g_ctx.fn_stream_is_capturing =
      reinterpret_cast<AdapterCtx::FnStreamIsCapturing>(dlsym(cu, "cuStreamIsCapturing"));
  g_ctx.fn_dtoh = reinterpret_cast<AdapterCtx::FnDtoH>(dlsym(cu, "cuMemcpyDtoH_v2"));
  g_ctx.fn_memcpy = reinterpret_cast<AdapterCtx::FnMemcpy>(dlsym(cu, "cuMemcpy"));
  g_ctx.fn_mem_info = reinterpret_cast<CUresult (*)(size_t*, size_t*)>(dlsym(cu, "cuMemGetInfo_v2"));
  g_ctx.fn_ctx_sync = reinterpret_cast<AdapterCtx::FnCtxSync>(dlsym(cu, "cuCtxSynchronize"));
  g_ctx.fn_stream_sync =
      reinterpret_cast<AdapterCtx::FnStreamSync>(dlsym(cu, "cuStreamSynchronize"));
}

void enable_capture_hooks() {
  enable_launch_callbacks();
  if (g_ctx.capture_hooks_enabled.exchange(true, std::memory_order_acq_rel)) return;
  resolve_driver_syms();
  enable_state_callbacks();
}

void poll_dynamic_capture_cmd() {
  if (!g_ctx.ring) return;
  auto& cmd = g_ctx.ring->header().capture_cmd;
  uint32_t seq = cmd.seq.load(std::memory_order_acquire);
  if (__builtin_expect(seq == g_ctx.last_cap_seq.load(std::memory_order_relaxed), 1)) return;
  std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
  if (seq == g_ctx.last_cap_seq.load(std::memory_order_relaxed)) return;
  if (g_ctx.capture.status() == CaptureStatus::Capturing) return;
  g_ctx.last_cap_seq.store(seq, std::memory_order_release);
  enable_capture_hooks();
  g_ctx.capture_raw_path.assign(cmd.raw_path, strnlen(cmd.raw_path, sizeof(cmd.raw_path)));
  g_ctx.capture_min_dur_ns = cmd.min_duration_ns;
  g_ctx.capture.arm(std::string(cmd.name_glob, strnlen(cmd.name_glob, sizeof(cmd.name_glob))),
                    cmd.timeout_launches, cmd.max_bytes);
  g_ctx.ring->header().capture_status.store(static_cast<uint32_t>(CaptureStatus::Armed),
                                            std::memory_order_release);
}

uint64_t cupti_now_ns() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return static_cast<uint64_t>(t.tv_sec * 1000000000ll + t.tv_nsec +
                               g_ctx.ring->header().cupti_minus_raw_ns.load(std::memory_order_relaxed));
}

void CUPTIAPI on_buffer_complete(CUcontext ctx, uint32_t stream_id, uint8_t* buffer, size_t, size_t valid_size) {
  if (!buffer) return;
  CpuTimer timer;
  poll_dynamic_capture_cmd();
  if (g_ctx.ring)
    g_ctx.ring->header().cupti_buffers_completed.fetch_add(1, std::memory_order_relaxed);
  if (g_ctx.num_dropped && g_ctx.ring) {
    size_t drp = 0;
    if (g_ctx.num_dropped(ctx, stream_id, &drp) == CUPTI_SUCCESS && drp > 0)
      g_ctx.ring->header().cupti_dropped.fetch_add(drp, std::memory_order_relaxed);
  }
  if (valid_size > 0 && g_ctx.next_rec && g_ctx.ring) {
    const auto& preds = g_ctx.ring->predicates();
    uint32_t nrules = preds.count.load(std::memory_order_acquire);
    auto vmg = g_ctx.vm->lock_batch();
    vmg.sync_rules(nrules);
    if (__builtin_expect(nrules != g_ctx.cached_aux_nrules, 0)) {
      bool aux = false;
      for (uint32_t r = 0; r < nrules && r < PredicateTable::kMaxRules; ++r) {
        auto m = preds.rules[r].metric;
        if (m == PredMetric::GpuIdleGap || m == PredMetric::CollectiveStall) {
          aux = true;
          break;
        }
      }
      g_ctx.has_idle_or_stall_rules = aux;
      g_ctx.cached_aux_nrules = nrules;
    }
    uint32_t warmup = preds.warmup_steps;
    bool check_tags = g_ctx.tag_hooks_enabled.load(std::memory_order_acquire);
    bool check_aux = g_ctx.has_idle_or_stall_rules;
    bool cap_on = g_ctx.capture_hooks_enabled.load(std::memory_order_relaxed);
    uint64_t dev_mask = 0;
    uint64_t kcount = 0;
    const char* last_name = nullptr;
    uint32_t last_nid = 0;
    CorrTag* ctags = check_tags ? g_ctx.corr_tags.load(std::memory_order_acquire) : nullptr;
    const bool toggled = g_cpu_ns || g_ctx.ring->header().sample_pct < 100;
    auto bw = g_ctx.ring->begin_batch(4096);
    auto emit_kernel = [&](const ActivityKernelRec* k) {
      if (__builtin_expect(!k->end, 0)) {
        if (!toggled) g_ctx.ring->header().cupti_dropped.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      ++kcount;
      uint32_t name_id;
      if (__builtin_expect(k->name == last_name && last_name != nullptr, 1)) {
        name_id = last_nid;
      } else {
        name_id = g_ctx.names->intern_cstr(k->name);
        last_name = k->name;
        last_nid = name_id;
      }
      uint32_t dev = k->deviceId < 64 ? k->deviceId : 0;
      if (k->deviceId < 64) dev_mask |= (1ull << k->deviceId);
      uint32_t flags = k->graphId ? kFlagGraphNode : kFlagNone;
      uint64_t dur = k->end >= k->start ? (k->end - k->start) : 0;
      if (__builtin_expect(cap_on, 0)) {
        uint32_t want_corr = g_ctx.pending_cap_corr.load(std::memory_order_relaxed);
        if (want_corr != 0 && k->correlationId == want_corr)
          g_ctx.pending_cap_cupti_ns.store(dur ? dur : 1, std::memory_order_release);
      }
      uint32_t dur32 = dur > 0xffffffffull ? (flags |= kFlagDurationOverflow, 0xffffffffu)
                                           : static_cast<uint32_t>(dur);
      flags |= vmg.eval_fast(bw.next_id(), name_id, dur, nrules, warmup);
      uint64_t qns = (k->queued && k->start >= k->queued)
                         ? (k->start - k->queued)
                         : ((k->submitted && k->start >= k->submitted) ? (k->start - k->submitted) : 0);
      uint32_t smem = static_cast<uint32_t>(std::max<int32_t>(0, k->staticSharedMemory) +
                                            std::max<int32_t>(0, k->dynamicSharedMemory));
      vmg.record_meta(name_id, static_cast<uint32_t>(std::max(0, k->gridX)),
                      static_cast<uint32_t>(std::max(0, k->gridY)),
                      static_cast<uint32_t>(std::max(0, k->gridZ)),
                      static_cast<uint32_t>(std::max(0, k->blockX)),
                      static_cast<uint32_t>(std::max(0, k->blockY)),
                      static_cast<uint32_t>(std::max(0, k->blockZ)), k->registersPerThread, smem, qns,
                      k->graphId != 0, flags);
      if (__builtin_expect(check_aux, 0)) {
        uint64_t& last_end = g_ctx.last_kernel_end_ns[dev];
        uint64_t gap_ns = (last_end > 0 && k->start > last_end) ? (k->start - last_end) : 0;
        if (k->end > last_end) last_end = k->end;
        for (uint32_t r = 0; r < nrules && r < PredicateTable::kMaxRules; ++r) {
          const auto& p = preds.rules[r];
          if (p.metric == PredMetric::GpuIdleGap && gap_ns >= p.threshold_ns) {
            g_ctx.ring->triggers().push({bw.next_id(), p.rule_id, name_id, gap_ns, 0});
          } else if (p.metric == PredMetric::CollectiveStall && dur >= p.threshold_ns &&
                     PredicateTable::glob_match(p.name_glob, k->name)) {
            g_ctx.ring->triggers().push({bw.next_id(), p.rule_id, name_id, dur, 0});
          }
        }
      }
      uint32_t step_id = 0, layer_id = 0, comm_id = 0;
      if (__builtin_expect(check_tags, 0)) {
        if (ctags) {
          uint32_t base = k->correlationId & kCorrMask;
          for (uint32_t p = 0; p < 8; ++p) {
            auto& slot = ctags[(base + p) & kCorrMask];
            if (slot.corr_id.load(std::memory_order_acquire) == k->correlationId) {
              step_id = slot.step.load(std::memory_order_relaxed);
              layer_id = slot.layer_id.load(std::memory_order_relaxed);
              comm_id = slot.comm_id.load(std::memory_order_relaxed);
              if (!k->graphId) {
                uint32_t cid = k->correlationId;
                slot.corr_id.compare_exchange_strong(cid, 0, std::memory_order_release,
                                                     std::memory_order_relaxed);
              }
              break;
            }
          }
        }
        if (k->graphId) {
          std::lock_guard<std::mutex> lk(g_ctx.graph_tag_mu);
          if (auto it = g_ctx.graph_node_layers.find(k->graphNodeId);
              it != g_ctx.graph_node_layers.end() && it->second != 0) {
            layer_id = it->second;
          }
        }
      }
      uint32_t gnode = k->graphId ? static_cast<uint32_t>(k->graphNodeId) : comm_id;
      bw.write_raw(k->start, k->correlationId, name_id, step_id, layer_id, k->streamId, k->graphId,
                   gnode, static_cast<uint16_t>(k->deviceId), EventKind::Kernel, flags, dur32);
      if (__builtin_expect(bw.full(), 0)) {
        bw.commit();
        bw = g_ctx.ring->begin_batch(4096);
      }
    };
    auto emit_aux = [&](const CUpti_Activity* r) {
      if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
        const auto* m = reinterpret_cast<const ActivityMemcpyRec*>(r);
        if (!m->end) return;
        const char* tag = "memcpy:OTHER";
        switch (m->copyKind) {
          case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: tag = "memcpy:H2D"; break;
          case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: tag = "memcpy:D2H"; break;
          case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: tag = "memcpy:D2D"; break;
          case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: tag = "memcpy:P2P"; break;
          case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: tag = "memcpy:H2H"; break;
          default: break;
        }
        uint64_t dur = m->end >= m->start ? (m->end - m->start) : 0;
        uint32_t fl = m->graphId ? kFlagGraphNode : kFlagNone;
        uint32_t dur32 = dur > 0xffffffffull ? (fl |= kFlagDurationOverflow, 0xffffffffu) : static_cast<uint32_t>(dur);
        uint32_t nid = g_ctx.names->intern(tag);
        if (m->deviceId < 64) dev_mask |= (1ull << m->deviceId);
        bw.write_raw(m->start, m->bytes, nid, 0, 0, m->streamId, m->graphId,
                     static_cast<uint32_t>(m->graphNodeId), static_cast<uint16_t>(m->deviceId),
                     EventKind::Memcpy, fl, dur32);
      } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
        const auto* m = reinterpret_cast<const ActivityMemsetRec*>(r);
        if (!m->end) return;
        uint64_t dur = m->end >= m->start ? (m->end - m->start) : 0;
        uint32_t fl = m->graphId ? kFlagGraphNode : kFlagNone;
        uint32_t dur32 = dur > 0xffffffffull ? (fl |= kFlagDurationOverflow, 0xffffffffu) : static_cast<uint32_t>(dur);
        uint32_t nid = g_ctx.names->intern("memset:D");
        if (m->deviceId < 64) dev_mask |= (1ull << m->deviceId);
        bw.write_raw(m->start, m->bytes, nid, 0, 0, m->streamId, m->graphId,
                     static_cast<uint32_t>(m->graphNodeId), static_cast<uint16_t>(m->deviceId),
                     EventKind::Memcpy, fl, dur32);
      } else if (r->kind == CUPTI_ACTIVITY_KIND_SYNCHRONIZATION) {
        const auto* s = reinterpret_cast<const ActivitySyncRec*>(r);
        if (!s->end) return;
        const char* tag = "sync:other";
        switch (s->type) {
          case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_EVENT_SYNCHRONIZE: tag = "sync:event"; break;
          case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT: tag = "sync:stream_wait"; break;
          case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE: tag = "sync:stream"; break;
          case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_CONTEXT_SYNCHRONIZE: tag = "sync:context"; break;
          default: break;
        }
        uint64_t dur = s->end >= s->start ? (s->end - s->start) : 0;
        uint32_t fl = kFlagNone;
        uint32_t dur32 = dur > 0xffffffffull ? (fl |= kFlagDurationOverflow, 0xffffffffu) : static_cast<uint32_t>(dur);
        uint32_t nid = g_ctx.names->intern(tag);
        bw.write_raw(s->start, s->correlationId, nid, 0, 0, s->streamId, 0, 0, 0,
                     EventKind::Sync, fl, dur32);
      } else {
        return;
      }
      if (__builtin_expect(bw.full(), 0)) {
        bw.commit();
        bw = g_ctx.ring->begin_batch(4096);
      }
    };
    CUpti_Activity* rec = nullptr;
    if (__builtin_expect(!check_aux, 1)) {
      while (g_ctx.next_rec(buffer, valid_size, &rec) == CUPTI_SUCCESS) {
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || rec->kind == CUPTI_ACTIVITY_KIND_KERNEL)
          emit_kernel(reinterpret_cast<const ActivityKernelRec*>(rec));
        else
          emit_aux(rec);
      }
    } else {
      static thread_local std::vector<const ActivityKernelRec*> kernels;
      kernels.clear();
      while (g_ctx.next_rec(buffer, valid_size, &rec) == CUPTI_SUCCESS) {
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || rec->kind == CUPTI_ACTIVITY_KIND_KERNEL)
          kernels.push_back(reinterpret_cast<const ActivityKernelRec*>(rec));
        else
          emit_aux(rec);
      }
      if (kernels.size() > 1) {
        std::sort(kernels.begin(), kernels.end(),
                  [](const ActivityKernelRec* a, const ActivityKernelRec* b) { return a->start < b->start; });
      }
      for (const ActivityKernelRec* k : kernels) emit_kernel(k);
    }
    bw.commit();
    if (kcount > 0) {
      g_ctx.total_kernels.fetch_add(kcount, std::memory_order_relaxed);
      g_ctx.last_activity_mono_ns.store(now_mono_ns(), std::memory_order_release);
    }
    if (dev_mask)
      g_ctx.ring->header().active_device_mask.fetch_or(dev_mask, std::memory_order_relaxed);
  }
  for (auto& slot : g_ctx.pool) {
    uint8_t* expected = nullptr;
    if (slot.compare_exchange_strong(expected, buffer, std::memory_order_release,
                                     std::memory_order_relaxed))
      return;
  }
  std::free(buffer);
}

bool write_all(int fd, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  while (n > 0) {
    ssize_t w = ::write(fd, b, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    b += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

struct RawBufWriter {
  int fd;
  bool enc = false;
  ChaCha20 cipher;
  Poly1305 mac;
  uint64_t ct_len = 0;
  uint8_t buf[65536];
  size_t pos = 0;
  explicit RawBufWriter(int f) : fd(f) {}

  bool enable_encryption(const char* hex) {
    uint8_t key[32];
    if (!ChaCha20::parse_key(hex, key)) return false;
    uint8_t nonce[12]{};
    int rfd = ::open("/dev/urandom", O_RDONLY);
    if (rfd < 0) return false;
    ssize_t n = ::read(rfd, nonce, sizeof(nonce));
    ::close(rfd);
    if (n != sizeof(nonce)) return false;
    cipher.init(key, nonce);
    uint8_t otk[32];
    cipher.poly1305_key(otk);
    mac.init(otk);
    for (volatile uint8_t* p = key; p < key + 32; ++p) *p = 0;
    for (volatile uint8_t* p = otk; p < otk + 32; ++p) *p = 0;
    if (!write_all(fd, "CPX2", 4) || !write_all(fd, nonce, sizeof(nonce))) return false;
    enc = true;
    return true;
  }

  bool flush() {
    if (!pos) return true;
    if (enc) {
      cipher.xor_bytes(buf, buf, pos);
      mac.update(buf, pos);
      ct_len += pos;
    }
    bool ok = write_all(fd, buf, pos);
    pos = 0;
    return ok;
  }

  bool finish() {
    if (!flush()) return false;
    if (!enc) return true;
    uint8_t tag[16];
    mac.finish_aead(ct_len, tag);
    return write_all(fd, tag, sizeof(tag));
  }

  bool put(const void* p, size_t n) {
    if (!n) return true;
    const uint8_t* src = static_cast<const uint8_t*>(p);
    if (!enc && n >= sizeof(buf)) {
      if (!flush()) return false;
      return write_all(fd, src, n);
    }
    while (n > 0) {
      size_t room = sizeof(buf) - pos;
      size_t chunk = n < room ? n : room;
      std::memcpy(buf + pos, src, chunk);
      pos += chunk;
      src += chunk;
      n -= chunk;
      if (pos == sizeof(buf) && !flush()) return false;
    }
    return true;
  }
};

bool write_raw_capture_file(const std::string& path, const CapturedLaunch& l) {
  int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_NOFOLLOW, 0600);
  if (fd < 0) return false;
  RawBufWriter w{fd};
  if (const char* k = std::getenv("CUPROOF_RAW_KEY"); k && k[0]) {
    if (!w.enable_encryption(k)) {
      ::close(fd);
      ::unlink(path.c_str());
      return false;
    }
  }
  uint32_t klen = static_cast<uint32_t>(l.kernel_name.size());
  uint64_t plen = l.ptx_or_cubin.size();
  uint32_t nbufs = static_cast<uint32_t>(l.buffers.size());
  uint32_t nparams = static_cast<uint32_t>(l.params.size());
  uint32_t nrelocs = static_cast<uint32_t>(l.relocs.size());
  uint8_t extra_flag =
      (l.is_extra_params ? 1 : 0) | (l.is_cooperative ? 2 : 0) | (l.is_graph ? 4 : 0);
  bool ok = w.put(l.grid, sizeof(l.grid)) && w.put(l.block, sizeof(l.block)) &&
            w.put(l.cluster, sizeof(l.cluster)) &&
            w.put(&l.smem_bytes, sizeof(l.smem_bytes)) &&
            w.put(&extra_flag, sizeof(extra_flag)) && w.put(&klen, sizeof(klen)) &&
            w.put(l.kernel_name.data(), klen) && w.put(&plen, sizeof(plen)) &&
            w.put(l.ptx_or_cubin.data(), plen) && w.put(&nbufs, sizeof(nbufs));
  for (size_t i = 0; ok && i < l.buffers.size(); ++i) {
    uint64_t dlen = l.buffers[i].data.size();
    uint64_t rlen = l.buffers[i].ref_data.size();
    ok = w.put(&dlen, 8) && w.put(l.buffers[i].data.data(), dlen) &&
         w.put(&rlen, 8) && w.put(l.buffers[i].ref_data.data(), rlen);
  }
  if (ok) ok = w.put(&nparams, sizeof(nparams));
  for (size_t i = 0; ok && i < l.params.size(); ++i) {
    uint64_t psz = l.params[i].size();
    ok = w.put(&psz, 8) && w.put(l.params[i].data(), psz);
  }
  uint32_t nattrs = static_cast<uint32_t>(l.launch_attrs.size());
  uint32_t ntm = static_cast<uint32_t>(l.tensor_map_relocs.size());
  uint32_t nglobals = static_cast<uint32_t>(l.globals.size());
  uint32_t ngnodes = static_cast<uint32_t>(l.graph_nodes.size());
  uint32_t ngedges = static_cast<uint32_t>(l.graph_edges.size());
  if (ok)
    ok = w.put(&nrelocs, sizeof(nrelocs)) &&
         w.put(l.relocs.data(), l.relocs.size() * sizeof(ParamReloc)) &&
         w.put(&nattrs, sizeof(nattrs)) &&
         w.put(l.launch_attrs.data(), l.launch_attrs.size() * sizeof(LaunchAttr)) &&
         w.put(&ntm, sizeof(ntm)) &&
         w.put(l.tensor_map_relocs.data(), l.tensor_map_relocs.size() * sizeof(TensorMapReloc)) &&
         w.put(&nglobals, sizeof(nglobals));
  for (size_t i = 0; ok && i < l.globals.size(); ++i) {
    uint32_t gnlen = static_cast<uint32_t>(l.globals[i].name.size());
    uint64_t gdlen = l.globals[i].data.size();
    ok = w.put(&gnlen, sizeof(gnlen)) && w.put(l.globals[i].name.data(), gnlen) &&
         w.put(&gdlen, sizeof(gdlen)) && w.put(l.globals[i].data.data(), gdlen);
  }
  if (ok) ok = w.put(&ngnodes, sizeof(ngnodes));
  for (size_t i = 0; ok && i < l.graph_nodes.size(); ++i) {
    const auto& gn = l.graph_nodes[i];
    uint32_t nklen = static_cast<uint32_t>(gn.kernel_name.size());
    uint64_t nplen = gn.ptx_or_cubin.size();
    uint8_t nex = gn.is_extra_params ? 1 : 0;
    uint32_t nnp = static_cast<uint32_t>(gn.params.size());
    uint32_t nnr = static_cast<uint32_t>(gn.relocs.size());
    uint32_t nntm = static_cast<uint32_t>(gn.tensor_map_relocs.size());
    ok = w.put(&nklen, sizeof(nklen)) && w.put(gn.kernel_name.data(), nklen) &&
         w.put(&nplen, sizeof(nplen)) && w.put(gn.ptx_or_cubin.data(), nplen) &&
         w.put(gn.grid, sizeof(gn.grid)) && w.put(gn.block, sizeof(gn.block)) &&
         w.put(&gn.smem_bytes, sizeof(gn.smem_bytes)) && w.put(&nex, sizeof(nex)) &&
         w.put(&nnp, sizeof(nnp));
    for (size_t pi = 0; ok && pi < gn.params.size(); ++pi) {
      uint64_t psz = gn.params[pi].size();
      ok = w.put(&psz, 8) && w.put(gn.params[pi].data(), psz);
    }
    if (ok) {
      uint32_t nnla = static_cast<uint32_t>(gn.launch_attrs.size());
      ok = w.put(&nnr, sizeof(nnr)) && w.put(gn.relocs.data(), gn.relocs.size() * sizeof(ParamReloc)) &&
           w.put(&nntm, sizeof(nntm)) &&
           w.put(gn.tensor_map_relocs.data(), gn.tensor_map_relocs.size() * sizeof(TensorMapReloc)) &&
           w.put(&nnla, sizeof(nnla)) &&
           w.put(gn.launch_attrs.data(), gn.launch_attrs.size() * sizeof(LaunchAttr));
    }
  }
  if (ok)
    ok = w.put(&ngedges, sizeof(ngedges)) &&
         w.put(l.graph_edges.data(), l.graph_edges.size() * sizeof(GraphEdge));
  const uint32_t name_len = static_cast<uint32_t>(l.gpu_name.size()), nptx = static_cast<uint32_t>(l.ptx_images.size());
  ok = ok && w.put(&l.live_duration_ns, 8) && w.put(&l.sm_arch, 4) && w.put(&name_len, 4) &&
       w.put(l.gpu_name.data(), name_len) && w.put(&nptx, 4);
  for (size_t i = 0; ok && i < l.ptx_images.size(); ++i) {
    const uint64_t n = l.ptx_images[i].size();
    ok = w.put(&n, 8) && w.put(l.ptx_images[i].data(), n);
  }
  ok = ok && w.finish();
  ::close(fd);
  if (!ok) ::unlink(path.c_str());
  return ok;
}

size_t find_cubin_idx_locked(std::string_view sym) {
  std::string key(sym);
  if (auto it = g_ctx.sym_to_cubin.find(key); it != g_ctx.sym_to_cubin.end()) return it->second;
  std::string exact;
  exact.reserve(sym.size() + 2);
  exact.push_back('\0');
  exact.append(sym);
  exact.push_back('\0');
  for (size_t i = g_ctx.cubins.size(); i-- > 0;) {
    if (g_ctx.cubins[i].data.find(exact) != std::string::npos) {
      g_ctx.sym_to_cubin[std::move(key)] = i;
      return i;
    }
  }
  for (size_t i = g_ctx.cubins.size(); i-- > 0;) {
    if (g_ctx.cubins[i].data.find(sym) != std::string::npos) {
      g_ctx.sym_to_cubin[std::move(key)] = i;
      return i;
    }
  }
  return static_cast<size_t>(-1);
}

bool has_cubin_for_symbol(std::string_view sym) {
  std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
  return find_cubin_idx_locked(sym) != static_cast<size_t>(-1);
}

std::string find_cubin_for_symbol(std::string_view sym) {
  std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
  size_t idx = find_cubin_idx_locked(sym);
  return idx != static_cast<size_t>(-1) ? g_ctx.cubins[idx].data : std::string{};
}

void store_cubin(const char* ptr, size_t sz) {
  if (!ptr || sz == 0 || sz > kMaxCubinBytes) return;
  uint64_t h = fnv1a_64(ptr, sz) ^ (static_cast<uint64_t>(sz) << 32);
  std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
  if (g_ctx.cubin_hashes.find(h) != g_ctx.cubin_hashes.end()) return;
  bool evicted = false;
  while (!g_ctx.cubins.empty() && g_ctx.cubin_bytes + sz > kMaxCubinBytes) {
    g_ctx.cubin_hashes.erase(g_ctx.cubins.front().hash);
    g_ctx.cubin_bytes -= g_ctx.cubins.front().data.size();
    g_ctx.cubins.pop_front();
    evicted = true;
  }
  if (evicted) g_ctx.sym_to_cubin.clear();
  g_ctx.cubin_hashes[h] = g_ctx.cubins.size();
  g_ctx.cubins.push_back({h, std::string(ptr, sz)});
  g_ctx.cubin_bytes += sz;
}

void store_image(uintptr_t handle, const void* image) {
  const bool wrapper = image && read_as<uint32_t>(image) == kFatWrapperMagic;
  std::string ptx = wrapper ? std::string{} : extract_ptx(image);
  std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
  if (wrapper || !ptx.empty()) g_ctx.images[handle] = {wrapper ? image : nullptr, std::move(ptx)};
}

void add_ptx(CapturedLaunch& l, const std::string& sym) {
  std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
  const auto s = g_ctx.sym_to_image.find(sym);
  if (s == g_ctx.sym_to_image.end()) return;
  const auto it = g_ctx.images.find(s->second);
  if (it == g_ctx.images.end()) return;
  std::string ptx = it->second.wrapper ? extract_ptx(it->second.wrapper) : it->second.ptx;
  if (!ptx.empty() && std::find(l.ptx_images.begin(), l.ptx_images.end(), ptx) == l.ptx_images.end())
    l.ptx_images.push_back(std::move(ptx));
}

bool on_module_call(CUpti_CallbackId cbid, const CUpti_CallbackData* info) {
  const void* fp = info->functionParams;
  const auto* rv = static_cast<const CUresult*>(info->functionReturnValue);
  const bool done = info->callbackSite == CUPTI_API_EXIT && rv && *rv == CUDA_SUCCESS;
  auto load = [&](const auto* handle, const void* image) {
    if (done && handle) store_image(reinterpret_cast<uintptr_t>(*handle), image);
  };
  auto name = [&](auto handle, const char* sym) {
    if (!done || !sym) return;
    std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
    if (g_ctx.images.contains(reinterpret_cast<uintptr_t>(handle)))
      g_ctx.sym_to_image[sym] = reinterpret_cast<uintptr_t>(handle);
    else
      g_ctx.sym_to_image.erase(sym);
  };
  auto unload = [&](auto handle) {
    if (info->callbackSite != CUPTI_API_ENTER) return;
    std::lock_guard<std::mutex> lk(g_ctx.cubin_mu);
    g_ctx.images.erase(reinterpret_cast<uintptr_t>(handle));
  };
  switch (cbid) {
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData: {
      auto* p = static_cast<const cuModuleLoadData_params*>(fp);
      return load(p->module, p->image), true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx: {
      auto* p = static_cast<const cuModuleLoadDataEx_params*>(fp);
      return load(p->module, p->image), true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary: {
      auto* p = static_cast<const cuModuleLoadFatBinary_params*>(fp);
      return load(p->module, p->fatCubin), true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction: {
      auto* p = static_cast<const cuModuleGetFunction_params*>(fp);
      return name(p->hmod, p->name), true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuModuleUnload:
      return unload(static_cast<const cuModuleUnload_params*>(fp)->hmod), true;
#if CUDA_VERSION >= 12000
    case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData: {
      auto* p = static_cast<const cuLibraryLoadData_params*>(fp);
      return load(p->library, p->code), true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel: {
      auto* p = static_cast<const cuLibraryGetKernel_params*>(fp);
      return name(p->library, p->name), true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload:
      return unload(static_cast<const cuLibraryUnload_params*>(fp)->library), true;
#endif
    default:
      return false;
  }
}

void describe_gpu(CapturedLaunch& l) {
  void* cu = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  auto get_dev = reinterpret_cast<decltype(&cuCtxGetDevice)>(dlsym(cu, "cuCtxGetDevice"));
  auto get_attr = reinterpret_cast<decltype(&cuDeviceGetAttribute)>(dlsym(cu, "cuDeviceGetAttribute"));
  auto get_name = reinterpret_cast<decltype(&cuDeviceGetName)>(dlsym(cu, "cuDeviceGetName"));
  CUdevice dev = 0;
  int major = 0, minor = 0;
  char name[128]{};
  if (!get_dev || !get_attr || !get_name || get_dev(&dev) != CUDA_SUCCESS) return;
  get_attr(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  get_attr(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  get_name(name, sizeof(name) - 1, dev);
  l.sm_arch = static_cast<uint32_t>(major * 10 + minor);
  l.gpu_name = name;
}

inline bool is_steady_alloc() {
  uint32_t st = tl_step ? tl_step : g_ctx.max_step.load(std::memory_order_relaxed);
  return st > 5 || g_ctx.total_kernels.load(std::memory_order_relaxed) > 50;
}

void extract_launch_params(CUfunction fn, CUkernel kern, void** kparams, void** extra,
                           std::vector<std::vector<uint8_t>>& raw_params,
                           std::vector<ParamSpan>& layout, bool& is_extra) {
  raw_params.clear();
  layout.clear();
  is_extra = false;
  if (fn || kern) {
    InternalOpGuard guard;
    for (size_t i = 0; i < 64; ++i) {
      size_t off = 0, sz = 0;
      bool ok = (fn && g_ctx.fn_func_param_info &&
                 g_ctx.fn_func_param_info(fn, i, &off, &sz) == CUDA_SUCCESS) ||
                (kern && g_ctx.fn_kernel_param_info &&
                 g_ctx.fn_kernel_param_info(kern, i, &off, &sz) == CUDA_SUCCESS) ||
                (fn && g_ctx.fn_kernel_param_info &&
                 g_ctx.fn_kernel_param_info(reinterpret_cast<CUkernel>(fn), i, &off, &sz) ==
                     CUDA_SUCCESS);
      if (!ok) break;
      layout.push_back({off, sz});
    }
  }
  if (extra) {
    const uint8_t* ebuf = nullptr;
    size_t esz = 0;
    for (size_t i = 0; i < 64 && extra[i] != CU_LAUNCH_PARAM_END; ++i) {
      if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER && extra[i + 1]) {
        ebuf = static_cast<const uint8_t*>(extra[++i]);
      } else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE && extra[i + 1]) {
        esz = *static_cast<const size_t*>(extra[++i]);
      }
    }
    if (ebuf && esz > 0 && esz <= (1ull << 20)) {
      raw_params.emplace_back(ebuf, ebuf + esz);
      is_extra = true;
    }
  } else if (kparams) {
    for (size_t i = 0; i < layout.size(); ++i) {
      if (!kparams[i]) break;
      const uint8_t* ptr = static_cast<const uint8_t*>(kparams[i]);
      raw_params.emplace_back(ptr, ptr + layout[i].size);
    }
  }
}

bool build_node_info(CUgraph graph, CUfunction fn, CUkernel kern, const uint32_t g[3],
                     const uint32_t b[3], uint32_t smem, void** kparams, void** extra,
                     GraphRegistry::NodeInfo& ni) {
  if (!fn && !kern) return false;
  resolve_driver_syms();
  InternalOpGuard guard;
  if (!fn && kern && g_ctx.fn_kernel_get_func) {
    CUfunction resolved = nullptr;
    if (g_ctx.fn_kernel_get_func(&resolved, kern) == CUDA_SUCCESS && resolved) fn = resolved;
  }
  ni.graph = reinterpret_cast<uintptr_t>(graph);
  ni.fn = reinterpret_cast<uintptr_t>(fn);
  ni.kern = reinterpret_cast<uintptr_t>(kern);
  CUmodule mod = nullptr;
  if (fn && g_ctx.fn_func_module && g_ctx.fn_func_module(&mod, fn) == CUDA_SUCCESS)
    ni.module = reinterpret_cast<uintptr_t>(mod);
  const char* kname = nullptr;
  if (fn && g_ctx.fn_func_name && g_ctx.fn_func_name(&kname, fn) == CUDA_SUCCESS && kname)
    ni.kernel_name = kname;
  else if (kern && g_ctx.fn_kernel_name && g_ctx.fn_kernel_name(&kname, kern) == CUDA_SUCCESS &&
           kname)
    ni.kernel_name = kname;
  std::memcpy(ni.grid, g, sizeof(ni.grid));
  std::memcpy(ni.block, b, sizeof(ni.block));
  ni.smem_bytes = smem;
  extract_launch_params(fn, kern, kparams, extra, ni.params, ni.param_layout, ni.is_extra_params);
  return true;
}

void record_graph_kernel_node(CUgraph graph, CUgraphNode node, CUgraphExec exec, CUfunction fn,
                              CUkernel kern, const uint32_t g[3], const uint32_t b[3],
                              uint32_t smem, void** kparams, void** extra,
                              const CUgraphNode* deps, size_t ndeps, bool update_only = false) {
  if (!node) return;
  GraphRegistry::NodeInfo ni;
  if (!build_node_info(graph, fn, kern, g, b, smem, kparams, extra, ni)) return;
  if (exec) {
    g_ctx.graphs.on_exec_set_params(reinterpret_cast<uintptr_t>(exec),
                                    reinterpret_cast<uintptr_t>(node), std::move(ni));
  } else if (update_only) {
    g_ctx.graphs.on_update_node_params(reinterpret_cast<uintptr_t>(node), std::move(ni));
  } else {
    std::vector<uintptr_t> dvec;
    dvec.reserve(ndeps);
    for (size_t i = 0; i < ndeps; ++i) dvec.push_back(reinterpret_cast<uintptr_t>(deps[i]));
    g_ctx.graphs.on_add_kernel_node(reinterpret_cast<uintptr_t>(graph),
                                    reinterpret_cast<uintptr_t>(node), std::move(ni), dvec.data(),
                                    dvec.size());
  }
}

void discover_module_globals(uintptr_t mod_handle, std::string_view kernel_name) {
  if (!mod_handle || !g_ctx.fn_mod_get_global) return;
  {
    std::lock_guard<std::mutex> lk(g_ctx.discovered_mods_mu);
    if (!g_ctx.discovered_mods.insert(mod_handle).second) return;
  }
  std::string cubin = find_cubin_for_symbol(kernel_name);
  if (cubin.size() < sizeof(Elf64_Ehdr)) return;
  const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(cubin.data());
  if (std::memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_ident[EI_CLASS] != ELFCLASS64) return;
  if (!eh->e_shoff || !eh->e_shnum || eh->e_shentsize != sizeof(Elf64_Shdr) ||
      eh->e_shoff + static_cast<size_t>(eh->e_shnum) * sizeof(Elf64_Shdr) > cubin.size())
    return;
  const auto* shdrs = reinterpret_cast<const Elf64_Shdr*>(cubin.data() + eh->e_shoff);
  CUmodule mod = reinterpret_cast<CUmodule>(mod_handle);
  InternalOpGuard guard;
  for (uint16_t si = 0; si < eh->e_shnum; ++si) {
    if (shdrs[si].sh_type != SHT_SYMTAB || shdrs[si].sh_entsize != sizeof(Elf64_Sym)) continue;
    if (shdrs[si].sh_link >= eh->e_shnum) continue;
    const auto& str_sh = shdrs[shdrs[si].sh_link];
    if (shdrs[si].sh_offset + shdrs[si].sh_size > cubin.size() ||
        str_sh.sh_offset + str_sh.sh_size > cubin.size())
      continue;
    const auto* syms = reinterpret_cast<const Elf64_Sym*>(cubin.data() + shdrs[si].sh_offset);
    size_t nsyms = shdrs[si].sh_size / sizeof(Elf64_Sym);
    const char* strs = cubin.data() + str_sh.sh_offset;
    for (size_t i = 0; i < nsyms; ++i) {
      if (ELF64_ST_TYPE(syms[i].st_info) != STT_OBJECT || syms[i].st_size == 0 ||
          syms[i].st_shndx == SHN_UNDEF || syms[i].st_name >= str_sh.sh_size)
        continue;
      const char* name = strs + syms[i].st_name;
      if (!name[0]) continue;
      CUdeviceptr dptr = 0;
      size_t sz = 0;
      if (g_ctx.fn_mod_get_global(&dptr, &sz, mod, name) == CUDA_SUCCESS && dptr && sz > 0)
        g_ctx.globals.on_get_global(mod_handle, name, static_cast<uint64_t>(dptr), sz);
    }
  }
}

void query_kernel_node_attrs(CUgraphNode node, std::vector<LaunchAttr>& out) {
  out.clear();
#if CUDA_VERSION >= 12000
  if (!node || !g_ctx.fn_graph_node_get_attr) return;
  InternalOpGuard guard;
  CUkernelNodeAttrValue val{};
  if (g_ctx.fn_graph_node_get_attr(node, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &val) ==
          CUDA_SUCCESS &&
      val.clusterDim.x > 0) {
    out.push_back({static_cast<uint32_t>(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION), val.clusterDim.x,
                   val.clusterDim.y, val.clusterDim.z});
  }
  if (g_ctx.fn_graph_node_get_attr(node, CU_LAUNCH_ATTRIBUTE_COOPERATIVE, &val) == CUDA_SUCCESS &&
      val.cooperative != 0) {
    out.push_back({static_cast<uint32_t>(CU_LAUNCH_ATTRIBUTE_COOPERATIVE),
                   static_cast<uint32_t>(val.cooperative), 0, 0});
  }
  if (g_ctx.fn_graph_node_get_attr(node, CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
                                   &val) == CUDA_SUCCESS &&
      val.clusterSchedulingPolicyPreference != CU_CLUSTER_SCHEDULING_POLICY_DEFAULT) {
    out.push_back({static_cast<uint32_t>(CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE),
                   static_cast<uint32_t>(val.clusterSchedulingPolicyPreference), 0, 0});
  }
  if (g_ctx.fn_graph_node_get_attr(node, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                                   &val) == CUDA_SUCCESS &&
      val.programmaticStreamSerializationAllowed != 0) {
    out.push_back({static_cast<uint32_t>(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION),
                   static_cast<uint32_t>(val.programmaticStreamSerializationAllowed), 0, 0});
  }
  if (g_ctx.fn_graph_node_get_attr(node, CU_LAUNCH_ATTRIBUTE_PRIORITY, &val) == CUDA_SUCCESS &&
      val.priority != 0) {
    out.push_back({static_cast<uint32_t>(CU_LAUNCH_ATTRIBUTE_PRIORITY),
                   static_cast<uint32_t>(val.priority), 0, 0});
  }
  if (g_ctx.fn_graph_node_get_attr(node, CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN, &val) ==
          CUDA_SUCCESS &&
      val.memSyncDomain != CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT) {
    out.push_back({static_cast<uint32_t>(CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN),
                   static_cast<uint32_t>(val.memSyncDomain), 0, 0});
  }
#else
  (void)node;
#endif
}

GraphRegistry::NodeInfo make_memset_node_info(CUgraph hGraph, const CUDA_MEMSET_NODE_PARAMS& mp) {
  GraphRegistry::NodeInfo ni;
  ni.graph = reinterpret_cast<uintptr_t>(hGraph);
  ni.kernel_name = "__cuproof_memset__";
  ni.is_memset = true;
  uint64_t dst = static_cast<uint64_t>(mp.dst);
  std::vector<uint8_t> p0(8);
  std::memcpy(p0.data(), &dst, 8);
  std::vector<uint8_t> p1(32);
  uint64_t w = mp.width, h = mp.height, pitch = mp.pitch;
  uint32_t val = mp.value, esz = mp.elementSize;
  std::memcpy(p1.data() + 0, &w, 8);
  std::memcpy(p1.data() + 8, &h, 8);
  std::memcpy(p1.data() + 16, &pitch, 8);
  std::memcpy(p1.data() + 24, &val, 4);
  std::memcpy(p1.data() + 28, &esz, 4);
  ni.params.push_back(std::move(p0));
  ni.params.push_back(std::move(p1));
  return ni;
}

void snapshot_cuda_graph(CUgraph hGraph, GraphRegistry::ExecSnapshot& out, int depth = 0) {
  if (!hGraph || depth > 8 || !g_ctx.fn_graph_get_nodes || !g_ctx.fn_graph_get_edges ||
      !g_ctx.fn_graph_node_get_type || !g_ctx.fn_graph_node_get_params)
    return;
  InternalOpGuard guard;
  size_t nn = 0;
  if (g_ctx.fn_graph_get_nodes(hGraph, nullptr, &nn) != CUDA_SUCCESS || nn == 0 || nn > 4096)
    return;
  std::vector<CUgraphNode> raw_nodes(nn);
  if (g_ctx.fn_graph_get_nodes(hGraph, raw_nodes.data(), &nn) != CUDA_SUCCESS) return;
  std::unordered_map<uintptr_t, std::vector<uintptr_t>> child_roots;
  std::unordered_map<uintptr_t, std::vector<uintptr_t>> child_leaves;
  for (size_t i = 0; i < nn; ++i) {
    CUgraphNodeType nt = CU_GRAPH_NODE_TYPE_EMPTY;
    if (g_ctx.fn_graph_node_get_type(raw_nodes[i], &nt) != CUDA_SUCCESS) continue;
    if (nt == CU_GRAPH_NODE_TYPE_KERNEL) {
      CUDA_KERNEL_NODE_PARAMS np{};
      if (g_ctx.fn_graph_node_get_params(raw_nodes[i], &np) == CUDA_SUCCESS) {
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        GraphRegistry::NodeInfo ni;
        if (build_node_info(hGraph, np.func, np.kern, g, b, np.sharedMemBytes, np.kernelParams,
                            np.extra, ni)) {
          query_kernel_node_attrs(raw_nodes[i], ni.launch_attrs);
          out.nodes.emplace_back(reinterpret_cast<uintptr_t>(raw_nodes[i]), std::move(ni));
        }
      }
    } else if (nt == CU_GRAPH_NODE_TYPE_MEMSET && g_ctx.fn_graph_memset_get_params) {
      CUDA_MEMSET_NODE_PARAMS mp{};
      if (g_ctx.fn_graph_memset_get_params(raw_nodes[i], &mp) == CUDA_SUCCESS) {
        out.nodes.emplace_back(reinterpret_cast<uintptr_t>(raw_nodes[i]),
                               make_memset_node_info(hGraph, mp));
      }
    } else if (nt == CU_GRAPH_NODE_TYPE_GRAPH && g_ctx.fn_graph_child_graph_get) {
      CUgraph child = nullptr;
      if (g_ctx.fn_graph_child_graph_get(raw_nodes[i], &child) == CUDA_SUCCESS && child) {
        GraphRegistry::ExecSnapshot sub;
        snapshot_cuda_graph(child, sub, depth + 1);
        if (!sub.nodes.empty()) {
          std::unordered_set<uintptr_t> has_in, has_out;
          for (const auto& [u, v] : sub.edges) {
            has_out.insert(u);
            has_in.insert(v);
          }
          uintptr_t cid = reinterpret_cast<uintptr_t>(raw_nodes[i]);
          for (const auto& [nid, _] : sub.nodes) {
            if (!has_in.count(nid)) child_roots[cid].push_back(nid);
            if (!has_out.count(nid)) child_leaves[cid].push_back(nid);
          }
          for (auto& kv : sub.nodes) {
            kv.second.parent_child_node = cid;
            out.nodes.push_back(std::move(kv));
          }
          for (const auto& e : sub.edges) out.edges.push_back(e);
        }
      }
    } else if (nt != CU_GRAPH_NODE_TYPE_EMPTY) {
      GraphRegistry::NodeInfo ni;
      ni.graph = reinterpret_cast<uintptr_t>(hGraph);
      ni.is_unsupported = true;
      out.nodes.emplace_back(reinterpret_cast<uintptr_t>(raw_nodes[i]), std::move(ni));
    }
  }
  size_t ne = 0;
  if (g_ctx.fn_graph_get_edges(hGraph, nullptr, nullptr, &ne) == CUDA_SUCCESS && ne > 0 &&
      ne <= 32768) {
    std::vector<CUgraphNode> from(ne), to(ne);
    if (g_ctx.fn_graph_get_edges(hGraph, from.data(), to.data(), &ne) == CUDA_SUCCESS) {
      for (size_t i = 0; i < ne; ++i) {
        uintptr_t u = reinterpret_cast<uintptr_t>(from[i]);
        uintptr_t v = reinterpret_cast<uintptr_t>(to[i]);
        auto uit = child_leaves.find(u);
        auto vit = child_roots.find(v);
        if (uit == child_leaves.end() && vit == child_roots.end()) {
          out.edges.emplace_back(u, v);
        } else {
          std::vector<uintptr_t> us = uit != child_leaves.end() ? uit->second : std::vector<uintptr_t>{u};
          std::vector<uintptr_t> vs = vit != child_roots.end() ? vit->second : std::vector<uintptr_t>{v};
          for (uintptr_t a : us)
            for (uintptr_t b : vs) out.edges.emplace_back(a, b);
        }
      }
    }
  }
}

void on_graph_instantiate_hook(CUgraphExec exec, CUgraph graph) {
  if (!exec || !graph) return;
  resolve_driver_syms();
  GraphRegistry::ExecSnapshot snap;
  snapshot_cuda_graph(graph, snap);
  if (!snap.nodes.empty()) {
    g_ctx.graphs.on_instantiate_snapshot(reinterpret_cast<uintptr_t>(exec), std::move(snap));
  } else {
    g_ctx.graphs.on_instantiate(reinterpret_cast<uintptr_t>(exec),
                                reinterpret_cast<uintptr_t>(graph));
  }
}

bool is_stream_capturing(CUstream stream) {
  if (!g_ctx.fn_stream_is_capturing) return false;
  InternalOpGuard guard;
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  return g_ctx.fn_stream_is_capturing(stream, &st) == CUDA_SUCCESS &&
         st != CU_STREAM_CAPTURE_STATUS_NONE;
}

constexpr uint32_t blocks64(uint64_t bytes) {
  return static_cast<uint32_t>(std::min<uint64_t>((bytes + 63) >> 6, UINT32_MAX));
}

void push_events(EventKind kind, uint32_t name_id, const InjectedEvent* ev, uint32_t n) {
  if (!g_ctx.ring || !g_ctx.vm) return;
  auto guard = g_ctx.vm->lock_batch();
  while (n) {
    auto bw = g_ctx.ring->begin_batch(std::min(n, 1024u));
    for (; n && !bw.full(); --n, ++ev)
      bw.write_raw(ev->ts ? ev->ts : cupti_now_ns(), ev->corr, name_id, ev->step, ev->layer_id, ev->index, 0, 0,
                   0, kind, 0, ev->value);
    bw.commit();
  }
}

void push_memory(EventKind kind, uint64_t ptr, uint32_t blocks) {
  const InjectedEvent ev{0, ptr, tl_step, tl_layer_id, 0, blocks};
  push_events(kind, g_ctx.names->intern("mem:driver"), &ev, 1);
}

void push_oom(uint64_t bytes) {
  size_t free_b = 0, total = 0;
  if (g_ctx.fn_mem_info) {
    InternalOpGuard guard;
    g_ctx.fn_mem_info(&free_b, &total);
  }
  const uint32_t nid = g_ctx.names->intern("mem:oom");
  const InjectedEvent ev{0, bytes, tl_step, tl_layer_id, blocks64(free_b), blocks64(total)};
  push_events(EventKind::Telemetry, nid, &ev, 1);
  g_ctx.ring->triggers().push({0, kOomRuleId, nid, bytes, free_b});
}

bool on_memory_call(CUpti_CallbackId cbid, const CUpti_CallbackData* info) {
  const void* fp = info->functionParams;
  const void* out = nullptr;
  uint64_t ptr = 0, bytes = 0;
  bool frees = false, device = true;
  auto alloc = [&](const auto* p, const void* slot, bool on_device = true) {
    out = slot;
    bytes = p->bytesize;
    device = on_device;
  };
  auto release = [&](auto p, bool on_device = true) {
    ptr = uint64_t(p);
    frees = true;
    device = on_device;
  };
  switch (cbid) {
#define CUPROOF_ALLOC(fn, field, ...)                             \
  case CUPTI_DRIVER_TRACE_CBID_##fn: {                            \
    auto* p = static_cast<const fn##_params*>(fp);                \
    alloc(p, p->field __VA_OPT__(, ) __VA_ARGS__);                \
    break;                                                        \
  }
#define CUPROOF_FREE(fn, field, ...)                                                       \
  case CUPTI_DRIVER_TRACE_CBID_##fn:                                                       \
    release(static_cast<const fn##_params*>(fp)->field __VA_OPT__(, ) __VA_ARGS__);        \
    break;
    CUPROOF_ALLOC(cuMemAlloc_v2, dptr)
    CUPROOF_ALLOC(cuMemAllocAsync, dptr)
    CUPROOF_ALLOC(cuMemAllocAsync_ptsz, dptr)
    CUPROOF_ALLOC(cuMemAllocFromPoolAsync, dptr)
    CUPROOF_ALLOC(cuMemAllocFromPoolAsync_ptsz, dptr)
    CUPROOF_ALLOC(cuMemAllocManaged, dptr, false)
    CUPROOF_ALLOC(cuMemHostAlloc, pp, false)
    CUPROOF_ALLOC(cuMemAllocHost_v2, pp, false)
    CUPROOF_FREE(cuMemFree_v2, dptr)
    CUPROOF_FREE(cuMemFreeAsync, dptr)
    CUPROOF_FREE(cuMemFreeAsync_ptsz, dptr)
    CUPROOF_FREE(cuMemUnmap, ptr)
    CUPROOF_FREE(cuMemFreeHost, p, false)
    CUPROOF_FREE(cuMemHostUnregister, p, false)
#undef CUPROOF_ALLOC
#undef CUPROOF_FREE
    case CUPTI_DRIVER_TRACE_CBID_cuMemMap: {
      auto* p = static_cast<const cuMemMap_params*>(fp);
      ptr = p->ptr;
      bytes = p->size;
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemCreate:
      bytes = static_cast<const cuMemCreate_params*>(fp)->size;
      break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister_v2: {
      auto* p = static_cast<const cuMemHostRegister_v2_params*>(fp);
      ptr = reinterpret_cast<uint64_t>(p->p);
      bytes = p->bytesize;
      device = false;
      break;
    }
    default:
      return false;
  }
  if (frees) {
    if (info->callbackSite != CUPTI_API_ENTER) return true;
    g_ctx.allocs.on_free(ptr);
    if (device) push_memory(EventKind::Free, ptr, 0);
    return true;
  }
  if (info->callbackSite != CUPTI_API_EXIT) return true;
  const auto* rv = static_cast<const CUresult*>(info->functionReturnValue);
  if (rv && *rv == CUDA_ERROR_OUT_OF_MEMORY && device) push_oom(bytes);
  if (rv && *rv != CUDA_SUCCESS) return true;
  if (out) ptr = *static_cast<const uint64_t*>(out);
  if (!ptr) return true;
  g_ctx.allocs.on_alloc(ptr, bytes, is_steady_alloc());
  if (device) push_memory(EventKind::Alloc, ptr, blocks64(bytes));
  return true;
}

void CUPTIAPI driver_cb(void*, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void* cbdata) {
  if (!cbdata) return;
  if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
    if (cbid == CUPTI_CBID_RESOURCE_MODULE_LOADED) {
      auto* rd = static_cast<const CUpti_ResourceData*>(cbdata);
      auto* md = static_cast<const CUpti_ModuleResourceData*>(rd->resourceDescriptor);
      if (md && md->pCubin && md->cubinSize > 0) store_cubin(md->pCubin, md->cubinSize);
    } else if (tl_in_internal_op) {
      return;
    } else if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED) {
      auto* gd = static_cast<const CUpti_GraphData*>(
          static_cast<const CUpti_ResourceData*>(cbdata)->resourceDescriptor);
      if (gd && gd->node) {
        if (g_ctx.get_graph_node_id && tl_layer_id) {
          uint64_t nid = 0;
          if (g_ctx.get_graph_node_id(gd->node, &nid) == CUPTI_SUCCESS && nid) {
            std::lock_guard<std::mutex> lk(g_ctx.graph_tag_mu);
            g_ctx.graph_node_layers[nid] = tl_layer_id;
          }
        }
        if (gd->nodeType == CU_GRAPH_NODE_TYPE_KERNEL && gd->graph && g_ctx.fn_graph_node_get_params) {
          InternalOpGuard guard;
          CUDA_KERNEL_NODE_PARAMS np{};
          if (g_ctx.fn_graph_node_get_params(gd->node, &np) == CUDA_SUCCESS && (np.func || np.kern)) {
            uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
            uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
            record_graph_kernel_node(gd->graph, gd->node, nullptr, np.func, np.kern, g, b,
                                     np.sharedMemBytes, np.kernelParams, np.extra, nullptr, 0);
          }
        }
      }
    } else if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED) {
      auto* gd = static_cast<const CUpti_GraphData*>(
          static_cast<const CUpti_ResourceData*>(cbdata)->resourceDescriptor);
      if (gd && gd->graph && gd->node && gd->dependency) {
        uintptr_t from = reinterpret_cast<uintptr_t>(gd->dependency);
        uintptr_t to = reinterpret_cast<uintptr_t>(gd->node);
        g_ctx.graphs.on_add_dependencies(reinterpret_cast<uintptr_t>(gd->graph), &from, &to, 1);
      }
    } else if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) {
      auto* gd = static_cast<const CUpti_GraphData*>(
          static_cast<const CUpti_ResourceData*>(cbdata)->resourceDescriptor);
      if (gd && gd->originalNode && gd->node) {
        if (gd->graph) {
          g_ctx.graphs.on_clone_node(reinterpret_cast<uintptr_t>(gd->graph),
                                     reinterpret_cast<uintptr_t>(gd->originalNode),
                                     reinterpret_cast<uintptr_t>(gd->node));
        }
        if (g_ctx.get_graph_node_id) {
          uint64_t oid = 0, nid = 0;
          if (g_ctx.get_graph_node_id(gd->originalNode, &oid) == CUPTI_SUCCESS &&
              g_ctx.get_graph_node_id(gd->node, &nid) == CUPTI_SUCCESS && oid && nid) {
            std::lock_guard<std::mutex> lk(g_ctx.graph_tag_mu);
            if (auto it = g_ctx.graph_node_layers.find(oid); it != g_ctx.graph_node_layers.end())
              g_ctx.graph_node_layers[nid] = it->second;
          }
        }
      }
    }
    return;
  }
  if (__builtin_expect(domain != CUPTI_CB_DOMAIN_DRIVER_API || tl_in_internal_op, 0)) return;
  CpuTimer timer;
  auto* info = static_cast<const CUpti_CallbackData*>(cbdata);
  bool is_launch = (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz ||
                    cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunchWithArguments);
  if (__builtin_expect(!is_launch, 0)) {
    if (on_memory_call(cbid, info) || on_module_call(cbid, info)) {
#if CUDA_VERSION >= 12000
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeTiled &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuTensorMapEncodeTiled_params*>(info->functionParams);
      auto* rv = static_cast<const CUresult*>(info->functionReturnValue);
      if (p && p->tensorMap && (!rv || *rv == CUDA_SUCCESS) && p->tensorRank >= 1 && p->tensorRank <= 5) {
        TensorMapDesc d{};
        d.kind = static_cast<uint8_t>(TensorMapKind::Tiled);
        d.rank = static_cast<uint8_t>(p->tensorRank);
        d.data_type = static_cast<uint32_t>(p->tensorDataType);
        d.global_address = reinterpret_cast<uint64_t>(p->globalAddress);
        for (uint32_t i = 0; i < p->tensorRank; ++i) {
          if (p->globalDim) d.global_dim[i] = p->globalDim[i];
          if (p->boxDim) d.box_dim[i] = p->boxDim[i];
          if (p->elementStrides) d.element_strides[i] = p->elementStrides[i];
        }
        for (uint32_t i = 0; i + 1 < p->tensorRank; ++i) {
          if (p->globalStrides) d.global_strides[i] = p->globalStrides[i];
        }
        d.interleave = static_cast<uint32_t>(p->interleave);
        d.swizzle = static_cast<uint32_t>(p->swizzle);
        d.l2_promotion = static_cast<uint32_t>(p->l2Promotion);
        d.oob_fill = static_cast<uint32_t>(p->oobFill);
        g_ctx.tensor_maps.record(p->tensorMap, d);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeIm2col &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuTensorMapEncodeIm2col_params*>(info->functionParams);
      auto* rv = static_cast<const CUresult*>(info->functionReturnValue);
      if (p && p->tensorMap && (!rv || *rv == CUDA_SUCCESS) && p->tensorRank >= 3 && p->tensorRank <= 5) {
        TensorMapDesc d{};
        d.kind = static_cast<uint8_t>(TensorMapKind::Im2col);
        d.rank = static_cast<uint8_t>(p->tensorRank);
        d.data_type = static_cast<uint32_t>(p->tensorDataType);
        d.global_address = reinterpret_cast<uint64_t>(p->globalAddress);
        for (uint32_t i = 0; i < p->tensorRank; ++i) {
          if (p->globalDim) d.global_dim[i] = p->globalDim[i];
          if (p->elementStrides) d.element_strides[i] = p->elementStrides[i];
        }
        for (uint32_t i = 0; i + 1 < p->tensorRank; ++i) {
          if (p->globalStrides) d.global_strides[i] = p->globalStrides[i];
        }
        for (uint32_t i = 0; i + 2 < p->tensorRank; ++i) {
          if (p->pixelBoxLowerCorner) d.lower_corner[i] = p->pixelBoxLowerCorner[i];
          if (p->pixelBoxUpperCorner) d.upper_corner[i] = p->pixelBoxUpperCorner[i];
        }
        d.channels_per_pixel = p->channelsPerPixel;
        d.pixels_per_column = p->pixelsPerColumn;
        d.interleave = static_cast<uint32_t>(p->interleave);
        d.swizzle = static_cast<uint32_t>(p->swizzle);
        d.l2_promotion = static_cast<uint32_t>(p->l2Promotion);
        d.oob_fill = static_cast<uint32_t>(p->oobFill);
        g_ctx.tensor_maps.record(p->tensorMap, d);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuTensorMapReplaceAddress) {
      auto* p = static_cast<const cuTensorMapReplaceAddress_params*>(info->functionParams);
      if (info->callbackSite == CUPTI_API_ENTER) {
        tl_tmap_replace_old_hash = (p && p->tensorMap) ? fnv1a_64_bytes(p->tensorMap, 128) : 0;
      } else if (info->callbackSite == CUPTI_API_EXIT && p && p->tensorMap &&
                 tl_tmap_replace_old_hash) {
        auto* rv = static_cast<const CUresult*>(info->functionReturnValue);
        if (!rv || *rv == CUDA_SUCCESS) {
          if (auto prev = g_ctx.tensor_maps.lookup(tl_tmap_replace_old_hash)) {
            TensorMapDesc updated = *prev;
            updated.global_address = reinterpret_cast<uint64_t>(p->globalAddress);
            g_ctx.tensor_maps.record(p->tensorMap, updated);
          }
        }
        tl_tmap_replace_old_hash = 0;
      }
#endif
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuModuleGetGlobal_v2_params*>(info->functionParams);
      if (p && p->dptr && *p->dptr && p->name) {
        size_t gsz = p->bytes ? *p->bytes : 0;
        if (!gsz && g_ctx.fn_mod_get_global && p->hmod) {
          InternalOpGuard guard;
          CUdeviceptr tmp = 0;
          g_ctx.fn_mod_get_global(&tmp, &gsz, p->hmod, p->name);
        }
        if (gsz > 0) {
          g_ctx.globals.on_get_global(reinterpret_cast<uintptr_t>(p->hmod), p->name,
                                      static_cast<uint64_t>(*p->dptr), gsz);
        }
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuModuleGetGlobal_params*>(info->functionParams);
      if (p && p->dptr && *p->dptr && p->name) {
        size_t gsz = p->bytes ? *p->bytes : 0;
        if (!gsz && g_ctx.fn_mod_get_global && p->hmod) {
          InternalOpGuard guard;
          CUdeviceptr tmp = 0;
          g_ctx.fn_mod_get_global(&tmp, &gsz, p->hmod, p->name);
        }
        if (gsz > 0) {
          g_ctx.globals.on_get_global(reinterpret_cast<uintptr_t>(p->hmod), p->name,
                                      static_cast<uint64_t>(*p->dptr), gsz);
        }
      }
#if CUDA_VERSION >= 12000
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuLibraryGetGlobal_params*>(info->functionParams);
      if (p && p->dptr && *p->dptr && p->name) {
        size_t gsz = p->bytes ? *p->bytes : 0;
        if (!gsz && g_ctx.fn_lib_get_global && p->library) {
          InternalOpGuard guard;
          CUdeviceptr tmp = 0;
          g_ctx.fn_lib_get_global(&tmp, &gsz, p->library, p->name);
        }
        if (gsz > 0) {
          g_ctx.globals.on_get_global(0, p->name, static_cast<uint64_t>(*p->dptr), gsz, true);
        }
      }
#endif
    } else if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2 ||
                cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds) &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuMemcpyHtoD_v2_params*>(info->functionParams);
      if (p) g_ctx.globals.on_htod(static_cast<uint64_t>(p->dstDevice), p->srcHost, p->ByteCount);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuMemcpyHtoD_params*>(info->functionParams);
      if (p) g_ctx.globals.on_htod(static_cast<uint64_t>(p->dstDevice), p->srcHost, p->ByteCount);
    } else if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2 ||
                cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz) &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuMemcpyHtoDAsync_v2_params*>(info->functionParams);
      if (p) g_ctx.globals.on_htod(static_cast<uint64_t>(p->dstDevice), p->srcHost, p->ByteCount);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuMemcpyHtoDAsync_params*>(info->functionParams);
      if (p) g_ctx.globals.on_htod(static_cast<uint64_t>(p->dstDevice), p->srcHost, p->ByteCount);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpy && info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuMemcpy_params*>(info->functionParams);
      if (p) g_ctx.globals.on_htod(static_cast<uint64_t>(p->dst), nullptr, p->ByteCount);
    } else if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync ||
                cbid == CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz) &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuMemcpyAsync_params*>(info->functionParams);
      if (p) g_ctx.globals.on_htod(static_cast<uint64_t>(p->dst), nullptr, p->ByteCount);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphAddKernelNode_v2_params*>(info->functionParams);
      if (p && p->phGraphNode && *p->phGraphNode && p->nodeParams) {
        const auto& np = *p->nodeParams;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(p->hGraph, *p->phGraphNode, nullptr, np.func, np.kern, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, p->dependencies,
                                 p->numDependencies);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphAddKernelNode_params*>(info->functionParams);
      if (p && p->phGraphNode && *p->phGraphNode && p->nodeParams) {
        const auto& np = *p->nodeParams;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(p->hGraph, *p->phGraphNode, nullptr, np.func, nullptr, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, p->dependencies,
                                 p->numDependencies);
      }
#if CUDA_VERSION >= 12030
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphAddNode_params*>(info->functionParams);
      if (p && p->phGraphNode && *p->phGraphNode && p->nodeParams &&
          p->nodeParams->type == CU_GRAPH_NODE_TYPE_KERNEL) {
        const auto& np = p->nodeParams->kernel;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(p->hGraph, *p->phGraphNode, nullptr, np.func, np.kern, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, p->dependencies,
                                 p->numDependencies);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphAddNode_v2_params*>(info->functionParams);
      if (p && p->phGraphNode && *p->phGraphNode && p->nodeParams &&
          p->nodeParams->type == CU_GRAPH_NODE_TYPE_KERNEL) {
        const auto& np = p->nodeParams->kernel;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(p->hGraph, *p->phGraphNode, nullptr, np.func, np.kern, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, p->dependencies,
                                 p->numDependencies);
      }
#endif
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphKernelNodeSetParams_v2_params*>(info->functionParams);
      if (p && p->hNode && p->nodeParams) {
        const auto& np = *p->nodeParams;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(nullptr, p->hNode, nullptr, np.func, np.kern, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, nullptr, 0, true);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphKernelNodeSetParams_params*>(info->functionParams);
      if (p && p->hNode && p->nodeParams) {
        const auto& np = *p->nodeParams;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(nullptr, p->hNode, nullptr, np.func, nullptr, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, nullptr, 0, true);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecKernelNodeSetParams_v2_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hNode && p->nodeParams) {
        const auto& np = *p->nodeParams;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(nullptr, p->hNode, p->hGraphExec, np.func, np.kern, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, nullptr, 0);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecKernelNodeSetParams_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hNode && p->nodeParams) {
        const auto& np = *p->nodeParams;
        uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
        uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
        record_graph_kernel_node(nullptr, p->hNode, p->hGraphExec, np.func, nullptr, g, b,
                                 np.sharedMemBytes, np.kernelParams, np.extra, nullptr, 0);
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphMemsetNodeSetParams &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphMemsetNodeSetParams_params*>(info->functionParams);
      if (p && p->hNode && p->nodeParams) {
        g_ctx.graphs.on_update_node_params(reinterpret_cast<uintptr_t>(p->hNode),
                                           make_memset_node_info(nullptr, *p->nodeParams));
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemsetNodeSetParams &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecMemsetNodeSetParams_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hNode && p->memsetParams) {
        g_ctx.graphs.on_exec_set_params(reinterpret_cast<uintptr_t>(p->hGraphExec),
                                        reinterpret_cast<uintptr_t>(p->hNode),
                                        make_memset_node_info(nullptr, *p->memsetParams));
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecChildGraphNodeSetParams_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hNode && p->childGraph) {
        GraphRegistry::ExecSnapshot sub;
        snapshot_cuda_graph(p->childGraph, sub);
        g_ctx.graphs.on_exec_set_child_graph(reinterpret_cast<uintptr_t>(p->hGraphExec),
                                             reinterpret_cast<uintptr_t>(p->hNode), std::move(sub));
      }
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetEnabled &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphNodeSetEnabled_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hNode) {
        g_ctx.graphs.on_exec_set_enabled(reinterpret_cast<uintptr_t>(p->hGraphExec),
                                         reinterpret_cast<uintptr_t>(p->hNode), p->isEnabled != 0);
      }
#if CUDA_VERSION >= 12030
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecNodeSetParams_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hNode && p->nodeParams) {
        if (p->nodeParams->type == CU_GRAPH_NODE_TYPE_KERNEL) {
          const auto& np = p->nodeParams->kernel;
          uint32_t g[3]{np.gridDimX, np.gridDimY, np.gridDimZ};
          uint32_t b[3]{np.blockDimX, np.blockDimY, np.blockDimZ};
          record_graph_kernel_node(nullptr, p->hNode, p->hGraphExec, np.func, np.kern, g, b,
                                   np.sharedMemBytes, np.kernelParams, np.extra, nullptr, 0);
        } else if (p->nodeParams->type == CU_GRAPH_NODE_TYPE_MEMSET) {
          g_ctx.graphs.on_exec_set_params(reinterpret_cast<uintptr_t>(p->hGraphExec),
                                          reinterpret_cast<uintptr_t>(p->hNode),
                                          make_memset_node_info(
                                              nullptr, CUDA_MEMSET_NODE_PARAMS{
                                                           p->nodeParams->memset.dst,
                                                           p->nodeParams->memset.pitch,
                                                           p->nodeParams->memset.value,
                                                           p->nodeParams->memset.elementSize,
                                                           p->nodeParams->memset.width,
                                                           p->nodeParams->memset.height}));
        } else if (p->nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH &&
                   p->nodeParams->graph.graph) {
          GraphRegistry::ExecSnapshot sub;
          snapshot_cuda_graph(p->nodeParams->graph.graph, sub);
          g_ctx.graphs.on_exec_set_child_graph(reinterpret_cast<uintptr_t>(p->hGraphExec),
                                               reinterpret_cast<uintptr_t>(p->hNode),
                                               std::move(sub));
        } else if (p->nodeParams->type != CU_GRAPH_NODE_TYPE_EMPTY) {
          GraphRegistry::NodeInfo unsup;
          unsup.is_unsupported = true;
          g_ctx.graphs.on_exec_set_params(reinterpret_cast<uintptr_t>(p->hGraphExec),
                                          reinterpret_cast<uintptr_t>(p->hNode), std::move(unsup));
        }
      }
#endif
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddDependencies &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphAddDependencies_params*>(info->functionParams);
      if (p && p->hGraph && p->from && p->to && p->numDependencies > 0) {
        std::vector<uintptr_t> f(p->numDependencies), t(p->numDependencies);
        for (size_t i = 0; i < p->numDependencies; ++i) {
          f[i] = reinterpret_cast<uintptr_t>(p->from[i]);
          t[i] = reinterpret_cast<uintptr_t>(p->to[i]);
        }
        g_ctx.graphs.on_add_dependencies(reinterpret_cast<uintptr_t>(p->hGraph), f.data(), t.data(),
                                         p->numDependencies);
      }
#if CUDA_VERSION >= 12030
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddDependencies_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphAddDependencies_v2_params*>(info->functionParams);
      if (p && p->hGraph && p->from && p->to && p->numDependencies > 0) {
        std::vector<uintptr_t> f(p->numDependencies), t(p->numDependencies);
        for (size_t i = 0; i < p->numDependencies; ++i) {
          f[i] = reinterpret_cast<uintptr_t>(p->from[i]);
          t[i] = reinterpret_cast<uintptr_t>(p->to[i]);
        }
        g_ctx.graphs.on_add_dependencies(reinterpret_cast<uintptr_t>(p->hGraph), f.data(), t.data(),
                                         p->numDependencies);
      }
#endif
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphInstantiate_params*>(info->functionParams);
      if (p && p->phGraphExec && *p->phGraphExec && p->hGraph)
        on_graph_instantiate_hook(*p->phGraphExec, p->hGraph);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphInstantiate_v2_params*>(info->functionParams);
      if (p && p->phGraphExec && *p->phGraphExec && p->hGraph)
        on_graph_instantiate_hook(*p->phGraphExec, p->hGraph);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphInstantiateWithFlags_params*>(info->functionParams);
      if (p && p->phGraphExec && *p->phGraphExec && p->hGraph)
        on_graph_instantiate_hook(*p->phGraphExec, p->hGraph);
#if CUDA_VERSION >= 12000
    } else if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams ||
                cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz) &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphInstantiateWithParams_params*>(info->functionParams);
      if (p && p->phGraphExec && *p->phGraphExec && p->hGraph)
        on_graph_instantiate_hook(*p->phGraphExec, p->hGraph);
#endif
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecUpdate_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hGraph) on_graph_instantiate_hook(p->hGraphExec, p->hGraph);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2 &&
               info->callbackSite == CUPTI_API_EXIT) {
      auto* p = static_cast<const cuGraphExecUpdate_v2_params*>(info->functionParams);
      if (p && p->hGraphExec && p->hGraph) on_graph_instantiate_hook(p->hGraphExec, p->hGraph);
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuGraphDestroy_params*>(info->functionParams);
      if (p) g_ctx.graphs.on_destroy_graph(reinterpret_cast<uintptr_t>(p->hGraph));
    } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy &&
               info->callbackSite == CUPTI_API_ENTER) {
      auto* p = static_cast<const cuGraphExecDestroy_params*>(info->functionParams);
      if (p) g_ctx.graphs.on_destroy_exec(reinterpret_cast<uintptr_t>(p->hGraphExec));
    }
    return;
  }

  if (info->callbackSite == CUPTI_API_EXIT) {
    uint32_t exp = info->correlationId;
    if (__builtin_expect(g_ctx.pending_ref_corr.load(std::memory_order_relaxed) != exp || !exp, 1))
      return;
    if (!g_ctx.pending_ref_corr.compare_exchange_strong(exp, 0, std::memory_order_acq_rel))
      return;
    if (info->functionReturnValue &&
        *static_cast<const CUresult*>(info->functionReturnValue) != CUDA_SUCCESS) {
      std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
      g_ctx.capture.launch().clear_payload();
      g_ctx.pending_cap_corr.store(0, std::memory_order_relaxed);
      g_ctx.pending_cap_cupti_ns.store(0, std::memory_order_relaxed);
      g_ctx.capture.disarm(CaptureStatus::NotReproduced);
      if (g_ctx.ring) {
        g_ctx.ring->header().capture_status.store(
            static_cast<uint32_t>(CaptureStatus::NotReproduced), std::memory_order_release);
      }
      return;
    }
    auto& l = g_ctx.capture.launch();
    if ((g_ctx.fn_stream_sync || g_ctx.fn_ctx_sync) && g_ctx.fn_dtoh) {
      InternalOpGuard guard;
      auto sync_stream = [&]() {
        if (g_ctx.fn_stream_sync)
          g_ctx.fn_stream_sync(g_ctx.capture_stream);
        else
          g_ctx.fn_ctx_sync();
      };
      auto copy_dtoh = [](void* dst, uint64_t ptr, uint64_t sz) {
        if (g_ctx.fn_memcpy &&
            g_ctx.fn_memcpy(reinterpret_cast<CUdeviceptr>(dst), static_cast<CUdeviceptr>(ptr),
                            sz) == CUDA_SUCCESS)
          return true;
        return g_ctx.fn_dtoh && g_ctx.fn_dtoh(dst, static_cast<CUdeviceptr>(ptr), sz) == CUDA_SUCCESS;
      };
      sync_stream();
      uint64_t gpu_ns = now_mono_ns() - g_ctx.capture_start_ns;
      uint64_t cupti_ns = g_ctx.pending_cap_cupti_ns.exchange(0, std::memory_order_acquire);
      g_ctx.pending_cap_corr.store(0, std::memory_order_relaxed);
      if (cupti_ns > 0 && !l.is_graph) gpu_ns = cupti_ns;
      l.live_duration_ns = gpu_ns;
      if (g_ctx.capture_min_dur_ns > 0 && gpu_ns < g_ctx.capture_min_dur_ns) {
        std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
        l.clear_payload();
        g_ctx.capture.rearm_after_fast_match();
        if (g_ctx.ring) {
          g_ctx.ring->header().capture_status.store(
              static_cast<uint32_t>(g_ctx.capture.status()), std::memory_order_release);
        }
        return;
      }
      if (l.is_graph) {
        for (auto& gn : l.graph_nodes)
          if (gn.kernel_name != "__cuproof_memset__")
            gn.ptx_or_cubin = find_cubin_for_symbol(gn.kernel_name), add_ptx(l, gn.kernel_name);
      } else {
        l.ptx_or_cubin = find_cubin_for_symbol(l.kernel_name);
        add_ptx(l, l.kernel_name);
      }
      describe_gpu(l);
      for (auto& b : l.buffers) {
        if (b.data.empty()) continue;
        b.ref_data.resize(b.data.size());
        if (!copy_dtoh(b.ref_data.data(), b.device_base, b.ref_data.size())) b.ref_data.clear();
      }
    }
    std::string raw_path;
    {
      std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
      raw_path = g_ctx.capture_raw_path;
    }
    if (!raw_path.empty()) {
      bool wrote = write_raw_capture_file(raw_path, l);
      std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
      l.clear_payload();
      if (wrote) {
        g_ctx.capture.finish_capture();
        if (g_ctx.ring) {
          g_ctx.ring->header().capture_status.store(static_cast<uint32_t>(CaptureStatus::Captured),
                                                    std::memory_order_release);
          g_ctx.ring->header().capture_ready.store(1, std::memory_order_release);
        }
      } else {
        g_ctx.capture.disarm(CaptureStatus::TooLarge);
        if (g_ctx.ring) {
          g_ctx.ring->header().capture_status.store(static_cast<uint32_t>(CaptureStatus::TooLarge),
                                                    std::memory_order_release);
        }
      }
    } else {
      std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
      g_ctx.capture.finish_capture();
    }
    return;
  }

  g_ctx.last_activity_mono_ns.store(now_mono_ns(), std::memory_order_release);
  if (g_ctx.tag_hooks_enabled.load(std::memory_order_relaxed)) {
    uint32_t st = tl_step;
    uint32_t ly = tl_layer_id;
    uint32_t cm = tl_comm_id;
    if ((st || ly || cm) && info->correlationId && info->correlationId != 0xffffffffu) {
      CorrTag* ctags = g_ctx.ensure_corr_tags();
      uint32_t base = info->correlationId & kCorrMask;
      for (uint32_t p = 0; p < 8; ++p) {
        auto& slot = ctags[(base + p) & kCorrMask];
        uint32_t cur = slot.corr_id.load(std::memory_order_relaxed);
        if (cur == 0 && slot.corr_id.compare_exchange_strong(cur, 0xffffffffu,
                                                             std::memory_order_acq_rel,
                                                             std::memory_order_relaxed)) {
          slot.step.store(st, std::memory_order_relaxed);
          slot.layer_id.store(ly, std::memory_order_relaxed);
          slot.comm_id.store(cm, std::memory_order_relaxed);
          slot.corr_id.store(info->correlationId, std::memory_order_release);
          break;
        }
        if (cur == info->correlationId) {
          slot.step.store(st, std::memory_order_relaxed);
          slot.layer_id.store(ly, std::memory_order_relaxed);
          slot.comm_id.store(cm, std::memory_order_relaxed);
          break;
        }
      }
    }
  }

  if (__builtin_expect(g_ctx.ring && g_ctx.ring->predicates().count.load(std::memory_order_relaxed) > 0, 0))
    poll_dynamic_capture_cmd();

  if (__builtin_expect(g_ctx.capture.status() != CaptureStatus::Armed, 1)) return;

  if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunchWithArguments) {
    if (g_ctx.capture.try_claim()) {
      g_ctx.capture.disarm(CaptureStatus::UnsupportedLaunch);
      if (g_ctx.ring) {
        g_ctx.ring->header().capture_status.store(
            static_cast<uint32_t>(CaptureStatus::UnsupportedLaunch), std::memory_order_release);
      }
    }
    return;
  }

  if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
      cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
    auto* p = static_cast<const cuGraphLaunch_params*>(info->functionParams);
    if (!p || !p->hGraph || is_stream_capturing(p->hStream)) return;
    std::vector<std::pair<uintptr_t, GraphRegistry::NodeInfo>> gnodes;
    std::vector<std::pair<uintptr_t, uintptr_t>> gedges;
    if (!g_ctx.graphs.get_exec_graph(reinterpret_cast<uintptr_t>(p->hGraph), gnodes, gedges))
      return;
    bool claimed = false;
    {
      std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
      bool any_match = false;
      for (const auto& [_, ni] : gnodes) {
        if (!ni.is_memset && !ni.is_unsupported && !ni.is_disabled &&
            g_ctx.capture.matches_name(ni.kernel_name)) {
          any_match = true;
          break;
        }
      }
      claimed = any_match && g_ctx.capture.try_claim();
    }
    if (!claimed) return;
    InternalOpGuard guard;
    if (g_ctx.fn_stream_sync) g_ctx.fn_stream_sync(p->hStream);
    else if (g_ctx.fn_ctx_sync) g_ctx.fn_ctx_sync();
    for (const auto& [_, ni] : gnodes) {
      if (!ni.is_memset && !ni.is_unsupported && ni.module)
        discover_module_globals(ni.module, ni.kernel_name);
    }
    auto copy_fn = [](void* dst, uint64_t ptr, uint64_t sz) {
      if (g_ctx.fn_memcpy &&
          g_ctx.fn_memcpy(reinterpret_cast<CUdeviceptr>(dst), static_cast<CUdeviceptr>(ptr), sz) ==
              CUDA_SUCCESS)
        return true;
      return g_ctx.fn_dtoh && g_ctx.fn_dtoh(dst, static_cast<CUdeviceptr>(ptr), sz) == CUDA_SUCCESS;
    };
    if (g_ctx.capture.on_graph_pre_launch(gnodes, gedges, g_ctx.allocs, copy_fn, false,
                                          &g_ctx.tensor_maps, &g_ctx.globals)) {
      auto& l = g_ctx.capture.launch();
      bool all_cubins = true;
      if (l.is_graph) {
        for (const auto& gn : l.graph_nodes) {
          if (gn.kernel_name != "__cuproof_memset__" && !has_cubin_for_symbol(gn.kernel_name)) {
            all_cubins = false;
            break;
          }
        }
      } else {
        all_cubins = has_cubin_for_symbol(l.kernel_name);
      }
      if (!all_cubins) {
        l.clear_payload();
        g_ctx.capture.disarm(CaptureStatus::NotReproduced);
        if (g_ctx.ring) {
          g_ctx.ring->header().capture_status.store(
              static_cast<uint32_t>(CaptureStatus::NotReproduced), std::memory_order_release);
        }
        return;
      }
      g_ctx.capture_stream = p->hStream;
      g_ctx.capture_start_ns = now_mono_ns();
      g_ctx.pending_cap_cupti_ns.store(0, std::memory_order_relaxed);
      g_ctx.pending_cap_corr.store(info->correlationId, std::memory_order_release);
      g_ctx.pending_ref_corr.store(info->correlationId, std::memory_order_release);
    } else if (g_ctx.ring) {
      g_ctx.ring->header().capture_status.store(static_cast<uint32_t>(g_ctx.capture.status()),
                                                std::memory_order_release);
    }
    return;
  }

  CUstream launch_stream = nullptr;
  if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
      cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
    auto* p = static_cast<const cuLaunchKernel_params*>(info->functionParams);
    if (p) launch_stream = p->hStream;
  } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel ||
             cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz) {
    auto* p = static_cast<const cuLaunchCooperativeKernel_params*>(info->functionParams);
    if (p) launch_stream = p->hStream;
  } else {
    auto* p = static_cast<const cuLaunchKernelEx_params*>(info->functionParams);
    if (p && p->config) launch_stream = p->config->hStream;
  }
  if (is_stream_capturing(launch_stream)) return;

  {
    std::lock_guard<std::mutex> lk(g_ctx.capture_mu);
    if (!g_ctx.capture.try_claim()) return;
  }
  const char* kname = info->symbolName;
  CUfunction fn = nullptr;
  CUstream stream = nullptr;
  uint32_t g[3]{1, 1, 1}, b[3]{1, 1, 1}, cl[3]{0, 0, 0}, smem = 0;
  bool is_coop = false;
  std::vector<LaunchAttr> lattrs;
  void** kparams = nullptr;
  void** extra = nullptr;
  if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
      cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
    auto* p = static_cast<const cuLaunchKernel_params*>(info->functionParams);
    if (!p || !p->f) return g_ctx.capture.release_non_match();
    fn = p->f;
    stream = p->hStream;
    if (!kname && g_ctx.fn_func_name) g_ctx.fn_func_name(&kname, p->f);
    g[0] = p->gridDimX; g[1] = p->gridDimY; g[2] = p->gridDimZ;
    b[0] = p->blockDimX; b[1] = p->blockDimY; b[2] = p->blockDimZ;
    smem = p->sharedMemBytes;
    kparams = p->kernelParams;
    extra = p->extra;
  } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel ||
             cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz) {
    auto* p = static_cast<const cuLaunchCooperativeKernel_params*>(info->functionParams);
    if (!p || !p->f) return g_ctx.capture.release_non_match();
    fn = p->f;
    stream = p->hStream;
    if (!kname && g_ctx.fn_func_name) g_ctx.fn_func_name(&kname, p->f);
    g[0] = p->gridDimX; g[1] = p->gridDimY; g[2] = p->gridDimZ;
    b[0] = p->blockDimX; b[1] = p->blockDimY; b[2] = p->blockDimZ;
    smem = p->sharedMemBytes;
    kparams = p->kernelParams;
    is_coop = true;
  } else {
    auto* p = static_cast<const cuLaunchKernelEx_params*>(info->functionParams);
    if (!p || !p->f || !p->config) return g_ctx.capture.release_non_match();
    fn = p->f;
    stream = p->config->hStream;
    if (!kname && g_ctx.fn_func_name) g_ctx.fn_func_name(&kname, p->f);
    g[0] = p->config->gridDimX; g[1] = p->config->gridDimY; g[2] = p->config->gridDimZ;
    b[0] = p->config->blockDimX; b[1] = p->config->blockDimY; b[2] = p->config->blockDimZ;
    smem = p->config->sharedMemBytes;
    kparams = p->kernelParams;
    extra = p->extra;
    if (p->config->attrs) {
      for (unsigned int ai = 0; ai < p->config->numAttrs; ++ai) {
        const auto& a = p->config->attrs[ai];
        if (a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
          cl[0] = a.value.clusterDim.x;
          cl[1] = a.value.clusterDim.y;
          cl[2] = a.value.clusterDim.z;
          lattrs.push_back({static_cast<uint32_t>(a.id), cl[0], cl[1], cl[2]});
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE) {
          if (a.value.cooperative) is_coop = true;
          lattrs.push_back({static_cast<uint32_t>(a.id), static_cast<uint32_t>(a.value.cooperative), 0, 0});
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE) {
          lattrs.push_back({static_cast<uint32_t>(a.id), static_cast<uint32_t>(a.value.clusterSchedulingPolicyPreference), 0, 0});
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
          lattrs.push_back({static_cast<uint32_t>(a.id), static_cast<uint32_t>(a.value.programmaticStreamSerializationAllowed), 0, 0});
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_PRIORITY) {
          lattrs.push_back({static_cast<uint32_t>(a.id), static_cast<uint32_t>(a.value.priority), 0, 0});
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN) {
          lattrs.push_back({static_cast<uint32_t>(a.id), static_cast<uint32_t>(a.value.memSyncDomain), 0, 0});
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP) {
          lattrs.push_back({static_cast<uint32_t>(a.id), a.value.memSyncDomainMap.default_, a.value.memSyncDomainMap.remote, 0});
        }
      }
    }
  }
  if (!kname) return g_ctx.capture.release_non_match();

  std::vector<std::vector<uint8_t>> raw_params;
  std::vector<ParamSpan> param_layout;
  bool is_extra = false;
  extract_launch_params(fn, nullptr, kparams, extra, raw_params, param_layout, is_extra);
  if (!kparams && !is_extra && !param_layout.empty()) {
    if (g_ctx.capture.matches_name(kname)) {
      g_ctx.capture.disarm(CaptureStatus::UnsupportedLaunch);
      if (g_ctx.ring) {
        g_ctx.ring->header().capture_status.store(
            static_cast<uint32_t>(CaptureStatus::UnsupportedLaunch), std::memory_order_release);
      }
      return;
    }
    return g_ctx.capture.release_non_match();
  }
  InternalOpGuard guard;
  if (g_ctx.fn_stream_sync) g_ctx.fn_stream_sync(stream);
  else if (g_ctx.fn_ctx_sync) g_ctx.fn_ctx_sync();
  CUmodule mod = nullptr;
  uintptr_t mod_handle = 0;
  if (g_ctx.fn_func_module && g_ctx.fn_func_module(&mod, fn) == CUDA_SUCCESS)
    mod_handle = reinterpret_cast<uintptr_t>(mod);
  discover_module_globals(mod_handle, kname);
  auto copy_fn = [](void* dst, uint64_t ptr, uint64_t sz) {
    if (g_ctx.fn_memcpy &&
        g_ctx.fn_memcpy(reinterpret_cast<CUdeviceptr>(dst), static_cast<CUdeviceptr>(ptr), sz) ==
            CUDA_SUCCESS)
      return true;
    return g_ctx.fn_dtoh && g_ctx.fn_dtoh(dst, static_cast<CUdeviceptr>(ptr), sz) == CUDA_SUCCESS;
  };
  if (g_ctx.capture.on_pre_launch(kname, g, b, smem, raw_params, g_ctx.allocs, copy_fn, false,
                                  param_layout, is_extra, &g_ctx.tensor_maps, &g_ctx.globals,
                                  mod_handle)) {
    g_ctx.capture.launch().is_extra_params = is_extra;
    g_ctx.capture.launch().is_cooperative = is_coop;
    std::memcpy(g_ctx.capture.launch().cluster, cl, sizeof(cl));
    g_ctx.capture.launch().launch_attrs = std::move(lattrs);
    if (!has_cubin_for_symbol(kname)) {
      g_ctx.capture.launch().clear_payload();
      g_ctx.capture.disarm(CaptureStatus::NotReproduced);
      if (g_ctx.ring) {
        g_ctx.ring->header().capture_status.store(
            static_cast<uint32_t>(CaptureStatus::NotReproduced), std::memory_order_release);
      }
      return;
    }
    g_ctx.capture_stream = stream;
    g_ctx.capture_start_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    g_ctx.pending_cap_cupti_ns.store(0, std::memory_order_relaxed);
    g_ctx.pending_cap_corr.store(info->correlationId, std::memory_order_release);
    g_ctx.pending_ref_corr.store(info->correlationId, std::memory_order_release);
  } else if (g_ctx.ring) {
    g_ctx.ring->header().capture_status.store(static_cast<uint32_t>(g_ctx.capture.status()),
                                              std::memory_order_release);
  }
}

struct SecondaryCtx {
  SingleWriterRing* ring = nullptr;
  std::atomic<bool> reported{false};
};

SecondaryCtx g_sec;

void CUPTIAPI secondary_launch_cb(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*) {
  if (!g_sec.reported.exchange(true, std::memory_order_acq_rel) && g_sec.ring)
    g_sec.ring->header().multi_process_skipped.fetch_add(1, std::memory_order_relaxed);
}
}

void CuptiAdapter::watch_secondary_launches(SingleWriterRing& ring) {
  auto mark_skipped = [&]() {
    ring.header().multi_process_skipped.fetch_add(1, std::memory_order_relaxed);
  };
  void* lib = dlopen(kPrimaryCuptiLib, RTLD_LAZY | RTLD_LOCAL);
  if (!lib) lib = dlopen("libcupti.so", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) return mark_skipped();
  auto subscribe = reinterpret_cast<FnSubscribe>(dlsym(lib, "cuptiSubscribe"));
  auto enable_cb = reinterpret_cast<FnEnableCb>(dlsym(lib, "cuptiEnableCallback"));
  if (!subscribe || !enable_cb) return mark_skipped();
  g_sec.ring = &ring;
  CUpti_SubscriberHandle sub = nullptr;
  if (subscribe(&sub, secondary_launch_cb, nullptr) != CUPTI_SUCCESS) return mark_skipped();
  static constexpr CUpti_CallbackId kLaunchIds[] = {
      CUPTI_DRIVER_TRACE_CBID_cuLaunch,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchGrid,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchGridAsync,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunchWithArguments,
  };
  for (CUpti_CallbackId id : kLaunchIds) {
    if (enable_cb(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, id) != CUPTI_SUCCESS) return mark_skipped();
  }
}

CuptiAdapter::CuptiAdapter(SingleWriterRing& ring, FastPathVM& vm)
    : ring_(ring), vm_(vm), names_(ring.names()) {}

CuptiAdapter::~CuptiAdapter() { flush_and_stop(); }

bool CuptiAdapter::start(uint32_t sample_pct) {
  if (sample_pct == 0 || sample_pct > 100) sample_pct = 100;
  ring_.header().sample_pct = sample_pct;
  auto set_status = [&](CuptiStatus s) {
    ring_.header().cupti_status.store(static_cast<uint32_t>(s), std::memory_order_release);
  };
  lib_ = dlopen(kPrimaryCuptiLib, RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) lib_ = dlopen("libcupti.so", RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) {
    set_status(CuptiStatus::LoadFailed);
    return false;
  }

  auto get_ver = reinterpret_cast<FnVersion>(dlsym(lib_, "cuptiGetVersion"));
  uint32_t ver = 0;
  if (!get_ver || get_ver(&ver) != CUPTI_SUCCESS || ver < kMinCuptiApiVer) {
    set_status(CuptiStatus::UnsupportedVersion);
    return false;
  }

  auto subscribe = reinterpret_cast<FnSubscribe>(dlsym(lib_, "cuptiSubscribe"));
  auto unsubscribe = reinterpret_cast<FnUnsubscribe>(dlsym(lib_, "cuptiUnsubscribe"));
  auto reg_cb = reinterpret_cast<FnRegCb>(dlsym(lib_, "cuptiActivityRegisterCallbacks"));
  auto enable = reinterpret_cast<FnEnable>(dlsym(lib_, "cuptiActivityEnable"));
  auto disable = reinterpret_cast<FnDisable>(dlsym(lib_, "cuptiActivityDisable"));
  auto next_rec = reinterpret_cast<FnNextRec>(dlsym(lib_, "cuptiActivityGetNextRecord"));
  auto flush = reinterpret_cast<FnFlush>(dlsym(lib_, "cuptiActivityFlushAll"));
  auto num_dropped = reinterpret_cast<FnDropped>(dlsym(lib_, "cuptiActivityGetNumDroppedRecords"));
  auto enable_cb = reinterpret_cast<FnEnableCb>(dlsym(lib_, "cuptiEnableCallback"));
  if (!subscribe || !reg_cb || !enable || !next_rec || !flush) {
    set_status(CuptiStatus::LoadFailed);
    return false;
  }

  CUptiResult st = subscribe(&g_ctx.sub, driver_cb, nullptr);
  if (st == CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED) {
    set_status(CuptiStatus::Conflict);
    return false;
  }
  if (st != CUPTI_SUCCESS) {
    set_status(CuptiStatus::InitFailed);
    return false;
  }

  g_ctx.ring = &ring_;
  g_ctx.allocs.attach(&ring_.header().alloc_stats);
  g_ctx.vm = &vm_;
  g_ctx.names = &names_;
  g_ctx.next_rec = next_rec;
  g_ctx.flush = flush;
  g_ctx.num_dropped = num_dropped;
  g_ctx.enable = enable;
  g_ctx.disable = disable;
  g_ctx.unsubscribe = unsubscribe;
  g_ctx.enable_cb = enable_cb;
  g_ctx.get_graph_node_id = reinterpret_cast<FnGraphNodeId>(dlsym(lib_, "cuptiGetGraphNodeId"));

  if (reg_cb(on_buffer_request, on_buffer_complete) != CUPTI_SUCCESS ||
      enable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) {
    if (unsubscribe && g_ctx.sub) unsubscribe(g_ctx.sub);
    set_status(CuptiStatus::InitFailed);
    return false;
  }
  const char* disable_ms = std::getenv("CUPROOF_DISABLE_MEMCPY_SYNC");
  if (!(disable_ms && disable_ms[0] == '1')) {
    enable(CUPTI_ACTIVITY_KIND_MEMCPY);
    enable(CUPTI_ACTIVITY_KIND_MEMSET);
    enable(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION);
  }
  const char* disable_alloc = std::getenv("CUPROOF_DISABLE_ALLOC_TRACKING");
  bool want_alloc = !(disable_alloc && disable_alloc[0] == '1');
  const char* cap_glob = std::getenv("CUPROOF_CAPTURE_KERNEL");
  if (want_alloc && enable_cb && g_ctx.sub) {
    resolve_driver_syms();
    enable_state_callbacks();
  }
  if (cap_glob && cap_glob[0]) {
    if (const char* raw_out = std::getenv("CUPROOF_CAPTURE_RAW")) g_ctx.capture_raw_path = raw_out;
    uint64_t max_mb = 256;
    if (const char* mb = std::getenv("CUPROOF_CAPTURE_MAX_MB")) max_mb = std::strtoull(mb, nullptr, 10);
    enable_capture_hooks();
    if (enable_cb && g_ctx.fn_dtoh) {
      g_ctx.capture.arm(cap_glob, 100000, max_mb << 20);
      ring_.header().capture_status.store(static_cast<uint32_t>(CaptureStatus::Armed),
                                          std::memory_order_release);
    }
  }
  set_status(CuptiStatus::Ok);
  active_ = true;
  watchdog_running_.store(true, std::memory_order_release);
  watchdog_ = std::thread([this]() {
    uint64_t alerted_at[PredicateTable::kMaxRules]{};
    uint32_t hang_id = 0;
    for (uint32_t tick = 0; watchdog_running_.load(std::memory_order_acquire); ++tick) {
      if (tick % kAnchorTicks == 0) anchor_clock();
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (!watchdog_running_.load(std::memory_order_acquire)) break;
      poll_dynamic_capture_cmd();
      const auto& preds = ring_.predicates();
      uint32_t nrules = preds.count.load(std::memory_order_acquire);
      if (nrules == 0) continue;
      bool has_idle = false;
      for (uint32_t r = 0; r < nrules && r < PredicateTable::kMaxRules; ++r) {
        if (preds.rules[r].metric == PredMetric::GpuIdleGap) {
          has_idle = true;
          break;
        }
      }
      if (!has_idle) continue;
      enable_launch_callbacks();
      uint64_t last_act = g_ctx.last_activity_mono_ns.load(std::memory_order_acquire);
      if (last_act == 0) continue;
      uint64_t now = now_mono_ns();
      if (now <= last_act) continue;
      uint64_t idle_ns = now - last_act;
      for (uint32_t r = 0; r < nrules && r < PredicateTable::kMaxRules; ++r) {
        const auto& p = preds.rules[r];
        if (p.metric == PredMetric::GpuIdleGap && idle_ns >= std::max(p.threshold_ns, kMinHangNs) &&
            alerted_at[r] != last_act) {
          if (!hang_id && g_ctx.names) hang_id = g_ctx.names->intern("gpu_hang");
          ring_.triggers().push({0, p.rule_id, hang_id, idle_ns, 0});
          alerted_at[r] = last_act;
        }
      }
    }
  });
  if (const char* hz = std::getenv("CUPROOF_PM_SAMPLING_HZ"))
    pm_.start(lib_, std::clamp<uint32_t>(std::strtoul(hz, nullptr, 10), 1000, 5000));
  const char* budget = std::getenv("CUPROOF_MAX_OVERHEAD_PCT");
  if (const double max_pct = budget ? std::strtod(budget, nullptr) : 0.0; max_pct > 0 && disable && flush) {
    const char* cost = std::getenv("CUPROOF_CUPTI_NS");
    const double cupti_ns = std::clamp(cost ? std::strtod(cost, nullptr) : kDefaultCuptiNs, 100.0, 5000.0);
    g_cpu_ns = &ring_.header().cupti_cpu_ns;
    sampling_.store(true, std::memory_order_release);
    sampler_ = std::thread([this, max_pct, cupti_ns] { run_budget(max_pct, cupti_ns); });
  } else if (sample_pct < 100 && disable) {
    uint32_t on_ms = sample_pct * 2;
    if (on_ms < 2) on_ms = 2;
    uint32_t off_ms = 200 > on_ms ? (200 - on_ms) : 2;
    sampling_.store(true, std::memory_order_release);
    sampler_ = std::thread([this, on_ms, off_ms]() {
      while (sampling_.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(on_ms));
        if (!sampling_.load(std::memory_order_acquire)) break;
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (active_ && g_ctx.disable) g_ctx.disable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
          if (active_) flush_records(kMaxPendingBufs);
        }
        for (uint32_t t = 0; t < off_ms && sampling_.load(std::memory_order_acquire); t += 5)
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!sampling_.load(std::memory_order_acquire)) break;
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (active_ && g_ctx.enable) g_ctx.enable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        }
      }
    });
  }
  return true;
}

void CuptiAdapter::anchor_clock() {
  const auto get = reinterpret_cast<CUptiResult (*)(uint64_t*)>(dlsym(lib_, "cuptiGetTimestamp"));
  const auto raw = [] {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1000000000ll + t.tv_nsec;
  };
  int64_t best = INT64_MAX;
  for (int i = 0; get && i < 8; ++i) {
    uint64_t gpu = 0;
    const int64_t before = raw();
    if (get(&gpu) != CUPTI_SUCCESS) return;
    const int64_t after = raw();
    if (after - before >= best) continue;
    best = after - before;
    ring_.header().cupti_minus_raw_ns.store(static_cast<int64_t>(gpu) - before - best / 2, std::memory_order_release);
  }
}

void CuptiAdapter::run_budget(double max_pct, double cupti_ns) {
  auto& h = ring_.header();
  OverheadBudget ctl(max_pct);
  uint64_t on_ns = 0, off_ns = 0;
  const auto toggle = [&](bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_) (on ? g_ctx.enable : g_ctx.disable)(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  };
  while (sampling_.load(std::memory_order_acquire)) {
    const uint64_t t0 = now_mono_ns(), cpu0 = h.cupti_cpu_ns.load(std::memory_order_relaxed);
    const uint64_t n0 = g_ctx.total_kernels.load(std::memory_order_relaxed);
    const uint64_t on_target = static_cast<uint64_t>(ctl.duty() * kBudgetWindowNs);
    std::this_thread::sleep_for(std::chrono::nanoseconds(on_target));
    uint64_t t1 = now_mono_ns();
    if (on_target < kBudgetWindowNs) {
      toggle(false);
      t1 = now_mono_ns();
    }
    flush_records(kMaxPendingBufs);
    if (on_target < kBudgetWindowNs) {
      const uint64_t used = now_mono_ns() - t0;
      if (used < kBudgetWindowNs) std::this_thread::sleep_for(std::chrono::nanoseconds(kBudgetWindowNs - used));
      toggle(true);
    }
    const uint64_t t2 = now_mono_ns();
    on_ns += t1 - t0;
    if (on_target < kBudgetWindowNs) off_ns += t2 - t1;
    h.effective_sample_pct.store(static_cast<float>(100.0 * static_cast<double>(on_ns) / static_cast<double>(on_ns + off_ns)),
                                 std::memory_order_relaxed);
    h.budget_throttled_ms.store(static_cast<uint32_t>(off_ns / 1000000), std::memory_order_relaxed);
    const double spent = static_cast<double>(h.cupti_cpu_ns.load(std::memory_order_relaxed) - cpu0) +
                         static_cast<double>(g_ctx.total_kernels.load(std::memory_order_relaxed) - n0) * cupti_ns;
    if (ctl.update(spent / static_cast<double>(t2 - t0))) {
      const auto st = g_ctx.capture.status();
      if (st != CaptureStatus::Armed && st != CaptureStatus::Capturing) set_launch_callbacks(false);
    }
  }
}

void CuptiAdapter::flush_and_stop() {
  pm_.stop();
  watchdog_running_.store(false, std::memory_order_release);
  if (watchdog_.joinable()) watchdog_.join();
  sampling_.store(false, std::memory_order_release);
  if (sampler_.joinable()) sampler_.join();
  std::lock_guard<std::mutex> lk(mu_);
  if (!active_) return;
  active_ = false;
  if (g_ctx.flush) g_ctx.flush(0);
  if (g_ctx.disable) {
    g_ctx.disable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    g_ctx.disable(CUPTI_ACTIVITY_KIND_MEMCPY);
    g_ctx.disable(CUPTI_ACTIVITY_KIND_MEMSET);
    g_ctx.disable(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION);
  }
  if (g_ctx.unsubscribe && g_ctx.sub) g_ctx.unsubscribe(g_ctx.sub);
}

}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_set_step(uint32_t step) {
  if (!cuproof::g_ctx.tag_hooks_enabled.exchange(true, std::memory_order_acq_rel))
    cuproof::enable_launch_callbacks();
  cuproof::tl_step = step;
  uint32_t prev = cuproof::g_ctx.max_step.load(std::memory_order_relaxed);
  while (step > prev && !cuproof::g_ctx.max_step.compare_exchange_weak(
                            prev, step, std::memory_order_relaxed)) {}
}

extern "C" __attribute__((visibility("default"))) uint32_t* cuproof_inject_layer_id_ptr() {
  return nullptr;
}

extern "C" __attribute__((visibility("default"))) uint32_t* cuproof_inject_step_ptr() {
  return nullptr;
}

extern "C" __attribute__((visibility("default"))) uint32_t cuproof_inject_intern_layer(
    const char* layer) {
  if (!cuproof::g_ctx.tag_hooks_enabled.exchange(true, std::memory_order_acq_rel))
    cuproof::enable_launch_callbacks();
  return (layer && layer[0] && cuproof::g_ctx.names) ? cuproof::g_ctx.names->intern(layer) : 0;
}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_set_layer_id(uint32_t lid) {
  if (!cuproof::g_ctx.tag_hooks_enabled.exchange(true, std::memory_order_acq_rel))
    cuproof::enable_launch_callbacks();
  cuproof::tl_layer_id = lid;
}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_set_layer(const char* layer) {
  cuproof_inject_set_layer_id(cuproof_inject_intern_layer(layer));
}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_set_comm(const char* comm) {
  uint32_t cid = cuproof_inject_intern_layer(comm);
  cuproof::tl_comm_id = cid;
}

extern "C" __attribute__((visibility("default"))) uint64_t cuproof_inject_now() {
  return cuproof::g_ctx.ring ? cuproof::cupti_now_ns() : 0;
}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_events(
    uint16_t kind, const char* name, const cuproof::InjectedEvent* ev, uint32_t n) {
  const uint32_t nid = (name && name[0] && cuproof::g_ctx.names) ? cuproof::g_ctx.names->intern(name) : 0;
  if (nid) cuproof::push_events(static_cast<cuproof::EventKind>(kind), nid, ev, n);
}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_poll_capture() {
  cuproof::poll_dynamic_capture_cmd();
}

extern "C" __attribute__((visibility("default"))) void cuproof_inject_report_loss(uint32_t step,
                                                                                   float loss) {
  if (!cuproof::g_ctx.ring) return;
  const auto& preds = cuproof::g_ctx.ring->predicates();
  uint32_t nrules = preds.count.load(std::memory_order_acquire);
  bool bad = std::isnan(loss) || std::isinf(loss);
  float prev = cuproof::g_ctx.last_loss;
  if (!bad && loss > 0.0f) cuproof::g_ctx.last_loss = loss;
  uint32_t loss_id = cuproof::g_ctx.names ? cuproof::g_ctx.names->intern("loss") : 0;
  for (uint32_t r = 0; r < nrules && r < cuproof::PredicateTable::kMaxRules; ++r) {
    const auto& p = preds.rules[r];
    if (p.metric == cuproof::PredMetric::NanDetected && bad) {
      cuproof::g_ctx.ring->triggers().push({step, p.rule_id, loss_id, 0, 0});
    } else if (p.metric == cuproof::PredMetric::LossSpike && !bad && prev > 0.0f &&
               static_cast<double>(loss) > p.ratio * static_cast<double>(prev)) {
      cuproof::g_ctx.ring->triggers().push(
          {step, p.rule_id, loss_id,
           static_cast<uint64_t>(std::llround(static_cast<double>(loss) * 1e6)),
           static_cast<uint64_t>(std::llround(static_cast<double>(prev) * 1e6))});
    }
  }
}
