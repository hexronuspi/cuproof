#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "worker/bundle.h"

extern "C" int cuproof_package_raw_capture(const char* raw_path, const char* out_bundle,
                                           const char* key, int redact);

__constant__ float c_tbl[4];
__device__ float* g_bias_ptr;
__device__ int g_counter;
__device__ int g_untracked_cnt = 0;

__global__ void k_const_and_ptr(float* out, const float* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * c_tbl[i & 3] + g_bias_ptr[i];
}

__global__ void k_inc_counter(float* mid, const float* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) atomicAdd(&g_counter, 1);
  if (i < n) mid[i] = in[i] + 3.0f;
}

__global__ void k_inc_untracked(float* mid, int* out_cnt, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) out_cnt[0] = atomicAdd(&g_untracked_cnt, 1) + 1;
  if (i < n) mid[i] = 4.0f;
}

__global__ void k_write_glb_ptr(int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) g_bias_ptr[i] += 8.0f;
}

__global__ void k_set_val(float* mid, float val, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) mid[i] = val;
}

static void CUDART_CB host_inc_cb(void* ud) {
  ++(*static_cast<int*>(ud));
}

__global__ void k_stage1(float* mid, const float* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) mid[i] = in[i] + 3.0f;
}

__global__ void k_stage2(float* out, const float* mid, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = mid[i] * 2.5f + 1.0f;
}

__global__ void k_indirect_add(float** ptr_tbl, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ptr_tbl[0][i] += 8.0f;
}

__global__ void k_match_1(float* mid, const float* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) mid[i] = in[i] + 2.0f;
}

__global__ void k_middle(float* mid, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) mid[i] = mid[i] * 3.0f;
}

__global__ void k_match_3(float* out, const float* mid, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = mid[i] + 4.0f;
}

#if CUDA_VERSION >= 12000
__global__ void k_tma_param(CUtensorMap tmap, float* out, const float* in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] + 5.0f;
}

__global__ void k_tma_load(const __grid_constant__ CUtensorMap tmap, float* out) {
#if __CUDA_ARCH__ >= 900
  alignas(128) __shared__ float tile[16][16];
  __shared__ uint64_t bar;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "l"(&bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "l"(&bar), "r"(static_cast<uint32_t>(sizeof(tile))) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "l"(tile), "l"(&tmap), "r"(blockIdx.x * 16), "r"(0), "l"(&bar) : "memory");
  }
  __syncthreads();
  uint32_t done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;"
                 " selp.b32 %0, 1, 0, p; }" : "=r"(done) : "l"(&bar) : "memory");
  out[blockIdx.x * 256 + threadIdx.x] = tile[threadIdx.x >> 4][threadIdx.x & 15];
#endif
}
#endif

static int run_workload(const std::string& mode) {
  constexpr int N = 1024;
  constexpr size_t BYTES = N * sizeof(float);
  std::vector<float> h_in(N), h_bias(N), h_out(N, 0.0f);
  for (int i = 0; i < N; ++i) {
    h_in[i] = static_cast<float>(i) * 0.25f;
    h_bias[i] = static_cast<float>(i % 7) * 0.5f;
  }
  float *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr, *d_bias = nullptr;
  assert(cudaMalloc(&d_in, BYTES) == cudaSuccess);
  assert(cudaMalloc(&d_mid, BYTES) == cudaSuccess);
  assert(cudaMalloc(&d_out, BYTES) == cudaSuccess);
  assert(cudaMalloc(&d_bias, BYTES) == cudaSuccess);
  assert(cudaMemcpy(d_in, h_in.data(), BYTES, cudaMemcpyHostToDevice) == cudaSuccess);
  assert(cudaMemcpy(d_bias, h_bias.data(), BYTES, cudaMemcpyHostToDevice) == cudaSuccess);
  assert(cudaMemset(d_mid, 0, BYTES) == cudaSuccess);
  assert(cudaMemset(d_out, 0, BYTES) == cudaSuccess);

  if (mode == "const_global") {
    float tbl[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    assert(cudaMemcpyToSymbol(c_tbl, tbl, sizeof(tbl)) == cudaSuccess);
    assert(cudaMemcpyToSymbol(g_bias_ptr, &d_bias, sizeof(d_bias)) == cudaSuccess);
    k_const_and_ptr<<<4, 256>>>(d_out, d_in, N);
    assert(cudaDeviceSynchronize() == cudaSuccess);
  } else if (mode == "rt_graph") {
    cudaGraph_t graph = nullptr;
    assert(cudaGraphCreate(&graph, 0) == cudaSuccess);
    cudaGraphNode_t n1 = nullptr, n2 = nullptr;
    int n_arg = N;
    void* args1[3] = {&d_mid, &d_in, &n_arg};
    cudaKernelNodeParams p1{};
    p1.func = reinterpret_cast<void*>(k_stage1);
    p1.gridDim = dim3(4, 1, 1);
    p1.blockDim = dim3(256, 1, 1);
    p1.kernelParams = args1;
    assert(cudaGraphAddKernelNode(&n1, graph, nullptr, 0, &p1) == cudaSuccess);
    void* args2[3] = {&d_out, &d_mid, &n_arg};
    cudaKernelNodeParams p2{};
    p2.func = reinterpret_cast<void*>(k_stage2);
    p2.gridDim = dim3(4, 1, 1);
    p2.blockDim = dim3(256, 1, 1);
    p2.kernelParams = args2;
    assert(cudaGraphAddKernelNode(&n2, graph, &n1, 1, &p2) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "stream_graph" || mode == "mid_graph") {
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_stage1<<<4, 256, 0, st>>>(d_mid, d_in, N);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) {
      float exp = (h_in[i] + 3.0f) * 2.5f + 1.0f;
      assert(h_out[i] == exp);
    }
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "mid_indirect") {
    float** d_tbl = nullptr;
    assert(cudaMalloc(&d_tbl, sizeof(float*)) == cudaSuccess);
    assert(cudaMemcpy(d_tbl, &d_mid, sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_indirect_add<<<4, 256, 0, st>>>(d_tbl, N);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    std::vector<float> h_mid(N);
    assert(cudaMemcpy(h_mid.data(), d_mid, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) {
      assert(h_mid[i] == 8.0f);
      assert(h_out[i] == 8.0f * 2.5f + 1.0f);
    }
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_tbl);
  } else if (mode == "mid_memset") {
    std::vector<float> h_eight(N, 8.0f);
    assert(cudaMemcpy(d_mid, h_eight.data(), BYTES, cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    assert(cudaMemsetAsync(d_mid, 0, BYTES, st) == cudaSuccess);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 1.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "start_memset") {
    std::vector<float> h_eight(N, 8.0f);
    assert(cudaMemcpy(d_in, h_eight.data(), BYTES, cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    assert(cudaMemsetAsync(d_in, 0, BYTES, st) == cudaSuccess);
    k_stage1<<<4, 256, 0, st>>>(d_mid, d_in, N);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 3.0f * 2.5f + 1.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "skip_middle") {
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_match_1<<<4, 256, 0, st>>>(d_mid, d_in, N);
    k_middle<<<4, 256, 0, st>>>(d_mid, N);
    k_match_3<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == (h_in[i] + 2.0f) * 3.0f + 4.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "mid_counter") {
    int zero = 0, got_cnt = 0;
    assert(cudaMemcpyToSymbol(g_counter, &zero, sizeof(zero)) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_inc_counter<<<4, 256, 0, st>>>(d_mid, d_in, N);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpyFromSymbol(&got_cnt, g_counter, sizeof(got_cnt)) == cudaSuccess);
    assert(got_cnt == 1);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "mid_glb_ptr_big") {
    void* d_big = nullptr;
    assert(cudaMalloc(&d_big, 72ull << 20) == cudaSuccess);
    assert(cudaMemcpyToSymbol(g_bias_ptr, &d_mid, sizeof(d_mid)) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_write_glb_ptr<<<4, 256, 0, st>>>(N);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    std::vector<float> h_mid(N);
    assert(cudaMemcpy(h_mid.data(), d_mid, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_mid[i] == 8.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_big);
  } else if (mode == "mid_host_cb") {
    int cb_calls = 0;
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_stage1<<<4, 256, 0, st>>>(d_mid, d_in, N);
    assert(cudaLaunchHostFunc(st, host_inc_cb, &cb_calls) == cudaSuccess);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cb_calls == 1);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "mid_exec_setparams") {
    cudaGraph_t graph = nullptr;
    assert(cudaGraphCreate(&graph, 0) == cudaSuccess);
    cudaGraphNode_t n1 = nullptr, n2 = nullptr;
    float v1 = 8.0f;
    int n_arg = N;
    void* args1[3] = {&d_mid, &v1, &n_arg};
    cudaKernelNodeParams p1{};
    p1.func = reinterpret_cast<void*>(k_set_val);
    p1.gridDim = dim3(4, 1, 1);
    p1.blockDim = dim3(256, 1, 1);
    p1.kernelParams = args1;
    assert(cudaGraphAddKernelNode(&n1, graph, nullptr, 0, &p1) == cudaSuccess);
    void* args2[3] = {&d_out, &d_mid, &n_arg};
    cudaKernelNodeParams p2{};
    p2.func = reinterpret_cast<void*>(k_stage2);
    p2.gridDim = dim3(4, 1, 1);
    p2.blockDim = dim3(256, 1, 1);
    p2.kernelParams = args2;
    assert(cudaGraphAddKernelNode(&n2, graph, &n1, 1, &p2) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    float v2 = 3.0f;
    void* args1_new[3] = {&d_mid, &v2, &n_arg};
    p1.kernelParams = args1_new;
    assert(cudaGraphExecKernelNodeSetParams(exec, n1, &p1) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 3.0f * 2.5f + 1.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "memset_between") {
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_match_1<<<4, 256, 0, st>>>(d_mid, d_in, N);
    assert(cudaMemsetAsync(d_mid, 0, BYTES, st) == cudaSuccess);
    k_match_3<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 4.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "prefix_before_two") {
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_stage1<<<4, 256, 0, st>>>(d_bias, d_in, N);
    k_match_1<<<4, 256, 0, st>>>(d_mid, d_bias, N);
    k_match_3<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == h_in[i] + 9.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "mid_untracked_counter") {
    int* d_cnt = nullptr;
    assert(cudaMalloc(&d_cnt, sizeof(int)) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_inc_untracked<<<4, 256, 0, st>>>(d_mid, d_cnt, N);
    k_stage2<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    int h_cnt = 0;
    assert(cudaMemcpy(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(h_cnt == 1);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_cnt);
  } else if (mode == "mid_exec_memset") {
    cudaGraph_t graph = nullptr;
    assert(cudaGraphCreate(&graph, 0) == cudaSuccess);
    cudaGraphNode_t n1 = nullptr, n2 = nullptr;
    cudaMemsetParams mp{};
    mp.dst = d_mid;
    mp.value = 0;
    mp.elementSize = 4;
    mp.width = N;
    mp.height = 1;
    assert(cudaGraphAddMemsetNode(&n1, graph, nullptr, 0, &mp) == cudaSuccess);
    int n_arg = N;
    void* args2[3] = {&d_out, &d_mid, &n_arg};
    cudaKernelNodeParams p2{};
    p2.func = reinterpret_cast<void*>(k_stage2);
    p2.gridDim = dim3(4, 1, 1);
    p2.blockDim = dim3(256, 1, 1);
    p2.kernelParams = args2;
    assert(cudaGraphAddKernelNode(&n2, graph, &n1, 1, &p2) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    float three = 3.0f;
    std::memcpy(&mp.value, &three, 4);
    assert(cudaGraphExecMemsetNodeSetParams(exec, n1, &mp) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 3.0f * 2.5f + 1.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "memcpy_between") {
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
    k_match_1<<<4, 256, 0, st>>>(d_mid, d_in, N);
    assert(cudaMemcpyAsync(d_mid, d_in, BYTES, cudaMemcpyDeviceToDevice, st) == cudaSuccess);
    k_match_3<<<4, 256, 0, st>>>(d_out, d_mid, N);
    cudaGraph_t graph = nullptr;
    assert(cudaStreamEndCapture(st, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == h_in[i] + 4.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "pool_alloc") {
    cudaMemPool_t pool = nullptr;
    assert(cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    float *p_in = nullptr, *p_out = nullptr;
    assert(cudaMallocFromPoolAsync(&p_in, BYTES, pool, st) == cudaSuccess);
    assert(cudaMallocFromPoolAsync(&p_out, BYTES, pool, st) == cudaSuccess);
    assert(cudaMemcpyAsync(p_in, h_in.data(), BYTES, cudaMemcpyHostToDevice, st) == cudaSuccess);
    assert(cudaMemsetAsync(p_out, 0, BYTES, st) == cudaSuccess);
    k_stage1<<<4, 256, 0, st>>>(p_out, p_in, N);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaFreeAsync(p_in, st) == cudaSuccess);
    assert(cudaFreeAsync(p_out, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    cudaStreamDestroy(st);
  } else if (mode == "exec_node_setparams") {
    cudaGraph_t graph = nullptr;
    assert(cudaGraphCreate(&graph, 0) == cudaSuccess);
    cudaGraphNode_t n1 = nullptr, n2 = nullptr;
    float v1 = 8.0f;
    int n_arg = N;
    void* args1[3] = {&d_mid, &v1, &n_arg};
    cudaKernelNodeParams p1{};
    p1.func = reinterpret_cast<void*>(k_set_val);
    p1.gridDim = dim3(4, 1, 1);
    p1.blockDim = dim3(256, 1, 1);
    p1.kernelParams = args1;
    assert(cudaGraphAddKernelNode(&n1, graph, nullptr, 0, &p1) == cudaSuccess);
    void* args2[3] = {&d_out, &d_mid, &n_arg};
    cudaKernelNodeParams p2{};
    p2.func = reinterpret_cast<void*>(k_stage2);
    p2.gridDim = dim3(4, 1, 1);
    p2.blockDim = dim3(256, 1, 1);
    p2.kernelParams = args2;
    assert(cudaGraphAddKernelNode(&n2, graph, &n1, 1, &p2) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    float v2 = 5.0f;
    void* args1_new[3] = {&d_mid, &v2, &n_arg};
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeKernel;
    np.kernel.func = reinterpret_cast<void*>(k_set_val);
    np.kernel.gridDim = dim3(4, 1, 1);
    np.kernel.blockDim = dim3(256, 1, 1);
    np.kernel.kernelParams = args1_new;
    assert(cudaGraphExecNodeSetParams(exec, n1, &np) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 5.0f * 2.5f + 1.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "disabled_node") {
    cudaGraph_t graph = nullptr;
    assert(cudaGraphCreate(&graph, 0) == cudaSuccess);
    cudaGraphNode_t n1 = nullptr, n2 = nullptr;
    int n_arg = N;
    void* args1[3] = {&d_mid, &d_in, &n_arg};
    cudaKernelNodeParams p1{};
    p1.func = reinterpret_cast<void*>(k_stage1);
    p1.gridDim = dim3(4, 1, 1);
    p1.blockDim = dim3(256, 1, 1);
    p1.kernelParams = args1;
    assert(cudaGraphAddKernelNode(&n1, graph, nullptr, 0, &p1) == cudaSuccess);
    void* args2[3] = {&d_out, &d_mid, &n_arg};
    cudaKernelNodeParams p2{};
    p2.func = reinterpret_cast<void*>(k_stage2);
    p2.gridDim = dim3(4, 1, 1);
    p2.blockDim = dim3(256, 1, 1);
    p2.kernelParams = args2;
    assert(cudaGraphAddKernelNode(&n2, graph, &n1, 1, &p2) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    assert(cudaGraphNodeSetEnabled(exec, n1, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == 1.0f);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
  } else if (mode == "exec_node_memset" || mode == "node_attrs" || mode == "child_setparams") {
    cudaGraph_t graph = nullptr, child = nullptr, child_new = nullptr;
    assert(cudaGraphCreate(&graph, 0) == cudaSuccess);
    cudaGraphNode_t n1 = nullptr, n2 = nullptr, nc = nullptr;
    int n_arg = N;
    float v_old = 2.0f, v_new = 6.0f, expect = 0.0f;
    cudaMemsetParams mp{};
    mp.dst = d_mid;
    mp.elementSize = 4;
    mp.width = N;
    mp.height = 1;
    mp.value = 0x40000000u;
    auto kernel_params = [&](void* f, void** args) {
      cudaKernelNodeParams p{};
      p.func = f;
      p.gridDim = dim3(4, 1, 1);
      p.blockDim = dim3(256, 1, 1);
      p.kernelParams = args;
      return p;
    };
    void* old_args[3] = {&d_mid, &v_old, &n_arg};
    void* new_args[3] = {&d_mid, &v_new, &n_arg};
    void* out_args[3] = {&d_out, &d_mid, &n_arg};
    auto p_old = kernel_params(reinterpret_cast<void*>(k_set_val), old_args);
    auto p_new = kernel_params(reinterpret_cast<void*>(k_set_val), new_args);
    auto p_out = kernel_params(reinterpret_cast<void*>(k_stage2), out_args);
    if (mode == "exec_node_memset") {
      assert(cudaGraphAddMemsetNode(&n1, graph, nullptr, 0, &mp) == cudaSuccess);
      expect = 3.0f;
    } else if (mode == "node_attrs") {
      assert(cudaGraphAddKernelNode(&n1, graph, nullptr, 0, &p_old) == cudaSuccess);
      expect = 2.0f;
    } else {
      assert(cudaGraphCreate(&child, 0) == cudaSuccess && cudaGraphCreate(&child_new, 0) == cudaSuccess);
      assert(cudaGraphAddKernelNode(&nc, child, nullptr, 0, &p_old) == cudaSuccess);
      assert(cudaGraphAddKernelNode(&nc, child_new, nullptr, 0, &p_new) == cudaSuccess);
      assert(cudaGraphAddChildGraphNode(&n1, graph, nullptr, 0, child) == cudaSuccess);
      expect = 6.0f;
    }
    assert(cudaGraphAddKernelNode(&n2, graph, &n1, 1, &p_out) == cudaSuccess);
    if (mode == "node_attrs") {
      cudaKernelNodeAttrValue v{};
      v.priority = -1;
      assert(cudaGraphKernelNodeSetAttribute(n2, cudaLaunchAttributePriority, &v) == cudaSuccess);
      v = {};
      v.memSyncDomain = cudaLaunchMemSyncDomainRemote;
      assert(cudaGraphKernelNodeSetAttribute(n2, cudaLaunchAttributeMemSyncDomain, &v) == cudaSuccess);
    }
    cudaGraphExec_t exec = nullptr;
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    if (mode == "exec_node_memset") {
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeMemset;
      np.memset.dst = mp.dst;
      np.memset.elementSize = mp.elementSize;
      np.memset.width = mp.width;
      np.memset.height = mp.height;
      np.memset.value = 0x40400000u;
      assert(cudaGraphExecNodeSetParams(exec, n1, &np) == cudaSuccess);
    } else if (mode == "child_setparams") {
      assert(cudaGraphExecChildGraphNodeSetParams(exec, n1, child_new) == cudaSuccess);
    }
    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    assert(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i) assert(h_out[i] == expect * 2.5f + 1.0f);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    if (child) cudaGraphDestroy(child);
    if (child_new) cudaGraphDestroy(child_new);
    cudaStreamDestroy(st);
  } else if (mode == "tma_replace") {
#if CUDA_VERSION >= 12000
    alignas(128) CUtensorMap tmap{};
    cuuint64_t gdim[2] = {64, 16};
    cuuint64_t gstr[1] = {64 * sizeof(float)};
    cuuint32_t bdim[2] = {16, 16};
    cuuint32_t estr[2] = {1, 1};
    assert(cuTensorMapEncodeTiled(
               &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_in, gdim, gstr, bdim, estr,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    assert(cuTensorMapReplaceAddress(&tmap, d_bias) == CUDA_SUCCESS);
    k_tma_load<<<4, 256>>>(tmap, d_out);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i)
      assert(h_out[i] == h_bias[(i / 256) * 16 + (i & 15) + ((i & 255) >> 4) * 64]);
#endif
  } else if (mode == "tma_im2col") {
#if CUDA_VERSION >= 12000
    float* d_img = nullptr;
    assert(cudaMalloc(&d_img, 4 * 8 * 8 * 16 * sizeof(float)) == cudaSuccess);
    assert(cudaMemset(d_img, 0, 4 * 8 * 8 * 16 * sizeof(float)) == cudaSuccess);
    alignas(128) CUtensorMap tmap{};
    cuuint64_t gdim[4] = {16, 8, 8, 4};
    cuuint64_t gstr[3] = {16 * sizeof(float), 16 * 8 * sizeof(float), 16 * 8 * 8 * sizeof(float)};
    int low[2] = {0, 0}, high[2] = {0, 0};
    cuuint32_t estr[4] = {1, 1, 1, 1};
    assert(cuTensorMapEncodeIm2col(
               &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, d_img, gdim, gstr, low, high, 16, 16,
               estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    k_tma_param<<<4, 256>>>(tmap, d_out, d_in, N);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    cudaFree(d_img);
#endif
  } else if (mode == "tma_encode") {
#if CUDA_VERSION >= 12000
    alignas(128) CUtensorMap tmap{};
    cuuint64_t gdim[2] = {64, 16};
    cuuint64_t gstr[1] = {64 * sizeof(float)};
    cuuint32_t bdim[2] = {16, 16};
    cuuint32_t estr[2] = {1, 1};
    CUresult rc = cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_in, gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    assert(rc == CUDA_SUCCESS);
    k_tma_load<<<4, 256>>>(tmap, d_out);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < N; ++i)
      assert(h_out[i] == h_in[(i / 256) * 16 + (i & 15) + ((i & 255) >> 4) * 64]);
#endif
  }

  cudaFree(d_in);
  cudaFree(d_mid);
  cudaFree(d_out);
  cudaFree(d_bias);
  return 0;
}

static std::string run_cmd(const std::string& cmd, int& out_rc) {
  FILE* fp = popen(cmd.c_str(), "r");
  assert(fp != nullptr);
  std::string out;
  char buf[512];
  while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) out.append(buf, n);
  int st = pclose(fp);
  out_rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  return out;
}

static void check_tensor_maps(const cuproof::CapturedLaunch& l) {
#if CUDA_VERSION >= 12000
  assert(!l.tensor_map_relocs.empty());
  for (const auto& r : l.tensor_map_relocs) {
    const auto& d = r.desc;
    alignas(128) CUtensorMap got{}, want{};
    std::memcpy(&want, l.params[r.param_idx].data() + r.param_offset, sizeof(want));
    auto type = static_cast<CUtensorMapDataType>(d.data_type);
    auto inter = static_cast<CUtensorMapInterleave>(d.interleave);
    auto swz = static_cast<CUtensorMapSwizzle>(d.swizzle);
    auto l2 = static_cast<CUtensorMapL2promotion>(d.l2_promotion);
    auto oob = static_cast<CUtensorMapFloatOOBfill>(d.oob_fill);
    void* addr = reinterpret_cast<void*>(d.global_address);
    CUresult rc = d.kind == static_cast<uint8_t>(cuproof::TensorMapKind::Im2col)
                      ? cuTensorMapEncodeIm2col(&got, type, d.rank, addr, d.global_dim, d.global_strides,
                                                d.lower_corner, d.upper_corner, d.channels_per_pixel,
                                                d.pixels_per_column, d.element_strides, inter, swz, l2, oob)
                      : cuTensorMapEncodeTiled(&got, type, d.rank, addr, d.global_dim, d.global_strides,
                                               d.box_dim, d.element_strides, inter, swz, l2, oob);
    assert(rc == CUDA_SUCCESS && std::memcmp(&got, &want, sizeof(got)) == 0);
  }
#endif
}

static void run_case(const std::string& self, const std::string& inject_so,
                     const std::string& replay_bin, const std::string& mode,
                     const std::string& glob, bool expect_graph, bool check_redact_globals,
                     bool expect_tma) {
  std::string shm = "/cuproof-e2e-" + mode + "-" + std::to_string(getpid());
  std::string raw = "/tmp/cuproof_e2e_" + mode + ".raw";
  std::string bun = "/tmp/cuproof_e2e_" + mode + ".cprepro";
  std::remove(raw.c_str());
  std::remove(bun.c_str());
  shm_unlink(shm.c_str());

  std::string cmd = "CUDA_INJECTION64_PATH=" + inject_so + " CUPROOF_SHM=" + shm +
                    " CUPROOF_SHM_CREATE=1 CUPROOF_CAPTURE_KERNEL='" + glob +
                    "' CUPROOF_CAPTURE_RAW=" + raw + " " + self + " --workload " + mode;
  int rc = 0;
  run_cmd(cmd, rc);
  shm_unlink(shm.c_str());
  assert(rc == 0);
  assert(cuproof_package_raw_capture(raw.c_str(), bun.c_str(), "", 0) == 0);

  cuproof::CapturedLaunch loaded;
  uint32_t flags = 0;
  assert(cuproof::read_bundle(bun, loaded, flags));
  assert(((flags & cuproof::kBundleGraph) != 0) == expect_graph);
  if (expect_tma) check_tensor_maps(loaded);
  if (mode == "node_attrs") {
    bool priority = false, domain = false;
    for (const auto& gn : loaded.graph_nodes)
      for (const auto& la : gn.launch_attrs) {
        priority |= la.id == CU_LAUNCH_ATTRIBUTE_PRIORITY && static_cast<int>(la.v0) == -1;
        domain |= la.id == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN && la.v0 == CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE;
      }
    assert(priority && domain);
  }

  if (check_redact_globals) {
    assert(!loaded.globals.empty());
    std::string red = "/tmp/cuproof_e2e_" + mode + "_red.cprepro";
    assert(cuproof_package_raw_capture(raw.c_str(), red.c_str(), "", 1) == 0);
    cuproof::CapturedLaunch rloaded;
    uint32_t rflags = 0;
    assert(cuproof::read_bundle(red, rloaded, rflags));
    assert(rflags & cuproof::kBundleRedacted);
    for (const auto& g : rloaded.globals)
      for (uint8_t b : g.data) assert(b == 0);
    std::remove(red.c_str());
  }

  int rrc = 0;
  std::string rout =
      run_cmd(replay_bin + " " + bun + " --trials 3 --warmup 1 --dtype fp32 --no-l2-flush", rrc);
  assert(rrc == 0);
  assert(rout.find("\"bitwise_match\":true") != std::string::npos);

  std::remove(raw.c_str());
  std::remove(bun.c_str());
}

static void run_unsupported_case(const std::string& self, const std::string& inject_so,
                                 const std::string& mode, const std::string& glob) {
  std::string shm = "/cuproof-e2e-" + mode + "-" + std::to_string(getpid());
  std::string raw = "/tmp/cuproof_e2e_" + mode + ".raw";
  std::remove(raw.c_str());
  shm_unlink(shm.c_str());
  std::string cmd = "CUDA_INJECTION64_PATH=" + inject_so + " CUPROOF_SHM=" + shm +
                    " CUPROOF_SHM_CREATE=1 CUPROOF_CAPTURE_KERNEL='" + glob +
                    "' CUPROOF_CAPTURE_RAW=" + raw + " " + self + " --workload " + mode;
  int rc = 0;
  run_cmd(cmd, rc);
  shm_unlink(shm.c_str());
  assert(rc == 0);
  FILE* f = std::fopen(raw.c_str(), "rb");
  assert(f == nullptr);
}

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--workload") == 0) return run_workload(argv[2]);
  assert(argc >= 3);
  std::string self = argv[0];
  std::string inject_so = argv[1];
  std::string replay_bin = argv[2];

  run_case(self, inject_so, replay_bin, "const_global", "*k_const_and_ptr*", false, true, false);
  run_case(self, inject_so, replay_bin, "rt_graph", "*k_stage*", true, false, false);
  run_case(self, inject_so, replay_bin, "stream_graph", "*k_stage*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_graph", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_indirect", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_memset", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "start_memset", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "skip_middle", "*k_match_*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_counter", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_untracked_counter", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_glb_ptr_big", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_exec_setparams", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "mid_exec_memset", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "memset_between", "*k_match_*", true, false, false);
  run_case(self, inject_so, replay_bin, "prefix_before_two", "*k_match_*", true, false, false);
  run_case(self, inject_so, replay_bin, "pool_alloc", "*k_stage1*", false, false, false);
  run_case(self, inject_so, replay_bin, "exec_node_setparams", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "disabled_node", "*k_stage2*", false, false, false);
  run_case(self, inject_so, replay_bin, "exec_node_memset", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "node_attrs", "*k_stage2*", true, false, false);
  run_case(self, inject_so, replay_bin, "child_setparams", "*k_stage2*", true, false, false);
  run_unsupported_case(self, inject_so, "mid_host_cb", "*k_stage2*");
  run_unsupported_case(self, inject_so, "memcpy_between", "*k_match_*");
#if CUDA_VERSION >= 12000
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
      major >= 9) {
    assert(cudaSetDevice(0) == cudaSuccess);
    run_case(self, inject_so, replay_bin, "tma_encode", "*k_tma_load*", false, false, true);
    run_case(self, inject_so, replay_bin, "tma_replace", "*k_tma_load*", false, false, true);
    run_case(self, inject_so, replay_bin, "tma_im2col", "*k_tma_param*", false, false, true);
  }
#endif
  return 0;
}
