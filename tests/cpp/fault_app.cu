#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

constexpr int kN = 64 * 256;

// #un-tested: SM80, SM86, SM89, SM90, SM100
static __device__ int idx() { return blockIdx.x * blockDim.x + threadIdx.x; }
static __device__ float spin(int iters) {
  float x = float(idx()) * 0.001f + 1.0f;
  for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0001f, 0.0001f);
  return x;
}
__global__ void work_kernel(float* out, int iters) { out[idx()] = spin(iters); }
__global__ void ncclDevKernel_test(float* out, int iters) { out[idx()] = spin(iters); }
__global__ void accum_kernel(float* out, int) { out[idx()] += 1.0f; }
__global__ void zero_kernel(float* out, int) { out[idx()] = 0.0f; }
__global__ void fp8_kernel(float* out, int) {
  reinterpret_cast<uint8_t*>(out)[idx()] = __nv_cvt_float_to_fp8(float(idx() % 400 + 1), __NV_NOSAT, __NV_E4M3);
}
__global__ void fp8nan_kernel(float* out, int) {
  reinterpret_cast<uint8_t*>(out)[idx()] = __nv_cvt_float_to_fp8(800.0f, __NV_NOSAT, __NV_E4M3);
}
__global__ void addr_kernel(unsigned long long out, int) { reinterpret_cast<float*>(out)[idx()] += 1.0f; }
__global__ void indirect_kernel(float** out, int) { out[0][idx()] += 1.0f; }
__device__ float table[256];
__global__ void fill_table() { table[threadIdx.x] = 3.0f; }
__global__ void table_kernel(float* out, int) { out[idx()] = table[threadIdx.x]; }

static void launch(void (*k)(float*, int), float* p, int iters = 1) { k<<<64, 256>>>(p, iters); }

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  std::string mode = argv[1];
  int n = std::atoi(argv[2]);
  auto alloc = [](size_t bytes) {
    float* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) std::exit(3);
    cudaMemset(p, 0, bytes);
    return p;
  };
  float* buf = alloc(mode == "big" ? 64ull << 20 : kN * sizeof(float));
  if (mode == "mixed") {
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(n);
    for (uint64_t i = 1; std::chrono::steady_clock::now() < end; ++i) launch(work_kernel, buf, i % 256 ? 10 : 600000);
  } else if (mode == "table") {
    fill_table<<<1, 256>>>();
    for (int i = 0; i < n; ++i) {
      launch(table_kernel, buf);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  } else if (mode == "gap") {
    for (int i = 0; i < n; ++i) {
      launch(work_kernel, buf, 600000);
      cudaDeviceSynchronize();
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    launch(work_kernel, buf);
  } else if (mode == "nccl") {
    for (int i = 0; i < n; ++i) launch(ncclDevKernel_test, buf, 1200000);
    launch(work_kernel, buf, 1200000);
  } else if (mode == "threads") {
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t)
      ts.emplace_back([&] {
        float* p = alloc(kN * sizeof(float));
        for (int i = 0; i < n; ++i) launch(accum_kernel, p);
        cudaDeviceSynchronize();
      });
    for (auto& t : ts) t.join();
  } else if (mode == "addr") {
    for (int i = 0; i < n; ++i) addr_kernel<<<64, 256>>>(reinterpret_cast<unsigned long long>(buf), 1);
  } else if (mode == "indirect") {
    float** ptrs = reinterpret_cast<float**>(alloc(sizeof(buf)));
    cudaMemcpy(ptrs, &buf, sizeof(buf), cudaMemcpyHostToDevice);
    for (int i = 0; i < n; ++i) indirect_kernel<<<64, 256>>>(ptrs, 1);
  } else if (mode == "graph") {
    void* h = dlopen(std::getenv("CUDA_INJECTION64_PATH"), RTLD_LAZY);
    auto layer = reinterpret_cast<void (*)(const char*)>(dlsym(h, "cuproof_inject_set_layer"));
    if (!layer) return 4;
    cudaGraph_t g;
    cudaGraphExec_t exec;
    cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
    layer("layerA");
    work_kernel<<<64, 256, 0, cudaStreamPerThread>>>(buf, 1);
    layer("layerB");
    accum_kernel<<<64, 256, 0, cudaStreamPerThread>>>(buf, 1);
    if (cudaStreamEndCapture(cudaStreamPerThread, &g) != cudaSuccess ||
        cudaGraphInstantiate(&exec, g, 0) != cudaSuccess)
      return 6;
    layer("launcher");
    for (int i = 0; i < n; ++i) cudaGraphLaunch(exec, cudaStreamPerThread);
  } else if (mode == "loss") {
    void* h = dlopen(std::getenv("CUDA_INJECTION64_PATH"), RTLD_LAZY);
    auto report = reinterpret_cast<void (*)(uint32_t, float)>(dlsym(h, "cuproof_inject_report_loss"));
    if (!report) return 4;
    launch(work_kernel, buf);
    std::this_thread::sleep_for(std::chrono::milliseconds(n));
    const float losses[] = {2.0f, 1.9f, 5.0f, 20.0f, NAN, INFINITY, 19.0f};
    for (uint32_t i = 0; i < 7; ++i) report(i + 1, losses[i]);
    std::this_thread::sleep_for(std::chrono::milliseconds(n));
  } else {
    auto k = mode == "accum" ? accum_kernel : mode == "zero" ? zero_kernel : mode == "fp8" ? fp8_kernel
           : mode == "fp8nan" ? fp8nan_kernel : work_kernel;
    for (int i = 0; i < n; ++i) launch(k, buf);
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return 5;
  cudaFree(buf);
  return 0;
}
