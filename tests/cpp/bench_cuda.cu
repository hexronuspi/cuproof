#include <cuda_runtime.h>
#include <dlfcn.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

__global__ void work_kernel(float* out, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = float(i) * 0.001f + 1.0f;
  for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0001f, 0.0001f);
  out[i] = x;
}

int main(int argc, char** argv) {
  int launches = argc > 1 ? std::atoi(argv[1]) : 10000;
  int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  bool step_mode = argc > 3 && std::strcmp(argv[3], "--steps") == 0;
  float* d_out = nullptr;
  if (cudaMalloc(&d_out, 256 * 64 * sizeof(float)) != cudaSuccess) return 1;

  if (step_mode) {
    using FnStep = void (*)(uint32_t);
    using FnLayer = void (*)(const char*);
    FnStep set_step = nullptr;
    FnLayer set_layer = nullptr;
    if (const char* p = std::getenv("CUDA_INJECTION64_PATH")) {
      void* h = dlopen(p, RTLD_LAZY | RTLD_NOLOAD);
      if (!h) h = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
      if (h) {
        set_step = reinterpret_cast<FnStep>(dlsym(h, "cuproof_inject_set_step"));
        set_layer = reinterpret_cast<FnLayer>(dlsym(h, "cuproof_inject_set_layer"));
      }
    }
    for (int s = 1; s <= launches; ++s) {
      std::string ly = "layer_" + std::to_string(s);
      if (set_step) set_step(static_cast<uint32_t>(s));
      if (set_layer) set_layer(ly.c_str());
      work_kernel<<<64, 256>>>(d_out, iters);
    }
    if (set_step) set_step(0);
    if (set_layer) set_layer("");
    cudaDeviceSynchronize();
    cudaFree(d_out);
    return 0;
  }

  for (int i = 0; i < 100; ++i) work_kernel<<<64, 256>>>(d_out, iters);
  cudaDeviceSynchronize();

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < launches; ++i) work_kernel<<<64, 256>>>(d_out, iters);
  cudaDeviceSynchronize();
  auto t1 = std::chrono::steady_clock::now();
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  std::printf("launches=%d total_ms=%.2f us_per_kernel=%.3f\n", launches, us / 1000.0, us / launches);
  cudaFree(d_out);
  return 0;
}
