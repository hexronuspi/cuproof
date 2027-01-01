#include <cuda_runtime.h>

#include <cstdlib>
#include <string>

constexpr int kThreads = 1 << 16;

// #un-tested: SM80, SM86, SM89, SM90, SM100
static __device__ int idx() { return blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void tune_setup(float* out, int iters) {
  extern __shared__ float s[];
  if (threadIdx.x == 0) {
    float x = float(iters) * 1e-6f;
    for (int i = 0; i < iters; ++i) x = fmaf(x, 0.9999f, 0.0001f);
    s[0] = x;
  }
  __syncthreads();
  out[idx()] = s[0] + float(idx());
}

__global__ void tune_block_dependent(float* out, int) { out[idx()] = float(blockDim.x); }

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  float* p = nullptr;
  if (cudaMalloc(&p, kThreads * sizeof(float)) != cudaSuccess) return 3;
  cudaMemset(p, 0, kThreads * sizeof(float));
  auto k = std::string(argv[1]) == "setup" ? tune_setup : tune_block_dependent;
  k<<<kThreads / 32, 32, 1024>>>(p, 20000);
  return cudaDeviceSynchronize() == cudaSuccess ? 0 : 4;
}
