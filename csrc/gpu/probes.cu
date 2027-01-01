#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

static __device__ __forceinline__ uint32_t read_smid() {
  uint32_t id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

static __device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void sm_probe_kernel(uint32_t* sm_ids, uint64_t* dur_ns, float* sink, int iters) {
  uint32_t sm0 = read_smid();
  uint64_t t0 = read_globaltimer();
  float x = float(threadIdx.x + 1) * 0.001f;
  float y = float(blockIdx.x + 1) * 0.002f;
  for (int i = 0; i < iters; ++i) {
    x = fmaf(x, 0.9999f, 0.0001f * y + 0.001f);
    y = fmaf(y, 0.9999f, 0.0001f * x + 0.002f);
  }
  __syncthreads();
  uint64_t t1 = read_globaltimer();
  uint32_t sm1 = read_smid();
  if (threadIdx.x == 0) {
    sm_ids[blockIdx.x] = (sm0 == sm1) ? sm0 : 0xffffffffu;
    dur_ns[blockIdx.x] = t1 >= t0 ? (t1 - t0) : 0;
    sink[blockIdx.x] = x + y;
  }
}

__global__ void stream_copy_kernel(const float4* __restrict src, float4* __restrict dst, size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t i = idx;
  for (; i + stride * 3 < n; i += stride * 4) {
    float4 a = src[i];
    float4 b = src[i + stride];
    float4 c = src[i + stride * 2];
    float4 d = src[i + stride * 3];
    dst[i] = a;
    dst[i + stride] = b;
    dst[i + stride * 2] = c;
    dst[i + stride * 3] = d;
  }
  for (; i < n; i += stride) dst[i] = src[i];
}

static double bench_bw_gbs(size_t bytes, int trials) {
  size_t n4 = bytes / sizeof(float4);
  float4 *d_src = nullptr, *d_dst = nullptr;
  if (cudaMalloc(&d_src, bytes) != cudaSuccess || cudaMalloc(&d_dst, bytes) != cudaSuccess) {
    if (d_src) cudaFree(d_src);
    if (d_dst) cudaFree(d_dst);
    return 0.0;
  }
  cudaMemset(d_src, 1, bytes);
  cudaMemset(d_dst, 0, bytes);
  int blocks = 256, threads = 256;
  for (int i = 0; i < 3; ++i) stream_copy_kernel<<<blocks, threads>>>(d_src, d_dst, n4);
  cudaDeviceSynchronize();
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::vector<double> ms_list;
  ms_list.reserve(trials);
  for (int i = 0; i < trials; ++i) {
    cudaEventRecord(e0);
    stream_copy_kernel<<<blocks, threads>>>(d_src, d_dst, n4);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    ms_list.push_back(ms);
  }
  std::sort(ms_list.begin(), ms_list.end());
  double p50_s = ms_list[ms_list.size() / 2] * 1e-3;
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(d_src);
  cudaFree(d_dst);
  return p50_s > 0.0 ? (2.0 * static_cast<double>(bytes) / p50_s) / 1e9 : 0.0;
}

__global__ void empty_kernel() {}

int launch_cost() {
  using clock = std::chrono::steady_clock;
  double best = 1e30;
  empty_kernel<<<1, 1>>>();
  if (cudaGetLastError() != cudaSuccess) return 1;
  for (int round = 0; round < 40; ++round) {
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    const auto t0 = clock::now();
    for (int i = 0; i < 500; ++i) empty_kernel<<<1, 1>>>();
    if (cudaGetLastError() != cudaSuccess) return 1;
    best = std::min(best, std::chrono::duration<double, std::nano>(clock::now() - t0).count() / 500);
  }
  std::printf("%.1f\n", best);
  return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--launch-cost") return launch_cost();
  int repeats = argc > 1 ? std::atoi(argv[1]) : 15;
  int iters = argc > 2 ? std::atoi(argv[2]) : 20000;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 2;

  std::printf("{\"gpus\":[");
  for (int d = 0; d < ndev; ++d) {
    cudaSetDevice(d);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, d);
    int nsm = prop.multiProcessorCount;
    int grid = nsm * 4;

    uint32_t* d_sm = nullptr;
    uint64_t* d_dur = nullptr;
    float* d_sink = nullptr;
    cudaMalloc(&d_sm, grid * sizeof(uint32_t));
    cudaMalloc(&d_dur, grid * sizeof(uint64_t));
    cudaMalloc(&d_sink, grid * sizeof(float));

    std::vector<uint32_t> h_sm(grid);
    std::vector<uint64_t> h_dur(grid);
    std::vector<std::vector<uint64_t>> per_sm(nsm);

    sm_probe_kernel<<<grid, 256>>>(d_sm, d_dur, d_sink, iters);
    cudaDeviceSynchronize();
    for (int r = 0; r < repeats; ++r) {
      sm_probe_kernel<<<grid, 256>>>(d_sm, d_dur, d_sink, iters);
      cudaDeviceSynchronize();
      cudaMemcpy(h_sm.data(), d_sm, grid * sizeof(uint32_t), cudaMemcpyDeviceToHost);
      cudaMemcpy(h_dur.data(), d_dur, grid * sizeof(uint64_t), cudaMemcpyDeviceToHost);
      for (int b = 0; b < grid; ++b) {
        if (h_sm[b] < static_cast<uint32_t>(nsm)) per_sm[h_sm[b]].push_back(h_dur[b]);
      }
    }

    size_t hbm_bytes = std::max<size_t>(256ull << 20, static_cast<size_t>(prop.l2CacheSize) * 4ull);
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && free_mem > 0) {
      size_t cap = free_mem / 4;
      if (hbm_bytes > cap) hbm_bytes = cap & ~static_cast<size_t>(15);
    }
    if (hbm_bytes > (512ull << 20)) hbm_bytes = 512ull << 20;
    double hbm_gbs = bench_bw_gbs(hbm_bytes, 10);
    double l2_gbs = bench_bw_gbs(2ull << 20, 20);

    if (d > 0) std::printf(",");
    std::printf("{\"device\":%d,\"name\":\"%s\",\"sm\":%d,\"sm_count\":%d,\"hbm_gbs\":%.2f,\"l2_gbs\":%.2f,\"sm_p50_ns\":[",
                d, prop.name, prop.major * 10 + prop.minor, nsm, hbm_gbs, l2_gbs);
    for (int s = 0; s < nsm; ++s) {
      uint64_t med = 0;
      if (!per_sm[s].empty()) {
        std::sort(per_sm[s].begin(), per_sm[s].end());
        med = per_sm[s][per_sm[s].size() / 2];
      }
      std::printf("%s%llu", s ? "," : "", static_cast<unsigned long long>(med));
    }
    std::printf("]}");

    cudaFree(d_sm);
    cudaFree(d_dur);
    cudaFree(d_sink);
  }
  std::printf("],\"p2p\":[");
  // #un-tested: multi-GPU P2P/NCCL
  bool first_p2p = true;
  if (ndev >= 2) {
    size_t p2p_bytes = 32ull << 20;
    for (int src = 0; src < ndev; ++src) {
      int dst = (src + 1) % ndev;
      int can = 0;
      cudaDeviceCanAccessPeer(&can, src, dst);
      void *ps = nullptr, *pd = nullptr;
      cudaSetDevice(src);
      cudaMalloc(&ps, p2p_bytes);
      cudaSetDevice(dst);
      cudaMalloc(&pd, p2p_bytes);
      cudaSetDevice(src);
      if (can) cudaDeviceEnablePeerAccess(dst, 0);
      cudaEvent_t e0 = nullptr, e1 = nullptr;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      cudaMemcpyPeerAsync(pd, dst, ps, src, p2p_bytes, 0);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int k = 0; k < 5; ++k) cudaMemcpyPeerAsync(pd, dst, ps, src, p2p_bytes, 0);
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0, e1);
      double gbs = ms > 0.0f ? (5.0 * static_cast<double>(p2p_bytes) / (ms * 1e-3)) / 1e9 : 0.0;
      std::printf("%s{\"src\":%d,\"dst\":%d,\"p2p_enabled\":%s,\"ring_gbs\":%.2f}",
                  first_p2p ? "" : ",", src, dst, can ? "true" : "false", gbs);
      first_p2p = false;
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      cudaSetDevice(src);
      cudaFree(ps);
      cudaSetDevice(dst);
      cudaFree(pd);
    }
  }
  std::printf("]}\n");
  return 0;
}
