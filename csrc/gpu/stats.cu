#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct GroupStats {
  uint32_t count;
  uint32_t zeros;
  uint32_t nans;
  uint32_t infs;
  float l1;
  float l2_sq;
  uint32_t max_abs_bits;
  float xw_l1;
};

// #un-tested: SM80, SM86, SM89, SM90, SM100
__global__ void tensor_stats_kernel(const float* __restrict w, const float* __restrict x,
                                    uint32_t num_groups, uint32_t group_size,
                                    uint32_t blocks_per_group, float zero_eps,
                                    GroupStats* __restrict out) {
  uint32_t g = blockIdx.x;
  if (g >= num_groups) return;
  const float* wg = w + static_cast<size_t>(g) * group_size;
  const float* xg = x ? (x + static_cast<size_t>(g) * group_size) : nullptr;

  uint32_t zeros = 0, nans = 0, infs = 0;
  float l1 = 0.0f, l2_sq = 0.0f, max_a = 0.0f, xw = 0.0f;
  uint32_t stride = blocks_per_group * blockDim.x;
  for (uint32_t i = blockIdx.y * blockDim.x + threadIdx.x; i < group_size; i += stride) {
    float v = wg[i];
    if (isnan(v)) {
      ++nans;
    } else if (isinf(v)) {
      ++infs;
    } else {
      float a = fabsf(v);
      if (a <= zero_eps) ++zeros;
      l1 += a;
      l2_sq += v * v;
      if (a > max_a) max_a = a;
      if (xg) {
        float xv = xg[i];
        if (!isnan(xv) && !isinf(xv)) xw += fabsf(xv) * a;
      }
    }
  }

  unsigned mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    zeros += __shfl_down_sync(mask, zeros, off);
    nans += __shfl_down_sync(mask, nans, off);
    infs += __shfl_down_sync(mask, infs, off);
    l1 += __shfl_down_sync(mask, l1, off);
    l2_sq += __shfl_down_sync(mask, l2_sq, off);
    float om = __shfl_down_sync(mask, max_a, off);
    if (om > max_a) max_a = om;
    xw += __shfl_down_sync(mask, xw, off);
  }
  __shared__ uint32_t s_z[8], s_n[8], s_i[8];
  __shared__ float s_l1[8], s_l2[8], s_m[8], s_xw[8];
  uint32_t lane = threadIdx.x & 31u;
  uint32_t wid = threadIdx.x >> 5;
  if (lane == 0) {
    s_z[wid] = zeros;
    s_n[wid] = nans;
    s_i[wid] = infs;
    s_l1[wid] = l1;
    s_l2[wid] = l2_sq;
    s_m[wid] = max_a;
    s_xw[wid] = xw;
  }
  __syncthreads();
  if (wid == 0) {
    bool act = lane < (blockDim.x >> 5);
    zeros = act ? s_z[lane] : 0;
    nans = act ? s_n[lane] : 0;
    infs = act ? s_i[lane] : 0;
    l1 = act ? s_l1[lane] : 0.0f;
    l2_sq = act ? s_l2[lane] : 0.0f;
    max_a = act ? s_m[lane] : 0.0f;
    xw = act ? s_xw[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      zeros += __shfl_down_sync(mask, zeros, off);
      nans += __shfl_down_sync(mask, nans, off);
      infs += __shfl_down_sync(mask, infs, off);
      l1 += __shfl_down_sync(mask, l1, off);
      l2_sq += __shfl_down_sync(mask, l2_sq, off);
      float om = __shfl_down_sync(mask, max_a, off);
      if (om > max_a) max_a = om;
      xw += __shfl_down_sync(mask, xw, off);
    }
    if (lane == 0) {
      atomicAdd(&out[g].zeros, zeros);
      atomicAdd(&out[g].nans, nans);
      atomicAdd(&out[g].infs, infs);
      atomicAdd(&out[g].l1, l1);
      atomicAdd(&out[g].l2_sq, l2_sq);
      atomicMax(&out[g].max_abs_bits, __float_as_uint(max_a));
      atomicAdd(&out[g].xw_l1, xw);
    }
  }
}

struct MmapF32 {
  const float* ptr = nullptr;
  size_t count = 0;
  size_t bytes = 0;
  bool open(const char* path) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || (st.st_size % sizeof(float)) != 0) {
      ::close(fd);
      return false;
    }
    bytes = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    ptr = static_cast<const float*>(p);
    count = bytes / sizeof(float);
    return true;
  }
  ~MmapF32() {
    if (ptr) ::munmap(const_cast<float*>(ptr), bytes);
  }
};

int main(int argc, char** argv) {
  const char* w_path = nullptr;
  const char* x_path = nullptr;
  uint32_t groups = 1;
  float eps = 1e-6f;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) w_path = argv[++i];
    else if (std::strcmp(argv[i], "--acts") == 0 && i + 1 < argc) x_path = argv[++i];
    else if (std::strcmp(argv[i], "--groups") == 0 && i + 1 < argc) groups = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--eps") == 0 && i + 1 < argc) eps = std::strtof(argv[++i], nullptr);
  }
  if (!w_path || groups == 0) {
    std::fprintf(stderr, "usage: cuproof-stats --weights FILE [--acts FILE] [--groups N] [--eps F]\n");
    return 2;
  }
  MmapF32 hw, hx;
  if (!hw.open(w_path) || hw.count % groups != 0) return 2;
  if (x_path && (!hx.open(x_path) || hx.count != hw.count)) return 2;
  uint32_t gsz = static_cast<uint32_t>(hw.count / groups);

  float *dw = nullptr, *dx = nullptr;
  GroupStats* dout = nullptr;
  if (cudaMalloc(&dw, hw.bytes) != cudaSuccess) return 2;
  cudaMemcpyAsync(dw, hw.ptr, hw.bytes, cudaMemcpyHostToDevice, 0);
  if (hx.ptr) {
    if (cudaMalloc(&dx, hx.bytes) != cudaSuccess) return 2;
    cudaMemcpyAsync(dx, hx.ptr, hx.bytes, cudaMemcpyHostToDevice, 0);
  }
  cudaMalloc(&dout, groups * sizeof(GroupStats));
  cudaMemsetAsync(dout, 0, groups * sizeof(GroupStats), 0);
  uint32_t bpg = (gsz + 255u) / 256u;
  if (bpg > 32u) bpg = 32u;
  if (bpg == 0) bpg = 1;
  dim3 grid(groups, bpg, 1);
  tensor_stats_kernel<<<grid, 256>>>(dw, dx, groups, gsz, bpg, eps, dout);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 2;

  std::vector<GroupStats> h_out(groups);
  cudaMemcpy(h_out.data(), dout, groups * sizeof(GroupStats), cudaMemcpyDeviceToHost);
  cudaFree(dw);
  if (dx) cudaFree(dx);
  cudaFree(dout);

  std::printf("{\"groups\":[");
  for (uint32_t g = 0; g < groups; ++g) {
    const auto& s = h_out[g];
    double zf = gsz ? static_cast<double>(s.zeros) / gsz : 0.0;
    double l2 = std::sqrt(static_cast<double>(s.l2_sq));
    float max_a = 0.0f;
    std::memcpy(&max_a, &s.max_abs_bits, 4);
    std::printf("%s{\"group\":%u,\"count\":%u,\"zero_frac\":%.6f,\"l1\":%.6g,\"l2\":%.6g,"
                "\"max_abs\":%.6g,\"nan_count\":%u,\"inf_count\":%u,\"xw_l1\":%.6g}",
                g ? "," : "", g, gsz, zf, s.l1, l2, max_a, s.nans, s.infs, s.xw_l1);
  }
  std::printf("]}\n");
  return 0;
}
