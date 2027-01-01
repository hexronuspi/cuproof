#include <cuda_runtime.h>

#include <cstdint>

#include "gpu/dtype.h"

namespace {
constexpr uint32_t kThreads = 256, kMaxBlocks = 1024, kFlags = 3;
constexpr uint32_t kHigh = 0x80808080u, kLow7 = 0x7f7f7f7fu;

__device__ uint32_t zero_bytes(uint32_t x) { return ~(x + kLow7) & kHigh; }

struct Verdict {
  uint32_t bad = 0, saturated = 0, underflow = 0;
};

__device__ void check_fp8(uint32_t w, uint32_t exponent, uint32_t largest, bool has_inf, Verdict& v) {
  const uint32_t m = w & kLow7;
  v.bad |= has_inf ? zero_bytes((m & exponent) ^ exponent) : zero_bytes(m ^ kLow7);
  v.saturated |= zero_bytes(m ^ largest);
  v.underflow |= zero_bytes(m & exponent) & ~zero_bytes(m);
}

template <cuproof::DType DT>
__device__ __forceinline__ void check_word(uint32_t w, Verdict& v) {
  if constexpr (DT == cuproof::DType::FP32) {
    v.bad |= (w & 0x7f800000u) == 0x7f800000u;
  } else if constexpr (DT == cuproof::DType::FP16) {
    v.bad |= (w & 0x7c00u) == 0x7c00u || (w & 0x7c000000u) == 0x7c000000u;
  } else if constexpr (DT == cuproof::DType::BF16) {
    v.bad |= (w & 0x7f80u) == 0x7f80u || (w & 0x7f800000u) == 0x7f800000u;
  } else if constexpr (DT == cuproof::DType::FP8_E4M3) {
    check_fp8(w, 0x78787878u, 0x7e7e7e7eu, false, v);
  } else if constexpr (DT == cuproof::DType::FP8_E5M2) {
    check_fp8(w, 0x7c7c7c7cu, 0x7b7b7b7bu, true, v);
  }
}

__device__ uint32_t keep_bytes(uint32_t w, int64_t at, int64_t begin, int64_t end) {
  for (int b = 0; b < 4; ++b)
    if (at + b < begin || at + b >= end) w &= ~(0xffu << (8 * b));
  return w;
}
}

// #un-tested: SM80, SM86, SM89, SM90, SM100
template <cuproof::DType DT>
__global__ void cuproof_check_finite_kernel(const void* __restrict__ ptr, size_t numel,
                                            uint32_t* __restrict__ d_flag, uint32_t tag) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const auto* __restrict__ base = reinterpret_cast<const uint4*>(addr & ~uintptr_t{15});
  const int64_t begin = addr & 15, end = begin + numel * cuproof::dtype_bytes(DT);
  const int64_t lanes = (end + 15) / 16;
  Verdict v;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < lanes; i += gridDim.x * blockDim.x) {
    uint4 q = __ldg(&base[i]);
    if (i == 0 || i == lanes - 1) {
      q.x = keep_bytes(q.x, i * 16, begin, end);
      q.y = keep_bytes(q.y, i * 16 + 4, begin, end);
      q.z = keep_bytes(q.z, i * 16 + 8, begin, end);
      q.w = keep_bytes(q.w, i * 16 + 12, begin, end);
    }
    check_word<DT>(q.x, v);
    check_word<DT>(q.y, v);
    check_word<DT>(q.z, v);
    check_word<DT>(q.w, v);
  }
  const int bad = __syncthreads_or(v.bad), sat = __syncthreads_or(v.saturated), under = __syncthreads_or(v.underflow);
  if (threadIdx.x) return;
  if (bad) atomicCAS_system(&d_flag[0], 0u, tag);
  if (sat) atomicCAS_system(&d_flag[1], 0u, tag);
  if (under) atomicCAS_system(&d_flag[2], 0u, tag);
}

namespace {
struct Flags {
  volatile uint32_t* host = nullptr;
  uint32_t* device = nullptr;
  Flags() {
    void* p = nullptr;
    if (cudaHostAlloc(&p, kFlags * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return;
    host = static_cast<uint32_t*>(p);
    for (uint32_t i = 0; i < kFlags; ++i) host[i] = 0;
    cudaHostGetDevicePointer(&device, p, 0);
  }
};

Flags& flags() {
  static Flags f;
  return f;
}
}

extern "C" {
int cuproof_finite_check(const void* ptr, uint64_t numel, uint32_t dtype, uint32_t tag, int device, void* stream) {
  if (!numel) return 0;
  int current = 0;
  if (cudaGetDevice(&current) != cudaSuccess || (current != device && cudaSetDevice(device) != cudaSuccess)) return -1;
  const auto dt = static_cast<cuproof::DType>(dtype);
  if (flags().device && cuproof::dtype_bytes(dt)) {
    const uint64_t blocks = (numel * cuproof::dtype_bytes(dt) + 31) / 16 / kThreads + 1;
    const uint32_t grid = static_cast<uint32_t>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
    auto st = static_cast<cudaStream_t>(stream);
    switch (dt) {
      case cuproof::DType::FP32:
        cuproof_check_finite_kernel<cuproof::DType::FP32><<<grid, kThreads, 0, st>>>(ptr, numel, flags().device, tag);
        break;
      case cuproof::DType::FP16:
        cuproof_check_finite_kernel<cuproof::DType::FP16><<<grid, kThreads, 0, st>>>(ptr, numel, flags().device, tag);
        break;
      case cuproof::DType::BF16:
        cuproof_check_finite_kernel<cuproof::DType::BF16><<<grid, kThreads, 0, st>>>(ptr, numel, flags().device, tag);
        break;
      case cuproof::DType::FP8_E4M3:
        cuproof_check_finite_kernel<cuproof::DType::FP8_E4M3><<<grid, kThreads, 0, st>>>(ptr, numel, flags().device, tag);
        break;
      case cuproof::DType::FP8_E5M2:
        cuproof_check_finite_kernel<cuproof::DType::FP8_E5M2><<<grid, kThreads, 0, st>>>(ptr, numel, flags().device, tag);
        break;
      case cuproof::DType::INT8:
        break;
    }
  } else {
    if (current != device) cudaSetDevice(current);
    return -1;
  }
  const int rc = cudaGetLastError();
  if (current != device) cudaSetDevice(current);
  return rc;
}

int cuproof_finite_poll(uint32_t* out) {
  auto* host = flags().host;
  if (!host) return -1;
  for (uint32_t i = 0; i < kFlags; ++i)
    out[i] = __atomic_exchange_n(const_cast<uint32_t*>(&host[i]), 0u, __ATOMIC_ACQ_REL);
  return 0;
}
}
