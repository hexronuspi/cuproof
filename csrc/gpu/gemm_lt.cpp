#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gpu/dtype.h"

namespace {
bool fill_device_pattern(void* dst, size_t nbytes, const void* elem, size_t elem_sz) {
  constexpr size_t kChunk = 1ull << 20;
  size_t chunk_elems = kChunk / elem_sz;
  size_t chunk_bytes = chunk_elems * elem_sz;
  std::vector<uint8_t> hbuf(chunk_bytes);
  for (size_t i = 0; i < chunk_elems; ++i) std::memcpy(hbuf.data() + i * elem_sz, elem, elem_sz);
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t rem = nbytes;
  while (rem > 0) {
    size_t sz = rem < chunk_bytes ? rem : chunk_bytes;
    if (cudaMemcpy(p, hbuf.data(), sz, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    p += sz;
    rem -= sz;
  }
  return true;
}
}

int main(int argc, char** argv) {
  const char* dtype_str = "fp16";
  int m = 2048, n = 2048, k = 2048, trials = 20, dev_idx = 0;
  if (const char* env_d = std::getenv("CUPROOF_DEVICE")) dev_idx = std::atoi(env_d);
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
      dev_idx = std::atoi(argv[++i]);
    } else {
      pos.push_back(argv[i]);
    }
  }
  if (pos.size() > 0) dtype_str = pos[0];
  if (pos.size() > 1) m = std::atoi(pos[1]);
  if (pos.size() > 2) n = std::atoi(pos[2]);
  if (pos.size() > 3) k = std::atoi(pos[3]);
  if (pos.size() > 4) trials = std::atoi(pos[4]);

  if (cudaSetDevice(dev_idx) != cudaSuccess) return 2;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev_idx) != cudaSuccess) return 2;
  int sm = prop.major * 10 + prop.minor;

  bool is_fp8 = std::strcmp(dtype_str, "fp8") == 0;
  bool is_fp16 = std::strcmp(dtype_str, "fp16") == 0;
  bool is_bf16 = std::strcmp(dtype_str, "bf16") == 0;
  bool is_fp4 = std::strcmp(dtype_str, "fp4") == 0;
  if (!is_fp8 && !is_fp16 && !is_bf16 && !is_fp4) {
    std::printf("{\"status\":\"UNSUPPORTED\",\"dtype\":\"%s\",\"sm\":%d}\n", dtype_str, sm);
    return 2;
  }
  if ((is_fp8 && !cuproof::supports_fp8(prop.major, prop.minor)) ||
      (is_bf16 && !cuproof::supports_bf16(prop.major, prop.minor)) ||
      (is_fp4 && !cuproof::supports_fp4(prop.major, prop.minor))) {
    std::printf("{\"status\":\"UNSUPPORTED\",\"dtype\":\"%s\",\"sm\":%d}\n", dtype_str, sm);
    return 0;
  }

  cudaDataType_t ab_type = CUDA_R_16F;
  cudaDataType_t cd_type = CUDA_R_16F;
  size_t ab_bytes_a = static_cast<size_t>(m) * k * 2;
  size_t ab_bytes_b = static_cast<size_t>(k) * n * 2;
  size_t cd_elem = 2;
  uint16_t pat16 = 0x3800u;
  uint8_t pat8 = 0x30u;
  bool use_pat16 = true;
  if (is_fp8) {
    ab_type = CUDA_R_8F_E4M3;
    ab_bytes_a = static_cast<size_t>(m) * k;
    ab_bytes_b = static_cast<size_t>(k) * n;
    use_pat16 = false;
  } else if (is_bf16) {
    ab_type = CUDA_R_16BF;
    cd_type = CUDA_R_16BF;
    pat16 = 0x3f00u;
  } else if (is_fp4) {
#if CUDART_VERSION >= 12080
    ab_type = CUDA_R_4F_E2M1;
    cd_type = CUDA_R_16BF;
    ab_bytes_a = (static_cast<size_t>(m) * k + 1) / 2;
    ab_bytes_b = (static_cast<size_t>(k) * n + 1) / 2;
    pat8 = 0x22u;
    use_pat16 = false;
#else
    std::printf("{\"status\":\"UNSUPPORTED\",\"dtype\":\"fp4\",\"sm\":%d}\n", sm);
    return 0;
#endif
  }

  void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dWork = nullptr;
  void *dScaleA = nullptr, *dScaleB = nullptr;
  constexpr size_t kWork = 32ull << 20;
  if (cudaMalloc(&dA, ab_bytes_a) != cudaSuccess ||
      cudaMalloc(&dB, ab_bytes_b) != cudaSuccess ||
      cudaMalloc(&dC, static_cast<size_t>(m) * n * cd_elem) != cudaSuccess ||
      cudaMalloc(&dWork, kWork) != cudaSuccess)
    return 2;
  if (use_pat16) {
    if (!fill_device_pattern(dA, ab_bytes_a, &pat16, 2)) return 2;
    if (ab_bytes_b <= ab_bytes_a) {
      if (cudaMemcpyAsync(dB, dA, ab_bytes_b, cudaMemcpyDeviceToDevice, 0) != cudaSuccess) return 2;
    } else if (!fill_device_pattern(dB, ab_bytes_b, &pat16, 2)) {
      return 2;
    }
  } else {
    cudaMemsetAsync(dA, pat8, ab_bytes_a, 0);
    cudaMemsetAsync(dB, pat8, ab_bytes_b, 0);
  }
  cudaMemsetAsync(dC, 0, static_cast<size_t>(m) * n * cd_elem, 0);

  cublasLtHandle_t lt = nullptr;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t heur{};
  int returned = 0;

  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  bool setup_ok =
      cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&lA, ab_type, k, m, k) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&lB, ab_type, k, n, k) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&lC, cd_type, m, n, m) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWork, sizeof(kWork)) == CUBLAS_STATUS_SUCCESS;
#if CUDART_VERSION >= 12080
  if (setup_ok && is_fp4) {
    size_t sa_bytes = ((static_cast<size_t>(m) + 127) / 128) * 128 *
                      (((static_cast<size_t>(k) / 16) + 3) / 4) * 4;
    size_t sb_bytes = ((static_cast<size_t>(n) + 127) / 128) * 128 *
                      (((static_cast<size_t>(k) / 16) + 3) / 4) * 4;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    setup_ok =
        cudaMalloc(&dScaleA, sa_bytes) == cudaSuccess &&
        cudaMalloc(&dScaleB, sb_bytes) == cudaSuccess &&
        cudaMemset(dScaleA, 0x38, sa_bytes) == cudaSuccess &&
        cudaMemset(dScaleB, 0x38, sb_bytes) == cudaSuccess &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScaleA, sizeof(dScaleA)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScaleB, sizeof(dScaleB)) == CUBLAS_STATUS_SUCCESS;
  }
#endif
  if (!setup_ok ||
      cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &heur, &returned) != CUBLAS_STATUS_SUCCESS ||
      returned == 0) {
    std::printf("{\"status\":\"UNSUPPORTED\",\"dtype\":\"%s\",\"sm\":%d}\n", dtype_str, sm);
    if (dScaleA) cudaFree(dScaleA);
    if (dScaleB) cudaFree(dScaleB);
    return 0;
  }

  float alpha = 1.0f, beta = 0.0f;
  for (int i = 0; i < 5; ++i)
    cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, &heur.algo, dWork, kWork, nullptr);
  cudaDeviceSynchronize();

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::vector<double> us_list;
  us_list.reserve(trials);
  for (int i = 0; i < trials; ++i) {
    cudaEventRecord(e0);
    if (cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, &heur.algo, dWork, kWork, nullptr) != CUBLAS_STATUS_SUCCESS)
      return 2;
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    us_list.push_back(static_cast<double>(ms) * 1000.0);
  }
  std::sort(us_list.begin(), us_list.end());
  double p50_us = us_list[us_list.size() / 2];
  double flops = 2.0 * static_cast<double>(m) * n * k;
  double tflops = flops / (p50_us * 1e6);
  std::printf("{\"status\":\"OK\",\"dtype\":\"%s\",\"device\":%d,\"sm\":%d,\"m\":%d,\"n\":%d,\"k\":%d,\"p50_us\":%.2f,\"tflops\":%.2f}\n",
              dtype_str, dev_idx, sm, m, n, k, p50_us, tflops);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(lA);
  cublasLtMatrixLayoutDestroy(lB);
  cublasLtMatrixLayoutDestroy(lC);
  cublasLtMatmulDescDestroy(desc);
  cublasLtDestroy(lt);
  if (dScaleA) cudaFree(dScaleA);
  if (dScaleB) cudaFree(dScaleB);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(dWork);
  return 0;
}
