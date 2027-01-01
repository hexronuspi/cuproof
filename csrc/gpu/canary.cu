#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/dtype.h"

namespace {
constexpr int kDim = 512, kThreads = 256, kSteps = 512, kBlocksPerSm = 4;
constexpr size_t kWork = 8ull << 20;

struct Check {
  const char* name;
  cudaDataType_t type;
  uint32_t bytes;
  uint64_t golden;
};
constexpr Check kGemms[] = {
    {"fp16", CUDA_R_16F, 2, 0xe6621c0ac639e185ull},
    {"bf16", CUDA_R_16BF, 2, 0xe6621c0ac639e185ull},
    {"fp8_e4m3", CUDA_R_8F_E4M3, 1, 0x0730e5a8b8012325ull},
};
constexpr uint32_t kVectorGolden = 0x4c287cb9u;

struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<uint32_t>(s >> 32);
  }
};

uint32_t encode(int v, const Check& c) {
  const float f = static_cast<float>(v);
  uint32_t b;
  std::memcpy(&b, &f, 4);
  if (c.type == CUDA_R_16BF) return b >> 16;
  if (!v) return 0;
  const uint32_t sign = b >> 31, exp = ((b >> 23) & 0xff) - 127, man = b & 0x7fffffu;
  return c.bytes == 2 ? sign << 15 | (exp + 15) << 10 | man >> 13 : sign << 7 | (exp + 7) << 3 | man >> 20;
}

int sample_val(const Check& c, uint32_t r) {
  return c.bytes == 2 ? static_cast<int>(r % 255) - 127 : static_cast<int>(r % 7) - 3;
}

std::vector<int> make_matrix(const Check& c, uint64_t salt) {
  Rng rng;
  rng.s ^= salt;
  std::vector<int> v(kDim * kDim);
  for (int& x : v) x = sample_val(c, rng.next());
  return v;
}

uint64_t hash_words(const float* p, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i) {
    const float canonical = p[i] + 0.0f;
    uint32_t w;
    std::memcpy(&w, &canonical, 4);
    h = (h ^ w) * 1099511628211ull;
  }
  return h;
}

uint64_t exact_hash(const Check& c) {
  const auto a = make_matrix(c, 1), b = make_matrix(c, 2);
  std::vector<float> out(kDim * kDim);
  for (int j = 0; j < kDim; ++j)
    for (int i = 0; i < kDim; ++i) {
      int sum = 0;
      for (int k = 0; k < kDim; ++k) sum += a[i * kDim + k] * b[j * kDim + k];
      out[j * kDim + i] = static_cast<float>(sum);
    }
  return hash_words(out.data(), out.size());
}

__host__ __device__ uint32_t vector_lane(uint32_t lane) {
  uint32_t h = lane * 2654435761u + 1u;
  float x = 1.0f + static_cast<float>(lane) * 0.00390625f;
  for (int i = 0; i < kSteps; ++i) {
    x = fmaf(x, 1.0009765625f, 0.333251953125f);
    if (x > 4.0f) x = x * 0.25f;
    uint32_t w;
    memcpy(&w, &x, 4);
    h = (h ^ w) * 16777619u;
    h ^= h >> 15;
  }
  return h;
}
}

// #un-tested: SM80, SM86, SM89, SM90, SM100
__global__ void canary_vector_kernel(uint32_t* sums, uint32_t* sms) {
  uint32_t h = vector_lane(threadIdx.x);
  for (int off = 16; off; off >>= 1) h += __shfl_down_sync(0xffffffffu, h, off);
  __shared__ uint32_t warps[kThreads / 32];
  if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = h;
  __syncthreads();
  if (threadIdx.x) return;
  uint32_t total = 0;
  for (uint32_t w : warps) total += w;
  sums[blockIdx.x] = total;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sms[blockIdx.x]));
}

namespace {
uint32_t exact_vector() {
  uint32_t total = 0;
  for (uint32_t i = 0; i < kThreads; ++i) total += vector_lane(i);
  return total;
}

const char* run_gemm_rounds(const Check& c, int rounds, const std::string& fault,
                            float* host, size_t host_n, cublasLtHandle_t lt,
                            cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t res,
                            cublasLtMatmulPreference_t pref, void* a, void* b, void* out,
                            void* work, uint8_t* stage) {
  const size_t in_bytes = size_t{kDim} * kDim * c.bytes, out_bytes = size_t{kDim} * kDim * 4;
  auto upload = [&](void* dst, uint64_t salt) {
    Rng rng;
    rng.s ^= salt;
    for (size_t i = 0; i < size_t{kDim} * kDim; ++i) {
      const uint32_t e = encode(sample_val(c, rng.next()), c);
      std::memcpy(stage + i * c.bytes, &e, c.bytes);
    }
    return cudaMemcpy(dst, stage, in_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
  };
  cublasLtMatrixLayout_t in = nullptr;
  cublasLtMatmulHeuristicResult_t heur{};
  int found = 0;
  const float one = 1.0f, zero = 0.0f;
  constexpr auto ok = CUBLAS_STATUS_SUCCESS;
  const bool ready =
      upload(a, 1) && upload(b, 2) &&
      cublasLtMatrixLayoutCreate(&in, c.type, kDim, kDim, kDim) == ok &&
      cublasLtMatmulAlgoGetHeuristic(lt, desc, in, in, res, res, pref, 1, &heur, &found) == ok && found;
  const char* state = ready ? "OK" : "ERROR";
  for (int r = 0; r < rounds && !std::strcmp(state, "OK"); ++r) {
    if (cublasLtMatmul(lt, desc, &one, a, in, b, in, &zero, out, res, out, res, &heur.algo, work, kWork, nullptr) != ok ||
        cudaMemcpy(host, out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      state = "ERROR";
      break;
    }
    if (fault == c.name) host[12345] = std::nextafterf(host[12345], 1e9f);
    if (hash_words(host, host_n) != c.golden) state = "MISMATCH";
  }
  if (in) cublasLtMatrixLayoutDestroy(in);
  return state;
}

int run_device(int dev, int rounds, const std::string& fault, bool last) {
  cudaDeviceProp prop{};
  if (cudaSetDevice(dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    std::printf("{\"device\":%d,\"status\":\"ERROR\",\"checks\":[],\"bad_sms\":[],\"simulated_fault\":%s}%s",
                dev, fault.empty() ? "false" : "true", last ? "" : ",");
    return 2;
  }
  std::string uuid = "GPU", checks, bad_sms;
  for (int i = 0; i < 16; ++i) {
    char hex[4];
    std::snprintf(hex, sizeof(hex), "%s%02x", i == 0 || i == 4 || i == 6 || i == 8 || i == 10 ? "-" : "", static_cast<uint8_t>(prop.uuid.bytes[i]));
    uuid += hex;
  }
  bool corrupt = false, failed = false;
  auto record = [&](const char* name, const char* state) {
    checks += std::string(checks.empty() ? "" : ",") + "{\"name\":\"" + name + "\",\"result\":\"" + state + "\"}";
    corrupt |= !std::strcmp(state, "MISMATCH");
    failed |= !std::strcmp(state, "ERROR");
  };
  const auto t0 = std::chrono::steady_clock::now();
  const size_t max_in = size_t{kDim} * kDim * 2, out_bytes = size_t{kDim} * kDim * 4;
  void *a = nullptr, *b = nullptr, *out = nullptr, *work = nullptr;
  std::vector<float> host(kDim * kDim);
  std::vector<uint8_t> stage(max_in);
  cublasLtHandle_t lt = nullptr;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t res = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  const cublasOperation_t trans = CUBLAS_OP_T;
  constexpr auto ok = CUBLAS_STATUS_SUCCESS;
  const bool lt_ok =
      cudaMalloc(&a, max_in) == cudaSuccess && cudaMalloc(&b, max_in) == cudaSuccess &&
      cudaMalloc(&out, out_bytes) == cudaSuccess && cudaMalloc(&work, kWork) == cudaSuccess &&
      cublasLtCreate(&lt) == ok && cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == ok &&
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) == ok &&
      cublasLtMatrixLayoutCreate(&res, CUDA_R_32F, kDim, kDim, kDim) == ok &&
      cublasLtMatmulPreferenceCreate(&pref) == ok &&
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWork, sizeof(kWork)) == ok;
  for (const Check& c : kGemms) {
    if ((c.bytes == 1 && !cuproof::supports_fp8(prop.major, prop.minor)) ||
        (c.type == CUDA_R_16BF && !cuproof::supports_bf16(prop.major, prop.minor))) {
      record(c.name, "UNSUPPORTED");
      continue;
    }
    record(c.name, lt_ok ? run_gemm_rounds(c, rounds, fault, host.data(), host.size(), lt, desc, res, pref, a, b, out, work, stage.data()) : "ERROR");
  }
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (res) cublasLtMatrixLayoutDestroy(res);
  if (desc) cublasLtMatmulDescDestroy(desc);
  if (lt) cublasLtDestroy(lt);
  for (void* p : {a, b, out, work})
    if (p) cudaFree(p);
  const int blocks = prop.multiProcessorCount * kBlocksPerSm;
  uint32_t* d = nullptr;
  std::vector<uint32_t> h(blocks * 2);
  const char* state = cudaMalloc(&d, h.size() * 4) == cudaSuccess &&
                              cudaMemset(d, 0, h.size() * 4) == cudaSuccess
                          ? "OK"
                          : "ERROR";
  for (int r = 0; r < rounds && !std::strcmp(state, "OK"); ++r) {
    canary_vector_kernel<<<blocks, kThreads>>>(d, d + blocks);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
      state = "ERROR";
      break;
    }
    if (fault == "vector") h[0] ^= 1u;
    for (int i = 0; i < blocks; ++i)
      if (h[i] != kVectorGolden) {
        state = "MISMATCH";
        bad_sms += (bad_sms.empty() ? "" : ",") + std::to_string(h[blocks + i]);
      }
  }
  record("vector", state);
  cudaFree(d);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("{\"device\":%d,\"uuid\":\"%s\",\"sm\":%d,\"cublas\":%d,\"status\":\"%s\",\"elapsed_ms\":%.2f,\"checks\":[%s],"
              "\"bad_sms\":[%s],\"simulated_fault\":%s}%s",
              dev, uuid.c_str(), prop.major * 10 + prop.minor, CUBLAS_VERSION, corrupt ? "CORRUPT" : failed ? "ERROR" : "CLEAN", ms,
              checks.c_str(), bad_sms.c_str(), fault.empty() ? "false" : "true", last ? "" : ",");
  return corrupt ? 3 : failed ? 2 : 0;
}
}

int main(int argc, char** argv) {
  int device = -1, rounds = 1;
  std::string fault;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--print-golden")) {
      for (const Check& c : kGemms) std::printf("%s 0x%016llx %d\n", c.name, static_cast<unsigned long long>(exact_hash(c)), exact_hash(c) == c.golden);
      std::printf("vector 0x%08x %d\n", exact_vector(), exact_vector() == kVectorGolden);
      return 0;
    }
    if (i + 1 >= argc) return 2;
    if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--rounds")) rounds = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--simulate-fault")) fault = argv[++i];
    else return 2;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || device >= count || rounds < 1) return 2;
  const int first = device < 0 ? 0 : device, end = device < 0 ? count : device + 1;
  int rc = 0;
  std::printf("[");
  for (int d = first; d < end; ++d) rc = std::max(rc, run_device(d, rounds, fault, d + 1 == end));
  std::printf("]\n");
  return rc;
}
