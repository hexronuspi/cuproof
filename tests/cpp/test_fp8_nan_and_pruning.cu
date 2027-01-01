#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

// #un-tested: SM80, SM86, SM89, SM90, SM100
__global__ void fp8_scale_kernel(const float* in, float* out, int n, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __nv_fp8_e4m3 q;
  q.__x = __nv_cvt_float_to_fp8(in[i] * scale, __NV_NOSAT, __NV_E4M3);
  out[i] = float(q);
}

__global__ void fp32_scale_kernel(const float* in, float* out, int n, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = in[i] * scale;
}

__global__ void multihead_proj_kernel(const float* x, const float* w, const int* active_heads,
                                      int num_active, int dim, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = 0.0f;
  for (int hi = 0; hi < num_active; ++hi) {
    int h = active_heads[hi];
    const float* wh = w + h * dim;
    for (int d = 0; d < dim; ++d) acc += x[i * dim + d] * wh[d];
  }
  out[i] = acc;
}

int main() {
  auto t0 = std::chrono::steady_clock::now();
  constexpr int N = 4096;
  std::vector<float> h_in(N, 200.0f), h_fp8(N, 0.0f), h_fp32(N, 0.0f);
  float *d_in = nullptr, *d_out = nullptr;
  cudaMalloc(&d_in, N * sizeof(float));
  cudaMalloc(&d_out, N * sizeof(float));
  cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice);

  fp8_scale_kernel<<<(N + 255) / 256, 256>>>(d_in, d_out, N, 4.0f);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fp8.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

  fp32_scale_kernel<<<(N + 255) / 256, 256>>>(d_in, d_out, N, 4.0f);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fp32.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

  bool fp8_nan = false, fp32_nan = false;
  for (int i = 0; i < N; ++i) {
    if (std::isnan(h_fp8[i]) || std::isinf(h_fp8[i])) fp8_nan = true;
    if (std::isnan(h_fp32[i]) || std::isinf(h_fp32[i])) fp32_nan = true;
  }
  auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
          .count();
  assert(fp8_nan && !fp32_nan);
  assert(elapsed_ms < 10000);
  cudaFree(d_in);
  cudaFree(d_out);

  constexpr int B = 4096, D = 128, H = 4;
  std::vector<float> hx(B * D, 0.25f), hw(H * D, 0.5f), h_base(B, 0.0f), h_pruned(B, 0.0f);
  for (int d = 0; d < D; ++d) hw[1 * D + d] = 0.0f;
  int h_all[4] = {0, 1, 2, 3};
  int h_live[3] = {0, 2, 3};

  float *dx = nullptr, *dw = nullptr, *dy = nullptr;
  int *da = nullptr, *dl = nullptr;
  cudaMalloc(&dx, hx.size() * sizeof(float));
  cudaMalloc(&dw, hw.size() * sizeof(float));
  cudaMalloc(&dy, B * sizeof(float));
  cudaMalloc(&da, sizeof(h_all));
  cudaMalloc(&dl, sizeof(h_live));
  cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(da, h_all, sizeof(h_all), cudaMemcpyHostToDevice);
  cudaMemcpy(dl, h_live, sizeof(h_live), cudaMemcpyHostToDevice);

  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  for (int i = 0; i < 5; ++i) multihead_proj_kernel<<<(B + 255) / 256, 256>>>(dx, dw, da, 4, D, dy, B);
  cudaDeviceSynchronize();
  cudaEventRecord(e0);
  for (int i = 0; i < 50; ++i) multihead_proj_kernel<<<(B + 255) / 256, 256>>>(dx, dw, da, 4, D, dy, B);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float base_ms = 0.0f;
  cudaEventElapsedTime(&base_ms, e0, e1);
  cudaMemcpy(h_base.data(), dy, B * sizeof(float), cudaMemcpyDeviceToHost);

  cudaEventRecord(e0);
  for (int i = 0; i < 50; ++i) multihead_proj_kernel<<<(B + 255) / 256, 256>>>(dx, dw, dl, 3, D, dy, B);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float pruned_ms = 0.0f;
  cudaEventElapsedTime(&pruned_ms, e0, e1);
  cudaMemcpy(h_pruned.data(), dy, B * sizeof(float), cudaMemcpyDeviceToHost);

  for (int i = 0; i < B; ++i) assert(std::fabs(h_base[i] - h_pruned[i]) < 1e-5f);
  assert(pruned_ms < base_ms);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dy);
  cudaFree(da);
  cudaFree(dl);
  std::printf("test_fp8_nan_and_pruning PASS (fp8_nan_ms=%lld, dead_head_speedup=%.1f%%)\n",
              static_cast<long long>(elapsed_ms), (base_ms - pruned_ms) / base_ms * 100.0f);
  return 0;
}
