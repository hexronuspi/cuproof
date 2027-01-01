#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "inject/allocator.h"
#include "inject/capture.h"
#include "worker/bundle.h"

using namespace cuproof;

static const char* kExtraPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_add_extra(.param .u64 out_ptr, .param .u64 in_ptr, .param .u32 n) {
  .reg .pred %p<2>;
  .reg .b32 %r<5>;
  .reg .f32 %f<3>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd1, [out_ptr];
  ld.param.u64 %rd2, [in_ptr];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r2, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r2, %r1;
  @%p1 bra DONE;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd4, %rd2, %rd3;
  add.s64 %rd5, %rd1, %rd3;
  ld.global.f32 %f1, [%rd4];
  add.f32 %f2, %f1, 0f3f800000;
  st.global.f32 [%rd5], %f2;
DONE:
  ret;
}
)";

static const char* kGlobalPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.const .align 4 .f32 c_scale;
.visible .entry vec_const_scale(.param .u64 out_ptr, .param .u64 in_ptr, .param .u32 n) {
  .reg .pred %p<2>;
  .reg .b32 %r<5>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd1, [out_ptr];
  ld.param.u64 %rd2, [in_ptr];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r2, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r2, %r1;
  @%p1 bra DONE;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd4, %rd2, %rd3;
  add.s64 %rd5, %rd1, %rd3;
  ld.global.f32 %f1, [%rd4];
  ld.const.f32 %f2, [c_scale];
  mul.f32 %f3, %f1, %f2;
  st.global.f32 [%rd5], %f3;
DONE:
  ret;
}
)";

static const char* kGraphPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry graph_step1(.param .u64 mid_ptr, .param .u64 in_ptr, .param .u32 n) {
  .reg .pred %p<2>;
  .reg .b32 %r<5>;
  .reg .f32 %f<3>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd1, [mid_ptr];
  ld.param.u64 %rd2, [in_ptr];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r2, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r2, %r1;
  @%p1 bra DONE;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd4, %rd2, %rd3;
  add.s64 %rd5, %rd1, %rd3;
  ld.global.f32 %f1, [%rd4];
  add.f32 %f2, %f1, 0f40400000;
  st.global.f32 [%rd5], %f2;
DONE:
  ret;
}
.visible .entry graph_step2(.param .u64 out_ptr, .param .u64 mid_ptr, .param .u32 n) {
  .reg .pred %p<2>;
  .reg .b32 %r<5>;
  .reg .f32 %f<3>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd1, [out_ptr];
  ld.param.u64 %rd2, [mid_ptr];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r2, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r2, %r1;
  @%p1 bra DONE;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd4, %rd2, %rd3;
  add.s64 %rd5, %rd1, %rd3;
  ld.global.f32 %f1, [%rd4];
  mul.f32 %f2, %f1, 0f40000000;
  st.global.f32 [%rd5], %f2;
DONE:
  ret;
}
)";

static std::vector<uint8_t> bytes_of(const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  return {b, b + n};
}

static std::string run_replay(const std::string& replay_bin, const std::string& bundle_path) {
  std::string cmd = replay_bin + " " + bundle_path + " --trials 3 --warmup 1 --dtype fp32 --no-l2-flush";
  FILE* fp = popen(cmd.c_str(), "r");
  assert(fp != nullptr);
  std::string out;
  char buf[512];
  while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) out.append(buf, n);
  int rc = pclose(fp);
  assert(rc == 0);
  return out;
}

int main(int argc, char** argv) {
  std::string replay_bin = argc > 1 ? argv[1] : "./cuproof-replay";
  constexpr uint32_t N = 1024;
  constexpr size_t BYTES = N * sizeof(float);
  uint32_t g[3]{4, 1, 1}, b[3]{256, 1, 1};
  std::vector<float> in_vals(N);
  for (uint32_t i = 0; i < N; ++i) in_vals[i] = static_cast<float>(i) * 0.5f;

  AllocMap allocs;
  uint64_t p_out = 0x10000000, p_in = 0x20000000, p_mid = 0x30000000;
  allocs.on_alloc(p_out, BYTES);
  allocs.on_alloc(p_in, BYTES);
  allocs.on_alloc(p_mid, BYTES);
  auto mock_copy = [&](void* dst, uint64_t ptr, uint64_t sz) {
    if (ptr == p_in) std::memcpy(dst, in_vals.data(), sz);
    else std::memset(dst, 0, sz);
    return true;
  };

  {
    std::vector<uint8_t> flat(20, 0);
    std::memcpy(flat.data() + 0, &p_out, 8);
    std::memcpy(flat.data() + 8, &p_in, 8);
    std::memcpy(flat.data() + 16, &N, 4);
    ArmedCapture cap;
    cap.arm("vec_add_extra", 2, 1 << 20);
    assert(cap.on_pre_launch("vec_add_extra", g, b, 0, {flat}, allocs, mock_copy, true,
                             {{0, 8}, {8, 8}, {16, 4}}, true));
    cap.launch().ptx_or_cubin = kExtraPtx;
    std::vector<float> ref(N);
    for (uint32_t i = 0; i < N; ++i) ref[i] = in_vals[i] + 1.0f;
    cap.launch().buffers[0].ref_data = bytes_of(ref.data(), BYTES);
    std::string path = "/tmp/cuproof_gpu_extra.cprepro";
    assert(write_bundle(path, cap.launch()));
    std::string out = run_replay(replay_bin, path);
    assert(out.find("\"bitwise_match\":true") != std::string::npos);
    std::remove(path.c_str());
  }

  {
    GlobalRegistry glb;
    uintptr_t mod = 0x9999;
    uint64_t gptr = 0x50000000;
    float scale = 3.5f;
    glb.on_get_global(mod, "c_scale", gptr, sizeof(scale));
    glb.on_htod(gptr, &scale, sizeof(scale));
    ArmedCapture cap;
    cap.arm("vec_const_scale", 2, 1 << 20);
    auto gcopy = [&](void* dst, uint64_t ptr, uint64_t sz) {
      if (ptr == gptr) { std::memcpy(dst, &scale, sz); return true; }
      return mock_copy(dst, ptr, sz);
    };
    assert(cap.on_pre_launch("vec_const_scale", g, b, 0,
                             {bytes_of(&p_out, 8), bytes_of(&p_in, 8), bytes_of(&N, 4)}, allocs,
                             gcopy, true, {}, false, nullptr, &glb, mod));
    cap.launch().ptx_or_cubin = kGlobalPtx;
    std::vector<float> ref(N);
    for (uint32_t i = 0; i < N; ++i) ref[i] = in_vals[i] * scale;
    cap.launch().buffers[0].ref_data = bytes_of(ref.data(), BYTES);
    std::string path = "/tmp/cuproof_gpu_global.cprepro";
    assert(write_bundle(path, cap.launch()));
    std::string out = run_replay(replay_bin, path);
    assert(out.find("\"bitwise_match\":true") != std::string::npos);
    std::remove(path.c_str());
  }

  {
    GraphRegistry greg;
    uintptr_t hG = 0x101, hE = 0x201, n1 = 0x301, n2 = 0x302;
    GraphRegistry::NodeInfo i1;
    i1.kernel_name = "graph_step1";
    std::memcpy(i1.grid, g, sizeof(g));
    std::memcpy(i1.block, b, sizeof(b));
    i1.params = {bytes_of(&p_mid, 8), bytes_of(&p_in, 8), bytes_of(&N, 4)};
    GraphRegistry::NodeInfo i2;
    i2.kernel_name = "graph_step2";
    std::memcpy(i2.grid, g, sizeof(g));
    std::memcpy(i2.block, b, sizeof(b));
    i2.params = {bytes_of(&p_out, 8), bytes_of(&p_mid, 8), bytes_of(&N, 4)};
    greg.on_add_kernel_node(hG, n1, i1, nullptr, 0);
    greg.on_add_kernel_node(hG, n2, i2, &n1, 1);
    greg.on_instantiate(hE, hG);
    std::vector<std::pair<uintptr_t, GraphRegistry::NodeInfo>> gnodes;
    std::vector<std::pair<uintptr_t, uintptr_t>> gedges;
    assert(greg.get_exec_graph(hE, gnodes, gedges));
    ArmedCapture cap;
    cap.arm("graph_step*", 2, 1 << 20);
    assert(cap.on_graph_pre_launch(gnodes, gedges, allocs, mock_copy));
    assert(cap.launch().is_graph && cap.launch().graph_nodes.size() == 2);
    cap.launch().graph_nodes[0].ptx_or_cubin = kGraphPtx;
    cap.launch().graph_nodes[1].ptx_or_cubin = kGraphPtx;
    std::vector<float> ref_mid(N), ref_out(N);
    for (uint32_t i = 0; i < N; ++i) {
      ref_mid[i] = in_vals[i] + 3.0f;
      ref_out[i] = ref_mid[i] * 2.0f;
    }
    for (auto& buf : cap.launch().buffers) {
      if (buf.device_base == p_mid) buf.ref_data = bytes_of(ref_mid.data(), BYTES);
      else if (buf.device_base == p_out) buf.ref_data = bytes_of(ref_out.data(), BYTES);
      else if (buf.device_base == p_in) buf.ref_data = bytes_of(in_vals.data(), BYTES);
    }
    std::string path = "/tmp/cuproof_gpu_graph.cprepro";
    assert(write_bundle(path, cap.launch()));
    std::string out = run_replay(replay_bin, path);
    assert(out.find("\"bitwise_match\":true") != std::string::npos);
    std::remove(path.c_str());
  }

  return 0;
}
