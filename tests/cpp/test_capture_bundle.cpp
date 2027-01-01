#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gpu/dtype.h"
#include "inject/allocator.h"
#include "inject/capture.h"
#include "worker/bundle.h"

using namespace cuproof;

static const char* kTestPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_scale(.param .u64 out_ptr, .param .u64 in_ptr, .param .u32 n) {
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

int main(int argc, char** argv) {
  static_assert(!supports_fp8(8, 0) && !supports_fp8(8, 6));
  static_assert(supports_fp8(8, 9) && supports_fp8(9, 0) && supports_fp8(12, 0));

  AllocMap allocs;
  allocs.on_alloc(0x10000000, 4096 * sizeof(float));
  allocs.on_alloc(0x20000000, 4096 * sizeof(float));
  auto hit = allocs.lookup(0x10000040);
  assert(hit && hit->first == 0x10000000 && hit->second == 4096 * sizeof(float));

  std::vector<float> in_vals(4096), ref_vals(4096);
  for (size_t i = 0; i < 4096; ++i) {
    in_vals[i] = static_cast<float>(i) * 0.25f;
    ref_vals[i] = in_vals[i] * 2.0f;
  }
  uint64_t p_out = 0x10000000, p_in = 0x20000000;
  uint32_t n_val = 4096;
  std::vector<std::vector<uint8_t>> raw_params = {
      bytes_of(&p_out, 8),
      bytes_of(&p_in, 8),
      bytes_of(&n_val, 4),
  };
  uint32_t g[3] = {16, 1, 1}, b[3] = {256, 1, 1};

  ArmedCapture cap;
  cap.arm("vec_*", 2, 1024 * 1024);
  auto mock_copy = [&](void* dst, uint64_t ptr, uint64_t sz) {
    if (ptr == 0x20000000) std::memcpy(dst, in_vals.data(), sz);
    else std::memset(dst, 0, sz);
    return true;
  };
  assert(cap.on_pre_launch("vec_scale", g, b, 0, raw_params, allocs, mock_copy));
  assert(cap.status() == CaptureStatus::Captured);
  assert(cap.launch().buffers.size() == 2 && cap.launch().relocs.size() == 2);
  cap.launch().ptx_or_cubin = kTestPtx;
  cap.launch().buffers[0].ref_data.resize(ref_vals.size() * sizeof(float));
  std::memcpy(cap.launch().buffers[0].ref_data.data(), ref_vals.data(),
              cap.launch().buffers[0].ref_data.size());

  std::string p_enc = argc > 1 ? argv[1] : "/tmp/cuproof_bundle_enc.cprepro";
  std::string p_red = "/tmp/cuproof_bundle_red.cprepro";
  assert(write_bundle(p_enc, cap.launch(), {"secret-passphrase", false}));

  CapturedLaunch loaded;
  uint32_t flags = 0;
  assert(!read_bundle(p_enc, loaded, flags, "wrong-key"));
  assert(read_bundle(p_enc, loaded, flags, "secret-passphrase"));
  assert((flags & kBundleEncrypted) && !(flags & kBundleRedacted));
  assert(loaded.kernel_name == "vec_scale" && loaded.buffers.size() == 2 && loaded.relocs.size() == 2);

  {
    std::string p_tamper = "/tmp/cuproof_bundle_tamper.cprepro";
    std::ifstream src(p_enc, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(src)), {});
    bytes[16] ^= 0x01;
    std::ofstream dst(p_tamper, std::ios::binary | std::ios::trunc);
    dst.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    dst.close();
    assert(!read_bundle(p_tamper, loaded, flags, "secret-passphrase"));
    std::remove(p_tamper.c_str());

    std::string p_bad = "/tmp/cuproof_bundle_bad.cprepro";
    std::ofstream bf(p_bad, std::ios::binary | std::ios::trunc);
    bf.write("corrupt", 7);
    bf.close();
    assert(!read_bundle(p_bad, loaded, flags, ""));
    std::remove(p_bad.c_str());
  }

  {
    ArmedCapture packed_cap;
    packed_cap.arm("gemm_*", 2, 1024 * 1024);
    std::vector<uint8_t> big_param(648, 0);
    uint64_t alias1 = 0x20000000 + 256;
    uint64_t alias2 = 0x20000000 + 512;
    std::memcpy(big_param.data() + 32, &alias1, 8);
    std::memcpy(big_param.data() + 256, &alias2, 8);
    std::vector<std::vector<uint8_t>> pparams = {big_param};
    int copy_calls = 0;
    assert(packed_cap.on_pre_launch("gemm_packed", g, b, 0, pparams, allocs,
                                    [&](void* dst, uint64_t ptr, uint64_t sz) {
                                      ++copy_calls;
                                      assert(ptr == 0x20000000 && sz == 4096 * sizeof(float));
                                      std::memset(dst, 0, sz);
                                      return true;
                                    }));
    assert(copy_calls == 1 && packed_cap.launch().buffers.size() == 1);
    assert(packed_cap.launch().relocs.size() == 2);
    assert(packed_cap.launch().relocs[0].param_offset == 32 &&
           packed_cap.launch().relocs[0].buf_offset == 256);
    assert(packed_cap.launch().relocs[1].param_offset == 256 &&
           packed_cap.launch().relocs[1].buf_offset == 512);
  }

  assert(write_bundle(p_red, cap.launch(), {"", true}));
  CapturedLaunch red_loaded;
  assert(read_bundle(p_red, red_loaded, flags, ""));
  assert(flags & kBundleRedacted);
  assert(std::memcmp(red_loaded.buffers[1].data.data(), in_vals.data(),
                     in_vals.size() * sizeof(float)) != 0);

  {
    ArmedCapture extra_cap;
    extra_cap.arm("_Z11extra_scalePfS_j", 2, 1024 * 1024);
    std::vector<uint8_t> flat(24, 0);
    std::memcpy(flat.data() + 0, &p_out, 8);
    std::memcpy(flat.data() + 8, &p_in, 8);
    std::memcpy(flat.data() + 16, &n_val, 4);
    std::vector<ParamSpan> layout = {{0, 8}, {8, 8}, {16, 4}};
    assert(extra_cap.on_pre_launch("_Z11extra_scalePfS_j", g, b, 0, {flat}, allocs, mock_copy,
                                   true, layout, true));
    assert(extra_cap.launch().is_extra_params);
    assert(extra_cap.launch().relocs.size() == 2);
    assert(extra_cap.launch().relocs[0].param_idx == 0 &&
           extra_cap.launch().relocs[0].param_offset == 0);
    assert(extra_cap.launch().relocs[1].param_idx == 0 &&
           extra_cap.launch().relocs[1].param_offset == 8);
    std::string p_ex = "/tmp/cuproof_bundle_extra.cprepro";
    assert(write_bundle(p_ex, extra_cap.launch()));
    CapturedLaunch ex_loaded;
    uint32_t ex_flags = 0;
    assert(read_bundle(p_ex, ex_loaded, ex_flags));
    assert((ex_flags & kBundleExtraParams) && ex_loaded.is_extra_params &&
           ex_loaded.relocs.size() == 2);
    std::remove(p_ex.c_str());
  }

  {
    TensorMapRegistry tm_reg;
    uint8_t fake_tiled[128]{};
    std::memset(fake_tiled, 0x5A, sizeof(fake_tiled));
    std::memcpy(fake_tiled, &p_in, 8);
    TensorMapDesc tiled{};
    tiled.kind = static_cast<uint8_t>(TensorMapKind::Tiled);
    tiled.rank = 2;
    tiled.data_type = 7;
    tiled.global_address = p_in;
    tiled.global_dim[0] = 64;
    tiled.global_dim[1] = 64;
    tiled.global_strides[0] = 256;
    tiled.box_dim[0] = 16;
    tiled.box_dim[1] = 16;
    tiled.element_strides[0] = 1;
    tiled.element_strides[1] = 1;
    tiled.swizzle = 2;
    tm_reg.record(fake_tiled, tiled);

    uint8_t fake_im2col[128]{};
    std::memset(fake_im2col, 0xA5, sizeof(fake_im2col));
    TensorMapDesc im2c{};
    im2c.kind = static_cast<uint8_t>(TensorMapKind::Im2col);
    im2c.rank = 4;
    im2c.data_type = 6;
    im2c.global_address = p_out;
    im2c.global_dim[0] = 32;
    im2c.global_dim[1] = 32;
    im2c.global_dim[2] = 32;
    im2c.global_dim[3] = 4;
    im2c.lower_corner[0] = -1;
    im2c.upper_corner[0] = 1;
    im2c.channels_per_pixel = 16;
    im2c.pixels_per_column = 16;
    tm_reg.record(fake_im2col, im2c);

    AllocMap tm_allocs;
    tm_allocs.on_alloc(p_out, 4096 * sizeof(float));
    tm_allocs.on_alloc(p_in, 4096 * sizeof(float));
    uint64_t p_ind = 0x30000000;
    tm_allocs.on_alloc(p_ind, 256);
    std::vector<uint8_t> ind_buf(256, 0);
    std::memcpy(ind_buf.data() + 64, fake_im2col, 128);

    std::vector<uint8_t> packed_tma(256, 0);
    std::memcpy(packed_tma.data() + 0, &p_ind, 8);
    std::memcpy(packed_tma.data() + 64, fake_tiled, 128);

    GlobalRegistry glb_reg;
    uintptr_t fake_mod = 0x1234;
    uint64_t glb_dptr = 0x40000000;
    float scale_tbl[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    glb_reg.on_get_global(fake_mod, "c_epilogue_scale", glb_dptr, sizeof(scale_tbl));
    glb_reg.on_htod(glb_dptr, scale_tbl, sizeof(scale_tbl));

    ArmedCapture tma_cap;
    tma_cap.arm("nvjet_*", 2, 4 * 1024 * 1024);
    auto tm_copy = [&](void* dst, uint64_t ptr, uint64_t sz) {
      if (ptr == p_ind) std::memcpy(dst, ind_buf.data(), sz);
      else if (ptr == glb_dptr) std::memcpy(dst, scale_tbl, sz);
      else std::memset(dst, 0, sz);
      return true;
    };
    assert(tma_cap.on_pre_launch("nvjet_hgemm_tma", g, b, 0, {packed_tma}, tm_allocs, tm_copy,
                                 true, {}, true, &tm_reg, &glb_reg, fake_mod));
    assert(tma_cap.launch().relocs.size() == 1);
    assert(tma_cap.launch().relocs[0].param_offset == 0);
    assert(tma_cap.launch().tensor_map_relocs.size() == 2);
    assert(tma_cap.launch().tensor_map_relocs[0].param_idx == 0 &&
           tma_cap.launch().tensor_map_relocs[0].param_offset == 64 &&
           tma_cap.launch().tensor_map_relocs[0].desc.kind ==
               static_cast<uint8_t>(TensorMapKind::Tiled));
    assert((tma_cap.launch().tensor_map_relocs[1].param_idx & ParamReloc::kIndirectBufFlag) != 0 &&
           tma_cap.launch().tensor_map_relocs[1].param_offset == 64 &&
           tma_cap.launch().tensor_map_relocs[1].desc.kind ==
               static_cast<uint8_t>(TensorMapKind::Im2col));
    assert(tma_cap.launch().globals.size() == 1 &&
           tma_cap.launch().globals[0].name == "c_epilogue_scale" &&
           tma_cap.launch().globals[0].data.size() == sizeof(scale_tbl));

    std::string p_tma = "/tmp/cuproof_bundle_tma.cprepro";
    assert(write_bundle(p_tma, tma_cap.launch()));
    CapturedLaunch tma_loaded;
    uint32_t tma_flags = 0;
    assert(read_bundle(p_tma, tma_loaded, tma_flags));
    assert(tma_loaded.tensor_map_relocs.size() == 2);
    assert(tma_loaded.tensor_map_relocs[0].desc.swizzle == 2);
    assert(tma_loaded.tensor_map_relocs[1].desc.channels_per_pixel == 16);
    assert(tma_loaded.globals.size() == 1 &&
           std::memcmp(tma_loaded.globals[0].data.data(), scale_tbl, sizeof(scale_tbl)) == 0);
    std::remove(p_tma.c_str());

    std::string p_tma_red = "/tmp/cuproof_bundle_tma_red.cprepro";
    assert(write_bundle(p_tma_red, tma_cap.launch(), {"", true}));
    CapturedLaunch tma_red_loaded;
    uint32_t tma_red_flags = 0;
    assert(read_bundle(p_tma_red, tma_red_loaded, tma_red_flags));
    assert((tma_red_flags & kBundleRedacted) && tma_red_loaded.globals.size() == 1);
    for (uint8_t byte : tma_red_loaded.globals[0].data) assert(byte == 0);
    std::remove(p_tma_red.c_str());

    GlobalRegistry ptr_glb;
    uint64_t gptr_addr = 0x45000000;
    uint64_t stored_ptr = p_in;
    ptr_glb.on_get_global(0, "g_dev_ptr", gptr_addr, sizeof(stored_ptr), true);
    ptr_glb.on_htod(gptr_addr, &stored_ptr, sizeof(stored_ptr));
    ArmedCapture gptr_cap;
    gptr_cap.arm("ptr_global_k", 2, 4 * 1024 * 1024);
    auto gptr_copy = [&](void* dst, uint64_t ptr, uint64_t sz) {
      if (ptr == gptr_addr) std::memcpy(dst, &stored_ptr, sz);
      else std::memset(dst, 0, sz);
      return true;
    };
    assert(gptr_cap.on_pre_launch("ptr_global_k", g, b, 0, {bytes_of(&p_out, 8)}, allocs, gptr_copy,
                                  true, {}, false, nullptr, &ptr_glb, 0));
    assert(gptr_cap.launch().buffers.size() == 2);
    bool found_greloc = false;
    for (const auto& r : gptr_cap.launch().relocs)
      if ((r.param_idx & ParamReloc::kGlobalBufFlag) && r.param_offset == 0) found_greloc = true;
    assert(found_greloc);
    std::string p_gptr = "/tmp/cuproof_bundle_gptr.cprepro";
    assert(write_bundle(p_gptr, gptr_cap.launch()));
    CapturedLaunch gptr_loaded;
    uint32_t gptr_flags = 0;
    assert(read_bundle(p_gptr, gptr_loaded, gptr_flags));
    assert(gptr_loaded.relocs.size() == gptr_cap.launch().relocs.size());
    std::remove(p_gptr.c_str());
  }

  {
    GraphRegistry greg;
    uintptr_t hGraph = 0x5001, hExec = 0x6001;
    uintptr_t nA = 0x7001, nU = 0x7002, nB = 0x7003;
    GraphRegistry::NodeInfo infoA;
    infoA.kernel_name = "stage_a";
    std::memcpy(infoA.grid, g, sizeof(g));
    std::memcpy(infoA.block, b, sizeof(b));
    infoA.params = {bytes_of(&p_out, 8), bytes_of(&p_in, 8)};
    GraphRegistry::NodeInfo infoU;
    infoU.kernel_name = "helper_noop";
    infoU.params = {bytes_of(&p_out, 8)};
    GraphRegistry::NodeInfo infoB;
    infoB.kernel_name = "stage_b";
    std::memcpy(infoB.grid, g, sizeof(g));
    std::memcpy(infoB.block, b, sizeof(b));
    infoB.params = {bytes_of(&p_out, 8), bytes_of(&n_val, 4)};

    greg.on_add_kernel_node(hGraph, nA, infoA, nullptr, 0);
    greg.on_add_kernel_node(hGraph, nU, infoU, &nA, 1);
    greg.on_add_kernel_node(hGraph, nB, infoB, &nU, 1);
    greg.on_instantiate(hExec, hGraph);
    greg.on_destroy_graph(hGraph);

    uint32_t n_override = 2048;
    GraphRegistry::NodeInfo infoB_ov = infoB;
    infoB_ov.params = {bytes_of(&p_out, 8), bytes_of(&n_override, 4)};
    greg.on_exec_set_params(hExec, nB, infoB_ov);

    std::vector<std::pair<uintptr_t, GraphRegistry::NodeInfo>> gnodes;
    std::vector<std::pair<uintptr_t, uintptr_t>> gedges;
    assert(greg.get_exec_graph(hExec, gnodes, gedges));
    assert(gnodes.size() == 3 && gedges.size() == 2);

    ArmedCapture root_gcap;
    root_gcap.arm("stage_a", 2, 1024 * 1024);
    assert(root_gcap.on_graph_pre_launch(gnodes, gedges, allocs, mock_copy));
    assert(!root_gcap.launch().is_graph && root_gcap.launch().kernel_name == "stage_a");

    ArmedCapture single_gcap;
    single_gcap.arm("stage_b", 2, 1024 * 1024);
    assert(single_gcap.on_graph_pre_launch(gnodes, gedges, allocs, mock_copy));
    assert(single_gcap.launch().is_graph && single_gcap.launch().graph_nodes.size() == 3);
    uint32_t got_n = 0;
    std::memcpy(&got_n, single_gcap.launch().graph_nodes[2].params[1].data(), 4);
    assert(got_n == 2048);

    ArmedCapture multi_gcap;
    multi_gcap.arm("stage_*", 2, 1024 * 1024);
    assert(multi_gcap.on_graph_pre_launch(gnodes, gedges, allocs, mock_copy));
    assert(multi_gcap.launch().is_graph);
    assert(multi_gcap.launch().graph_nodes.size() == 3);
    assert(multi_gcap.launch().buffers.size() == 2);
    assert(multi_gcap.launch().graph_edges.size() == 2);
    multi_gcap.launch().graph_nodes[0].ptx_or_cubin = kTestPtx;
    multi_gcap.launch().graph_nodes[1].ptx_or_cubin = kTestPtx;
    multi_gcap.launch().graph_nodes[2].ptx_or_cubin = kTestPtx;

    std::string p_grp = "/tmp/cuproof_bundle_graph.cprepro";
    assert(write_bundle(p_grp, multi_gcap.launch()));
    CapturedLaunch grp_loaded;
    uint32_t grp_flags = 0;
    assert(read_bundle(p_grp, grp_loaded, grp_flags));
    assert((grp_flags & kBundleGraph) && grp_loaded.is_graph);
    assert(grp_loaded.graph_nodes.size() == 3 && grp_loaded.graph_edges.size() == 2);
    std::string info = bundle_info_json(grp_loaded, grp_flags);
    assert(info.find("\"is_graph\":true") != std::string::npos);
    assert(info.find("\"graph_nodes\":3") != std::string::npos);
    std::remove(p_grp.c_str());

    GraphRegistry::NodeInfo unsup;
    unsup.is_unsupported = true;
    auto gnodes_unsup = gnodes;
    gnodes_unsup.emplace_back(0x7000, unsup);
    auto gedges_unsup = gedges;
    gedges_unsup.emplace_back(0x7000, nA);
    ArmedCapture unsup_cap;
    unsup_cap.arm("stage_b", 2, 1024 * 1024);
    assert(!unsup_cap.on_graph_pre_launch(gnodes_unsup, gedges_unsup, allocs, mock_copy));
    assert(unsup_cap.status() == CaptureStatus::UnsupportedLaunch);

    greg.on_destroy_exec(hExec);
    greg.on_destroy_graph(hGraph);
    assert(!greg.get_exec_graph(hExec, gnodes, gedges));
  }

  if (argc <= 1) std::remove(p_enc.c_str());
  if (argc <= 2) std::remove(p_red.c_str());
  else std::rename(p_red.c_str(), argv[2]);
  return 0;
}
