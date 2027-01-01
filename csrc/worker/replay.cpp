#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>

#include "worker/bundle.h"

namespace {
#if CUDA_VERSION >= 12000
constexpr uint32_t kClusterAttr = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
#else
constexpr uint32_t kClusterAttr = ~0u;
#endif

bool parse_dim3(const char* s, uint32_t out[3]) {
  unsigned x = 1, y = 1, z = 1;
  int n = std::sscanf(s, "%u,%u,%u", &x, &y, &z);
  if (n < 1) return false;
  out[0] = x;
  out[1] = n >= 2 ? y : 1;
  out[2] = n >= 3 ? z : 1;
  return true;
}

inline float fp16_to_f32(uint16_t h) {
  uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1fu;
  uint32_t m = h & 0x3ffu;
  uint32_t u = 0;
  if (e == 0) {
    if (!m) {
      u = s;
    } else {
      e = 1;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      u = s | ((e + 112u) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | (m ? 0x00400000u : 0u);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

float fp8_e4m3_to_f32(uint8_t v) {
  float sign = (v & 0x80u) ? -1.0f : 1.0f;
  uint32_t e = (v >> 3) & 0xfu;
  uint32_t m = v & 0x7u;
  if (e == 0xfu && m == 0x7u) return std::nanf("");
  if (e == 0) return m ? sign * std::ldexp(static_cast<float>(m), -9) : (sign < 0 ? -0.0f : 0.0f);
  return sign * std::ldexp(static_cast<float>(8u + m), static_cast<int>(e) - 10);
}

float fp8_e5m2_to_f32(uint8_t v) {
  float sign = (v & 0x80u) ? -1.0f : 1.0f;
  uint32_t e = (v >> 2) & 0x1fu;
  uint32_t m = v & 0x3u;
  if (e == 0x1fu) return m ? std::nanf("") : (sign * INFINITY);
  if (e == 0) return m ? sign * std::ldexp(static_cast<float>(m), -16) : (sign < 0 ? -0.0f : 0.0f);
  return sign * std::ldexp(static_cast<float>(4u + m), static_cast<int>(e) - 17);
}

uint64_t fnv1a_update(uint64_t h, const uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

bool reencode_tensor_map(const cuproof::TensorMapDesc& d, void* new_addr, void* dst_128) {
#if CUDA_VERSION >= 12000
  alignas(128) CUtensorMap tm{};
  CUresult rc = CUDA_ERROR_INVALID_VALUE;
  if (d.kind == static_cast<uint8_t>(cuproof::TensorMapKind::Tiled)) {
    rc = cuTensorMapEncodeTiled(
        &tm, static_cast<CUtensorMapDataType>(d.data_type), d.rank, new_addr, d.global_dim,
        d.global_strides, d.box_dim, d.element_strides,
        static_cast<CUtensorMapInterleave>(d.interleave), static_cast<CUtensorMapSwizzle>(d.swizzle),
        static_cast<CUtensorMapL2promotion>(d.l2_promotion),
        static_cast<CUtensorMapFloatOOBfill>(d.oob_fill));
  } else if (d.kind == static_cast<uint8_t>(cuproof::TensorMapKind::Im2col)) {
    rc = cuTensorMapEncodeIm2col(
        &tm, static_cast<CUtensorMapDataType>(d.data_type), d.rank, new_addr, d.global_dim,
        d.global_strides, d.lower_corner, d.upper_corner, d.channels_per_pixel, d.pixels_per_column,
        d.element_strides, static_cast<CUtensorMapInterleave>(d.interleave),
        static_cast<CUtensorMapSwizzle>(d.swizzle),
        static_cast<CUtensorMapL2promotion>(d.l2_promotion),
        static_cast<CUtensorMapFloatOOBfill>(d.oob_fill));
  }
  if (rc != CUDA_SUCCESS) return false;
  std::memcpy(dst_128, &tm, 128);
  return true;
#else
  (void)d;
  (void)new_addr;
  (void)dst_128;
  return false;
#endif
}

struct ResolvedGlobal {
  CUdeviceptr dptr = 0;
  const uint8_t* data = nullptr;
  size_t size = 0;
};

bool resolve_and_restore_globals(const std::vector<CUmodule>& mods,
                                 const std::vector<cuproof::CapturedGlobal>& globals,
                                 std::vector<ResolvedGlobal>& out) {
  out.clear();
  out.reserve(globals.size());
  for (const auto& g : globals) {
    if (g.data.empty()) continue;
    for (CUmodule m : mods) {
      CUdeviceptr gdptr = 0;
      size_t gsz = 0;
      if (cuModuleGetGlobal(&gdptr, &gsz, m, g.name.c_str()) == CUDA_SUCCESS &&
          gsz >= g.data.size()) {
        if (cuMemcpyHtoD(gdptr, g.data.data(), g.data.size()) != CUDA_SUCCESS) return false;
        out.push_back({gdptr, g.data.data(), g.data.size()});
        break;
      }
    }
  }
  return true;
}

bool apply_relocs(std::vector<std::vector<uint8_t>>& params,
                  const std::vector<cuproof::ParamReloc>& relocs,
                  const std::vector<cuproof::TensorMapReloc>& tm_relocs,
                  const std::vector<CUdeviceptr>& dptrs,
                  std::vector<cuproof::CapturedBuffer>& buffers,
                  std::vector<cuproof::CapturedGlobal>& globals) {
  for (const auto& r : relocs) {
    uint64_t new_ptr = static_cast<uint64_t>(dptrs[r.buf_idx]) + r.buf_offset;
    if (r.param_idx & cuproof::ParamReloc::kIndirectBufFlag) {
      uint32_t sbi = r.param_idx & ~cuproof::ParamReloc::kIndirectBufFlag;
      auto& sb = buffers[sbi];
      if (sb.ref_data.size() == sb.data.size() &&
          std::memcmp(sb.ref_data.data() + r.param_offset, sb.data.data() + r.param_offset, 8) == 0)
        std::memset(sb.ref_data.data() + r.param_offset, 0, 8);
      std::memcpy(sb.data.data() + r.param_offset, &new_ptr, 8);
    } else if (r.param_idx & cuproof::ParamReloc::kGlobalBufFlag) {
      uint32_t gi = r.param_idx & ~cuproof::ParamReloc::kGlobalBufFlag;
      std::memcpy(globals[gi].data.data() + r.param_offset, &new_ptr, 8);
    } else {
      std::memcpy(params[r.param_idx].data() + r.param_offset, &new_ptr, 8);
    }
  }
  for (const auto& tm : tm_relocs) {
    void* new_addr = reinterpret_cast<void*>(static_cast<uint64_t>(dptrs[tm.buf_idx]) + tm.buf_offset);
    if (tm.param_idx & cuproof::ParamReloc::kIndirectBufFlag) {
      uint32_t sbi = tm.param_idx & ~cuproof::ParamReloc::kIndirectBufFlag;
      auto& sb = buffers[sbi];
      if (sb.ref_data.size() == sb.data.size() &&
          std::memcmp(sb.ref_data.data() + tm.param_offset, sb.data.data() + tm.param_offset, 128) ==
              0)
        std::memset(sb.ref_data.data() + tm.param_offset, 0, 128);
      if (!reencode_tensor_map(tm.desc, new_addr, sb.data.data() + tm.param_offset)) return false;
    } else {
      if (!reencode_tensor_map(tm.desc, new_addr, params[tm.param_idx].data() + tm.param_offset))
        return false;
    }
  }
  return true;
}
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: cuproof-replay <bundle.cprepro> [--trials N] [--device N] [--override-block X,Y,Z] [--override-grid X,Y,Z] [--override-smem N] [--override-cluster X,Y,Z] [--module FILE] [--kernel NAME] [--describe] [--from-ptx] [--no-l2-flush]\n");
    return 2;
  }
  std::string path = argv[1];
  std::string key;
  if (const char* env_k = std::getenv("CUPROOF_BUNDLE_KEY")) key = env_k;
  int trials = 20, warmup = 5, dev_idx = 0;
  if (const char* env_d = std::getenv("CUPROOF_DEVICE")) dev_idx = std::atoi(env_d);
  bool l2_flush = true;
  std::string dtype = "bytes";
  bool ov_block = false, ov_grid = false, ov_smem = false, ov_cluster = false, describe = false, from_ptx = false;
  uint32_t block[3]{1, 1, 1}, grid[3]{1, 1, 1}, cluster[3]{1, 1, 1}, smem = 0;
  std::string module_path, kernel;

  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--trials") == 0 && i + 1 < argc) trials = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev_idx = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) dtype = argv[++i];
    else if (std::strcmp(argv[i], "--no-l2-flush") == 0) l2_flush = false;
    else if (std::strcmp(argv[i], "--override-block") == 0 && i + 1 < argc) ov_block = parse_dim3(argv[++i], block);
    else if (std::strcmp(argv[i], "--override-grid") == 0 && i + 1 < argc) ov_grid = parse_dim3(argv[++i], grid);
    else if (std::strcmp(argv[i], "--override-smem") == 0 && i + 1 < argc) {
      smem = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      ov_smem = true;
    }
    else if (std::strcmp(argv[i], "--override-cluster") == 0 && i + 1 < argc) ov_cluster = parse_dim3(argv[++i], cluster);
    else if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) module_path = argv[++i];
    else if (std::strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) kernel = argv[++i];
    else if (std::strcmp(argv[i], "--describe") == 0) describe = true;
    else if (std::strcmp(argv[i], "--from-ptx") == 0) from_ptx = true;
  }

  if (dtype != "fp32" && dtype != "fp16" && dtype != "bf16" && dtype != "fp8_e4m3" &&
      dtype != "fp8_e5m2" && dtype != "fp8" && dtype != "int8" && dtype != "bytes") {
    std::fprintf(stderr, "error: unsupported dtype %s\n", dtype.c_str());
    return 2;
  }

  cuproof::CapturedLaunch launch;
  uint32_t flags = 0;
  if (!cuproof::read_bundle(path, launch, flags, key)) {
    std::fprintf(stderr, "error: failed to read or authenticate bundle %s\n", path.c_str());
    return 2;
  }
  if (ov_block) std::memcpy(launch.block, block, sizeof(block));
  if (ov_grid) std::memcpy(launch.grid, grid, sizeof(grid));
  if (ov_smem) launch.smem_bytes = smem;
  if (ov_cluster) {
    std::erase_if(launch.launch_attrs, [](const auto& a) { return a.id == kClusterAttr; });
    launch.launch_attrs.push_back({kClusterAttr, cluster[0], cluster[1], cluster[2]});
  }
  if (!kernel.empty()) launch.kernel_name = kernel;
  if (!module_path.empty()) {
    std::ifstream f(module_path, std::ios::binary);
    launch.ptx_or_cubin.assign(std::istreambuf_iterator<char>(f), {});
    if (launch.ptx_or_cubin.empty()) {
      std::fprintf(stderr, "error: cannot read module %s\n", module_path.c_str());
      return 2;
    }
  }

  setenv("CUDA_CACHE_DISABLE", "1", 1);
  if (cuInit(0) != CUDA_SUCCESS) {
    std::fprintf(stderr, "error: cuInit failed\n");
    return 2;
  }
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuDeviceGet(&dev, dev_idx) != CUDA_SUCCESS || cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    std::fprintf(stderr, "error: CUDA context creation failed (device %d)\n", dev_idx);
    return 2;
  }

  int major = 0, minor = 0;
  char gpu_name[128]{};
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  cuDeviceGetName(gpu_name, sizeof(gpu_name) - 1, dev);
  const uint32_t local_arch = static_cast<uint32_t>(major * 10 + minor);
  const bool other_arch = launch.sm_arch && launch.sm_arch != local_arch;
  const bool use_ptx = module_path.empty() && (from_ptx || (other_arch && !launch.ptx_images.empty()));
  if (use_ptx && launch.ptx_images.empty()) {
    std::fprintf(stderr, "error: bundle holds no PTX\n");
    return 2;
  }

  const bool is_graph =
      ((flags & cuproof::kBundleGraph) != 0 || launch.is_graph) && !launch.graph_nodes.empty();

  std::vector<CUmodule> loaded_mods;
  std::unordered_map<uint64_t, CUmodule> mod_cache;
  auto get_or_load_mod = [&](const std::string& bin) -> CUmodule {
    if (bin.empty()) return nullptr;
    uint64_t h = cuproof::fnv1a_64_bytes(bin.data(), bin.size()) ^
                 (static_cast<uint64_t>(bin.size()) << 32);
    if (auto it = mod_cache.find(h); it != mod_cache.end()) return it->second;
    CUmodule m = nullptr;
    if (cuModuleLoadData(&m, bin.data()) != CUDA_SUCCESS) return nullptr;
    mod_cache[h] = m;
    loaded_mods.push_back(m);
    return m;
  };

  double jit_ms = 0.0;
  std::string jit_log;
  std::vector<CUmodule> ptx_mods;
  auto load_ptx = [&]() {
    if (!ptx_mods.empty()) return;
    for (const auto& image : launch.ptx_images) {
      std::vector<char> info(1u << 16), err(1u << 14);
      CUjit_option opts[] = {CU_JIT_WALL_TIME, CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                             CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_LOG_VERBOSE,
                             CU_JIT_TARGET};
      void* vals[] = {nullptr, info.data(), reinterpret_cast<void*>(info.size()), err.data(),
                      reinterpret_cast<void*>(err.size()), reinterpret_cast<void*>(1),
                      reinterpret_cast<void*>(static_cast<uintptr_t>(local_arch))};
      CUmodule m = nullptr;
      const CUresult rc = cuModuleLoadDataEx(&m, image.data(), 7, opts, vals);
      if (rc != CUDA_SUCCESS) {
        std::fprintf(stderr, "error: the driver could not compile the bundle's PTX for SM%u (CUresult=%d)%s %s\n", local_arch,
                     static_cast<int>(rc),
                     rc == CUDA_ERROR_NO_BINARY_FOR_GPU ? ": the PTX was built for a newer GPU" : "", err.data());
        continue;
      }
      float ms = 0.0f;
      std::memcpy(&ms, &vals[0], sizeof(ms));
      jit_ms += ms;
      jit_log += info.data();
      ptx_mods.push_back(m);
      loaded_mods.push_back(m);
    }
  };
  auto find_function = [&](CUfunction* out, const std::string& sass, const std::string& name) {
    if (!use_ptx) {
      CUmodule m = get_or_load_mod(sass);
      const bool ok = m && cuModuleGetFunction(out, m, name.c_str()) == CUDA_SUCCESS;
      if (!ok && other_arch)
        std::fprintf(stderr, "error: bundle only holds SM%u machine code and no PTX, so it cannot run on SM%u\n",
                     launch.sm_arch, local_arch);
      return ok;
    }
    load_ptx();
    return std::any_of(ptx_mods.begin(), ptx_mods.end(),
                       [&](CUmodule m) { return cuModuleGetFunction(out, m, name.c_str()) == CUDA_SUCCESS; });
  };

  CUfunction fn = nullptr;
  std::vector<CUfunction> graph_fns;
  if (is_graph) {
    graph_fns.resize(launch.graph_nodes.size(), nullptr);
    for (size_t i = 0; i < launch.graph_nodes.size(); ++i) {
      const auto& gn = launch.graph_nodes[i];
      if (gn.kernel_name == "__cuproof_memset__") continue;
      const std::string& bin = gn.ptx_or_cubin.empty() ? launch.ptx_or_cubin : gn.ptx_or_cubin;
      if (!find_function(&graph_fns[i], bin, gn.kernel_name)) {
        std::fprintf(stderr, "error: failed to load graph node module/function %s\n",
                     gn.kernel_name.c_str());
        for (CUmodule lm : loaded_mods) cuModuleUnload(lm);
        cuCtxDestroy(ctx);
        return 2;
      }
      if (gn.smem_bytes > 49152) {
        cuFuncSetAttribute(graph_fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           static_cast<int>(gn.smem_bytes));
      }
    }
  } else {
    if (!find_function(&fn, launch.ptx_or_cubin, launch.kernel_name)) {
      std::fprintf(stderr, "error: failed to load module/function %s\n", launch.kernel_name.c_str());
      for (CUmodule lm : loaded_mods) cuModuleUnload(lm);
      cuCtxDestroy(ctx);
      return 2;
    }
    if (launch.smem_bytes > 49152) {
      cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                         static_cast<int>(launch.smem_bytes));
    }
  }

  if (describe) {
    int max_threads = 0, static_smem = 0, regs = 0, max_smem = 0;
    if (fn) {
      cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
      cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
      cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
    }
    cuDeviceGetAttribute(&max_smem, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
    uint32_t c[3]{launch.cluster[0], launch.cluster[1], launch.cluster[2]};
    for (const auto& a : launch.launch_attrs)
      if (a.id == kClusterAttr) c[0] = a.v0, c[1] = a.v1, c[2] = a.v2;
    std::printf("{\"kernel\":\"%s\",\"is_graph\":%s,\"block\":[%u,%u,%u],\"grid\":[%u,%u,%u],\"cluster\":[%u,%u,%u],"
                "\"smem_bytes\":%u,\"static_smem_bytes\":%d,\"max_smem_bytes\":%d,\"max_threads_per_block\":%d,"
                "\"num_regs\":%d,\"sm_arch\":%u}\n",
                json_escape(launch.kernel_name).c_str(), is_graph ? "true" : "false", launch.block[0],
                launch.block[1], launch.block[2], launch.grid[0], launch.grid[1], launch.grid[2],
                std::max(c[0], 1u), std::max(c[1], 1u), std::max(c[2], 1u), launch.smem_bytes, static_smem,
                max_smem, max_threads, regs, local_arch);
    cuCtxDestroy(ctx);
    return 0;
  }

  std::vector<CUdeviceptr> dptrs(launch.buffers.size(), 0);
  for (size_t i = 0; i < launch.buffers.size(); ++i) {
    const auto& b = launch.buffers[i];
    if (!b.data.empty() && cuMemAlloc(&dptrs[i], b.data.size()) != CUDA_SUCCESS) return 2;
  }

  if (!apply_relocs(launch.params, launch.relocs, launch.tensor_map_relocs, dptrs, launch.buffers,
                    launch.globals)) {
    std::fprintf(stderr, "error: failed to relocate parameters or tensor maps\n");
    return 2;
  }
  if (is_graph) {
    for (auto& gn : launch.graph_nodes) {
      if (!apply_relocs(gn.params, gn.relocs, gn.tensor_map_relocs, dptrs, launch.buffers,
                        launch.globals)) {
        std::fprintf(stderr, "error: failed to relocate graph node %s\n", gn.kernel_name.c_str());
        return 2;
      }
    }
  }
  for (size_t i = 0; i < launch.buffers.size(); ++i) {
    const auto& b = launch.buffers[i];
    if (!b.data.empty() && cuMemcpyHtoD(dptrs[i], b.data.data(), b.data.size()) != CUDA_SUCCESS)
      return 2;
  }
  std::vector<ResolvedGlobal> resolved_globals;
  if (!resolve_and_restore_globals(loaded_mods, launch.globals, resolved_globals)) {
    std::fprintf(stderr, "error: failed to restore module globals\n");
    return 2;
  }

  CUgraph cu_graph = nullptr;
  CUgraphExec cu_graph_exec = nullptr;
  if (is_graph) {
    if (cuGraphCreate(&cu_graph, 0) != CUDA_SUCCESS) {
      std::fprintf(stderr, "error: cuGraphCreate failed\n");
      return 2;
    }
    std::vector<CUgraphNode> cu_nodes(launch.graph_nodes.size(), nullptr);
    for (size_t i = 0; i < launch.graph_nodes.size(); ++i) {
      auto& gn = launch.graph_nodes[i];
      if (gn.kernel_name == "__cuproof_memset__") {
        if (gn.params.size() < 2 || gn.params[0].size() < 8 || gn.params[1].size() < 32) {
          std::fprintf(stderr, "error: invalid memset graph node\n");
          return 2;
        }
        uint64_t dst = 0, w = 0, h = 0, pitch = 0;
        uint32_t val = 0, esz = 0;
        std::memcpy(&dst, gn.params[0].data(), 8);
        std::memcpy(&w, gn.params[1].data() + 0, 8);
        std::memcpy(&h, gn.params[1].data() + 8, 8);
        std::memcpy(&pitch, gn.params[1].data() + 16, 8);
        std::memcpy(&val, gn.params[1].data() + 24, 4);
        std::memcpy(&esz, gn.params[1].data() + 28, 4);
        CUDA_MEMSET_NODE_PARAMS mp{};
        mp.dst = static_cast<CUdeviceptr>(dst);
        mp.width = static_cast<size_t>(w);
        mp.height = static_cast<size_t>(h);
        mp.pitch = static_cast<size_t>(pitch);
        mp.value = val;
        mp.elementSize = esz;
        if (cuGraphAddMemsetNode(&cu_nodes[i], cu_graph, nullptr, 0, &mp, ctx) != CUDA_SUCCESS) {
          std::fprintf(stderr, "error: cuGraphAddMemsetNode failed\n");
          return 2;
        }
        continue;
      }
      std::vector<void*> nkparams(gn.params.size(), nullptr);
      for (size_t pi = 0; pi < gn.params.size(); ++pi) nkparams[pi] = gn.params[pi].data();
      size_t n_extra_sz = (gn.is_extra_params && gn.params.size() == 1) ? gn.params[0].size() : 0;
      void* n_extra_cfg[5] = {
          CU_LAUNCH_PARAM_BUFFER_POINTER,
          (gn.is_extra_params && gn.params.size() == 1) ? gn.params[0].data() : nullptr,
          CU_LAUNCH_PARAM_BUFFER_SIZE,
          &n_extra_sz,
          CU_LAUNCH_PARAM_END,
      };
      const bool n_use_extra = gn.is_extra_params && gn.params.size() == 1;
      CUDA_KERNEL_NODE_PARAMS np{};
      np.func = graph_fns[i];
      np.gridDimX = gn.grid[0];
      np.gridDimY = gn.grid[1];
      np.gridDimZ = gn.grid[2];
      np.blockDimX = gn.block[0];
      np.blockDimY = gn.block[1];
      np.blockDimZ = gn.block[2];
      np.sharedMemBytes = gn.smem_bytes;
      np.kernelParams = n_use_extra ? nullptr : nkparams.data();
      np.extra = n_use_extra ? n_extra_cfg : nullptr;
      if (cuGraphAddKernelNode(&cu_nodes[i], cu_graph, nullptr, 0, &np) != CUDA_SUCCESS) {
        std::fprintf(stderr, "error: cuGraphAddKernelNode failed for %s\n", gn.kernel_name.c_str());
        return 2;
      }
#if CUDA_VERSION >= 12000
      for (const auto& la : gn.launch_attrs) {
        CUkernelNodeAttrValue val{};
        auto aid = static_cast<CUkernelNodeAttrID>(la.id);
        if (aid == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
          val.clusterDim.x = la.v0;
          val.clusterDim.y = la.v1 ? la.v1 : 1;
          val.clusterDim.z = la.v2 ? la.v2 : 1;
        } else if (aid == CU_LAUNCH_ATTRIBUTE_COOPERATIVE) {
          val.cooperative = static_cast<int>(la.v0);
        } else if (aid == CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE) {
          val.clusterSchedulingPolicyPreference = static_cast<CUclusterSchedulingPolicy>(la.v0);
        } else if (aid == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
          val.programmaticStreamSerializationAllowed = static_cast<int>(la.v0);
        } else if (aid == CU_LAUNCH_ATTRIBUTE_PRIORITY) {
          val.priority = static_cast<int>(la.v0);
        } else if (aid == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN) {
          val.memSyncDomain = static_cast<CUlaunchMemSyncDomain>(la.v0);
        } else if (aid == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP) {
          val.memSyncDomainMap.default_ = static_cast<unsigned char>(la.v0);
          val.memSyncDomainMap.remote = static_cast<unsigned char>(la.v1);
        } else {
          continue;
        }
        cuGraphKernelNodeSetAttribute(cu_nodes[i], aid, &val);
      }
#endif
    }
    for (const auto& e : launch.graph_edges) {
#if CUDA_VERSION >= 13000
      CUresult drc = cuGraphAddDependencies(cu_graph, &cu_nodes[e.from], &cu_nodes[e.to], nullptr, 1);
#else
      CUresult drc = cuGraphAddDependencies(cu_graph, &cu_nodes[e.from], &cu_nodes[e.to], 1);
#endif
      if (drc != CUDA_SUCCESS) {
        std::fprintf(stderr, "error: cuGraphAddDependencies failed\n");
        return 2;
      }
    }
#if CUDA_VERSION >= 12000
    CUresult irc = cuGraphInstantiate(&cu_graph_exec, cu_graph, 0);
#else
    CUresult irc = cuGraphInstantiate(&cu_graph_exec, cu_graph, nullptr, nullptr, 0);
#endif
    if (irc != CUDA_SUCCESS) {
      std::fprintf(stderr, "error: cuGraphInstantiate failed\n");
      return 2;
    }
  }
  std::vector<void*> kparams(launch.params.size(), nullptr);
  for (size_t i = 0; i < launch.params.size(); ++i) kparams[i] = launch.params[i].data();
  size_t extra_sz = (launch.is_extra_params && launch.params.size() == 1) ? launch.params[0].size() : 0;
  void* extra_cfg[5] = {
      CU_LAUNCH_PARAM_BUFFER_POINTER,
      (launch.is_extra_params && launch.params.size() == 1) ? launch.params[0].data() : nullptr,
      CU_LAUNCH_PARAM_BUFFER_SIZE,
      &extra_sz,
      CU_LAUNCH_PARAM_END,
  };
  const bool use_extra = launch.is_extra_params && launch.params.size() == 1;
#if CUDA_VERSION >= 12000
  const bool use_ex = !launch.launch_attrs.empty() || launch.cluster[0] > 0 ||
                      (launch.is_cooperative && launch.is_extra_params);
  CUlaunchConfig ex_cfg{};
  std::vector<CUlaunchAttribute> ex_attrs;
  if (use_ex) {
    ex_cfg.gridDimX = launch.grid[0];
    ex_cfg.gridDimY = launch.grid[1];
    ex_cfg.gridDimZ = launch.grid[2];
    ex_cfg.blockDimX = launch.block[0];
    ex_cfg.blockDimY = launch.block[1];
    ex_cfg.blockDimZ = launch.block[2];
    ex_cfg.sharedMemBytes = launch.smem_bytes;
    if (!launch.launch_attrs.empty()) {
      ex_attrs.reserve(launch.launch_attrs.size());
      for (const auto& la : launch.launch_attrs) {
        CUlaunchAttribute a{};
        a.id = static_cast<CUlaunchAttributeID>(la.id);
        if (a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
          a.value.clusterDim.x = la.v0;
          a.value.clusterDim.y = la.v1 ? la.v1 : 1;
          a.value.clusterDim.z = la.v2 ? la.v2 : 1;
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE) {
          a.value.cooperative = static_cast<int>(la.v0);
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE) {
          a.value.clusterSchedulingPolicyPreference =
              static_cast<CUclusterSchedulingPolicy>(la.v0);
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
          a.value.programmaticStreamSerializationAllowed = static_cast<int>(la.v0);
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_PRIORITY) {
          a.value.priority = static_cast<int>(la.v0);
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN) {
          a.value.memSyncDomain = static_cast<CUlaunchMemSyncDomain>(la.v0);
        } else if (a.id == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP) {
          a.value.memSyncDomainMap.default_ = static_cast<unsigned char>(la.v0);
          a.value.memSyncDomainMap.remote = static_cast<unsigned char>(la.v1);
        } else {
          continue;
        }
        ex_attrs.push_back(a);
      }
    } else {
      if (launch.cluster[0] > 0) {
        CUlaunchAttribute a{};
        a.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        a.value.clusterDim.x = launch.cluster[0];
        a.value.clusterDim.y = launch.cluster[1] ? launch.cluster[1] : 1;
        a.value.clusterDim.z = launch.cluster[2] ? launch.cluster[2] : 1;
        ex_attrs.push_back(a);
      }
      if (launch.is_cooperative) {
        CUlaunchAttribute a{};
        a.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        a.value.cooperative = 1;
        ex_attrs.push_back(a);
      }
    }
    ex_cfg.attrs = ex_attrs.data();
    ex_cfg.numAttrs = static_cast<unsigned int>(ex_attrs.size());
  }
#endif
  auto do_launch = [&]() -> CUresult {
    if (is_graph) return cuGraphLaunch(cu_graph_exec, nullptr);
#if CUDA_VERSION >= 12000
    if (use_ex) {
      return cuLaunchKernelEx(&ex_cfg, fn, use_extra ? nullptr : kparams.data(),
                              use_extra ? extra_cfg : nullptr);
    }
#endif
    if (launch.is_cooperative && !use_extra) {
      return cuLaunchCooperativeKernel(fn, launch.grid[0], launch.grid[1], launch.grid[2],
                                       launch.block[0], launch.block[1], launch.block[2],
                                       launch.smem_bytes, nullptr, kparams.data());
    }
    if (use_extra) {
      return cuLaunchKernel(fn, launch.grid[0], launch.grid[1], launch.grid[2], launch.block[0],
                            launch.block[1], launch.block[2], launch.smem_bytes, nullptr, nullptr,
                            extra_cfg);
    }
    return cuLaunchKernel(fn, launch.grid[0], launch.grid[1], launch.grid[2], launch.block[0],
                          launch.block[1], launch.block[2], launch.smem_bytes, nullptr,
                          kparams.data(), nullptr);
  };

  CUdeviceptr l2_buf = 0;
  size_t l2_bytes = 64ull << 20;
  if (l2_flush) {
    int l2_sz = 0;
    if (cuDeviceGetAttribute(&l2_sz, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev) == CUDA_SUCCESS && l2_sz > 0)
      l2_bytes = std::min<size_t>(64ull << 20, std::max<size_t>(static_cast<size_t>(l2_sz) * 2, 16ull << 20));
    cuMemAlloc(&l2_buf, l2_bytes);
  }

  bool inputs_dirty = false;
  auto restore_inputs = [&]() {
    if (!inputs_dirty) return;
    for (size_t i = 0; i < launch.buffers.size(); ++i)
      if (!launch.buffers[i].data.empty())
        cuMemcpyHtoDAsync(dptrs[i], launch.buffers[i].data.data(), launch.buffers[i].data.size(),
                          nullptr);
    for (const auto& rg : resolved_globals)
      cuMemcpyHtoDAsync(rg.dptr, rg.data, rg.size, nullptr);
    inputs_dirty = false;
  };

  for (int i = 0; i < warmup; ++i) {
    restore_inputs();
    inputs_dirty = true;
    CUresult lrc = do_launch();
    if (lrc != CUDA_SUCCESS) {
      std::fprintf(stderr, "error: cuLaunchKernel failed during warmup (CUresult=%d)\n",
                   static_cast<int>(lrc));
      return 2;
    }
  }
  if (warmup > 0) {
    CUresult src = cuCtxSynchronize();
    if (src != CUDA_SUCCESS) {
      std::fprintf(stderr, "error: cuCtxSynchronize failed after warmup (CUresult=%d)\n",
                   static_cast<int>(src));
      return 2;
    }
  }

  std::vector<CUevent> ev0(trials, nullptr), ev1(trials, nullptr);
  for (int i = 0; i < trials; ++i) {
    cuEventCreate(&ev0[i], CU_EVENT_DEFAULT);
    cuEventCreate(&ev1[i], CU_EVENT_DEFAULT);
  }
  std::vector<double> times_ns;
  times_ns.reserve(trials);

  for (int i = 0; i < trials; ++i) {
    restore_inputs();
    inputs_dirty = true;
    if (l2_buf) cuMemsetD8Async(l2_buf, static_cast<unsigned char>(i), l2_bytes, nullptr);
    cuEventRecord(ev0[i], nullptr);
    CUresult lrc = do_launch();
    if (lrc != CUDA_SUCCESS) {
      std::fprintf(stderr, "error: cuLaunchKernel failed during trial %d (CUresult=%d)\n", i,
                   static_cast<int>(lrc));
      return 2;
    }
    cuEventRecord(ev1[i], nullptr);
  }
  if (trials > 0 && cuEventSynchronize(ev1.back()) != CUDA_SUCCESS) {
    std::fprintf(stderr, "error: cuEventSynchronize failed\n");
    return 2;
  }
  for (int i = 0; i < trials; ++i) {
    float ms = 0.0f;
    cuEventElapsedTime(&ms, ev0[i], ev1[i]);
    times_ns.push_back(static_cast<double>(ms) * 1e6);
    cuEventDestroy(ev0[i]);
    cuEventDestroy(ev1[i]);
  }

  bool redacted = (flags & cuproof::kBundleRedacted) != 0;
  bool has_ref = false;
  bool bitwise = true;
  double max_abs_err = 0.0;
  bool has_nan = false;
  bool new_nan = false;
  uint64_t out_hash = 14695981039346656037ull;
  uint64_t hashed_bytes = 0;
  if (!redacted) {
    std::vector<uint8_t> out;
    float fp8_lut[256];
    const bool is_fp8 = (dtype == "fp8_e4m3" || dtype == "fp8" || dtype == "fp8_e5m2");
    if (is_fp8) {
      bool e5 = (dtype == "fp8_e5m2");
      for (int v = 0; v < 256; ++v)
        fp8_lut[v] = e5 ? fp8_e5m2_to_f32(static_cast<uint8_t>(v))
                        : fp8_e4m3_to_f32(static_cast<uint8_t>(v));
    }
    for (size_t i = 0; i < launch.buffers.size(); ++i) {
      const auto& b = launch.buffers[i];
      if (b.data.empty()) continue;
      out.resize(b.data.size());
      cuMemcpyDtoH(out.data(), dptrs[i], out.size());
      auto zero_indirect = [&](const auto& relocs, const auto& tm_relocs) {
        for (const auto& r : relocs)
          if (r.param_idx == (cuproof::ParamReloc::kIndirectBufFlag | i) &&
              r.param_offset + 8 <= out.size() &&
              std::memcmp(out.data() + r.param_offset, b.data.data() + r.param_offset, 8) == 0)
            std::memset(out.data() + r.param_offset, 0, 8);
        for (const auto& tm : tm_relocs)
          if (tm.param_idx == (cuproof::ParamReloc::kIndirectBufFlag | i) &&
              tm.param_offset + 128 <= out.size() &&
              std::memcmp(out.data() + tm.param_offset, b.data.data() + tm.param_offset, 128) == 0)
            std::memset(out.data() + tm.param_offset, 0, 128);
      };
      zero_indirect(launch.relocs, launch.tensor_map_relocs);
      for (const auto& gn : launch.graph_nodes) zero_indirect(gn.relocs, gn.tensor_map_relocs);
      out_hash = fnv1a_update(out_hash, out.data(), out.size());
      hashed_bytes += out.size();
      if (b.ref_data.empty() || b.ref_data.size() != b.data.size()) continue;
      has_ref = true;
      const bool buf_eq = std::memcmp(out.data(), b.ref_data.data(), out.size()) == 0;
      if (!buf_eq) bitwise = false;
      auto check_pair = [&](float fa, float fr) {
        bool a_nan = std::isnan(fa);
        bool r_nan = std::isnan(fr);
        bool a_inf = std::isinf(fa);
        bool r_inf = std::isinf(fr);
        if (a_nan || a_inf) has_nan = true;
        if (a_nan && r_nan) return;
        if (a_inf && r_inf && std::signbit(fa) == std::signbit(fr)) return;
        if (a_nan || a_inf || r_nan || r_inf) {
          new_nan = true;
          return;
        }
        double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fr));
        if (std::isfinite(d) && d > max_abs_err) max_abs_err = d;
      };
      if (dtype == "fp32" && out.size() % 4 == 0) {
        size_t nf = out.size() / 4;
        const uint32_t* au = reinterpret_cast<const uint32_t*>(out.data());
        if (buf_eq) {
          if (!has_nan) {
            for (size_t j = 0; j < nf; ++j)
              if ((au[j] & 0x7f800000u) == 0x7f800000u) { has_nan = true; break; }
          }
        } else {
          const float* a = reinterpret_cast<const float*>(out.data());
          const float* ref = reinterpret_cast<const float*>(b.ref_data.data());
          for (size_t j = 0; j < nf; ++j) check_pair(a[j], ref[j]);
        }
      } else if (dtype == "fp16" && out.size() % 2 == 0) {
        size_t nh = out.size() / 2;
        const uint16_t* a = reinterpret_cast<const uint16_t*>(out.data());
        if (buf_eq) {
          if (!has_nan) {
            for (size_t j = 0; j < nh; ++j)
              if ((a[j] & 0x7c00u) == 0x7c00u) { has_nan = true; break; }
          }
        } else {
          const uint16_t* ref = reinterpret_cast<const uint16_t*>(b.ref_data.data());
          for (size_t j = 0; j < nh; ++j) {
            if (a[j] == ref[j]) {
              if (!has_nan && (a[j] & 0x7c00u) == 0x7c00u) has_nan = true;
            } else {
              check_pair(fp16_to_f32(a[j]), fp16_to_f32(ref[j]));
            }
          }
        }
      } else if (dtype == "bf16" && out.size() % 2 == 0) {
        size_t nh = out.size() / 2;
        const uint16_t* a = reinterpret_cast<const uint16_t*>(out.data());
        if (buf_eq) {
          if (!has_nan) {
            for (size_t j = 0; j < nh; ++j)
              if ((a[j] & 0x7f80u) == 0x7f80u) { has_nan = true; break; }
          }
        } else {
          const uint16_t* ref = reinterpret_cast<const uint16_t*>(b.ref_data.data());
          for (size_t j = 0; j < nh; ++j) {
            if (a[j] == ref[j]) {
              if (!has_nan && (a[j] & 0x7f80u) == 0x7f80u) has_nan = true;
            } else {
              check_pair(bf16_to_f32(a[j]), bf16_to_f32(ref[j]));
            }
          }
        }
      } else if (is_fp8) {
        if (buf_eq) {
          if (!has_nan) {
            for (size_t j = 0; j < out.size(); ++j)
              if (!std::isfinite(fp8_lut[out[j]])) { has_nan = true; break; }
          }
        } else {
          for (size_t j = 0; j < out.size(); ++j)
            check_pair(fp8_lut[out[j]], fp8_lut[b.ref_data[j]]);
        }
      } else if (dtype == "int8") {
        if (!buf_eq) {
          for (size_t j = 0; j < out.size(); ++j) {
            double d = std::fabs(static_cast<double>(static_cast<int8_t>(out[j])) -
                                 static_cast<double>(static_cast<int8_t>(b.ref_data[j])));
            if (d > max_abs_err) max_abs_err = d;
          }
        }
      } else if (dtype == "bytes" && !bitwise) {
        max_abs_err = 1.0;
      }
    }
  }
  if (!has_ref) bitwise = false;
  const bool numeric = dtype != "bytes" && dtype != "int8";
  auto nan_json = [&](bool v) { return !numeric ? "null" : v ? "true" : "false"; };

  std::vector<double> sorted = times_ns;
  std::sort(sorted.begin(), sorted.end());
  double p50 = sorted.empty() ? 0.0 : sorted[sorted.size() / 2];

  std::string kname_esc = json_escape(launch.kernel_name);
  std::printf("{\"kernel\":\"%s\",\"dtype\":\"%s\",\"trials\":%d,\"p50_ns\":%.1f,\"min_ns\":%.1f,\"max_ns\":%.1f,"
              "\"redacted\":%s,\"has_ref\":%s,\"bitwise_match\":%s,\"max_abs_err\":%.6e,"
              "\"has_nan\":%s,\"new_nan\":%s,\"hashed_bytes\":%llu,\"output_hash\":\"%016llx\",\"times_ns\":[",
              kname_esc.c_str(), dtype.c_str(), trials, p50, sorted.empty() ? 0.0 : sorted.front(),
              sorted.empty() ? 0.0 : sorted.back(), redacted ? "true" : "false",
              has_ref ? "true" : "false", bitwise ? "true" : "false",
              std::isfinite(max_abs_err) ? max_abs_err : -1.0, nan_json(has_nan),
              nan_json(new_nan), static_cast<unsigned long long>(hashed_bytes),
              static_cast<unsigned long long>(out_hash));
  for (size_t i = 0; i < times_ns.size(); ++i)
    std::printf("%s%.1f", i ? "," : "", times_ns[i]);
  std::printf("],\"device\":%d,\"gpu_name\":\"%s\",\"sm_arch\":%u,\"source_gpu_name\":\"%s\",\"source_sm_arch\":%u,"
              "\"source_duration_ns\":%llu,\"code\":\"%s\"",
              dev_idx, json_escape(gpu_name).c_str(), local_arch, json_escape(launch.gpu_name).c_str(), launch.sm_arch,
              static_cast<unsigned long long>(launch.live_duration_ns), use_ptx ? "ptx" : "sass");
  if (use_ptx) {
    int regs = 0, smem_static = 0;
    if (fn) {
      cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
      cuFuncGetAttribute(&smem_static, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    }
    std::printf(",\"jit\":{\"compile_ms\":%.3f,\"num_regs\":%d,\"static_smem_bytes\":%d,\"log\":\"%s\"}", jit_ms, regs,
                smem_static, json_escape(jit_log).c_str());
  }
  std::printf("}\n");

  if (cu_graph_exec) cuGraphExecDestroy(cu_graph_exec);
  if (cu_graph) cuGraphDestroy(cu_graph);
  if (l2_buf) cuMemFree(l2_buf);
  for (CUdeviceptr p : dptrs)
    if (p) cuMemFree(p);
  for (CUmodule lm : loaded_mods) cuModuleUnload(lm);
  cuCtxDestroy(ctx);
  return 0;
}
