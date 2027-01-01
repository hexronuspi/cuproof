#include "worker/bundle.h"

#include <fcntl.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>

namespace cuproof {

namespace {
constexpr uint64_t kBundleMagic = 0x6370726570726f03ull;
constexpr uint32_t kBundleVersion = 5;
constexpr uint32_t kMinBundleVersion = 3;
constexpr uint64_t kMaxRawBytes = 2ull << 30;
constexpr uint32_t kMaxItems = 1024;

struct BundleHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t flags;
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t cluster[3];
  uint32_t smem_bytes;
  uint32_t buf_count;
  uint32_t param_count;
  uint32_t reloc_count;
  uint64_t live_duration_ns;
  uint64_t raw_payload_len;
  uint64_t stored_payload_len;
  uint8_t salt[16];
  uint8_t iv[12];
  uint8_t tag[16];
};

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

bool derive_key_scrypt(const std::string& pass, const uint8_t salt[16], uint8_t key[32]) {
  return EVP_PBE_scrypt(pass.data(), pass.size(), salt, 16, 16384, 8, 1, 64ull << 20, key, 32) == 1;
}

bool write_all_fd(int fd, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  while (n > 0) {
    ssize_t w = ::write(fd, b, n);
    if (w <= 0) return false;
    b += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

struct ZlibStreamIn {
  z_stream zs{};
  bool active = false;
  bool eof = false;
  uint64_t total_len = 0;
  uint64_t pos = 0;

  ~ZlibStreamIn() {
    if (active) inflateEnd(&zs);
  }
  bool init(const uint8_t* comp, size_t comp_sz, uint64_t raw_len) {
    total_len = raw_len;
    zs.next_in = const_cast<Bytef*>(comp);
    zs.avail_in = static_cast<uInt>(comp_sz);
    if (inflateInit(&zs) != Z_OK) return false;
    active = true;
    return true;
  }
  uint64_t left() const { return total_len - pos; }
  bool read(void* dst, size_t n) {
    if (n > left()) return false;
    if (!n) return true;
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
      if (eof) return false;
      size_t chunk = n - got;
      uInt ask = chunk > 0x40000000u ? 0x40000000u : static_cast<uInt>(chunk);
      zs.next_out = out + got;
      zs.avail_out = ask;
      int rc = inflate(&zs, Z_NO_FLUSH);
      size_t produced = ask - zs.avail_out;
      got += produced;
      if (rc == Z_STREAM_END) {
        eof = true;
        if (got < n) return false;
      } else if (rc != Z_OK || (produced == 0 && zs.avail_in == 0)) {
        return false;
      }
    }
    pos += n;
    return true;
  }
  bool read_u64(uint64_t& v) { return read(&v, 8); }
  bool finish() {
    uint8_t sink[4096];
    while (pos < total_len) {
      size_t c = std::min<size_t>(sizeof(sink), static_cast<size_t>(total_len - pos));
      if (!read(sink, c)) return false;
    }
    if (!eof) {
      uint8_t extra = 0;
      zs.next_out = &extra;
      zs.avail_out = 1;
      int rc = inflate(&zs, Z_NO_FLUSH);
      if (rc != Z_STREAM_END || zs.avail_out != 1) return false;
      eof = true;
    }
    return zs.total_out == total_len;
  }
};

bool aes_gcm_encrypt_inplace(std::vector<uint8_t>& buf, const uint8_t* aad, size_t aad_len,
                             const uint8_t key[32], const uint8_t iv[12], uint8_t tag[16]) {
  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (!ctx) return false;
  int len = 0;
  size_t total = 0;
  bool ok = EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, key, iv) == 1 &&
            EVP_EncryptUpdate(ctx, nullptr, &len, aad, static_cast<int>(aad_len)) == 1;
  constexpr size_t kChunk = 1u << 30;
  for (size_t off = 0; ok && off < buf.size();) {
    int c = static_cast<int>(std::min(kChunk, buf.size() - off));
    ok = EVP_EncryptUpdate(ctx, buf.data() + total, &len, buf.data() + off, c) == 1;
    total += static_cast<size_t>(len);
    off += static_cast<size_t>(c);
  }
  if (ok) ok = EVP_EncryptFinal_ex(ctx, buf.data() + total, &len) == 1;
  total += static_cast<size_t>(len);
  if (ok) ok = EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag) == 1;
  EVP_CIPHER_CTX_free(ctx);
  if (ok) buf.resize(total);
  return ok;
}

bool aes_gcm_decrypt_inplace(uint8_t* buf, size_t buf_len, const uint8_t* aad, size_t aad_len,
                             const uint8_t key[32], const uint8_t iv[12], const uint8_t tag[16],
                             size_t& out_len) {
  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (!ctx) return false;
  int len = 0;
  size_t total = 0;
  bool ok = EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, key, iv) == 1 &&
            EVP_DecryptUpdate(ctx, nullptr, &len, aad, static_cast<int>(aad_len)) == 1;
  constexpr size_t kChunk = 1u << 30;
  for (size_t off = 0; ok && off < buf_len;) {
    int c = static_cast<int>(std::min(kChunk, buf_len - off));
    ok = EVP_DecryptUpdate(ctx, buf + total, &len, buf + off, c) == 1;
    total += static_cast<size_t>(len);
    off += static_cast<size_t>(c);
  }
  if (ok)
    ok = EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, const_cast<uint8_t*>(tag)) == 1 &&
         EVP_DecryptFinal_ex(ctx, buf + total, &len) == 1;
  total += static_cast<size_t>(len);
  EVP_CIPHER_CTX_free(ctx);
  if (ok) out_len = total;
  return ok;
}
}

bool write_bundle(const std::string& path, const CapturedLaunch& launch,
                  const BundleOptions& opts) {
  const bool has_ext = !launch.launch_attrs.empty() || !launch.tensor_map_relocs.empty() ||
                       !launch.globals.empty() || !launch.graph_nodes.empty() ||
                       !launch.graph_edges.empty() || launch.is_graph || launch.sm_arch ||
                       !launch.ptx_images.empty();
  uint64_t raw_size = 16 + launch.kernel_name.size() + launch.ptx_or_cubin.size() +
                      launch.relocs.size() * sizeof(ParamReloc);
  for (const auto& b : launch.buffers) {
    raw_size += 16 + b.data.size() + (opts.redact_tensors ? 0 : b.ref_data.size());
    if (raw_size > kMaxRawBytes) return false;
  }
  for (const auto& p : launch.params) {
    raw_size += 8 + p.size();
    if (raw_size > kMaxRawBytes) return false;
  }
  if (has_ext) {
    raw_size += 8 + launch.launch_attrs.size() * sizeof(LaunchAttr);
    raw_size += 8 + launch.tensor_map_relocs.size() * sizeof(TensorMapReloc);
    raw_size += 8;
    for (const auto& g : launch.globals) {
      raw_size += 16 + g.name.size() + g.data.size();
      if (raw_size > kMaxRawBytes) return false;
    }
    raw_size += 8;
    for (const auto& gn : launch.graph_nodes) {
      raw_size += 16 + gn.kernel_name.size() + gn.ptx_or_cubin.size() + sizeof(gn.grid) +
                  sizeof(gn.block) + sizeof(gn.smem_bytes) + 1 + 8 + 8 +
                  gn.relocs.size() * sizeof(ParamReloc) + 8 +
                  gn.tensor_map_relocs.size() * sizeof(TensorMapReloc) + 8 +
                  gn.launch_attrs.size() * sizeof(LaunchAttr);
      for (const auto& p : gn.params) raw_size += 8 + p.size();
      if (raw_size > kMaxRawBytes) return false;
    }
    raw_size += 8 + launch.graph_edges.size() * sizeof(GraphEdge);
    raw_size += 24 + launch.gpu_name.size();
    for (const auto& ptx : launch.ptx_images) raw_size += 8 + ptx.size();
  }
  if (raw_size > kMaxRawBytes) return false;

  const bool stream_plain = opts.encrypt_key.empty();
  int out_fd = -1;
  std::vector<uint8_t> comp;
  uint64_t stored_len = 0;
  BundleHeader hdr{};
  if (stream_plain) {
    out_fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (out_fd < 0) return false;
    if (!write_all_fd(out_fd, &hdr, sizeof(hdr))) {
      ::close(out_fd);
      std::remove(path.c_str());
      return false;
    }
  } else {
    comp.reserve(static_cast<size_t>(std::min<uint64_t>(raw_size / 2 + 4096, compressBound(static_cast<uLong>(raw_size)))));
  }
  z_stream zs{};
  if (deflateInit2(&zs, 1, Z_DEFLATED, 15, 9, Z_DEFAULT_STRATEGY) != Z_OK) {
    if (out_fd >= 0) {
      ::close(out_fd);
      std::remove(path.c_str());
    }
    return false;
  }
  std::vector<uint8_t> zbuf_vec(262144);
  uint8_t* zbuf = zbuf_vec.data();
  constexpr uInt kZbufSz = 262144;
  auto emit_comp = [&](size_t have) -> bool {
    if (!have) return true;
    if (stream_plain) {
      stored_len += have;
      return write_all_fd(out_fd, zbuf, have);
    }
    comp.insert(comp.end(), zbuf, zbuf + have);
    return true;
  };
  auto def_put = [&](const void* p, size_t n) -> bool {
    if (!n) return true;
    const uint8_t* ptr = static_cast<const uint8_t*>(p);
    while (n > 0) {
      uInt chunk = n > 0x40000000u ? 0x40000000u : static_cast<uInt>(n);
      zs.next_in = const_cast<Bytef*>(ptr);
      zs.avail_in = chunk;
      ptr += chunk;
      n -= chunk;
      while (zs.avail_in > 0) {
        zs.next_out = zbuf;
        zs.avail_out = kZbufSz;
        if (deflate(&zs, Z_NO_FLUSH) == Z_STREAM_ERROR) return false;
        if (!emit_comp(kZbufSz - zs.avail_out)) return false;
      }
    }
    return true;
  };
  auto def_u64 = [&](uint64_t v) -> bool { return def_put(&v, 8); };
  static const uint8_t kZeros[65536]{};
  auto def_zeros = [&](size_t n) -> bool {
    while (n > 0) {
      size_t c = n < sizeof(kZeros) ? n : sizeof(kZeros);
      if (!def_put(kZeros, c)) return false;
      n -= c;
    }
    return true;
  };
  bool zok = def_u64(launch.kernel_name.size()) &&
             def_put(launch.kernel_name.data(), launch.kernel_name.size()) &&
             def_u64(launch.ptx_or_cubin.size()) &&
             def_put(launch.ptx_or_cubin.data(), launch.ptx_or_cubin.size());
  for (size_t i = 0; zok && i < launch.buffers.size(); ++i) {
    const auto& b = launch.buffers[i];
    zok = def_u64(b.data.size());
    if (zok) {
      if (opts.redact_tensors) {
        zok = def_zeros(b.data.size()) && def_u64(0);
      } else {
        zok = def_put(b.data.data(), b.data.size()) && def_u64(b.ref_data.size()) &&
              def_put(b.ref_data.data(), b.ref_data.size());
      }
    }
  }
  for (size_t i = 0; zok && i < launch.params.size(); ++i)
    zok = def_u64(launch.params[i].size()) && def_put(launch.params[i].data(), launch.params[i].size());
  if (zok && !launch.relocs.empty())
    zok = def_put(launch.relocs.data(), launch.relocs.size() * sizeof(ParamReloc));
  if (zok && has_ext) {
    zok = def_u64(launch.launch_attrs.size()) &&
          def_put(launch.launch_attrs.data(), launch.launch_attrs.size() * sizeof(LaunchAttr)) &&
          def_u64(launch.tensor_map_relocs.size()) &&
          def_put(launch.tensor_map_relocs.data(),
                  launch.tensor_map_relocs.size() * sizeof(TensorMapReloc)) &&
          def_u64(launch.globals.size());
    for (size_t i = 0; zok && i < launch.globals.size(); ++i) {
      zok = def_u64(launch.globals[i].name.size()) &&
            def_put(launch.globals[i].name.data(), launch.globals[i].name.size()) &&
            def_u64(launch.globals[i].data.size());
      if (zok) {
        if (opts.redact_tensors)
          zok = def_zeros(launch.globals[i].data.size());
        else
          zok = def_put(launch.globals[i].data.data(), launch.globals[i].data.size());
      }
    }
    if (zok) zok = def_u64(launch.graph_nodes.size());
    for (size_t i = 0; zok && i < launch.graph_nodes.size(); ++i) {
      const auto& gn = launch.graph_nodes[i];
      uint8_t ex = gn.is_extra_params ? 1 : 0;
      zok = def_u64(gn.kernel_name.size()) &&
            def_put(gn.kernel_name.data(), gn.kernel_name.size()) &&
            def_u64(gn.ptx_or_cubin.size()) &&
            def_put(gn.ptx_or_cubin.data(), gn.ptx_or_cubin.size()) &&
            def_put(gn.grid, sizeof(gn.grid)) && def_put(gn.block, sizeof(gn.block)) &&
            def_put(&gn.smem_bytes, sizeof(gn.smem_bytes)) && def_put(&ex, 1) &&
            def_u64(gn.params.size());
      for (size_t pi = 0; zok && pi < gn.params.size(); ++pi)
        zok = def_u64(gn.params[pi].size()) && def_put(gn.params[pi].data(), gn.params[pi].size());
      if (zok)
        zok = def_u64(gn.relocs.size()) &&
              def_put(gn.relocs.data(), gn.relocs.size() * sizeof(ParamReloc)) &&
              def_u64(gn.tensor_map_relocs.size()) &&
              def_put(gn.tensor_map_relocs.data(),
                      gn.tensor_map_relocs.size() * sizeof(TensorMapReloc)) &&
              def_u64(gn.launch_attrs.size()) &&
              def_put(gn.launch_attrs.data(), gn.launch_attrs.size() * sizeof(LaunchAttr));
    }
    if (zok)
      zok = def_u64(launch.graph_edges.size()) &&
            def_put(launch.graph_edges.data(), launch.graph_edges.size() * sizeof(GraphEdge)) &&
            def_u64(launch.sm_arch) && def_u64(launch.gpu_name.size()) &&
            def_put(launch.gpu_name.data(), launch.gpu_name.size()) && def_u64(launch.ptx_images.size());
    for (size_t i = 0; zok && i < launch.ptx_images.size(); ++i)
      zok = def_u64(launch.ptx_images[i].size()) && def_put(launch.ptx_images[i].data(), launch.ptx_images[i].size());
  }
  if (zok) {
    zs.next_in = nullptr;
    zs.avail_in = 0;
    for (;;) {
      zs.next_out = zbuf;
      zs.avail_out = kZbufSz;
      int rc = deflate(&zs, Z_FINISH);
      if (rc == Z_STREAM_ERROR) { zok = false; break; }
      if (!emit_comp(kZbufSz - zs.avail_out)) { zok = false; break; }
      if (rc == Z_STREAM_END) break;
    }
  }
  deflateEnd(&zs);
  if (!zok) {
    if (out_fd >= 0) {
      ::close(out_fd);
      std::remove(path.c_str());
    }
    return false;
  }
  uint64_t final_raw_len = raw_size;

  hdr.magic = kBundleMagic;
  hdr.version = kBundleVersion;
  if (opts.redact_tensors) hdr.flags |= kBundleRedacted;
  if (launch.is_extra_params) hdr.flags |= kBundleExtraParams;
  if (launch.is_cooperative) hdr.flags |= kBundleCooperative;
  if (launch.is_graph) hdr.flags |= kBundleGraph;
  std::memcpy(hdr.grid, launch.grid, sizeof(hdr.grid));
  std::memcpy(hdr.block, launch.block, sizeof(hdr.block));
  std::memcpy(hdr.cluster, launch.cluster, sizeof(hdr.cluster));
  hdr.smem_bytes = launch.smem_bytes;
  hdr.buf_count = static_cast<uint32_t>(launch.buffers.size());
  hdr.param_count = static_cast<uint32_t>(launch.params.size());
  hdr.reloc_count = static_cast<uint32_t>(launch.relocs.size());
  hdr.live_duration_ns = launch.live_duration_ns;
  hdr.raw_payload_len = final_raw_len;
  hdr.stored_payload_len = stream_plain ? stored_len : comp.size();

  if (stream_plain) {
    bool ok = (::pwrite(out_fd, &hdr, sizeof(hdr), 0) == static_cast<ssize_t>(sizeof(hdr)));
    if (::close(out_fd) != 0) ok = false;
    if (ok)
      ::chmod(path.c_str(), 0600);
    else
      std::remove(path.c_str());
    return ok;
  }

  hdr.flags |= kBundleEncrypted;
  if (RAND_bytes(hdr.salt, sizeof(hdr.salt)) != 1 || RAND_bytes(hdr.iv, sizeof(hdr.iv)) != 1)
    return false;
  uint8_t key[32];
  if (!derive_key_scrypt(opts.encrypt_key, hdr.salt, key)) return false;
  BundleHeader aad_hdr = hdr;
  std::memset(aad_hdr.tag, 0, sizeof(aad_hdr.tag));
  if (!aes_gcm_encrypt_inplace(comp, reinterpret_cast<const uint8_t*>(&aad_hdr), sizeof(aad_hdr),
                               key, hdr.iv, hdr.tag))
    return false;
  hdr.stored_payload_len = comp.size();

  int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
  if (fd < 0) return false;
  bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) && write_all_fd(fd, comp.data(), comp.size());
  if (::close(fd) != 0) ok = false;
  if (ok)
    ::chmod(path.c_str(), 0600);
  else
    std::remove(path.c_str());
  return ok;
}

bool read_bundle(const std::string& path, CapturedLaunch& out, uint32_t& out_flags,
                 const std::string& decrypt_key) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  std::streamoff file_sz = f.tellg();
  if (file_sz < static_cast<std::streamoff>(sizeof(BundleHeader))) return false;
  f.seekg(0, std::ios::beg);

  BundleHeader hdr{};
  f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!f || hdr.magic != kBundleMagic) return false;
  if (hdr.version < kMinBundleVersion || hdr.version > kBundleVersion) {
    std::fprintf(stderr, "error: bundle format version %u is not supported (this build reads %u to %u)\n",
                 hdr.version, kMinBundleVersion, kBundleVersion);
    return false;
  }
  if (hdr.buf_count > kMaxItems || hdr.param_count > kMaxItems || hdr.reloc_count > kMaxItems ||
      hdr.raw_payload_len > kMaxRawBytes)
    return false;
  uint64_t avail = static_cast<uint64_t>(file_sz) - sizeof(BundleHeader);
  if (hdr.stored_payload_len != avail || hdr.stored_payload_len > kMaxRawBytes + 65536ull) return false;

  std::unique_ptr<uint8_t[]> stored_buf(hdr.stored_payload_len ? new uint8_t[hdr.stored_payload_len] : nullptr);
  if (hdr.stored_payload_len) f.read(reinterpret_cast<char*>(stored_buf.get()), hdr.stored_payload_len);
  if (!f) return false;

  size_t comp_sz = static_cast<size_t>(hdr.stored_payload_len);
  if (hdr.flags & kBundleEncrypted) {
    if (decrypt_key.empty()) return false;
    uint8_t key[32];
    if (!derive_key_scrypt(decrypt_key, hdr.salt, key)) return false;
    BundleHeader aad_hdr = hdr;
    std::memset(aad_hdr.tag, 0, sizeof(aad_hdr.tag));
    if (!aes_gcm_decrypt_inplace(stored_buf.get(), static_cast<size_t>(hdr.stored_payload_len),
                                 reinterpret_cast<const uint8_t*>(&aad_hdr), sizeof(aad_hdr), key,
                                 hdr.iv, hdr.tag, comp_sz))
      return false;
  }

  ZlibStreamIn zin;
  if (!zin.init(stored_buf.get(), comp_sz, hdr.raw_payload_len)) return false;

  auto read_str = [&](std::string& s) -> bool {
    uint64_t n = 0;
    if (!zin.read_u64(n) || n > zin.left()) return false;
    s.resize(static_cast<size_t>(n));
    return zin.read(s.data(), static_cast<size_t>(n));
  };
  auto read_vec = [&](std::vector<uint8_t>& v) -> bool {
    uint64_t n = 0;
    if (!zin.read_u64(n) || n > zin.left()) return false;
    v.resize(static_cast<size_t>(n));
    return zin.read(v.data(), static_cast<size_t>(n));
  };

  if (!read_str(out.kernel_name) || !read_str(out.ptx_or_cubin)) return false;

  out.buffers.clear();
  out.buffers.reserve(hdr.buf_count);
  for (uint32_t i = 0; i < hdr.buf_count; ++i) {
    CapturedBuffer cb;
    if (!read_vec(cb.data) || !read_vec(cb.ref_data)) return false;
    out.buffers.push_back(std::move(cb));
  }

  out.params.clear();
  out.params.reserve(hdr.param_count);
  for (uint32_t i = 0; i < hdr.param_count; ++i) {
    std::vector<uint8_t> pv;
    if (!read_vec(pv)) return false;
    out.params.push_back(std::move(pv));
  }

  size_t reloc_bytes = static_cast<size_t>(hdr.reloc_count) * sizeof(ParamReloc);
  if (reloc_bytes > zin.left()) return false;
  out.relocs.resize(hdr.reloc_count);
  if (reloc_bytes && !zin.read(out.relocs.data(), reloc_bytes)) return false;
  out.launch_attrs.clear();
  out.tensor_map_relocs.clear();
  out.globals.clear();
  out.graph_nodes.clear();
  out.graph_edges.clear();
  out.sm_arch = 0;
  out.gpu_name.clear();
  out.ptx_images.clear();
  if (zin.left() >= 8) {
    uint64_t nattrs = 0;
    if (!zin.read_u64(nattrs) || nattrs > 64 || nattrs * sizeof(LaunchAttr) > zin.left())
      return false;
    out.launch_attrs.resize(static_cast<size_t>(nattrs));
    if (nattrs && !zin.read(out.launch_attrs.data(), static_cast<size_t>(nattrs) * sizeof(LaunchAttr)))
      return false;
  }
  if (zin.left() >= 8) {
    uint64_t ntm = 0;
    if (!zin.read_u64(ntm) || ntm > kMaxItems || ntm * sizeof(TensorMapReloc) > zin.left())
      return false;
    out.tensor_map_relocs.resize(static_cast<size_t>(ntm));
    if (ntm && !zin.read(out.tensor_map_relocs.data(), static_cast<size_t>(ntm) * sizeof(TensorMapReloc)))
      return false;
  }
  if (zin.left() >= 8) {
    uint64_t nglobals = 0;
    if (!zin.read_u64(nglobals) || nglobals > kMaxItems) return false;
    out.globals.reserve(static_cast<size_t>(nglobals));
    for (uint64_t i = 0; i < nglobals; ++i) {
      CapturedGlobal cg;
      if (!read_str(cg.name) || !read_vec(cg.data)) return false;
      out.globals.push_back(std::move(cg));
    }
  }
  if (zin.left() >= 8) {
    uint64_t ngnodes = 0;
    if (!zin.read_u64(ngnodes) || ngnodes > kMaxItems) return false;
    out.graph_nodes.reserve(static_cast<size_t>(ngnodes));
    for (uint64_t i = 0; i < ngnodes; ++i) {
      GraphKernelNode gn;
      uint64_t nnp = 0, nnr = 0, nntm = 0;
      uint8_t ex = 0;
      if (!read_str(gn.kernel_name) || !read_str(gn.ptx_or_cubin) ||
          !zin.read(gn.grid, sizeof(gn.grid)) || !zin.read(gn.block, sizeof(gn.block)) ||
          !zin.read(&gn.smem_bytes, sizeof(gn.smem_bytes)) || !zin.read(&ex, 1) ||
          !zin.read_u64(nnp) || nnp > kMaxItems)
        return false;
      gn.is_extra_params = ex != 0;
      gn.params.reserve(static_cast<size_t>(nnp));
      for (uint64_t pi = 0; pi < nnp; ++pi) {
        std::vector<uint8_t> pv;
        if (!read_vec(pv)) return false;
        gn.params.push_back(std::move(pv));
      }
      if (!zin.read_u64(nnr) || nnr > kMaxItems || nnr * sizeof(ParamReloc) > zin.left())
        return false;
      gn.relocs.resize(static_cast<size_t>(nnr));
      if (nnr && !zin.read(gn.relocs.data(), static_cast<size_t>(nnr) * sizeof(ParamReloc)))
        return false;
      if (!zin.read_u64(nntm) || nntm > kMaxItems || nntm * sizeof(TensorMapReloc) > zin.left())
        return false;
      gn.tensor_map_relocs.resize(static_cast<size_t>(nntm));
      if (nntm && !zin.read(gn.tensor_map_relocs.data(), static_cast<size_t>(nntm) * sizeof(TensorMapReloc)))
        return false;
      uint64_t nnla = 0;
      if (hdr.version >= 4 && !zin.read_u64(nnla)) return false;
      if (nnla > 64 || nnla * sizeof(LaunchAttr) > zin.left()) return false;
      gn.launch_attrs.resize(static_cast<size_t>(nnla));
      if (nnla && !zin.read(gn.launch_attrs.data(), static_cast<size_t>(nnla) * sizeof(LaunchAttr)))
        return false;
      out.graph_nodes.push_back(std::move(gn));
    }
    uint64_t ngedges = 0;
    if (!zin.read_u64(ngedges) || ngedges > kMaxItems * 8 || ngedges * sizeof(GraphEdge) > zin.left())
      return false;
    out.graph_edges.resize(static_cast<size_t>(ngedges));
    if (ngedges && !zin.read(out.graph_edges.data(), static_cast<size_t>(ngedges) * sizeof(GraphEdge)))
      return false;
  }
  if (hdr.version >= 5 && zin.left() >= 8) {
    uint64_t arch = 0, count = 0;
    if (!zin.read_u64(arch) || !read_str(out.gpu_name) || !zin.read_u64(count) || count > kMaxItems)
      return false;
    out.sm_arch = static_cast<uint32_t>(arch);
    out.ptx_images.resize(static_cast<size_t>(count));
    for (auto& ptx : out.ptx_images)
      if (!read_str(ptx)) return false;
  }
  if (!zin.finish()) return false;
  stored_buf.reset();
  auto check_relocs = [&](const std::vector<ParamReloc>& rels,
                          const std::vector<std::vector<uint8_t>>& params) -> bool {
    for (const auto& r : rels) {
      if (r.buf_idx >= out.buffers.size()) return false;
      if (r.buf_offset > out.buffers[r.buf_idx].data.size()) return false;
      if (r.param_idx & ParamReloc::kIndirectBufFlag) {
        uint32_t sbi = r.param_idx & ~ParamReloc::kIndirectBufFlag;
        if (sbi >= out.buffers.size() || r.param_offset > out.buffers[sbi].data.size() ||
            out.buffers[sbi].data.size() - r.param_offset < 8)
          return false;
      } else if (r.param_idx & ParamReloc::kGlobalBufFlag) {
        uint32_t gi = r.param_idx & ~ParamReloc::kGlobalBufFlag;
        if (gi >= out.globals.size() || r.param_offset > out.globals[gi].data.size() ||
            out.globals[gi].data.size() - r.param_offset < 8)
          return false;
      } else {
        if (r.param_idx >= params.size() || r.param_offset > params[r.param_idx].size() ||
            params[r.param_idx].size() - r.param_offset < 8)
          return false;
      }
    }
    return true;
  };
  auto check_tm_relocs = [&](const std::vector<TensorMapReloc>& rels,
                             const std::vector<std::vector<uint8_t>>& params) -> bool {
    for (const auto& r : rels) {
      if (r.buf_idx >= out.buffers.size()) return false;
      if (r.buf_offset > out.buffers[r.buf_idx].data.size()) return false;
      if (r.param_idx & ParamReloc::kIndirectBufFlag) {
        uint32_t sbi = r.param_idx & ~ParamReloc::kIndirectBufFlag;
        if (sbi >= out.buffers.size() || r.param_offset > out.buffers[sbi].data.size() ||
            out.buffers[sbi].data.size() - r.param_offset < 128)
          return false;
      } else {
        if (r.param_idx >= params.size() || r.param_offset > params[r.param_idx].size() ||
            params[r.param_idx].size() - r.param_offset < 128)
          return false;
      }
    }
    return true;
  };
  if (!check_relocs(out.relocs, out.params) || !check_tm_relocs(out.tensor_map_relocs, out.params))
    return false;
  for (const auto& gn : out.graph_nodes) {
    if (!check_relocs(gn.relocs, gn.params) || !check_tm_relocs(gn.tensor_map_relocs, gn.params))
      return false;
  }
  for (const auto& e : out.graph_edges) {
    if (e.from >= out.graph_nodes.size() || e.to >= out.graph_nodes.size() || e.from == e.to)
      return false;
  }

  std::memcpy(out.grid, hdr.grid, sizeof(out.grid));
  std::memcpy(out.block, hdr.block, sizeof(out.block));
  std::memcpy(out.cluster, hdr.cluster, sizeof(out.cluster));
  out.smem_bytes = hdr.smem_bytes;
  out.is_extra_params = (hdr.flags & kBundleExtraParams) != 0;
  out.is_cooperative = (hdr.flags & kBundleCooperative) != 0;
  out.is_graph = (hdr.flags & kBundleGraph) != 0;
  out.live_duration_ns = hdr.live_duration_ns;
  out_flags = hdr.flags;
  return true;
}

std::string bundle_info_json(const CapturedLaunch& launch, uint32_t flags) {
  std::ostringstream ss;
  ss << "{\"kernel\":\"" << json_escape(launch.kernel_name) << "\",\"grid\":[" << launch.grid[0] << ","
     << launch.grid[1] << "," << launch.grid[2] << "],\"block\":[" << launch.block[0] << ","
     << launch.block[1] << "," << launch.block[2] << "],\"smem_bytes\":" << launch.smem_bytes
     << ",\"buf_count\":" << launch.buffers.size() << ",\"param_count\":" << launch.params.size()
     << ",\"reloc_count\":" << launch.relocs.size() << ",\"ptx_bytes\":" << launch.ptx_or_cubin.size()
     << ",\"encrypted\":" << ((flags & kBundleEncrypted) ? "true" : "false")
     << ",\"redacted\":" << ((flags & kBundleRedacted) ? "true" : "false")
     << ",\"is_graph\":" << ((flags & kBundleGraph) ? "true" : "false")
     << ",\"graph_nodes\":" << launch.graph_nodes.size()
     << ",\"tensor_map_relocs\":" << launch.tensor_map_relocs.size()
     << ",\"globals\":" << launch.globals.size() << ",\"sm_arch\":" << launch.sm_arch
     << ",\"live_duration_ns\":" << launch.live_duration_ns << ",\"ptx_images\":" << launch.ptx_images.size()
     << ",\"gpu_name\":\"" << json_escape(launch.gpu_name) << "\"}";
  return ss.str();
}

}
