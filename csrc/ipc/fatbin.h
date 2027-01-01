#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace cuproof {

constexpr uint32_t kFatWrapperMagic = 0x466243b1;
constexpr uint32_t kFatMagic = 0xba55ed50;
constexpr uint32_t kElfMagic = 0x464c457f;
constexpr size_t kMaxPtxBytes = 64u << 20;

struct FatWrapper {
  uint32_t magic, version;
  const void* data;
  const void* extra;
};
struct FatHeader {
  uint32_t magic;
  uint16_t version, header_size;
  uint64_t size;
};
struct FatEntry {
  uint16_t kind, version;
  uint32_t header_size;
  uint64_t payload_size;
};
constexpr uint16_t kFatPtx = 1;

template <class T>
T read_as(const void* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

inline std::string extract_ptx(const void* image) {
  if (!image) return {};
  uint32_t magic = read_as<uint32_t>(image);
  if (magic == kFatWrapperMagic) {
    image = read_as<FatWrapper>(image).data;
    if (!image) return {};
    magic = read_as<uint32_t>(image);
  }
  const char* p = static_cast<const char*>(image);
  if (magic == kElfMagic) return {};
  if (magic != kFatMagic) {
    const size_t n = strnlen(p, kMaxPtxBytes);
    if (n >= kMaxPtxBytes || std::string_view(p, n).find(".version") == std::string_view::npos)
      return {};
    return std::string(p, n);
  }
  FatHeader h = read_as<FatHeader>(p);
  if (h.header_size < sizeof(h)) return {};
  const char* body = p + h.header_size;
  size_t total_ptx = 0;
  for (uint64_t off = 0; h.size - off >= sizeof(FatEntry);) {
    const auto e = read_as<FatEntry>(body + off);
    const uint64_t left = h.size - off;
    if (e.header_size < sizeof(e) || e.header_size > left || e.payload_size > left - e.header_size) return {};
    const uint64_t n = e.header_size + e.payload_size;
    if (e.kind == kFatPtx) {
      if (n > kMaxPtxBytes - sizeof(h) - total_ptx) return {};
      total_ptx += n;
    }
    off += n;
  }
  if (total_ptx == 0) return {};
  std::string out;
  out.reserve(sizeof(h) + total_ptx);
  out.append(p, sizeof(h));
  for (uint64_t off = 0; h.size - off >= sizeof(FatEntry);) {
    const auto e = read_as<FatEntry>(body + off);
    const uint64_t n = e.header_size + e.payload_size;
    if (e.kind == kFatPtx) out.append(body + off, n);
    off += n;
  }
  h.header_size = sizeof(h);
  h.size = total_ptx;
  std::memcpy(out.data(), &h, sizeof(h));
  return out;
}

}
