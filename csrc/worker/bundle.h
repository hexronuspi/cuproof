#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "inject/capture.h"

namespace cuproof {

enum BundleFlags : uint32_t {
  kBundleNone = 0,
  kBundleEncrypted = 1u << 0,
  kBundleRedacted = 1u << 1,
  kBundleExtraParams = 1u << 2,
  kBundleCooperative = 1u << 3,
  kBundleGraph = 1u << 4,
};

struct BundleOptions {
  std::string encrypt_key;
  bool redact_tensors = false;
};

bool write_bundle(const std::string& path, const CapturedLaunch& launch,
                  const BundleOptions& opts = {});
bool read_bundle(const std::string& path, CapturedLaunch& out, uint32_t& out_flags,
                 const std::string& decrypt_key = {});
std::string bundle_info_json(const CapturedLaunch& launch, uint32_t flags);

}
