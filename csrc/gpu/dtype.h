#pragma once
#include <cstdint>

namespace cuproof {

enum class DType : uint8_t { FP32 = 0, FP16 = 1, BF16 = 2, FP8_E4M3 = 3, INT8 = 4, FP8_E5M2 = 5 };

inline constexpr uint32_t dtype_bytes(DType d) {
  switch (d) {
    case DType::FP32: return 4;
    case DType::FP16:
    case DType::BF16: return 2;
    case DType::FP8_E4M3:
    case DType::FP8_E5M2:
    case DType::INT8: return 1;
  }
  return 0;
}

inline constexpr bool supports_fp8(int sm_major, int sm_minor) {
  int sm = sm_major * 10 + sm_minor;
  return sm >= 89;
}

inline constexpr bool supports_bf16(int sm_major, int sm_minor) {
  int sm = sm_major * 10 + sm_minor;
  return sm >= 80;
}

inline constexpr bool supports_fp4(int sm_major, int sm_minor) {
  int sm = sm_major * 10 + sm_minor;
  return sm >= 100;
}

}
