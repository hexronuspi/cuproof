#pragma once
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace cuproof {

class ChaCha20 {
  static inline uint32_t rotl(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }
  static inline uint32_t load32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
  }
  static inline void qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    a += b; d ^= a; d = rotl(d, 16);
    c += d; b ^= c; b = rotl(b, 12);
    a += b; d ^= a; d = rotl(d, 8);
    c += d; b ^= c; b = rotl(b, 7);
  }

  void block_words(uint32_t out[16]) {
    uint32_t x[16];
    std::memcpy(x, state_, sizeof(x));
    for (int i = 0; i < 10; ++i) {
      qr(x[0], x[4], x[8], x[12]); qr(x[1], x[5], x[9], x[13]);
      qr(x[2], x[6], x[10], x[14]); qr(x[3], x[7], x[11], x[15]);
      qr(x[0], x[5], x[10], x[15]); qr(x[1], x[6], x[11], x[12]);
      qr(x[2], x[7], x[8], x[13]); qr(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; ++i) out[i] = x[i] + state_[i];
    ++state_[12];
  }

#if defined(__x86_64__) && defined(__GNUC__)
  __attribute__((target("avx2")))
  static inline __m256i vrotl8(__m256i v, int n) {
    return _mm256_or_si256(_mm256_slli_epi32(v, n), _mm256_srli_epi32(v, 32 - n));
  }
  __attribute__((target("avx2")))
  static inline void vqr8(__m256i& a, __m256i& b, __m256i& c, __m256i& d,
                          __m256i rot16, __m256i rot8) {
    a = _mm256_add_epi32(a, b); d = _mm256_xor_si256(d, a); d = _mm256_shuffle_epi8(d, rot16);
    c = _mm256_add_epi32(c, d); b = _mm256_xor_si256(b, c); b = vrotl8(b, 12);
    a = _mm256_add_epi32(a, b); d = _mm256_xor_si256(d, a); d = _mm256_shuffle_epi8(d, rot8);
    c = _mm256_add_epi32(c, d); b = _mm256_xor_si256(b, c); b = vrotl8(b, 7);
  }
  __attribute__((target("avx2"), noinline))
  size_t xor_avx2_loop(uint8_t* dst, const uint8_t* src, size_t n) {
    const __m256i rot16 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i rot8 = _mm256_setr_epi8(
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14,
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    const __m256i inc8 = _mm256_set1_epi32(8);
    __m256i s[16];
    for (int i = 0; i < 16; ++i) s[i] = _mm256_set1_epi32(static_cast<int>(state_[i]));
    s[12] = _mm256_add_epi32(s[12], _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0));
    size_t done = 0;
    while (n - done >= 512) {
      __m256i x[16];
      for (int i = 0; i < 16; ++i) x[i] = s[i];
      for (int i = 0; i < 10; ++i) {
        vqr8(x[0], x[4], x[8], x[12], rot16, rot8); vqr8(x[1], x[5], x[9], x[13], rot16, rot8);
        vqr8(x[2], x[6], x[10], x[14], rot16, rot8); vqr8(x[3], x[7], x[11], x[15], rot16, rot8);
        vqr8(x[0], x[5], x[10], x[15], rot16, rot8); vqr8(x[1], x[6], x[11], x[12], rot16, rot8);
        vqr8(x[2], x[7], x[8], x[13], rot16, rot8); vqr8(x[3], x[4], x[9], x[14], rot16, rot8);
      }
      for (int i = 0; i < 16; ++i) x[i] = _mm256_add_epi32(x[i], s[i]);
      s[12] = _mm256_add_epi32(s[12], inc8);
      for (int half = 0; half < 2; ++half) {
        int b0 = half * 8;
        __m256i a0 = _mm256_unpacklo_epi32(x[b0 + 0], x[b0 + 1]);
        __m256i a1 = _mm256_unpackhi_epi32(x[b0 + 0], x[b0 + 1]);
        __m256i a2 = _mm256_unpacklo_epi32(x[b0 + 2], x[b0 + 3]);
        __m256i a3 = _mm256_unpackhi_epi32(x[b0 + 2], x[b0 + 3]);
        __m256i p[4] = {
            _mm256_unpacklo_epi64(a0, a2), _mm256_unpackhi_epi64(a0, a2),
            _mm256_unpacklo_epi64(a1, a3), _mm256_unpackhi_epi64(a1, a3),
        };
        __m256i c0 = _mm256_unpacklo_epi32(x[b0 + 4], x[b0 + 5]);
        __m256i c1 = _mm256_unpackhi_epi32(x[b0 + 4], x[b0 + 5]);
        __m256i c2 = _mm256_unpacklo_epi32(x[b0 + 6], x[b0 + 7]);
        __m256i c3 = _mm256_unpackhi_epi32(x[b0 + 6], x[b0 + 7]);
        __m256i q[4] = {
            _mm256_unpacklo_epi64(c0, c2), _mm256_unpackhi_epi64(c0, c2),
            _mm256_unpacklo_epi64(c1, c3), _mm256_unpackhi_epi64(c1, c3),
        };
        size_t h_off = static_cast<size_t>(half) * 32;
        for (int b = 0; b < 4; ++b) {
          __m256i k0 = _mm256_permute2x128_si256(p[b], q[b], 0x20);
          __m256i k1 = _mm256_permute2x128_si256(p[b], q[b], 0x31);
          size_t o0 = done + static_cast<size_t>(b) * 64 + h_off;
          size_t o1 = done + static_cast<size_t>(b + 4) * 64 + h_off;
          __m256i i0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + o0));
          __m256i i1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + o1));
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + o0), _mm256_xor_si256(i0, k0));
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + o1), _mm256_xor_si256(i1, k1));
        }
      }
      done += 512;
    }
    state_[12] += static_cast<uint32_t>(done >> 6);
    return done;
  }
#endif

#if defined(__SSE2__)
  static inline __m128i vrotl(__m128i v, int n) {
    return _mm_or_si128(_mm_slli_epi32(v, n), _mm_srli_epi32(v, 32 - n));
  }
  static inline void vqr(__m128i& a, __m128i& b, __m128i& c, __m128i& d) {
    a = _mm_add_epi32(a, b); d = _mm_xor_si128(d, a); d = vrotl(d, 16);
    c = _mm_add_epi32(c, d); b = _mm_xor_si128(b, c); b = vrotl(b, 12);
    a = _mm_add_epi32(a, b); d = _mm_xor_si128(d, a); d = vrotl(d, 8);
    c = _mm_add_epi32(c, d); b = _mm_xor_si128(b, c); b = vrotl(b, 7);
  }
  void xor_4blocks_sse2(uint8_t* dst, const uint8_t* src) {
    __m128i s[16], x[16];
    for (int i = 0; i < 16; ++i) s[i] = _mm_set1_epi32(static_cast<int>(state_[i]));
    s[12] = _mm_add_epi32(s[12], _mm_set_epi32(3, 2, 1, 0));
    for (int i = 0; i < 16; ++i) x[i] = s[i];
    for (int i = 0; i < 10; ++i) {
      vqr(x[0], x[4], x[8], x[12]); vqr(x[1], x[5], x[9], x[13]);
      vqr(x[2], x[6], x[10], x[14]); vqr(x[3], x[7], x[11], x[15]);
      vqr(x[0], x[5], x[10], x[15]); vqr(x[1], x[6], x[11], x[12]);
      vqr(x[2], x[7], x[8], x[13]); vqr(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; ++i) x[i] = _mm_add_epi32(x[i], s[i]);
    state_[12] += 4;
    for (int g = 0; g < 4; ++g) {
      __m128i t0 = _mm_unpacklo_epi32(x[g * 4 + 0], x[g * 4 + 1]);
      __m128i t1 = _mm_unpackhi_epi32(x[g * 4 + 0], x[g * 4 + 1]);
      __m128i t2 = _mm_unpacklo_epi32(x[g * 4 + 2], x[g * 4 + 3]);
      __m128i t3 = _mm_unpackhi_epi32(x[g * 4 + 2], x[g * 4 + 3]);
      __m128i r[4] = {
          _mm_unpacklo_epi64(t0, t2),
          _mm_unpackhi_epi64(t0, t2),
          _mm_unpacklo_epi64(t1, t3),
          _mm_unpackhi_epi64(t1, t3),
      };
      for (int b = 0; b < 4; ++b) {
        size_t off = static_cast<size_t>(b) * 64 + static_cast<size_t>(g) * 16;
        __m128i in = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(in, r[b]));
      }
    }
  }
#endif

  void block() {
    uint32_t x[16];
    block_words(x);
    std::memcpy(ks_, x, 64);
    pos_ = 0;
  }

 public:
  static bool parse_key(const char* hex, uint8_t out[32]) {
    if (!hex || std::strlen(hex) != 64) return false;
    for (int i = 0; i < 32; ++i) {
      const char* end = hex + i * 2 + 2;
      if (std::from_chars(end - 2, end, out[i], 16).ptr != end) return false;
    }
    return true;
  }

  void init(const uint8_t key[32], const uint8_t nonce[12], uint32_t counter = 1) {
    state_[0] = 0x61707865u; state_[1] = 0x3320646eu;
    state_[2] = 0x79622d32u; state_[3] = 0x6b206574u;
    for (int i = 0; i < 8; ++i) state_[4 + i] = load32(key + i * 4);
    state_[12] = counter;
    for (int i = 0; i < 3; ++i) state_[13 + i] = load32(nonce + i * 4);
    pos_ = 64;
  }

  void poly1305_key(uint8_t out[32]) {
    uint32_t saved = state_[12];
    state_[12] = 0;
    uint32_t k[16];
    block_words(k);
    std::memcpy(out, k, 32);
    state_[12] = saved;
    pos_ = 64;
  }

  void xor_bytes(uint8_t* dst, const uint8_t* src, size_t n) {
    size_t i = 0;
    while (i < n && pos_ != 64) {
      dst[i] = src[i] ^ ks_[pos_++];
      ++i;
    }
#if defined(__x86_64__) && defined(__GNUC__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && n - i >= 512) i += xor_avx2_loop(dst + i, src + i, n - i);
#endif
#if defined(__SSE2__)
    while (n - i >= 256) {
      xor_4blocks_sse2(dst + i, src + i);
      i += 256;
    }
#endif
    while (n - i >= 64) {
      uint32_t k[16], s[16];
      block_words(k);
      std::memcpy(s, src + i, 64);
      for (int w = 0; w < 16; ++w) s[w] ^= k[w];
      std::memcpy(dst + i, s, 64);
      i += 64;
    }
    if (i < n) {
      block();
      while (i < n) {
        dst[i] = src[i] ^ ks_[pos_++];
        ++i;
      }
    }
  }

 private:
  uint32_t state_[16]{};
  uint8_t ks_[64]{};
  size_t pos_ = 64;
};

class Poly1305 {
  static inline uint64_t load64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
  }
  void block(const uint8_t* p, uint64_t hib) {
    using u128 = unsigned __int128;
    u128 a0 = static_cast<u128>(h0_) + load64(p);
    u128 a1 = static_cast<u128>(h1_) + load64(p + 8) + (a0 >> 64);
    uint64_t x0 = static_cast<uint64_t>(a0), x1 = static_cast<uint64_t>(a1);
    uint64_t x2 = h2_ + hib + static_cast<uint64_t>(a1 >> 64);
    uint64_t s1 = r1_ + (r1_ >> 2);
    u128 t0 = static_cast<u128>(x0) * r0_ + static_cast<u128>(x1) * s1;
    u128 t1 = static_cast<u128>(x0) * r1_ + static_cast<u128>(x1) * r0_ + static_cast<u128>(x2) * s1;
    u128 t2 = static_cast<u128>(x2) * r0_;
    t1 += t0 >> 64;
    t2 += t1 >> 64;
    uint64_t c = static_cast<uint64_t>(t2 >> 2) * 5;
    h2_ = static_cast<uint64_t>(t2 & 3);
    u128 z0 = static_cast<u128>(static_cast<uint64_t>(t0)) + c;
    u128 z1 = static_cast<u128>(static_cast<uint64_t>(t1)) + (z0 >> 64);
    h0_ = static_cast<uint64_t>(z0);
    h1_ = static_cast<uint64_t>(z1);
    h2_ += static_cast<uint64_t>(z1 >> 64);
  }

 public:
  void init(const uint8_t key[32]) {
    r0_ = load64(key) & 0x0ffffffc0fffffffull;
    r1_ = load64(key + 8) & 0x0ffffffc0ffffffcull;
    s0_ = load64(key + 16);
    s1_ = load64(key + 24);
    h0_ = h1_ = h2_ = 0;
    left_ = 0;
  }

  void update(const uint8_t* p, size_t n) {
    if (left_) {
      size_t take = n < (16 - left_) ? n : (16 - left_);
      std::memcpy(buf_ + left_, p, take);
      left_ += take;
      p += take;
      n -= take;
      if (left_ == 16) {
        block(buf_, 1);
        left_ = 0;
      }
    }
    while (n >= 16) {
      block(p, 1);
      p += 16;
      n -= 16;
    }
    if (n) {
      std::memcpy(buf_, p, n);
      left_ = n;
    }
  }

  void finish_aead(uint64_t ct_len, uint8_t tag[16]) {
    if (left_) {
      std::memset(buf_ + left_, 0, 16 - left_);
      block(buf_, 1);
      left_ = 0;
    }
    uint8_t lens[16]{};
    std::memcpy(lens + 8, &ct_len, 8);
    block(lens, 1);
    using u128 = unsigned __int128;
    u128 g0 = static_cast<u128>(h0_) + 5;
    u128 g1 = static_cast<u128>(h1_) + (g0 >> 64);
    uint64_t mask = -((h2_ + static_cast<uint64_t>(g1 >> 64)) >> 2);
    h0_ = (h0_ & ~mask) | (static_cast<uint64_t>(g0) & mask);
    h1_ = (h1_ & ~mask) | (static_cast<uint64_t>(g1) & mask);
    u128 f0 = static_cast<u128>(h0_) + s0_;
    uint64_t o0 = static_cast<uint64_t>(f0);
    uint64_t o1 = h1_ + s1_ + static_cast<uint64_t>(f0 >> 64);
    std::memcpy(tag, &o0, 8);
    std::memcpy(tag + 8, &o1, 8);
  }

  static bool eq16(const uint8_t a[16], const uint8_t b[16]) {
    uint8_t d = 0;
    for (int i = 0; i < 16; ++i) d |= a[i] ^ b[i];
    return d == 0;
  }

 private:
  uint64_t r0_ = 0, r1_ = 0, s0_ = 0, s1_ = 0, h0_ = 0, h1_ = 0, h2_ = 0;
  uint8_t buf_[16]{};
  size_t left_ = 0;
};

}