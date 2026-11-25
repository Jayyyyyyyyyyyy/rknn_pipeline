#pragma once
// IEEE-754 binary16 <-> float。aarch64 上用硬件 fcvt(经 __fp16 存储类型),其它平台用位运算实现。
#include <cstdint>
#include <cstring>

inline float half_to_float(uint16_t h) {
#if defined(__aarch64__) && defined(__GNUC__)
  __fp16 x;
  std::memcpy(&x, &h, 2);
  return (float)x;
#else
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
  if (exp == 0) {
    if (man == 0) bits = sign;                                    // ±0
    else {                                                        // 非规格数
      exp = 127 - 15 + 1;
      while (!(man & 0x400u)) { man <<= 1; --exp; }
      man &= 0x3FFu;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);  // inf / nan
  else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  float f; std::memcpy(&f, &bits, 4);
  return f;
#endif
}

// float -> half(就近舍入到偶数),仅测试 / 基准造数据用
inline uint16_t float_to_half(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t e8 = (int32_t)((x >> 23) & 0xFF);
  int32_t exp = e8 - 127 + 15;
  uint32_t man = x & 0x7FFFFFu;
  if (e8 == 0xFF) return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0u));
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    man |= 0x800000u;
    const uint32_t shift = (uint32_t)(14 - exp);
    uint32_t hm = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (hm & 1))) ++hm;
    return (uint16_t)(sign | hm);
  }
  uint32_t h = sign | ((uint32_t)exp << 10) | (man >> 13);
  const uint32_t rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
  return (uint16_t)h;
}
