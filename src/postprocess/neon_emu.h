#pragma once
// 仅供 x86 上测试用的 NEON 子集"模拟":用普通循环实现 seg_post.cc 用到的那几条内在函数,
// 目的是在没有 ARM 设备时验证 argmax 的**算法逻辑**(通道选择、并列取小下标、尾部处理、stride)。
// 它不能替代真实 NEON:请在板上运行 test_seg,那才是对真实指令的验证。
#include <cstdint>
#include <cstring>

struct int8x16_t { int8_t v[16]; };   struct uint8x16_t { uint8_t v[16]; };
struct int16x8_t { int16_t v[8]; };   struct uint16x8_t { uint16_t v[8]; };
struct uint16x4_t { uint16_t v[4]; }; struct uint8x8_t { uint8_t v[8]; };
struct float32x4_t { float v[4]; };   struct uint32x4_t { uint32_t v[4]; };

inline int8x16_t vld1q_s8(const int8_t* p) { int8x16_t r; std::memcpy(r.v, p, 16); return r; }
inline uint16x8_t vld1q_u16(const uint16_t* p) { uint16x8_t r; std::memcpy(r.v, p, 16); return r; }
inline float32x4_t vld1q_f32(const float* p) { float32x4_t r; std::memcpy(r.v, p, 16); return r; }
inline void vst1q_u8(uint8_t* p, uint8x16_t a) { std::memcpy(p, a.v, 16); }
inline void vst1_u8(uint8_t* p, uint8x8_t a) { std::memcpy(p, a.v, 8); }

inline uint8x16_t vdupq_n_u8(uint8_t x) { uint8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = x; return r; }
inline int16x8_t vdupq_n_s16(int16_t x) { int16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = x; return r; }
inline uint16x8_t vdupq_n_u16(uint16_t x) { uint16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = x; return r; }
inline uint32x4_t vdupq_n_u32(uint32_t x) { uint32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = x; return r; }

inline uint8x16_t vcgtq_s8(int8x16_t a, int8x16_t b) { uint8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = a.v[i] > b.v[i] ? 0xFF : 0; return r; }
inline uint16x8_t vcgtq_s16(int16x8_t a, int16x8_t b) { uint16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] > b.v[i] ? 0xFFFF : 0; return r; }
inline uint32x4_t vcgtq_f32(float32x4_t a, float32x4_t b) { uint32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] > b.v[i] ? 0xFFFFFFFFu : 0; return r; }

inline int8x16_t vmaxq_s8(int8x16_t a, int8x16_t b) { int8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }
inline int16x8_t vmaxq_s16(int16x8_t a, int16x8_t b) { int16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }
inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }

// 位选择:mask 为 1 的位取 a,否则取 b
inline uint8x16_t vbslq_u8(uint8x16_t m, uint8x16_t a, uint8x16_t b) { uint8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = (m.v[i] & a.v[i]) | (~m.v[i] & b.v[i]); return r; }
inline uint16x8_t vbslq_u16(uint16x8_t m, uint16x8_t a, uint16x8_t b) { uint16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (uint16_t)((m.v[i] & a.v[i]) | (~m.v[i] & b.v[i])); return r; }
inline uint32x4_t vbslq_u32(uint32x4_t m, uint32x4_t a, uint32x4_t b) { uint32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = (m.v[i] & a.v[i]) | (~m.v[i] & b.v[i]); return r; }

inline int16x8_t vreinterpretq_s16_u16(uint16x8_t a) { int16x8_t r; std::memcpy(r.v, a.v, 16); return r; }
inline int16x8_t vandq_s16(int16x8_t a, int16x8_t b) { int16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int16_t)(a.v[i] & b.v[i]); return r; }
inline int16x8_t veorq_s16(int16x8_t a, int16x8_t b) { int16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int16_t)(a.v[i] ^ b.v[i]); return r; }
#define vshrq_n_s16(a, n) emu_vshrq_n_s16((a), (n))
inline int16x8_t emu_vshrq_n_s16(int16x8_t a, int n) { int16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (int16_t)(a.v[i] >> n); return r; }   // 算术右移

inline uint16x4_t vmovn_u32(uint32x4_t a) { uint16x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = (uint16_t)a.v[i]; return r; }
inline uint8x8_t vmovn_u16(uint16x8_t a) { uint8x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = (uint8_t)a.v[i]; return r; }
inline uint16x8_t vcombine_u16(uint16x4_t lo, uint16x4_t hi) { uint16x8_t r; std::memcpy(r.v, lo.v, 8); std::memcpy(r.v + 4, hi.v, 8); return r; }
