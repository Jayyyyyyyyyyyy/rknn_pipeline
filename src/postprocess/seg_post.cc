#include "seg_post.h"

#include <cstring>
#include <vector>
#include "half.h"
#include <algorithm>
#include <cmath>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#define SEG_HAVE_NEON 1
#elif defined(SEG_NEON_EMU)
#include "neon_emu.h"
#define SEG_HAVE_NEON 1
#endif

namespace {
constexpr int kMaxC = 256;

// ---------------------------------------------------------------- 标量内核:一次一个像素
void row_scalar_i8(const int8_t* const* ch, int nc, int w, uint8_t* out) {
  for (int x = 0; x < w; ++x) {
    int best = ch[0][x], bi = 0;
    for (int c = 1; c < nc; ++c) { const int v = ch[c][x]; if (v > best) { best = v; bi = c; } }
    out[x] = (uint8_t)bi;
  }
}
void row_scalar_f16(const uint16_t* const* ch, int nc, int w, uint8_t* out) {
  for (int x = 0; x < w; ++x) {
    float best = half_to_float(ch[0][x]); int bi = 0;
    for (int c = 1; c < nc; ++c) { const float v = half_to_float(ch[c][x]); if (v > best) { best = v; bi = c; } }
    out[x] = (uint8_t)bi;
  }
}
void row_scalar_f32(const float* const* ch, int nc, int w, uint8_t* out) {
  for (int x = 0; x < w; ++x) {
    float best = ch[0][x]; int bi = 0;
    for (int c = 1; c < nc; ++c) { const float v = ch[c][x]; if (v > best) { best = v; bi = c; } }
    out[x] = (uint8_t)bi;
  }
}

#ifdef SEG_HAVE_NEON
// ---------------------------------------------------------------- NEON 内核
// 通用套路:一次装入同一位置的 N 个像素(N 由元素宽度决定),对每个通道做
//   gt   = (v > best)          逐 lane 比较,得到全 1 / 全 0 掩码
//   best = max(best, v)        逐 lane 取最大
//   idx  = gt ? c : idx        按掩码选择通道号(无分支)
// 严格大于 => 并列时保留较小的通道下标。

// INT8:一次 16 个像素
void row_neon_i8(const int8_t* const* ch, int nc, int w, uint8_t* out) {
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    int8x16_t best = vld1q_s8(ch[0] + x);
    uint8x16_t idx = vdupq_n_u8(0);
    for (int c = 1; c < nc; ++c) {
      const int8x16_t v = vld1q_s8(ch[c] + x);
      const uint8x16_t gt = vcgtq_s8(v, best);
      best = vmaxq_s8(best, v);
      idx = vbslq_u8(gt, vdupq_n_u8((uint8_t)c), idx);
    }
    vst1q_u8(out + x, idx);
  }
  for (; x < w; ++x) {                                   // 尾部不足 16 个像素的部分
    int best = ch[0][x], bi = 0;
    for (int c = 1; c < nc; ++c) { const int v = ch[c][x]; if (v > best) { best = v; bi = c; } }
    out[x] = (uint8_t)bi;
  }
}

// FP16:一次 8 个像素。half 位模式是"符号-幅度"编码,直接当有符号整数比较会把负数排反;
// 用 key = bits ^ ((bits >> 15) & 0x7FFF) 变成单调的有符号整数后即可用整数比较(不需要 FP16 算术指令)。
// 仅有的差别:-0 的 key(-1) 小于 +0 的 key(0),即 -0 与 +0 不算并列(实际 logits 恰好为 ±0 且需要比较的情况可忽略)。
inline int16x8_t half_key(const uint16_t* p) {
  const int16x8_t s = vreinterpretq_s16_u16(vld1q_u16(p));
  return veorq_s16(s, vandq_s16(vshrq_n_s16(s, 15), vdupq_n_s16(0x7FFF)));
}
void row_neon_f16(const uint16_t* const* ch, int nc, int w, uint8_t* out) {
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    int16x8_t best = half_key(ch[0] + x);
    uint16x8_t idx = vdupq_n_u16(0);
    for (int c = 1; c < nc; ++c) {
      const int16x8_t v = half_key(ch[c] + x);
      const uint16x8_t gt = vcgtq_s16(v, best);
      best = vmaxq_s16(best, v);
      idx = vbslq_u16(gt, vdupq_n_u16((uint16_t)c), idx);
    }
    vst1_u8(out + x, vmovn_u16(idx));                    // 8 个 u16 窄化成 8 个 u8,一次存 8 字节
  }
  for (; x < w; ++x) {
    float best = half_to_float(ch[0][x]); int bi = 0;
    for (int c = 1; c < nc; ++c) { const float v = half_to_float(ch[c][x]); if (v > best) { best = v; bi = c; } }
    out[x] = (uint8_t)bi;
  }
}

// FP32:一次 8 个像素(两组 4 lane)
void row_neon_f32(const float* const* ch, int nc, int w, uint8_t* out) {
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    float32x4_t b0 = vld1q_f32(ch[0] + x), b1 = vld1q_f32(ch[0] + x + 4);
    uint32x4_t i0 = vdupq_n_u32(0), i1 = vdupq_n_u32(0);
    for (int c = 1; c < nc; ++c) {
      const float32x4_t v0 = vld1q_f32(ch[c] + x), v1 = vld1q_f32(ch[c] + x + 4);
      const uint32x4_t g0 = vcgtq_f32(v0, b0), g1 = vcgtq_f32(v1, b1);
      b0 = vmaxq_f32(b0, v0); b1 = vmaxq_f32(b1, v1);
      const uint32x4_t cc = vdupq_n_u32((uint32_t)c);
      i0 = vbslq_u32(g0, cc, i0); i1 = vbslq_u32(g1, cc, i1);
    }
    vst1_u8(out + x, vmovn_u16(vcombine_u16(vmovn_u32(i0), vmovn_u32(i1))));
  }
  for (; x < w; ++x) {
    float best = ch[0][x]; int bi = 0;
    for (int c = 1; c < nc; ++c) { const float v = ch[c][x]; if (v > best) { best = v; bi = c; } }
    out[x] = (uint8_t)bi;
  }
}
#endif  // SEG_HAVE_NEON
}  // namespace

bool SegPost::neon_compiled() {
#ifdef SEG_HAVE_NEON
  return true;
#else
  return false;
#endif
}

const char* SegPost::impl_name(SegImpl impl) {
  if (impl == SegImpl::AUTO) impl = neon_compiled() ? SegImpl::NEON : SegImpl::SCALAR;
  if (impl == SegImpl::NEON && !neon_compiled()) impl = SegImpl::SCALAR;
  return impl == SegImpl::NEON ? "neon" : "scalar";
}

void argmax_channels(const QTensor& t, int nc, int h, int w, uint8_t* mask, SegImpl impl) {
  [[maybe_unused]] const bool neon = std::strcmp(SegPost::impl_name(impl), "neon") == 0;
  const int ws = t.w_stride ? t.w_stride : t.w;
  const size_t plane = (size_t)t.h * ws;
  for (int y = 0; y < h; ++y) {
    uint8_t* out = mask + (size_t)y * w;
    switch (t.dtype) {
      case DType::I8: {
        const int8_t* ch[kMaxC];
        for (int c = 0; c < nc; ++c) ch[c] = t.data + c * plane + (size_t)y * ws;
#ifdef SEG_HAVE_NEON
        if (neon) { row_neon_i8(ch, nc, w, out); break; }
#endif
        row_scalar_i8(ch, nc, w, out);
        break;
      }
      case DType::F16: {
        const uint16_t* base = reinterpret_cast<const uint16_t*>(t.data);
        const uint16_t* ch[kMaxC];
        for (int c = 0; c < nc; ++c) ch[c] = base + c * plane + (size_t)y * ws;
#ifdef SEG_HAVE_NEON
        if (neon) { row_neon_f16(ch, nc, w, out); break; }
#endif
        row_scalar_f16(ch, nc, w, out);
        break;
      }
      case DType::F32: {
        const float* base = reinterpret_cast<const float*>(t.data);
        const float* ch[kMaxC];
        for (int c = 0; c < nc; ++c) ch[c] = base + c * plane + (size_t)y * ws;
#ifdef SEG_HAVE_NEON
        if (neon) { row_neon_f32(ch, nc, w, out); break; }
#endif
        row_scalar_f32(ch, nc, w, out);
        break;
      }
    }
  }
}

bool SegPost::setup(const TensorMeta& m, int in_w, int in_h, std::string* err) {
  auto fail = [&](const std::string& s) { if (err) *err = s; return false; };
  if (m.c < 2 || m.c > kMaxC - 1) return fail("语义分割类别数 " + std::to_string(m.c) + " 不在 [2,255] 内");
  if (m.h != in_h || m.w != in_w)
    return fail("分割输出 " + std::to_string(m.h) + "x" + std::to_string(m.w) + " 与输入 " + std::to_string(in_h) + "x" +
                std::to_string(in_w) + " 不一致(当前只支持全分辨率 logits)");
  nc_ = m.c; h_ = m.h; w_ = m.w;
  return true;
}

void SegPost::run(const QTensor& t, uint8_t* mask, SegImpl impl) const {
  argmax_channels(t, nc_, h_, w_, mask, impl);
}

void SegPost::run_with_margin(const QTensor& t, uint8_t* mask, uint8_t* margin, int stride,
                              SegImpl impl) const {
  run(t, mask, impl);
  if (!margin) return;
  const int st = std::max(1, stride);
  const int gw = margin_grid_dim(w_, st), gh = margin_grid_dim(h_, st);
  const int n = gw * gh;
  const int ws = t.w_stride ? t.w_stride : t.w;
  const size_t plane = (size_t)t.h * ws;
  constexpr float kMarginGain = 64.f;  // logit margin -> uint8, >=4 logits 饱和
  // 通道外/采样行内遍历(顺序读 logits 行,避免逐点跨 400KB channel plane 随机读)
  if (t.dtype == DType::I8) {
    thread_local std::vector<int16_t> best, second;
    best.assign((size_t)n, -32768);
    second.assign((size_t)n, -32768);
    for (int c = 0; c < nc_; ++c) {
      const int8_t* plane_p = t.data + c * plane;
      for (int gy = 0; gy < gh; ++gy) {
        const int y = std::min(h_ - 1, gy * st);
        const int8_t* row = plane_p + (size_t)y * ws;
        int16_t* b = best.data() + (size_t)gy * gw;
        int16_t* s = second.data() + (size_t)gy * gw;
        for (int gx = 0; gx < gw; ++gx) {
          const int x = std::min(w_ - 1, gx * st);
          const int16_t v = row[x];
          if (v > b[gx]) { s[gx] = b[gx]; b[gx] = v; }
          else if (v > s[gx]) s[gx] = v;
        }
      }
    }
    for (int i = 0; i < n; ++i) {
      float v = (float)(best[i] - second[i]) * t.scale * kMarginGain;
      if (v < 0.f) v = 0.f;
      if (v > 255.f) v = 255.f;
      margin[i] = (uint8_t)std::lround(v);
    }
    return;
  }
  thread_local std::vector<float> bestf, secondf;
  bestf.assign((size_t)n, -1e30f);
  secondf.assign((size_t)n, -1e30f);
  const bool f16 = t.dtype == DType::F16;
  for (int c = 0; c < nc_; ++c) {
    const uint16_t* base16 = reinterpret_cast<const uint16_t*>(t.data) + c * plane;
    const float* base32 = reinterpret_cast<const float*>(t.data) + c * plane;
    for (int gy = 0; gy < gh; ++gy) {
      const int y = std::min(h_ - 1, gy * st);
      const size_t row_off = (size_t)y * ws;
      float* b = bestf.data() + (size_t)gy * gw;
      float* s = secondf.data() + (size_t)gy * gw;
      for (int gx = 0; gx < gw; ++gx) {
        const int x = std::min(w_ - 1, gx * st);
        const float v = f16 ? half_to_float(base16[row_off + x]) : base32[row_off + x];
        if (v > b[gx]) { s[gx] = b[gx]; b[gx] = v; }
        else if (v > s[gx]) s[gx] = v;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    float v = (bestf[i] - secondf[i]) * kMarginGain;
    if (v < 0.f) v = 0.f;
    if (v > 255.f) v = 255.f;
    margin[i] = (uint8_t)std::lround(v);
  }
}
