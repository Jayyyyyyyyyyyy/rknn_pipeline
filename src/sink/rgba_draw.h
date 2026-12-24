#pragma once
// RGBA(bgra 顺序,与 RK_FORMAT_BGRA_8888 对齐)覆盖层绘制:
// 检测框(按类别着色,不写字)、pose 骨架与关键点、分割调色板展开。
// 全部画在独立的覆盖层 buffer 上,由 RGA 以 SRC_OVER 混合到视频帧。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define RGBA_HAVE_NEON 1
#endif

#include "../postprocess/yolo26_post.h"

struct Ir { int x0, y0, x1, y1; };  // 半开矩形 [x0,x1) x [y0,y1)

struct RgbaView {
  uint8_t* data;      // BGRA,每像素 4 字节
  int w, h, stride;   // stride 单位:像素
  // 记录本次绘制碰过的矩形(脏区清除用;nullptr = 不记录)。sink 用它只清上一帧
  // 画过的地方,省掉每帧整幅 memset。
  std::vector<Ir>* dirty = nullptr;
};

struct Bgra { uint8_t b, g, r, a; };

// COCO 17 关键点骨架(连接对)
static const int kCocoSkeleton[19][2] = {{15,13},{13,11},{16,14},{14,12},{11,12},{5,11},{6,12},{5,6},{5,7},{6,8},
                                         {7,9},{8,10},{1,2},{0,1},{0,2},{1,3},{2,4},{3,5},{4,6}};

// ultralytics utils/plotting.py 的 pose 配色(RGB)与 limb / kpt 颜色索引
static const uint8_t kPosePalette[20][3] = {
    {255,128,0},{255,153,51},{255,178,102},{230,230,0},{255,153,255},{153,204,255},{255,102,255},{255,51,255},
    {102,178,255},{51,153,255},{255,153,153},{255,102,102},{255,51,51},{153,255,153},{102,255,102},{51,255,51},
    {0,255,0},{0,0,255},{255,0,0},{255,255,255}};
static const int kLimbColorIdx[19] = {9,9,9,9,7,7,7,0,0,0,0,0,16,16,16,16,16,16,16};
static const int kKptColorIdx[17] = {16,16,16,16,16,0,0,0,0,0,0,9,9,9,9,9,9};

inline Bgra rgb_to_bgra(int r, int g, int b, uint8_t a = 255) {
  return {(uint8_t)b, (uint8_t)g, (uint8_t)r, a};
}

// RGA 的 SRC_OVER 按预乘 alpha 合成(dst = src + dst*(1-a)),写覆盖层前必须把颜色预乘,
// 否则半透明色会被整体加亮(半透明灰会变成近白)。
inline Bgra premul(Bgra c) {
  return {(uint8_t)((c.b * c.a + 127) / 255), (uint8_t)((c.g * c.a + 127) / 255),
          (uint8_t)((c.r * c.a + 127) / 255), c.a};
}

// 合并记录一次粗粒度脏矩形(线段/圆等不再逐小段 push,避免脏区数量爆炸
// 触发整幅 8MB memset 回退)
inline void rgba_mark(const RgbaView& im, int x0, int y0, int x1, int y1) {
  if (!im.dirty) return;
  x0 = std::max(0, x0); y0 = std::max(0, y0);
  x1 = std::min(im.w, x1); y1 = std::min(im.h, y1);
  if (x1 > x0 && y1 > y0) im.dirty->push_back({x0, y0, x1, y1});
}

// 填充 [x0,x1) x [y0,y1),不记脏区(内部用)
inline void rgba_fill_raw(const RgbaView& im, int x0, int y0, int x1, int y1, Bgra c) {
  x0 = std::max(0, x0); y0 = std::max(0, y0);
  x1 = std::min(im.w, x1); y1 = std::min(im.h, y1);
  if (x1 <= x0 || y1 <= y0) return;
  for (int y = y0; y < y1; ++y) {
    Bgra* row = (Bgra*)(im.data + (size_t)y * im.stride * 4);
    for (int x = x0; x < x1; ++x) row[x] = c;
  }
}

// 填充 [x0,x1) x [y0,y1)
inline void rgba_fill(const RgbaView& im, int x0, int y0, int x1, int y1, Bgra c) {
  rgba_mark(im, x0, y0, x1, y1);
  rgba_fill_raw(im, x0, y0, x1, y1, c);
}

inline void rgba_rect(const RgbaView& im, int x1, int y1, int x2, int y2, int t, Bgra c) {
  rgba_fill(im, x1, y1, x2, y1 + t, c);
  rgba_fill(im, x1, y2 - t, x2, y2, c);
  rgba_fill(im, x1, y1, x1 + t, y2, c);
  rgba_fill(im, x2 - t, y1, x2, y2, c);
}

inline void rgba_line(const RgbaView& im, int x0, int y0, int x1, int y1, int t, Bgra c) {
  const int dx = x1 - x0, dy = y1 - y0;
  const int n = std::max(1, std::max(std::abs(dx), std::abs(dy)));
  const int step = std::max(1, t);
  for (int i = 0; i <= n; i += step) {
    const int x = x0 + (int)((long long)dx * i / n), y = y0 + (int)((long long)dy * i / n);
    rgba_fill_raw(im, x - t / 2, y - t / 2, x - t / 2 + t, y - t / 2 + t, c);
  }
  rgba_mark(im, std::min(x0, x1) - t, std::min(y0, y1) - t, std::max(x0, x1) + t + 1, std::max(y0, y1) + t + 1);
}

inline void rgba_circle(const RgbaView& im, int cx, int cy, int r, Bgra c) {
  for (int dy = -r; dy <= r; ++dy) {
    const int hw = (int)std::lround(std::sqrt((double)(r * r - dy * dy)));
    rgba_fill_raw(im, cx - hw, cy + dy, cx + hw + 1, cy + dy + 1, c);
  }
  rgba_mark(im, cx - r, cy - r, cx + r + 1, cy + r + 1);
}

// 上半圆片(圆心贴底边,只画 dy<=0 的半边):锚点范围用
inline void rgba_half_disc(const RgbaView& im, int cx, int cy, int r, Bgra c) {
  for (int dy = -r; dy <= 0; ++dy) {
    const int hw = (int)std::lround(std::sqrt((double)(r * r - dy * dy)));
    rgba_fill_raw(im, cx - hw, cy + dy, cx + hw + 1, cy + dy + 1, c);
  }
  rgba_mark(im, cx - r, cy - r, cx + r + 1, cy + 1);
}

// 上半圆弧线(厚度 t)
inline void rgba_half_arc(const RgbaView& im, int cx, int cy, int r, int t, Bgra c) {
  const int n = std::max(16, r * 2);
  for (int i = 0; i <= n; ++i) {
    const double a = 3.14159265358979 * i / n;
    const int x = cx + (int)std::lround(r * std::cos(a));
    const int y = cy - (int)std::lround(r * std::sin(a));
    rgba_fill_raw(im, x - t / 2, y - t / 2, x - t / 2 + t, y - t / 2 + t, c);
  }
  rgba_mark(im, cx - r - t, cy - r - t, cx + r + t + 1, cy + t + 1);
}

// 检测类别配色(8 色循环,与 nv12_draw 的 class_color 同源但走 RGB)
inline Bgra class_bgra(int cls) {
  static const int P[8][3] = {{255,84,255},{21,44,150},{107,255,29},{148,1,226},
                              {0,170,178},{234,212,105},{180,40,200},{60,200,120}};
  const int i = ((cls % 8) + 8) % 8;
  return rgb_to_bgra(P[i][0], P[i][1], P[i][2]);
}

inline Bgra pose_bgra(int palette_idx) {
  static const uint8_t P[20][3] = {
      {255,128,0},{255,153,51},{255,178,102},{230,230,0},{255,153,255},{153,204,255},{255,102,255},{255,51,255},
      {102,178,255},{51,153,255},{255,153,153},{255,102,102},{255,51,51},{153,255,153},{102,255,102},{51,255,51},
      {0,255,0},{0,0,255},{255,0,0},{255,255,255}};
  const int i = ((palette_idx % 20) + 20) % 20;
  return rgb_to_bgra(P[i][0], P[i][1], P[i][2]);
}

// 在覆盖层上画一批 det / pose 结果(框按类别着色,不写字;pose 画骨架+关键点)
inline void rgba_draw_dets(const RgbaView& im, const std::vector<Det>& dets, float kpt_conf) {
  const int lw = std::max((int)std::nearbyint((im.h + im.w) / 2.0 * 0.003), 2);
  const int radius = std::max((int)std::nearbyint((im.h + im.w) / 2.0 * 0.008), lw + 1);
  const int limb_w = (lw + 1) / 2;
  for (size_t i = 0; i < dets.size(); ++i) {
    const Det& d = dets[i];
    const bool pose = d.nk > 0;
    const Bgra c = pose ? pose_bgra((int)i) : class_bgra(d.cls);
    rgba_rect(im, (int)d.x1, (int)d.y1, (int)d.x2, (int)d.y2, lw, c);
    if (d.nk == 17) {
      for (int j = 0; j < 19; ++j) {
        const int a = kCocoSkeleton[j][0], b = kCocoSkeleton[j][1];
        if (d.kv[a] < kpt_conf || d.kv[b] < kpt_conf) continue;
        const uint8_t* lc = kPosePalette[kLimbColorIdx[j]];
        rgba_line(im, (int)d.kx[a], (int)d.ky[a], (int)d.kx[b], (int)d.ky[b], limb_w, rgb_to_bgra(lc[0], lc[1], lc[2]));
      }
    }
    for (int k = 0; k < d.nk; ++k) {
      if (d.kv[k] < kpt_conf) continue;
      const uint8_t* kc = kPosePalette[kKptColorIdx[k < 17 ? k : 0]];
      rgba_circle(im, (int)d.kx[k], (int)d.ky[k], radius, rgb_to_bgra(kc[0], kc[1], kc[2]));
    }
  }
}

// 把 mask 内容区(掩码坐标 (skip_x,skip_y) 起的 im.w×im.h)按语义调色板 1:1
// 画进小画布,之后 RGA 放大到全分辨率再混合。CPU 只写 nw×nh(~1/9 像素量)。
// 配色:0=walkable 浅绿,1=vehicle_way 浅红,2=curb 浅黄,3=crosswalk 浅蓝;
// 其余类别不画(a=0)。
inline void rgba_mask_small(const RgbaView& im, const uint8_t* mask, int mw,
                            int skip_x, int skip_y, uint8_t alpha) {
  static const int pal[4][3] = {{144,238,144},{255,150,150},{255,236,139},{173,216,230}};
  Bgra lut[4];
  for (int c = 0; c < 4; ++c) lut[c] = rgb_to_bgra(pal[c][0], pal[c][1], pal[c][2], alpha);
#ifdef RGBA_HAVE_NEON
  // 16 像素/次:每个通道用 16 项 TBL 查表(索引 >=16 自动得 0,
  // 索引 4..15 表项为 0),再 vst4q 交织成 BGRA 写出 64 字节
  alignas(16) uint8_t tb[16] = {lut[0].b, lut[1].b, lut[2].b, lut[3].b};
  alignas(16) uint8_t tg[16] = {lut[0].g, lut[1].g, lut[2].g, lut[3].g};
  alignas(16) uint8_t tr[16] = {lut[0].r, lut[1].r, lut[2].r, lut[3].r};
  alignas(16) uint8_t ta[16] = {lut[0].a, lut[1].a, lut[2].a, lut[3].a};
  const uint8x16_t vtbl_b = vld1q_u8(tb), vtbl_g = vld1q_u8(tg);
  const uint8x16_t vtbl_r = vld1q_u8(tr), vtbl_a = vld1q_u8(ta);
  for (int y = 0; y < im.h; ++y) {
    const uint8_t* mrow = mask + (size_t)(y + skip_y) * mw + skip_x;
    uint8_t* row = im.data + (size_t)y * im.stride * 4;
    int x = 0;
    for (; x + 16 <= im.w; x += 16) {
      const uint8x16_t idx = vld1q_u8(mrow + x);
      uint8x16x4_t o;
      o.val[0] = vqtbl1q_u8(vtbl_b, idx);
      o.val[1] = vqtbl1q_u8(vtbl_g, idx);
      o.val[2] = vqtbl1q_u8(vtbl_r, idx);
      o.val[3] = vqtbl1q_u8(vtbl_a, idx);
      vst4q_u8(row + (size_t)x * 4, o);
    }
    for (; x < im.w; ++x) {
      const uint8_t v = mrow[x];
      Bgra* p = (Bgra*)(row + (size_t)x * 4);
      *p = v < 4 ? lut[v] : Bgra{0, 0, 0, 0};
    }
  }
#else
  Bgra lut[256];
  for (int c = 0; c < 256; ++c)
    lut[c] = c < 4 ? rgb_to_bgra(pal[c][0], pal[c][1], pal[c][2], alpha) : Bgra{0, 0, 0, 0};
  for (int y = 0; y < im.h; ++y) {
    const uint8_t* mrow = mask + (size_t)(y + skip_y) * mw + skip_x;
    Bgra* row = (Bgra*)(im.data + (size_t)y * im.stride * 4);
    for (int x = 0; x < im.w; ++x) row[x] = lut[mrow[x]];
  }
#endif
}
