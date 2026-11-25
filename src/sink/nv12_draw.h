#pragma once
// 直接在 NV12 上画框 / 画数字标签(CPU,仅画边框,开销很小)。
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

struct Nv12View { uint8_t* data; int w, h, stride, vstride; };
struct YUV { uint8_t y, u, v; };

// 填充 [x0,x1) x [y0,y1),坐标按 2 对齐(UV 为 2x2 下采样)
inline void nv12_fill(const Nv12View& im, int x0, int y0, int x1, int y1, YUV c) {
  x0 = std::max(0, x0 & ~1); y0 = std::max(0, y0 & ~1);
  x1 = std::min(im.w, (x1 + 1) & ~1); y1 = std::min(im.h, (y1 + 1) & ~1);
  if (x1 <= x0 || y1 <= y0) return;
  for (int y = y0; y < y1; ++y) std::memset(im.data + (size_t)y * im.stride + x0, c.y, (size_t)(x1 - x0));
  uint8_t* uv = im.data + (size_t)im.stride * im.vstride;
  for (int y = y0; y < y1; y += 2) {
    uint8_t* p = uv + (size_t)(y / 2) * im.stride + x0;
    for (int x = x0; x < x1; x += 2) { p[0] = c.u; p[1] = c.v; p += 2; }
  }
}

inline void nv12_rect(const Nv12View& im, int x1, int y1, int x2, int y2, int t, YUV c) {
  nv12_fill(im, x1, y1, x2, y1 + t, c);
  nv12_fill(im, x1, y2 - t, x2, y2, c);
  nv12_fill(im, x1, y1, x1 + t, y2, c);
  nv12_fill(im, x2 - t, y1, x2, y2, c);
}

// 3x5 数字字体,每行 3 bit(bit2 = 最左)
inline void nv12_text(const Nv12View& im, int x, int y, const std::string& s, int sc, YUV fg, YUV bg) {
  static const uint8_t F[10][5] = {{7,5,5,5,7},{2,6,2,2,7},{7,1,7,4,7},{7,1,7,1,7},{5,5,7,1,1},
                                   {7,4,7,1,7},{7,4,7,5,7},{7,1,1,1,1},{7,5,7,5,7},{7,5,7,1,7}};
  x &= ~1; y &= ~1;
  const int cw = 4 * sc, ch = 6 * sc;
  static const uint8_t DOT[5] = {0, 0, 0, 0, 2};
  nv12_fill(im, x, y, x + (int)s.size() * cw + sc, y + ch, bg);
  int cx = x + sc;
  for (char ch_ : s) {
    if ((ch_ >= '0' && ch_ <= '9') || ch_ == '.') {
      const uint8_t* g = ch_ == '.' ? DOT : F[ch_ - '0'];
      for (int r = 0; r < 5; ++r)
        for (int b = 0; b < 3; ++b)
          if (g[r] & (4 >> b)) nv12_fill(im, cx + b * sc, y + sc / 2 + r * sc, cx + (b + 1) * sc, y + sc / 2 + (r + 1) * sc, fg);
    }
    cx += cw;
  }
}

inline YUV class_color(int cls) {
  static const YUV P[8] = {{76,84,255},{150,44,21},{29,255,107},{226,1,148},
                           {178,170,0},{105,212,234},{200,40,180},{120,200,60}};
  return P[((cls % 8) + 8) % 8];
}

// 线段:沿主方向逐点填充 t x t 的小方块
inline void nv12_line(const Nv12View& im, int x0, int y0, int x1, int y1, int t, YUV c) {
  const int dx = x1 - x0, dy = y1 - y0;
  const int n = std::max(1, std::max(std::abs(dx), std::abs(dy)));
  const int step = std::max(1, t / 2);
  for (int i = 0; i <= n; i += step) {
    const int x = x0 + (int)((long long)dx * i / n), y = y0 + (int)((long long)dy * i / n);
    nv12_fill(im, x - t / 2, y - t / 2, x - t / 2 + t, y - t / 2 + t, c);
  }
}

// COCO 17 关键点骨架
static const int kCocoSkeleton[19][2] = {{15,13},{13,11},{16,14},{14,12},{11,12},{5,11},{6,12},{5,6},{5,7},{6,8},
                                         {7,9},{8,10},{1,2},{0,1},{0,2},{1,3},{2,4},{3,5},{4,6}};

// 实心圆
inline void nv12_circle(const Nv12View& im, int cx, int cy, int r, YUV c) {
  for (int dy = -r; dy <= r; ++dy) {
    const int hw = (int)std::lround(std::sqrt((double)(r * r - dy * dy)));
    nv12_fill(im, cx - hw, cy + dy, cx + hw + 1, cy + dy + 1, c);
  }
}

// RGB -> YUV(BT.601 有限范围)
inline YUV rgb_to_yuv(int r, int g, int b) {
  auto cl = [](double v) { return (uint8_t)std::min(240.0, std::max(16.0, v + 0.5)); };
  return {cl(16 + 0.257 * r + 0.504 * g + 0.098 * b), cl(128 - 0.148 * r - 0.291 * g + 0.439 * b),
          cl(128 + 0.439 * r - 0.368 * g - 0.071 * b)};
}

// ultralytics utils/plotting.py 的 pose 配色(RGB)与 limb / kpt 颜色索引,和 infer_yolo26_pose_video.py 一致
static const uint8_t kPosePalette[20][3] = {
    {255,128,0},{255,153,51},{255,178,102},{230,230,0},{255,153,255},{153,204,255},{255,102,255},{255,51,255},
    {102,178,255},{51,153,255},{255,153,153},{255,102,102},{255,51,51},{153,255,153},{102,255,102},{51,255,51},
    {0,255,0},{0,0,255},{255,0,0},{255,255,255}};
static const int kLimbColorIdx[19] = {9,9,9,9,7,7,7,0,0,0,0,0,16,16,16,16,16,16,16};
static const int kKptColorIdx[17] = {16,16,16,16,16,0,0,0,0,0,0,9,9,9,9,9,9};
inline YUV pose_color(int palette_idx) {
  const uint8_t* c = kPosePalette[((palette_idx % 20) + 20) % 20];
  return rgb_to_yuv(c[0], c[1], c[2]);
}
