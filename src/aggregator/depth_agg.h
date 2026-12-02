#pragma once
// 深度聚合:把深度图里的"框内距离"算出来(纯 CPU,不依赖 MPP / RKNN,可在 x86 上单测)。
//
// 深度图像素值 = 厘米,0 = 无效;DepthView::lb 是深度模型自己的 letterbox
// (原图坐标 -> 模型输入坐标),检测框是原图坐标,所以先经 lb 映射再采样。
//
// 框内取"深度众数":连续深度值先按 min~max 分 64 桶,取样本最多的桶的均值。
// 单一均值会被框内的背景/遮挡拉偏;众数桶对应框内占主导的那个深度面。
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "yolo26_post.h"  // Det / Letterbox

struct DepthView {
  const uint16_t* data = nullptr;  // 厘米,0 = 无效
  int w = 0, h = 0;
  Letterbox lb{};  // 原图 -> 深度图坐标
};

// 返回框内深度(米);<0 = 无效(无有效像素 / 样本太少 / 视图为空)
inline float box_depth_meters(const DepthView& dv, float fx1, float fy1, float fx2, float fy2) {
  if (!dv.data || dv.w <= 0 || dv.h <= 0) return -1.f;
  const float sx = dv.lb.sx > 0.f ? dv.lb.sx : 1.f;
  const float sy = dv.lb.sy > 0.f ? dv.lb.sy : 1.f;
  if (fx1 > fx2) std::swap(fx1, fx2);
  if (fy1 > fy2) std::swap(fy1, fy2);
  int x1 = (int)std::lround(fx1 * sx + dv.lb.pad_x);
  int y1 = (int)std::lround(fy1 * sy + dv.lb.pad_y);
  int x2 = (int)std::lround(fx2 * sx + dv.lb.pad_x);
  int y2 = (int)std::lround(fy2 * sy + dv.lb.pad_y);
  x1 = std::max(0, std::min(x1, dv.w - 1));
  y1 = std::max(0, std::min(y1, dv.h - 1));
  x2 = std::max(0, std::min(x2, dv.w - 1));
  y2 = std::max(0, std::min(y2, dv.h - 1));
  if (x2 - x1 < 2 || y2 - y1 < 2) return -1.f;

  // 步长让样本数落在 ~2048 以内;细长框退化为逐点采样
  const float area = (float)(x2 - x1 + 1) * (float)(y2 - y1 + 1);
  const int step = std::max(1, (int)std::lround(std::sqrt(area / 2048.f)));
  uint16_t samp[2048];
  int ns = 0;
  for (int yy = y1; yy <= y2 && ns < 2048; yy += step)
    for (int xx = x1; xx <= x2 && ns < 2048; xx += step) {
      const uint16_t v = dv.data[(size_t)yy * dv.w + xx];
      if (v > 0) samp[ns++] = v;
    }
  if (ns < 8) return -1.f;  // 有效像素太少,不给距离

  uint16_t vmin = samp[0], vmax = samp[0];
  for (int i = 1; i < ns; ++i) {
    vmin = std::min(vmin, samp[i]);
    vmax = std::max(vmax, samp[i]);
  }
  if (vmin == vmax) return vmin / 100.f;

  const float to_bucket = 63.f / (float)(vmax - vmin);
  int cnt[64] = {};
  int64_t sum[64] = {};
  for (int i = 0; i < ns; ++i) {
    int b = (int)((float)(samp[i] - vmin) * to_bucket);
    b = std::max(0, std::min(b, 63));
    ++cnt[b];
    sum[b] += samp[i];
  }
  int best = 0;
  for (int b = 1; b < 64; ++b)
    if (cnt[b] > cnt[best]) best = b;
  if (cnt[best] == 0) return -1.f;
  return (float)((double)sum[best] / cnt[best]) / 100.f;
}
