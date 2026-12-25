#pragma once
// 分割置信质量:统计锁定区域内的采样 top1-top2 margin 均值。
// margin 网格每 stride 像素采样一个点(见 seg_post.h),只读网格点所在 region 像素,
// 不分配额外缓冲;返回 <0 表示没有可用采样点。
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "corridor.h"

inline float nav_seg_margin_mean(const uint8_t* margin, int gw, int gh, int stride,
                                 const PathMaskView& v, const uint8_t* region,
                                 int* out_cells = nullptr, int grid_step = 1) {
  if (out_cells) *out_cells = 0;
  if (!margin || !region || gw <= 0 || gh <= 0 || !v.mask || v.w <= 0 || v.h <= 0) return -1.f;
  const int st = std::max(1, stride);
  const int gs = std::max(1, grid_step);
  uint64_t sum = 0;
  int cells = 0;
  for (int gy = 0; gy < gh; gy += gs) {
    const int my = std::min(v.h - 1, gy * st);
    const uint8_t* reg_row = region + (size_t)my * v.w;
    const uint8_t* mrow = margin + (size_t)gy * gw;
    for (int gx = 0; gx < gw; gx += gs) {
      const int mx = std::min(v.w - 1, gx * st);
      if (!reg_row[mx]) continue;
      sum += mrow[gx];
      ++cells;
    }
  }
  if (out_cells) *out_cells = cells;
  if (cells <= 0) return -1.f;
  return (float)sum / (float)cells;
}
