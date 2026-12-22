#pragma once
// 锚点区域锁定:锚点是画面底部中心一个固定小半圆(圆心/半径都是配置常量,逐帧不动),
// 与它有交集的可行走连通域即"当前可行区域"。分割结果只决定锁定哪块连通域,
// 目标点才随分割变化。region 输出 1=锁定连通域,0=其他,后续扫描/连线校验都用它。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "corridor.h"

struct AnchorSpec {
  float cx = 0.5f;       // 半圆圆心 x(原图归一化)
  float cy = 1.0f;       // 半圆圆心 y(贴底边,只取上半圆)
  float radius = 0.05f;  // 半径(帧宽归一化)
};

struct RegionLock {
  bool found = false;                   // 半圆与某个可行连通域有交集
  int overlap_px = 0;                   // 交集像素数
  int region_px = 0;                    // 锁定连通域像素数
  float cx_norm = 0.f, cy_norm = 0.f;   // 交集中心(原图归一化,诊断/绘制用)
};

// 只展开与半圆相交的连通域(4 邻域),取交集最大的那个写进 region。
// region/stack 由调用方复用,避免每帧分配。
inline RegionLock nav_lock_region(const PathMaskView& v, int path_class, const AnchorSpec& a,
                                  std::vector<uint8_t>* region, std::vector<int>* stack) {
  RegionLock out;
  if (!v.mask || v.w <= 0 || v.h <= 0 || !region || !stack) return out;
  const PathMaskBounds b = nav_mask_bounds(v);
  if (!b.ok()) return out;
  const uint8_t cls = (uint8_t)std::clamp(path_class, 0, 255);
  const float sx = b.sx, sy = b.sy;
  const int pad_x = v.lb.pad_x, pad_y = v.lb.pad_y;
  const float acx = a.cx * b.src_w * sx + pad_x;
  const float acy = a.cy * b.src_h * sy + pad_y;
  const float rpx = std::max(2.f, a.radius * b.src_w * sx);
  const int x0 = std::max(b.cx0, (int)std::floor(acx - rpx));
  const int x1 = std::min(b.cx1, (int)std::ceil(acx + rpx));
  const int y0 = std::max(b.cy0, (int)std::floor(acy - rpx));
  const int y1 = std::min(b.cy1, (int)std::floor(acy));
  if (x1 < x0 || y1 < y0) return out;

  const size_t n = (size_t)v.w * (size_t)v.h;
  region->assign(n, 0);  // 0=未访问,k>=1 连通域编号
  stack->clear();

  auto in_semi = [&](int mx, int my) {
    if (my > y1) return false;
    const float dx = mx - acx, dy = my - acy;
    return dx * dx + dy * dy <= rpx * rpx;
  };

  int best_label = 0, best_overlap = 0, best_px = 0;
  float best_sx = 0.f, best_sy = 0.f;
  int label = 0;
  for (int my = y0; my <= y1; ++my) {
    const uint8_t* row = v.mask + (size_t)my * v.w;
    for (int mx = x0; mx <= x1; ++mx) {
      const size_t si = (size_t)my * v.w + mx;
      if (row[mx] != cls || (*region)[si] != 0 || !in_semi(mx, my)) continue;
      if (label >= 254) break;  // 编号用尽(极少见),不再展开新连通域
      ++label;
      int overlap = 0, px = 0;
      float sumx = 0.f, sumy = 0.f;
      (*region)[si] = (uint8_t)label;
      stack->push_back((int)si);
      while (!stack->empty()) {
        const int idx = stack->back();
        stack->pop_back();
        const int cy = idx / v.w, cx = idx % v.w;
        ++px;
        if (in_semi(cx, cy)) {
          ++overlap;
          sumx += cx;
          sumy += cy;
        }
        const int nbx[4] = {cx - 1, cx + 1, cx, cx};
        const int nby[4] = {cy, cy, cy - 1, cy + 1};
        for (int k = 0; k < 4; ++k) {
          if (nbx[k] < b.cx0 || nbx[k] > b.cx1 || nby[k] < b.cy0 || nby[k] > b.cy1) continue;
          const size_t ni = (size_t)nby[k] * v.w + nbx[k];
          if ((*region)[ni] != 0 || v.mask[ni] != cls) continue;
          (*region)[ni] = (uint8_t)label;
          stack->push_back((int)ni);
        }
      }
      if (overlap > best_overlap) {
        best_overlap = overlap;
        best_px = px;
        best_label = label;
        best_sx = sumx;
        best_sy = sumy;
      }
    }
  }
  if (!best_label || best_overlap <= 0) return out;
  for (size_t i = 0; i < n; ++i) (*region)[i] = (*region)[i] == (uint8_t)best_label ? 1 : 0;
  out.found = true;
  out.overlap_px = best_overlap;
  out.region_px = best_px;
  out.cx_norm = ((best_sx / best_overlap) - pad_x) / sx / (float)b.src_w;
  out.cy_norm = ((best_sy / best_overlap) - pad_y) / sy / (float)b.src_h;
  return out;
}
