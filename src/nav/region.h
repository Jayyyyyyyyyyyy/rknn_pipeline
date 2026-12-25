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
  int anchor_px = 0;                    // 半圆覆盖像素数(quality overlap 分母)
  int region_px = 0;                    // 锁定连通域像素数
  float cx_norm = 0.f, cy_norm = 0.f;   // 交集中心(原图归一化,诊断/绘制用)
};

// 只展开与半圆相交的连通域(4 邻域),取交集最大的那个写进 region。
// region/stack 由调用方复用,避免每帧分配。
// visited 非空时额外提供"访问过的像素下标"列表:跨帧只需清理/转换这些像素,
// 省掉每次整幅 region 清 0(640x640=400KB)与全图重标;BFS 用打包坐标避免逐像素除法。
inline RegionLock nav_lock_region(const PathMaskView& v, int path_class, const AnchorSpec& a,
                                  std::vector<uint8_t>* region, std::vector<int>* stack,
                                  std::vector<int>* visited = nullptr) {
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

  const int W = v.w;
  const size_t n = (size_t)W * (size_t)v.h;
  // visited 存已访问的行段三元组 (y, x0, x1):下一帧按段清零/转换,无需整幅 assign;
  // flood fill 按行段展开(扫描线),每段 memset 标记,避免逐像素压栈/分支
  std::vector<int> local_vis;
  std::vector<int>* vis = visited ? visited : &local_vis;
  if (visited && region->size() == n) {
    uint8_t* rg = region->data();
    for (size_t i = 0; i + 2 < vis->size(); i += 3)
      std::memset(rg + (size_t)(*vis)[i] * W + (*vis)[i + 1], 0,
                  (size_t)((*vis)[i + 2] - (*vis)[i + 1] + 1));
  } else {
    region->assign(n, 0);  // 0=未访问,k>=1 连通域编号
  }
  vis->clear();
  stack->clear();
  (void)stack;
  uint8_t* reg = region->data();
  const uint8_t* mask = v.mask;

  // 半圆逐行整数 x 区间(先按原 float 判定求精确边界)
  const int ny = y1 - y0 + 1;
  std::vector<int> row_lo((size_t)ny), row_hi((size_t)ny);
  for (int i = 0; i < ny; ++i) {
    const float dy = (float)(y0 + i) - acy;
    int lo = 1, hi = 0;
    for (int mx = x0; mx <= x1; ++mx) {
      const float dx = (float)mx - acx;
      if (dx * dx + dy * dy <= rpx * rpx) {
        if (hi < lo) lo = mx;
        hi = mx;
      }
    }
    row_lo[i] = lo;
    row_hi[i] = hi;
  }
  int anchor_px = 0;
  for (int i = 0; i < ny; ++i)
    if (row_hi[i] >= row_lo[i]) anchor_px += row_hi[i] - row_lo[i] + 1;
  auto in_semi = [&](int mx, int my) {
    if (my < y0 || my > y1) return false;
    const int r = my - y0;
    return mx >= row_lo[r] && mx <= row_hi[r];
  };

  int best_label = 0, best_overlap = 0, best_px = 0;
  float best_sx = 0.f, best_sy = 0.f;
  int label = 0;
  for (int my = y0; my <= y1; ++my) {
    const uint8_t* row = mask + (size_t)my * W;
    uint8_t* rrow = reg + (size_t)my * W;
    for (int mx = x0; mx <= x1; ++mx) {
      if (row[mx] != cls || rrow[mx] != 0 || !in_semi(mx, my)) continue;
      if (label >= 254) break;  // 编号用尽(极少见),不再展开新连通域
      ++label;
      const uint8_t lab = (uint8_t)label;
      int overlap = 0, px = 0;
      float sumx = 0.f, sumy = 0.f;
      const size_t comp0 = vis->size();
      auto add_run = [&](int y, int l, int r) {
        uint8_t* rr = reg + (size_t)y * W;
        std::memset(rr + l, lab, (size_t)(r - l + 1));
        vis->push_back(y);
        vis->push_back(l);
        vis->push_back(r);
        px += r - l + 1;
        if (y >= y0 && y <= y1) {
          const int ri = y - y0;
          const int ol = std::max(l, row_lo[ri]), orr = std::min(r, row_hi[ri]);
          if (orr >= ol) {
            const int c = orr - ol + 1;
            overlap += c;
            sumx += (float)(ol + orr) * 0.5f * (float)c;
            sumy += (float)y * (float)c;
          }
        }
      };
      // 从种子向左右扩成整段
      {
        const uint8_t* rowp = mask + (size_t)my * W;
        const uint8_t* regp = reg + (size_t)my * W;
        int l = mx, r = mx;
        while (l > b.cx0 && rowp[l - 1] == cls && regp[l - 1] == 0) --l;
        while (r < b.cx1 && rowp[r + 1] == cls && regp[r + 1] == 0) ++r;
        add_run(my, l, r);
      }
      // 以已访问行段为队列,向上下相邻行展开
      for (size_t qi = comp0; qi + 2 < vis->size(); qi += 3) {
        const int y = (*vis)[qi], l0 = (*vis)[qi + 1], r0 = (*vis)[qi + 2];
        for (int dir = -1; dir <= 1; dir += 2) {
          const int yy = y + dir;
          if (yy < b.cy0 || yy > b.cy1) continue;
          const uint8_t* rowp = mask + (size_t)yy * W;
          const uint8_t* regp = reg + (size_t)yy * W;
          int x = l0;
          while (x <= r0) {
            if (rowp[x] != cls || regp[x] != 0) {
              ++x;
              continue;
            }
            int l = x, r = x;
            while (l > b.cx0 && rowp[l - 1] == cls && regp[l - 1] == 0) --l;
            while (r < b.cx1 && rowp[r + 1] == cls && regp[r + 1] == 0) ++r;
            add_run(yy, l, r);
            x = r + 1;
          }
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
  if (best_label && best_overlap > 0) {
    const uint8_t lab = (uint8_t)best_label;
    for (size_t i = 0; i + 2 < vis->size(); i += 3) {
      const int y = (*vis)[i], l = (*vis)[i + 1], r = (*vis)[i + 2];
      uint8_t* rr = reg + (size_t)y * W;
      const uint8_t put = rr[l] == lab ? 1 : 0;
      std::memset(rr + l, put, (size_t)(r - l + 1));
    }
  } else {
    for (size_t i = 0; i + 2 < vis->size(); i += 3) {
      const int y = (*vis)[i], l = (*vis)[i + 1], r = (*vis)[i + 2];
      std::memset(reg + (size_t)y * W + l, 0, (size_t)(r - l + 1));
    }
    return out;
  }
  out.found = true;
  out.overlap_px = best_overlap;
  out.anchor_px = anchor_px;
  out.region_px = best_px;
  out.cx_norm = ((best_sx / best_overlap) - pad_x) / sx / (float)b.src_w;
  out.cy_norm = ((best_sy / best_overlap) - pad_y) / sy / (float)b.src_h;
  return out;
}
