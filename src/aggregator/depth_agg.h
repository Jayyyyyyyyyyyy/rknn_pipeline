#pragma once
// 深度聚合:把深度图里的"框内距离"算出来(纯 CPU,不依赖 MPP / RKNN,可在 x86 上单测)。
//
// 深度图像素值 = 厘米,0 = 无效;DepthView::lb 是深度模型自己的 letterbox
// (原图坐标 -> 模型输入坐标),检测框是原图坐标,所以先经 lb 映射再采样。
//
// 框内取"最近且占比足够"的深度面:固定 25cm 分桶,从近到远找第一个占比 >= 8%
// (且 >= 8 个样本)的桶。众数/均值都会被框内的背景或地面主导,近处障碍只占
// 少数时会被漏掉 —— STOP 关心的是"框里有没有近的东西",宁可略偏近也不漏报。
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "yolo26_post.h"  // Det / Letterbox

struct DepthView {
  const uint16_t* data = nullptr;  // 厘米,0 = 无效
  int w = 0, h = 0;
  Letterbox lb{};  // 原图 -> 深度图坐标
};

// 深度/检测配对时间窗:要求两者采集时间差 <= 窗口,且深度结果相对当前时间未过期。
inline bool depth_pair_fresh(int64_t det_capture_ns, int64_t dep_capture_ns, int64_t now_ns,
                             int64_t max_ns) {
  if (max_ns <= 0 || det_capture_ns <= 0 || dep_capture_ns <= 0) return false;
  const int64_t skew = det_capture_ns - dep_capture_ns;
  if (skew > max_ns || skew < -max_ns) return false;
  if (now_ns > 0 && (now_ns - dep_capture_ns > max_ns || now_ns < dep_capture_ns - max_ns))
    return false;
  return true;
}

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

  // 步长向上取整,保证样本数不超过 2048 且不截断 —— 按行截断会只采到框的上半部分
  // (图像坐标里就是远处),把近处障碍的占比稀释掉
  const float area = (float)(x2 - x1 + 1) * (float)(y2 - y1 + 1);
  const int step = std::max(1, (int)std::ceil(std::sqrt(area / 2048.f)));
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

  // 固定 25cm 分桶覆盖 0.3m~20m(近于 0.3m 归首桶,远于 20m 归末桶)
  constexpr int kMinCm = 30, kStepCm = 25, kBuckets = 79;
  int cnt[kBuckets] = {};
  int64_t sum[kBuckets] = {};
  for (int i = 0; i < ns; ++i) {
    int b = ((int)samp[i] - kMinCm) / kStepCm;
    b = std::max(0, std::min(b, kBuckets - 1));
    ++cnt[b];
    sum[b] += samp[i];
  }
  const int need = std::max(8, (int)(ns * 0.08f));  // 占比门槛:过滤零星噪点/细杆
  for (int b = 0; b < kBuckets; ++b) {
    if (cnt[b] < need) continue;
    return (float)((double)sum[b] / cnt[b]) / 100.f;
  }
  return -1.f;  // 没有占比足够的面
}
