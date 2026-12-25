#pragma once
// 连线引导(固定锚点 + 区域锁定方案核心):锚点是画面底部中心的固定小半圆,
// 目标点 = 锁定连通域(与半圆有交集的可行走区域)里随分割变化的最深点。
//   1) 目标 = 锁定区域最远采样行的区间中点(永远在可行区内,不外推);
//   2) 廊道校验:锚点→目标的连线中心逐行落在锁定区域内(半圆内的行不要求)且不与 det 框相交;
//   3) 廊道在域内且 |方向角| ≤ max_angle_deg → 保持执行;
//   4) 角度超限或廊道被截断 → 提示偏移;截断的廊道照实画出来,提示判定的廊道和画面是同一条
//      (不做可达退化)。
// 校验用"擦除 det 框后的类别图"——seg 会把车辆大侧面误判为可行类且与路面连通,
// 障碍以 det 为准;障碍融合(obstacle.h)则必须用未擦除的原图。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "corridor.h"
#include "region.h"
#include "yolo26_post.h"  // Det

// 把 det 框(原图坐标)从类别图副本中扣掉,填成非可行类,返回扣除后的类别图。
// 无有效 det 时直接返回原指针(零拷贝);buf 由调用方提供并复用。
inline const uint8_t* nav_erase_det_boxes(const PathMaskView& v, const std::vector<Det>& dets,
                                          uint8_t fill, std::vector<uint8_t>* buf) {
  if (!buf || !v.mask || v.w <= 0 || v.h <= 0) return v.mask;
  bool any = false;
  for (const Det& d : dets)
    if (d.nk == 0 && d.x2 > d.x1 && d.y2 > d.y1) { any = true; break; }
  if (!any) return v.mask;
  const size_t n = (size_t)v.w * (size_t)v.h;
  buf->resize(n);
  std::memcpy(buf->data(), v.mask, n);
  const float sx = v.lb.sx > 0.f ? v.lb.sx : 1.f;
  const float sy = v.lb.sy > 0.f ? v.lb.sy : 1.f;
  const int pad = 2;  // bbox 边缘常带 1~2 像素偏差,外扩免得残留一圈"路面"
  for (const Det& d : dets) {
    if (d.nk > 0 || d.x2 <= d.x1 || d.y2 <= d.y1) continue;
    const int x0 = std::max(0, std::min(v.w - 1, (int)std::lround(d.x1 * sx) + v.lb.pad_x - pad));
    const int x1 = std::max(0, std::min(v.w - 1, (int)std::lround(d.x2 * sx) + v.lb.pad_x + pad));
    const int y0 = std::max(0, std::min(v.h - 1, (int)std::lround(d.y1 * sy) + v.lb.pad_y - pad));
    const int y1 = std::max(0, std::min(v.h - 1, (int)std::lround(d.y2 * sy) + v.lb.pad_y + pad));
    for (int y = y0; y <= y1; ++y)
      std::memset(buf->data() + (size_t)y * v.w + x0, fill, (size_t)(x1 - x0 + 1));
  }
  return buf->data();
}

// 目标方向角(度,右正):归一化坐标 → 原图像素空间 atan2(dx,dy)。
// 注意 dy 用画高、dx 用画宽:浅目标(dy 小)会放大同一横向偏差的角度,
// 决策侧配套 angle_min_offset 横向下限(见 nav_stage.h)。判定与显示共用。
inline float nav_angle_deg(float tx_norm, float ty_norm, float ax_norm, float ay_norm,
                           int src_w, int src_h) {
  const float dy_px = (ay_norm - ty_norm) * (float)src_h;
  const float dx_px = (tx_norm - ax_norm) * (float)src_w;
  if (dy_px <= 0.f) return dx_px > 0.f ? 90.f : (dx_px < 0.f ? -90.f : 0.f);
  return std::atan2(dx_px, dy_px) * 180.0f / 3.1415926536f;
}

struct NavLineParams {
  float band_half = 0.03f;    // 目标行处带宽半宽(帧宽归一化,仅用于 overlay 画带)
  int stride_rows = 2;        // 连线校验的 mask 行采样步长
  float min_reach_y = 0.10f;  // 目标点距锚点行最小前视深度(原图归一化 y 差;更近不选)
  int anchor_skip_px = 0;     // 锚点半圆半径(mask 像素):半圆内的行不要求落在锁定区域内
  float fail_ratio_tol = 0.05f;  // 连通判定的失败行占比容忍:掩码边缘噪声/小缺口只断
                                 // 零星几行(<tol)不算截断;真障碍/真断路连续断大片
                                 // 远超 tol。0 = 每行都必须落在线内
  int max_fail_run = 1;          // 连续失败采样行上限:1=只容忍孤立单点;>=2 连续失败
                                 // 即判截断,不被总失败占比掩盖
};

struct NavLineResult {
  bool ok = false;             // connected && obstacle_free
  bool connected = false;      // 带状走廊全程可行走
  bool obstacle_free = true;   // 连线不与任何 det 框相交
  int rows_total = 0, rows_fail = 0;
  int max_fail_run_seen = 0;    // 本次连线最长连续失败采样点数(诊断/门槛)
  int block_cls = -1;          // 截断连线的障碍类别(-1=无)
  float angle_deg = 0.f;       // 方向角(右正)
  float margin_min = 1.f;      // 全程最小单侧余量(帧宽归一化)
  float x_at_target = 0.f;     // 目标行处连线 x(原图归一化)
  float band_lo = 0.f, band_hi = 0.f;  // 目标行处校验带宽(原图归一化 x)
};

// 单条候选连线的校验:锚点 A(ax,ay) -> 目标 T(tx,ty)。方向角按像素计算,
// 避免与画幅比耦合;障碍检查用 t 参数区间精确解,不依赖采样步长。
inline NavLineResult nav_line_check(const PathMaskView& v, const std::vector<Det>& dets,
                                    int path_class, float ax_norm, float ay_norm,
                                    float tx_norm, float ty_norm, const NavLineParams& p) {
  NavLineResult out;
  out.x_at_target = tx_norm;
  if (!v.mask || v.w <= 0 || v.h <= 0) return out;
  const PathMaskBounds b = nav_mask_bounds(v);
  if (!b.ok()) return out;

  out.angle_deg = nav_angle_deg(tx_norm, ty_norm, ax_norm, ay_norm, b.src_w, b.src_h);

  const uint8_t cls = (uint8_t)std::clamp(path_class, 0, 255);
  const float sx = b.sx, sy = b.sy;
  const int pad_x = v.lb.pad_x, pad_y = v.lb.pad_y;

  // ── 1. 连通(逐 mask 行;从目标行到锚点行):只要求连线中心落在锁定区域内 ──
  const int mxA = std::clamp((int)std::lround(ax_norm * b.src_w * sx) + pad_x, b.cx0, b.cx1);
  const int myA = std::clamp((int)std::lround(ay_norm * b.src_h * sy) + pad_y, b.cy0, b.cy1);
  const int mxT = std::clamp((int)std::lround(tx_norm * b.src_w * sx) + pad_x, b.cx0, b.cx1);
  const int myT = std::clamp((int)std::lround(ty_norm * b.src_h * sy) + pad_y, b.cy0, b.cy1);
  const int lo_row = std::min(myA, myT), hi_row = std::max(myA, myT);
  const int n_rows = hi_row - lo_row + 1;
  if (n_rows <= 0) return out;
  const int stride = std::max(1, p.stride_rows);
  int target_run_lo = -1, target_run_hi = -1;
  int fail_run = 0;
  for (int my = lo_row; my <= hi_row; my += stride) {
    // 锚点半圆内的行不要求落在锁定区域内(半圆本身就是起点范围)
    if (p.anchor_skip_px > 0 && my > myA - p.anchor_skip_px) continue;
    const float t = (float)(my - lo_row) / (float)n_rows;  // 0=远行,1=近行
    const int mx = std::clamp((int)std::lround(mxT + t * (mxA - mxT)), b.cx0, b.cx1);
    const uint8_t* row = v.mask + (size_t)my * v.w;
    ++out.rows_total;
    if (row[mx] != cls) {
      ++out.rows_fail;
      ++fail_run;
      if (fail_run > out.max_fail_run_seen) out.max_fail_run_seen = fail_run;
      continue;
    }
    fail_run = 0;
    int lo = mx, hi = mx;
    while (lo - 1 >= b.cx0 && row[lo - 1] == cls) --lo;
    while (hi + 1 <= b.cx1 && row[hi + 1] == cls) ++hi;
    const float ml = (float)(mx - lo) / (sx * (float)b.src_w);
    const float mr = (float)(hi - mx) / (sx * (float)b.src_w);
    if (my == myT) {
      target_run_lo = lo;
      target_run_hi = hi;
    }
    if (std::min(ml, mr) < out.margin_min) out.margin_min = std::min(ml, mr);  // 仅诊断
  }
  // 连通判定带失败行占比容忍:掩码边缘噪声/小缺口只断零星几行(<tol 占比)不算截断;
  // 真障碍/真断路会连续断大片(远超 tol)。tol<=0 = 旧行为(每行都必须落在线内)
  out.connected =
      out.rows_total <= 0 ||
      ((float)out.rows_fail <= p.fail_ratio_tol * (float)out.rows_total &&
       out.max_fail_run_seen <= std::max(1, p.max_fail_run));

  // 目标行处带宽(overlay 画带用):连线点两侧 min(band, run/2)
  {
    const float run_lo = (target_run_lo - pad_x) / (sx * (float)b.src_w);
    const float run_hi = (target_run_hi - pad_x) / (sx * (float)b.src_w);
    out.band_lo = std::max(run_lo, tx_norm - p.band_half);
    out.band_hi = std::min(run_hi, tx_norm + p.band_half);
    if (target_run_lo < 0) {
      out.band_lo = tx_norm - p.band_half;
      out.band_hi = tx_norm + p.band_half;
    }
  }

  // ── 2. 障碍检查(bbox 区间精确解) ──
  const float den = ay_norm - ty_norm;
  if (den > 1e-6f) {
    const float padn_x = 2.f / std::max(1.f, (float)b.src_w);
    const float padn_y = 2.f / std::max(1.f, (float)b.src_h);
    for (const Det& d : dets) {
      if (d.nk > 0 || d.x2 <= d.x1 || d.y2 <= d.y1) continue;
      const float x1 = d.x1 / (float)b.src_w - padn_x;
      const float x2 = d.x2 / (float)b.src_w + padn_x;
      const float y1 = d.y1 / (float)b.src_h - padn_y;
      const float y2 = d.y2 / (float)b.src_h + padn_y;
      float t0 = (y1 - ty_norm) / den, t1 = (y2 - ty_norm) / den;
      if (t0 > t1) std::swap(t0, t1);
      t0 = std::max(0.f, t0);
      t1 = std::min(1.f, t1);
      if (t1 < t0) continue;
      const float xa = tx_norm + t0 * (ax_norm - tx_norm);
      const float xb = tx_norm + t1 * (ax_norm - tx_norm);
      const float clo = std::min(xa, xb), chi = std::max(xa, xb);
      if (chi >= x1 && clo <= x2) {
        out.obstacle_free = false;
        out.block_cls = d.cls;
        break;
      }
    }
  }
  out.ok = out.connected && out.obstacle_free;
  return out;
}

// 区域锁定质量门:区域/走廊必须达到最小宽度、半圆交叠、区域面积,防极小掩码碎片
// 或擦边锁定驱动导航。纯函数,便于单测;阈值来自现场回放分布标定。
struct RegionQuality {
  bool ok = false;
  float anchor_width = 0.f;
  float overlap_frac = 0.f;
  float region_frac = 0.f;
};

inline RegionQuality nav_check_region_quality(const RegionLock& rl, const CorridorResult& c,
                                              int mask_w, int mask_h, float min_anchor_width,
                                              float min_overlap_frac, float min_region_frac) {
  RegionQuality q;
  q.anchor_width = c.found ? (c.anchor_hi - c.anchor_lo) : 0.f;
  q.overlap_frac = rl.anchor_px > 0 ? (float)rl.overlap_px / (float)rl.anchor_px : 0.f;
  const float area = (float)std::max(1, mask_w) * (float)std::max(1, mask_h);
  q.region_frac = (float)rl.region_px / area;
  q.ok = rl.found && c.found && q.anchor_width >= min_anchor_width &&
         q.overlap_frac >= min_overlap_frac && q.region_frac >= min_region_frac;
  return q;
}

// 引导结果:offset_norm = 目标 x - 锚点中心 x(帧宽归一化,右正)。
// 只输出逐帧原始几何量;EMA 平滑、角度判定与强制偏移原因分级在 nav_stage.h
// (单一平滑源架构:判定与显示共用 EMA 目标派生量)。
struct GuideResult {
  bool corridor_ok = false;   // 锁定区域存在(锚点半圆与可行域有交集)
  bool line_ok = false;       // 有目标廊道可画(截断也照实画,提示与画面一致)
  bool truncated = false;     // 廊道被截断(离开锁定区域或撞障碍)或区域过浅
  bool blocked = false;       // 截断由 det 障碍造成
  int picked_row = -1;        // 目标行下标(-1=区域太浅,无目标)
  float angle_deg = 0.f;      // 逐帧原始方向角(右正;决策用 nav_stage 的 EMA 角)
  float offset_norm = 0.f;
  float target_x_norm = 0.f, target_y_norm = 0.f;  // 引导目标点(可行区内)
  float lo_norm = 0.f, hi_norm = 0.f;              // 目标行处带宽/走廊区间
};

constexpr int kRegionClass = 1;  // 锁定区域视图里的"可行"取值(region.h 输出 0/1)

// v_region:锁定区域视图(region.h 输出,1=锁定区域);c 为它的行扫描结果;a 为固定锚点。
// 目标固定 = 锁定区域最深采样行的中线点(不做可达退化):画出来的廊道和判定提示的是同一条。
inline GuideResult nav_guide_select(const PathMaskView& v_region, const std::vector<Det>& dets,
                                    const CorridorResult& c, const AnchorSpec& a,
                                    const NavLineParams& p) {
  GuideResult out;
  if (!c.found || c.rows_n <= 0) return out;
  out.corridor_ok = true;
  const float ax = a.cx, ay = a.cy;

  const int deep = c.rows_n - 1;
  if (ay - c.row_y[deep] < p.min_reach_y) {
    // 区域太浅,没有可用前视目标
    out.truncated = true;
    out.target_x_norm = ax;
    out.target_y_norm = ay;
    return out;
  }

  const NavLineResult rd =
      nav_line_check(v_region, dets, kRegionClass, ax, ay, c.row_cx[deep], c.row_y[deep], p);
  out.picked_row = deep;
  out.line_ok = true;
  out.angle_deg = rd.angle_deg;
  out.offset_norm = c.row_cx[deep] - ax;
  out.target_x_norm = c.row_cx[deep];
  out.target_y_norm = c.row_y[deep];
  out.lo_norm = rd.band_lo;
  out.hi_norm = rd.band_hi;
  if (!rd.ok) {
    out.truncated = true;  // 廊道被截断(离开锁定区域或撞障碍)
    out.blocked = !rd.obstacle_free;
  }
  return out;
}
