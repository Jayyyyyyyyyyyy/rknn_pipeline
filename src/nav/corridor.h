#pragma once
// 走廊提取:seg 类别图按行取可行走连续段,输出锚点行/数据地平线/存在性。
// 行带按原图归一化 y 取样(底部=1.0),与相机/模型分辨率无关;
// 扫描限制在 letterbox 内容区内 —— padding 是模型输入填充值,argmax 出的类别无意义。
// 每行只取"脚下连通域"所在的那一段可行类像素:自底行向远行逐行吸附(优先重叠、
// 否则缝隙 ≤ max_gap 的最近段),避免绿化带对面的零散路面把区间拉偏。
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "yolo26_post.h"  // Letterbox

// 由帧尺寸与 mask 尺寸构造 letterbox(与 rga_sink::mask_letterbox / RgaLetterbox::init 同式)
inline Letterbox nav_mask_letterbox(int fw, int fh, int dw, int dh) {
  Letterbox lb;
  if (fw <= 0 || fh <= 0 || dw <= 0 || dh <= 0) return lb;
  const float sc = std::min((float)dw / fw, (float)dh / fh);
  const int nw = std::max(2, (int)std::lround(fw * sc) & ~1);
  const int nh = std::max(2, (int)std::lround(fh * sc) & ~1);
  lb.sx = (float)nw / fw;
  lb.sy = (float)nh / fh;
  lb.pad_x = ((dw - nw) / 2) & ~1;
  lb.pad_y = ((dh - nh) / 2) & ~1;
  lb.src_w = fw;
  lb.src_h = fh;
  lb.dst_w = dw;
  lb.dst_h = dh;
  return lb;
}

struct PathMaskView {
  const uint8_t* mask = nullptr;  // 类别图,紧凑 w*h,值 = 类 id
  int w = 0, h = 0;
  Letterbox lb{};  // 原图 -> mask 坐标;缺省(sx<=0)按同尺寸直取
};

// letterbox 内容区(mask 坐标)与原图缩放系数;扫描一律限制在内容区内
struct PathMaskBounds {
  float sx = 1.f, sy = 1.f;
  int src_w = 0, src_h = 0;
  int cx0 = 0, cx1 = -1, cy0 = 0, cy1 = -1;
  bool ok() const { return cx1 >= cx0 && cy1 >= cy0 && src_w > 0 && src_h > 0; }
};

inline PathMaskBounds nav_mask_bounds(const PathMaskView& v) {
  PathMaskBounds b;
  b.sx = v.lb.sx > 0.f ? v.lb.sx : 1.f;
  b.sy = v.lb.sy > 0.f ? v.lb.sy : 1.f;
  b.src_w = v.lb.src_w > 0 ? v.lb.src_w : v.w;
  b.src_h = v.lb.src_h > 0 ? v.lb.src_h : v.h;
  b.cx0 = std::max(0, v.lb.pad_x);
  b.cx1 = std::min(v.w - 1, v.lb.pad_x + (int)std::lround(b.src_w * b.sx) - 1);
  b.cy0 = std::max(0, v.lb.pad_y);
  b.cy1 = std::min(v.h - 1, v.lb.pad_y + (int)std::lround(b.src_h * b.sy) - 1);
  return b;
}

// 行内可行类连续段选择:与上一条带区间(prev)重叠最多者优先;无重叠时取缝隙
// 最小的段,缝隙 > max_gap 视为断开。prev 无效时取中心离 ref_x 最近的段作种子。
// ref_x/prev 均为 mask 像素坐标。
inline bool nav_pick_row_run(const uint8_t* row, int cx0, int cx1, uint8_t cls, float ref_x,
                             int prev_lo, int prev_hi, int max_gap, int* out_lo, int* out_hi) {
  bool have = false;
  int best_lo = -1, best_hi = -1, best_score = 0;
  for (int x = cx0; x <= cx1;) {
    if (row[x] != cls) {
      ++x;
      continue;
    }
    const int lo = x;
    while (x + 1 <= cx1 && row[x + 1] == cls) ++x;
    const int hi = x++;
    int score;
    if (prev_lo >= 0) {
      const int ov = std::min(hi, prev_hi) - std::max(lo, prev_lo);
      // 无重叠时缝隙取 max:min 会算出负值,反而压过重叠段(吸附跳到对侧零散路面)
      score = ov >= 0 ? -ov : std::max(lo - prev_hi, prev_lo - hi);
    } else {
      score = (int)std::lround(std::fabs((lo + hi) * 0.5f - ref_x));
    }
    if (!have || score < best_score) {
      have = true;
      best_score = score;
      best_lo = lo;
      best_hi = hi;
    }
  }
  if (!have) return false;
  if (prev_lo >= 0 && best_score > max_gap) return false;
  *out_lo = best_lo;
  *out_hi = best_hi;
  return true;
}

// 逐行吸附时允许的最大横向缝隙(mask 像素):内容宽的 8%,至少 3px
inline int nav_run_max_gap(const PathMaskBounds& b) {
  return std::max(3, (int)std::lround(0.08f * (b.cx1 - b.cx0 + 1)));
}

// 任意归一化 y 处的走廊水平区间(原图归一化 x);障碍底边行被障碍自身像素
// 遮挡(该行扫不到道路类)时向上探相邻行,最多 kProbeRows 行。
// ref_x_norm 为种子参考点(一般取近端行走中心线),仅首行使用,之后按连通段吸附
struct PathRowSpan {
  bool found = false;
  float lo_norm = 0.f, hi_norm = 0.f;
  float center_norm() const { return (lo_norm + hi_norm) * 0.5f; }
  float width_norm() const { return hi_norm - lo_norm; }
};

inline PathRowSpan nav_row_span(const PathMaskView& v, int path_class, float y_norm,
                                float ref_x_norm = 0.5f) {
  PathRowSpan out;
  if (!v.mask || v.w <= 0 || v.h <= 0) return out;
  const PathMaskBounds b = nav_mask_bounds(v);
  if (!b.ok()) return out;
  constexpr int kProbeRows = 8;
  const uint8_t cls = (uint8_t)std::clamp(path_class, 0, 255);
  const float ref_x = std::clamp(ref_x_norm, 0.f, 1.f) * b.src_w * b.sx + v.lb.pad_x;
  const int my0 = std::clamp(
      (int)std::lround(std::clamp(y_norm, 0.f, 1.f) * b.src_h * b.sy + v.lb.pad_y), b.cy0, b.cy1);
  const int max_gap = nav_run_max_gap(b);
  int prev_lo = -1, prev_hi = -1;
  for (int d = 0; d <= kProbeRows; ++d) {
    const int my = my0 - d;
    if (my < b.cy0) break;
    const uint8_t* row = v.mask + (size_t)my * v.w;
    int lo = -1, hi = -1;
    if (!nav_pick_row_run(row, b.cx0, b.cx1, cls, ref_x, prev_lo, prev_hi, max_gap, &lo, &hi))
      continue;
    prev_lo = lo;
    prev_hi = hi;
    out.found = true;
    out.lo_norm = ((lo - v.lb.pad_x) / b.sx) / b.src_w;
    out.hi_norm = ((hi - v.lb.pad_x) / b.sx) / b.src_w;
    return out;
  }
  return out;
}

// 走廊扫描结果:锚点 = 最近有效行(走廊存在性基准/连通种子),far_y = 数据地平线。
// row_* 为全部有效采样行的中线点列(近→远),guide 的目标点候选就取自这里。
struct CorridorResult {
  static constexpr int kMaxSamples = 10;
  bool found = false;
  int rows_valid = 0;
  int anchor_idx = -1;             // 锚点采样行索引(0 = 最近)
  float anchor_x = 0.f;            // 锚点行走廊区间中点(原图归一化 x)
  float anchor_lo = 0.f, anchor_hi = 0.f;
  float anchor_y = 0.f;            // 锚点行 y(原图归一化)
  float far_y = 1.1f;              // 最远有效数据行 y(>1 = 无数据);目标行不越过它
  int rows_n = 0;                  // 有效中线点数(≤ kMaxSamples,近→远)
  int anchor_pos = -1;             // 锚点在 row_* 中的下标
  float row_y[kMaxSamples] = {};   // 各有效行 y(原图归一化)
  float row_cx[kMaxSamples] = {};  // 各行区间中点 x(原图归一化)
};

inline CorridorResult nav_corridor_scan(const PathMaskView& v, int path_class, float row_top,
                                        float row_bottom, int check_rows, int check_min) {
  CorridorResult out;
  if (!v.mask || v.w <= 0 || v.h <= 0) return out;

  const PathMaskBounds b = nav_mask_bounds(v);
  if (!b.ok()) return out;

  const uint8_t cls = (uint8_t)std::clamp(path_class, 0, 255);
  const float ref_x = (b.cx0 + b.cx1) * 0.5f;
  const int max_gap = nav_run_max_gap(b);
  constexpr int kSamples = CorridorResult::kMaxSamples;
  int prev_lo = -1, prev_hi = -1;
  int lo[kSamples], hi[kSamples];
  float yn[kSamples];
  bool ok[kSamples] = {};
  for (int i = 0; i < kSamples; ++i) {
    const float t = (float)i / (kSamples - 1);
    yn[i] = std::clamp(row_bottom + (row_top - row_bottom) * t, 0.f, 1.f);
    const int my = std::clamp((int)std::lround(yn[i] * b.src_h * b.sy + v.lb.pad_y), b.cy0, b.cy1);
    const uint8_t* row = v.mask + (size_t)my * v.w;
    int a = -1, bb = -1;
    if (!nav_pick_row_run(row, b.cx0, b.cx1, cls, ref_x, prev_lo, prev_hi, max_gap, &a, &bb))
      continue;
    ok[i] = true;
    lo[i] = a;
    hi[i] = bb;
    prev_lo = a;
    prev_hi = bb;
  }

  // 走廊存在判定:最近 check_rows 行 k-of-n
  const int nchk = std::clamp(check_rows, 1, kSamples);
  int valid_cnt = 0, near = -1, total_valid = 0;
  for (int i = 0; i < kSamples; ++i)
    if (ok[i]) {
      ++total_valid;
      if (yn[i] < out.far_y) out.far_y = yn[i];
    }
  for (int i = 0; i < nchk; ++i)
    if (ok[i]) {
      ++valid_cnt;
      if (near < 0) near = i;
    }
  out.rows_valid = total_valid;
  if (valid_cnt < std::clamp(check_min, 1, nchk) || near < 0) return out;

  auto x_norm = [&](int mx) { return ((mx - v.lb.pad_x) / b.sx) / (float)b.src_w; };
  out.found = true;
  out.anchor_idx = near;
  out.anchor_y = yn[near];
  out.anchor_lo = x_norm(lo[near]);
  out.anchor_hi = x_norm(hi[near]);
  out.anchor_x = (out.anchor_lo + out.anchor_hi) * 0.5f;
  for (int i = 0; i < kSamples; ++i)
    if (ok[i]) {
      out.row_y[out.rows_n] = yn[i];
      out.row_cx[out.rows_n] = x_norm((lo[i] + hi[i]) / 2);
      if (i == near) out.anchor_pos = out.rows_n;
      ++out.rows_n;
    }
  return out;
}
