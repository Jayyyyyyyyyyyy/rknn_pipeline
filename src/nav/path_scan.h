#pragma once
// 盲道走廊扫描:在 seg 类别图上按行取走廊区间,输出近端中心线偏移/宽度。
// 行带按原图归一化 y 取样(底部=1.0),与相机分辨率/模型分辨率无关;
// 扫描限制在 letterbox 内容区内 —— padding 是模型输入填充值,argmax 出的类别无意义。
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

struct PathScanResult {
  bool corridor_found = false;
  int rows_valid = 0;
  float offset_norm = 0.f;  // 近端中心线相对画面中心(帧宽归一化,右正)
  float width_norm = 0.f;   // 近端走廊宽(帧宽归一化)
  int near_row = -1;        // 参与 offset 的采样行索引(0 = 最近)
};

inline PathScanResult nav_scan_path(const PathMaskView& v, int path_class, float row_top,
                                    float row_bottom, int check_rows, int check_min) {
  constexpr int kSamples = 10;
  PathScanResult out;
  if (!v.mask || v.w <= 0 || v.h <= 0) return out;

  const float sx = v.lb.sx > 0.f ? v.lb.sx : 1.f;
  const float sy = v.lb.sy > 0.f ? v.lb.sy : 1.f;
  const int src_w = v.lb.src_w > 0 ? v.lb.src_w : v.w;
  const int src_h = v.lb.src_h > 0 ? v.lb.src_h : v.h;
  // 内容区(排除 letterbox padding)
  const int cx0 = std::max(0, v.lb.pad_x);
  const int cx1 = std::min(v.w - 1, v.lb.pad_x + (int)std::lround(src_w * sx) - 1);
  const int cy0 = std::max(0, v.lb.pad_y);
  const int cy1 = std::min(v.h - 1, v.lb.pad_y + (int)std::lround(src_h * sy) - 1);
  if (cx1 <= cx0 || cy1 <= cy0) return out;

  const uint8_t cls = (uint8_t)std::clamp(path_class, 0, 255);
  int lo[kSamples], hi[kSamples];
  bool ok[kSamples] = {};
  for (int i = 0; i < kSamples; ++i) {
    const float t = (float)i / (kSamples - 1);
    const float yn = std::clamp(row_bottom + (row_top - row_bottom) * t, 0.f, 1.f);
    const int my = std::clamp((int)std::lround(yn * src_h * sy + v.lb.pad_y), cy0, cy1);
    const uint8_t* row = v.mask + (size_t)my * v.w;
    int a = -1, b = -1;
    for (int x = cx0; x <= cx1; ++x)
      if (row[x] == cls) {
        if (a < 0) a = x;
        b = x;
      }
    if (a >= 0) {
      ok[i] = true;
      lo[i] = a;
      hi[i] = b;
    }
  }

  const int nchk = std::clamp(check_rows, 1, kSamples);
  int valid_cnt = 0, near = -1, total_valid = 0;
  for (int i = 0; i < kSamples; ++i)
    if (ok[i]) ++total_valid;
  for (int i = 0; i < nchk; ++i)
    if (ok[i]) {
      ++valid_cnt;
      if (near < 0) near = i;
    }
  out.rows_valid = total_valid;
  if (valid_cnt < std::clamp(check_min, 1, nchk) || near < 0) return out;

  const float cx_src = ((lo[near] + hi[near]) * 0.5f - v.lb.pad_x) / sx;  // 原图像素
  out.offset_norm = cx_src / (float)src_w - 0.5f;
  out.width_norm = (hi[near] - lo[near] + 1) / sx / (float)src_w;
  out.corridor_found = true;
  out.near_row = near;
  return out;
}
