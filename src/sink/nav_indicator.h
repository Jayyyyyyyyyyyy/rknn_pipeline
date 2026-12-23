#pragma once
// 导航画面几何元素(原"底部方向指示器"的长方形面板已移除):
//   虚拟连线/廊道:锚点→目标中线 + ±band_half 边线(半透明灰);
//   近端参考点:该采样行的走廊区间线 + 区间中点靶标(原始值,未过稳像/EMA);
//   固定锚点半圆:画面底部中心,锁定可行走区域的依据。
// 状态/触发条件/数值改由 rga_sink 的左上角信息条显示(见 set_nav_info)。
#include <algorithm>
#include <cmath>
#include <utility>

#include "rgba_draw.h"
#include "../nav/nav_types.h"

struct NavIndicator {
  bool show = false;
  NavState state = NavState::Straight;
  float offset = 0.f;      // EMA 目标派生偏移(帧宽归一化,右正;与决策同源,参考点配色用)
  float deadband = 0.03f;
  float strong = 0.05f;
  // 近端走廊参考点原始值(原图归一化,未过稳像):区间线 + 中点靶标
  bool point_valid = false;
  float point_x = 0.f, point_y = 0.f;
  float row_lo = 0.f, row_hi = 0.f;
  // 虚拟连线/廊道(半透明灰):锚点→目标中线 + ±band_half 边线
  bool line_ok = false;
  float anchor_x = 0.5f, anchor_y = 1.f;
  float anchor_radius = 0.f;  // 锚点半圆半径(帧宽归一化;0=不画)
  float band_half = 0.03f;
};

inline void rgba_draw_nav_indicator(const RgbaView& im, const NavIndicator& ni) {
  if (!ni.show || im.w <= 0 || im.h <= 0) return;
  const float S = im.h / 1080.f;
  auto px = [S](float v) { return (int)std::lround(v * S); };

  // 状态配色(参考点/区间线用):停止红 / 直行绿 / 强偏橙红 / 轻偏琥珀
  const bool stop = ni.state == NavState::Stop;
  const bool straight = ni.state == NavState::Straight;
  const float aoff = std::fabs(ni.offset);
  Bgra accent;
  if (stop)
    accent = Bgra{40, 40, 230, 255};  // 红 RGB(230,40,40)
  else if (straight)
    accent = Bgra{70, 210, 70, 255};  // 绿 RGB(70,210,70)
  else if (aoff > ni.strong)
    accent = Bgra{40, 130, 255, 255};  // 橙红 RGB(255,130,40)
  else
    accent = Bgra{0, 190, 255, 255};  // 琥珀 RGB(255,190,0)

  // 虚拟连线/廊道(半透明灰)
  if (ni.line_ok && ni.point_valid) {
    const int ax = std::clamp((int)std::lround(ni.anchor_x * (im.w - 1)), 0, im.w - 1);
    const int ay = std::clamp((int)std::lround(ni.anchor_y * (im.h - 1)), 0, im.h - 1);
    const int tx = std::clamp((int)std::lround(ni.point_x * (im.w - 1)), 0, im.w - 1);
    const int ty = std::clamp((int)std::lround(ni.point_y * (im.h - 1)), 0, im.h - 1);
    const int bw = std::max(1, (int)std::lround(ni.band_half * (im.w - 1)));
    if (ay - ty > 2) {
      rgba_line(im, ax - bw, ay, tx - bw, ty, std::max(1, px(2.f)), premul(Bgra{150, 150, 150, 80}));
      rgba_line(im, ax + bw, ay, tx + bw, ty, std::max(1, px(2.f)), premul(Bgra{150, 150, 150, 80}));
      rgba_line(im, ax, ay, tx, ty, std::max(2, px(5.f)), premul(Bgra{150, 150, 150, 120}));
      rgba_circle(im, tx, ty, std::max(2, px(6.f)), premul(Bgra{150, 150, 150, 110}));
      rgba_circle(im, ax, ay, std::max(2, px(6.f)), premul(Bgra{150, 150, 150, 110}));
    }
  }

  // 近端参考点:该采样行走廊区间线 + 区间中点靶标(原始值,与平滑后的偏移对照)
  if (ni.point_valid) {
    const int xl = std::clamp((int)std::lround(ni.row_lo * (im.w - 1)), 0, im.w - 1);
    const int xr = std::clamp((int)std::lround(ni.row_hi * (im.w - 1)), 0, im.w - 1);
    const int pxx = std::clamp((int)std::lround(ni.point_x * (im.w - 1)), 0, im.w - 1);
    // 最近采样行常贴底边:整体上移半个靶标,保证区间线和圆环完整可见
    const int pyy = std::min(std::clamp((int)std::lround(ni.point_y * (im.h - 1)), 0, im.h - 1),
                             im.h - 1 - px(11.f));
    if (xr > xl) {
      rgba_fill(im, xl, pyy - px(2.f), xr + 1, pyy + px(2.f), Bgra{0, 0, 0, 110});
      rgba_fill(im, xl, pyy - px(1.f), xr + 1, pyy + px(1.f), accent);
      rgba_fill(im, xl - px(1.f), pyy - px(8.f), xl + px(2.f), pyy + px(8.f), accent);
      rgba_fill(im, xr - px(1.f), pyy - px(8.f), xr + px(2.f), pyy + px(8.f), accent);
    }
    rgba_circle(im, pxx, pyy, px(11.f), Bgra{0, 0, 0, 120});
    rgba_circle(im, pxx, pyy, px(8.f), accent);
    rgba_circle(im, pxx, pyy, px(3.f), Bgra{255, 255, 255, 255});
  }

  // 固定锚点半圆(画面底部中心,锁定可行走区域的依据)
  if (ni.anchor_radius > 0.f) {
    const int ax = std::clamp((int)std::lround(ni.anchor_x * (im.w - 1)), 0, im.w - 1);
    const int ay = std::clamp((int)std::lround(ni.anchor_y * (im.h - 1)), 0, im.h - 1);
    const int r = std::max(2, (int)std::lround(ni.anchor_radius * (im.w - 1)));
    rgba_half_disc(im, ax, ay, r, premul(Bgra{150, 150, 150, 40}));
    rgba_half_arc(im, ax, ay, r, std::max(1, px(2.f)), premul(Bgra{150, 150, 150, 120}));
  }
}
