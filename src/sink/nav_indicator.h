#pragma once
// 底部居中导航指示器:箭头按走廊偏移倾斜 = "往这个方向走",刻度游标显示偏移量。
//   箭头:直行时朝上(绿);偏移时朝偏移侧上方倾斜(琥珀=轻偏,橙红=强偏);
//   刻度:绿带 = 直行死区,游标位置 = 当前 EMA 偏移(满量程 ±span 帧宽);
//   停止:红色暂停图标。纯 CPU 画进 overlay BGRA 层,随 RGA 一次 SRC_OVER 混合。
// point_* 有效时另画"近端参考点":该采样行的走廊区间线 + 区间中点靶标(原始值,
// 未过稳像/EMA),用于肉眼核对扫描取点位置。
#include <algorithm>
#include <cmath>
#include <utility>

#include "rgba_draw.h"
#include "../nav/nav_types.h"

struct NavIndicator {
  bool show = false;
  NavState state = NavState::Straight;
  float offset = 0.f;      // EMA 偏移(帧宽归一化,右正)
  float deadband = 0.03f;  // 直行死区(绿带;死区内箭头回正),与 NavConfig 默认一致
  float strong = 0.05f;    // 强偏阈值(颜色分级)
  // 近端走廊参考点原始值(原图归一化,未过稳像):区间线 + 中点靶标
  bool point_valid = false;
  float point_x = 0.f, point_y = 0.f;
  float row_lo = 0.f, row_hi = 0.f;
};

inline void rgba_draw_nav_indicator(const RgbaView& im, const NavIndicator& ni) {
  if (!ni.show || im.w <= 0 || im.h <= 0) return;
  const float S = im.h / 1080.f;
  auto px = [S](float v) { return (int)std::lround(v * S); };
  const int PW = std::min(px(900.f), (int)(im.w * 0.55f));
  const int PH = px(150.f);
  if (PW < px(420.f) || PH < px(70.f)) return;  // 分辨率过小不出图
  const int x0 = (im.w - PW) / 2;
  const int y0 = im.h - px(40.f) - PH;
  if (y0 < 0) return;
  const int cx = x0 + PW / 2;

  // 底板 + 细边框
  rgba_fill(im, x0, y0, x0 + PW, y0 + PH, Bgra{18, 18, 18, 150});
  rgba_rect(im, x0, y0, x0 + PW, y0 + PH, std::max(1, px(2.f)), Bgra{200, 200, 200, 60});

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

  // 刻度带:基线 + 中心刻度 + 直行死区绿带
  constexpr float kSpan = 0.15f;  // 满量程:±15% 帧宽
  const int bar_y = y0 + PH - px(26.f);
  const int half = PW / 2 - px(56.f);
  auto x_of = [&](float off) {
    const float t = std::clamp(off / kSpan, -1.f, 1.f);
    return cx + (int)std::lround(t * half);
  };
  const int zone = (int)std::lround(std::clamp(ni.deadband, 0.f, kSpan) / kSpan * half);
  rgba_fill(im, cx - zone, bar_y - px(5.f), cx + zone + 1, bar_y + px(5.f),
            Bgra{60, 180, 60, 110});
  rgba_fill(im, x0 + px(40.f), bar_y - px(1.f), x0 + PW - px(40.f), bar_y + px(2.f),
            Bgra{200, 200, 200, 110});
  rgba_fill(im, cx - px(1.f), bar_y - px(10.f), cx + px(2.f), bar_y + px(12.f),
            Bgra{230, 230, 230, 200});

  if (stop) {
    // 暂停图标:红圆 + 两条白竖杠
    const int cy = y0 + PH / 2 - px(4.f);
    rgba_circle(im, cx, cy, px(34.f), accent);
    rgba_fill(im, cx - px(14.f), cy - px(18.f), cx - px(4.f), cy + px(18.f),
              Bgra{255, 255, 255, 255});
    rgba_fill(im, cx + px(4.f), cy - px(18.f), cx + px(14.f), cy + px(18.f),
              Bgra{255, 255, 255, 255});
  } else {
    // 大箭头:死区内回正朝上;偏移时朝偏移侧倾斜(±32°),指向应走的方向
    float t = 0.f;
    if (!straight) t = std::clamp(ni.offset / kSpan, -1.f, 1.f);
    const float th = t * 0.55f;
    const float s = std::sin(th), c = std::cos(th);
    auto rot = [&](float x, float y) {
      return std::pair<float, float>(x * c - y * s, x * s + y * c);
    };
    const float L = px(60.f), wing_w = px(30.f), wing_h = px(40.f);
    const int ax = cx, ay = y0 + PH / 2 - px(2.f);
    const auto u = rot(0.f, -L);
    const int tx = ax + (int)std::lround(u.first), ty = ay + (int)std::lround(u.second);
    const auto w1 = rot(-wing_w, wing_h), w2 = rot(wing_w, wing_h);
    const int thick = std::max(2, px(9.f));
    rgba_line(im, ax, ay, tx, ty, thick, accent);
    rgba_line(im, tx, ty, tx + (int)std::lround(w1.first), ty + (int)std::lround(w1.second),
              thick, accent);
    rgba_line(im, tx, ty, tx + (int)std::lround(w2.first), ty + (int)std::lround(w2.second),
              thick, accent);
  }

  // 游标:当前偏移位置(直行时贴中心);外圈状态色 + 白芯
  const int kx = x_of(straight ? 0.f : ni.offset);
  const int kr = px(10.f);
  rgba_circle(im, kx, bar_y + px(1.f), kr, accent);
  rgba_circle(im, kx, bar_y + px(1.f), std::max(1, kr - px(3.f)), Bgra{240, 240, 240, 230});

  // 近端参考点:该采样行走廊区间线 + 区间中点靶标(原始值,与平滑后的指示器对照)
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
}
