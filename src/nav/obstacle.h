#pragma once
// 障碍融合:det 框(原图坐标)+ seg 走廊类别图 -> NavObstacle(侧向/占道比/深度距离)。
// 用未擦除 det 框的原始类别图:障碍占住的地面必须在走廊宽里,否则 block_ratio 虚低。
//
// 侧向:bbox 中心 vs 障碍底边行处走廊中心(以锚点行中心为种子,向上逐行吸附)。
// block_ratio:障碍底边行处 bbox 与走廊区间的交叠宽 / 走廊宽 —— 占道比是
// "挡路"的判据,不是障碍中心;排序按距离由近到远(未知距离排最后)。
#include <algorithm>
#include <vector>

#include "corridor.h"
#include "nav_types.h"
#include "yolo26_post.h"  // Det / Letterbox

// 返回写入 out 的障碍数(<= max_out),按距离由近到远。
// 只保留与走廊有交叠或位于正前方的障碍;pose 关键点框(nk>0)跳过。
inline int nav_fuse_obstacles(const PathMaskView& v, int path_class,
                              const std::vector<Det>& dets, const CorridorResult& c,
                              float side_thresh, NavObstacle* out, int max_out,
                              float stop_block = 0.5f) {
  if (!out || max_out <= 0) return 0;
  const PathMaskBounds b = nav_mask_bounds(v);
  if (!b.ok()) return 0;
  const int src_w = b.src_w, src_h = b.src_h;
  // 障碍是否挡路,以"我脚下的走廊"为基准:种子用锚点行走廊中心,而不是障碍中心
  // (否则停在另一片可行区上的障碍会吸附到它自己那片,block_ratio 虚高)
  const float ref_c = c.found ? c.anchor_x : 0.5f;

  NavObstacle cand[16];
  int n = 0;
  for (const Det& d : dets) {
    if (d.nk > 0 || d.x2 <= d.x1 || d.y2 <= d.y1) continue;
    const float x1 = std::clamp(d.x1 / src_w, 0.f, 1.f);
    const float x2 = std::clamp(d.x2 / src_w, 0.f, 1.f);
    const float yb = std::clamp(d.y2 / src_h, 0.f, 1.f);
    const float cx = (x1 + x2) * 0.5f;

    const PathRowSpan span = nav_row_span(v, path_class, yb, ref_c);
    const float corr_c = span.found ? span.center_norm() : ref_c;
    float block = 0.f;
    if (span.found) {
      const float w = span.width_norm();
      const float inter = std::min(x2, span.hi_norm) - std::max(x1, span.lo_norm);
      if (w > 1e-6f && inter > 0.f) block = std::min(1.f, inter / w);
    }
    const float off = cx - corr_c;
    NavObstacle o;
    o.side =
        off < -side_thresh ? NavSide::Left : (off > side_thresh ? NavSide::Right : NavSide::Center);
    o.dist_m = d.dist;
    o.block_ratio = block;
    o.cx_norm = cx;
    o.cls = d.cls;
    // 贴边且不与走廊交叠的忽略(不挡路,不占决策名额)
    if (block <= 0.f && o.side != NavSide::Center) continue;
    if (n < 16) cand[n++] = o;
  }

  // 槽位超过 max_out 时按危险度保留:未知距离(尤其中心/高占道)优先,
  // 避免 4 个近距槽被远处已知框占满而丢掉 fail-closed 的未知阻挡框;
  // 选出的集合仍按距离由近到远输出(未知距离排最后,保持既有语义)。
  if (n > max_out) {
    auto hazard = [&](const NavObstacle& o) {
      const bool block = o.side == NavSide::Center ||
                         (stop_block > 0.f && o.block_ratio >= stop_block);
      return (block ? 2 : 0) + (o.dist_m < 0.f ? 1 : 0);
    };
    std::sort(cand, cand + n, [&](const NavObstacle& a, const NavObstacle& b) {
      const int ha = hazard(a), hb = hazard(b);
      if (ha != hb) return ha > hb;
      const float da = a.dist_m >= 0.f ? a.dist_m : 1e9f;
      const float db = b.dist_m >= 0.f ? b.dist_m : 1e9f;
      return da < db;
    });
    n = max_out;
  }
  std::sort(cand, cand + n, [](const NavObstacle& a, const NavObstacle& b) {
    const float da = a.dist_m >= 0.f ? a.dist_m : 1e9f;
    const float db = b.dist_m >= 0.f ? b.dist_m : 1e9f;
    return da < db;
  });
  const int cnt = std::min(n, max_out);
  for (int i = 0; i < cnt; ++i) out[i] = cand[i];
  return cnt;
}
