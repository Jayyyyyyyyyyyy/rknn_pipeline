#pragma once
// 障碍融合:det 框(原图坐标)+ seg 走廊类别图 -> NavObstacle(侧向/占道比/深度距离)。
// 纯头文件(只依赖 Det/Letterbox/path_scan),x86 免链接单测,depth_agg.h 同思路。
//
// 语义移植自 yolo_deploy/nav v4:
//   - 侧向:bbox 中心 vs 障碍底边行(我脚下走廊)的中心,|偏移| ≤ 帧宽×side_thresh 算正前方
//   - block_ratio:障碍底边行处 bbox 与走廊区间的交叠宽 / 走廊宽;
//     仅记录用于日志/调试(STOP 只看正前方,侧向障碍用偏移播报绕行)
// 与旧实现的差异:距离用 depth 模型米制(Det::dist),排序按距离而非 bbox 底边 y;
// 旧版"bbox 内 8x8 网格道路像素占比"过滤不再需要 —— 交叠/正前方判定已覆盖。
#include <algorithm>
#include <vector>

#include "nav_types.h"
#include "path_scan.h"
#include "yolo26_post.h"  // Det / Letterbox

// 返回写入 out 的障碍数(<= max_out),按距离由近到远(未知距离排最后)。
// 只保留与走廊有交叠或位于正前方的障碍;pose 关键点框(nk>0)跳过。
inline int nav_fuse_obstacles(const PathMaskView& v, int path_class,
                              const std::vector<Det>& dets, const PathScanResult& scan,
                              float side_thresh, NavObstacle* out, int max_out) {
  if (!out || max_out <= 0) return 0;
  const int src_w = v.lb.src_w > 0 ? v.lb.src_w : v.w;
  const int src_h = v.lb.src_h > 0 ? v.lb.src_h : v.h;
  if (src_w <= 0 || src_h <= 0) return 0;
  // 障碍是否挡路,以"我脚下的走廊"为基准:种子用近端行走中心线,而不是障碍中心
  // (否则停在另一片可行区上的障碍会吸附到它自己那片,block_ratio 虚高)
  const float ref_c = scan.corridor_found ? scan.center_norm : 0.5f;
  const float fallback_c = scan.corridor_found ? 0.5f + scan.offset_norm : 0.5f;

  NavObstacle cand[16];
  int n = 0;
  for (const Det& d : dets) {
    if (d.nk > 0 || d.x2 <= d.x1 || d.y2 <= d.y1) continue;
    const float x1 = std::clamp(d.x1 / src_w, 0.f, 1.f);
    const float x2 = std::clamp(d.x2 / src_w, 0.f, 1.f);
    const float yb = std::clamp(d.y2 / src_h, 0.f, 1.f);
    const float cx = (x1 + x2) * 0.5f;

    const PathRowSpan span = nav_row_span(v, path_class, yb, ref_c);
    const float corr_c = span.found ? span.center_norm() : fallback_c;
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

  std::sort(cand, cand + n, [](const NavObstacle& a, const NavObstacle& b) {
    const float da = a.dist_m >= 0.f ? a.dist_m : 1e9f;
    const float db = b.dist_m >= 0.f ? b.dist_m : 1e9f;
    return da < db;
  });
  const int cnt = std::min(n, max_out);
  for (int i = 0; i < cnt; ++i) out[i] = cand[i];
  return cnt;
}
