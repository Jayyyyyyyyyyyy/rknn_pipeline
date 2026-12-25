// nav 单测:走廊扫描(letterbox/k-of-n/连通域吸附/中线点列) + det 框擦除
// + 固定锚点区域锁定/连线校验/区域最深点引导 + 障碍融合(侧向/占道比) + 决策状态机
// (双阈值/滞回/stop_block/stop_hold/双档强制偏移计时/节流) + LK 光流/导航指示器。
// 全部 header-only(nav_types/corridor/guide/obstacle/decision),x86 免链接直接跑。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "corridor.h"
#include "decision.h"
#include "flow_lk.h"
#include "guide.h"
#include "nav_indicator.h"
#include "nav_types.h"
#include "obstacle.h"
#include "region.h"
#include "seg_quality.h"
#include "target_ema.h"

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static bool near(float a, float b, float eps = 2e-3f) { return std::fabs(a - b) <= eps; }

static void fill_rect(std::vector<uint8_t>& m, int w, int x1, int y1, int x2, int y2, uint8_t v) {
  for (int y = y1; y <= y2; ++y)
    for (int x = x1; x <= x2; ++x) m[(size_t)y * w + x] = v;
}

static PathMaskView id_view(std::vector<uint8_t>& m, int w, int h) {
  PathMaskView v;
  v.mask = m.data();
  v.w = w;
  v.h = h;
  v.lb.sx = 1.f;
  v.lb.sy = 1.f;
  v.lb.src_w = w;
  v.lb.src_h = h;
  v.lb.dst_w = w;
  v.lb.dst_h = h;
  return v;
}

static Det mk_det(float x1, float y1, float x2, float y2, float dist, int cls) {
  Det d{};
  d.x1 = x1;
  d.y1 = y1;
  d.x2 = x2;
  d.y2 = y2;
  d.score = 0.9f;
  d.cls = cls;
  d.dist = dist;
  return d;
}

// ── 1) 走廊扫描:居中/左偏/宽度/k-of-n/连通域吸附(identity letterbox) ──
static void test_corridor_scan() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 80, 100, 120, 199, 1);  // 类 1 = 道路(测试非 0 类别)
  auto v = id_view(m, 200, 200);
  auto r = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(r.found);
  CHECK(r.rows_valid == 10);
  CHECK(near(r.anchor_x, 0.5f));
  CHECK(near(r.anchor_lo, 0.4f));
  CHECK(near(r.anchor_hi, 0.6f));
  CHECK(near(r.anchor_y, 1.f));
  CHECK(near(r.far_y, 0.5f));  // 最远有效行 = 采样带顶
  // 中线点列(近→远):全 10 行有效,锚点 = 首点,最远行 y=0.5
  CHECK(r.rows_n == 10);
  CHECK(r.anchor_pos == 0);
  CHECK(near(r.row_y[0], 1.f) && near(r.row_cx[0], 0.5f));
  CHECK(near(r.row_y[9], 0.5f, 3e-3f) && near(r.row_cx[9], 0.5f));

  std::vector<uint8_t> ml(200 * 200, 2);
  fill_rect(ml, 200, 40, 100, 80, 199, 1);
  auto vl = id_view(ml, 200, 200);
  auto rl = nav_corridor_scan(vl, 1, 0.5f, 1.0f, 3, 2);
  CHECK(rl.found);
  CHECK(near(rl.anchor_x, 0.3f));  // 中心 60 -> 60/200

  // 用错类别扫描 -> 找不到
  auto r0 = nav_corridor_scan(v, 0, 0.5f, 1.0f, 3, 2);
  CHECK(!r0.found);
}

// ── 2) letterbox:1920x1080 -> 640x640,内容区 rows 140..499,锚点按原图归一化 ──
static void test_corridor_letterbox() {
  auto lb = nav_mask_letterbox(1920, 1080, 640, 640);
  CHECK(near(lb.sx, 1.f / 3.f, 1e-4f));
  CHECK(near(lb.sy, 1.f / 3.f, 1e-4f));
  CHECK(lb.pad_x == 0 && lb.pad_y == 140);
  std::vector<uint8_t> m(640 * 640, 0);
  fill_rect(m, 640, 250, 300, 390, 499, 1);  // 内容区内的道路
  PathMaskView v;
  v.mask = m.data();
  v.w = v.h = 640;
  v.lb = lb;
  auto r = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(r.found);
  CHECK(near(r.anchor_x, 0.5f));  // 中心 320 -> 原图 960 = 画面中心
  CHECK(near(r.anchor_lo, 750.f / 1920.f, 2e-4f));   // (250-0)*3/1920
  CHECK(near(r.anchor_hi, 1170.f / 1920.f, 2e-4f));  // (390)*3/1920

  // 只在 padding 里画道路 -> 内容区扫描应忽略
  std::vector<uint8_t> mp(640 * 640, 0);
  fill_rect(mp, 640, 0, 0, 639, 139, 1);  // 顶部 padding 带
  PathMaskView vp;
  vp.mask = mp.data();
  vp.w = vp.h = 640;
  vp.lb = lb;
  auto rp = nav_corridor_scan(vp, 1, 0.5f, 1.0f, 3, 2);
  CHECK(!rp.found);
}

// ── 3) k-of-n:单行(最底部)缺失不判丢失;两行缺失判丢失 ──
static void test_corridor_kofn() {
  std::vector<uint8_t> a(200 * 200, 0);
  fill_rect(a, 200, 80, 0, 120, 190, 1);  // 有效行止于 190:采样行 199 无效,188/177 有效
  auto va = id_view(a, 200, 200);
  auto ra = nav_corridor_scan(va, 1, 0.5f, 1.0f, 3, 2);
  CHECK(ra.found);
  CHECK(ra.rows_valid >= 2);
  CHECK(ra.anchor_idx == 1);  // 最近有效行是 i=1(row 188)
  CHECK(near(ra.anchor_y, 17.f / 18.f, 3e-3f));  // 1.0 - 0.5/9
  CHECK(ra.rows_n == 9);      // 采样行 199 无效,其余 9 行有效
  CHECK(ra.anchor_pos == 0);  // 锚点是第一个有效行
  CHECK(near(ra.row_y[0], 17.f / 18.f, 3e-3f));

  std::vector<uint8_t> b(200 * 200, 0);
  fill_rect(b, 200, 80, 0, 120, 180, 1);  // 采样行 199/188 无效,177 有效 -> k-of-n 失败
  auto vb = id_view(b, 200, 200);
  auto rb = nav_corridor_scan(vb, 1, 0.5f, 1.0f, 3, 2);
  CHECK(!rb.found);
}

// ── 3b) 连通域吸附:绿化带对面的零散路面不参与锚点/区间 ──
static void test_corridor_connected_region() {
  std::vector<uint8_t> m(200 * 200, 0);
  fill_rect(m, 200, 80, 0, 120, 199, 1);  // 脚下主走廊(中心 100)
  fill_rect(m, 200, 10, 0, 30, 199, 1);   // 远处另一块可行区,与主走廊断开
  auto v = id_view(m, 200, 200);
  auto r = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(r.found);
  CHECK(r.rows_valid == 10);  // 每行都能吸到主走廊
  CHECK(near(r.anchor_x, 0.5f));
  CHECK(near(r.anchor_lo, 0.4f) && near(r.anchor_hi, 0.6f));

  // 底行多段时按画面中心选种子:取"脚下"那块
  std::vector<uint8_t> ms(200 * 200, 0);
  fill_rect(ms, 200, 20, 0, 50, 199, 1);    // 左远块(中心 35)
  fill_rect(ms, 200, 120, 0, 160, 199, 1);  // 脚下块(中心 140)
  auto vs = id_view(ms, 200, 200);
  auto rs = nav_corridor_scan(vs, 1, 0.5f, 1.0f, 3, 2);
  CHECK(rs.found);
  CHECK(near(rs.anchor_x, 0.7f));
  CHECK(near(rs.anchor_lo, 0.6f) && near(rs.anchor_hi, 0.8f));
}

// ── 4) det 框擦除:框内填非可行类,框外不变;无有效 det 时零拷贝 ──
static void test_erase_det_boxes() {
  std::vector<uint8_t> m(200 * 200, 1);
  auto v = id_view(m, 200, 200);
  std::vector<Det> dets;
  dets.push_back(mk_det(80, 150, 120, 195, 1.2f, 1));
  Det pose = mk_det(20, 20, 40, 40, 1.0f, 6);
  pose.nk = 1;  // pose 关键点框不擦
  dets.push_back(pose);

  std::vector<uint8_t> buf;
  const uint8_t* out = nav_erase_det_boxes(v, dets, 255, &buf);
  CHECK(out != v.mask);  // 有有效 det -> 拷贝
  CHECK(buf.size() == 200 * 200);
  CHECK(out[196 * 200 + 100] == 255);   // 框内被擦
  CHECK(out[196 * 200 + 78] == 255);    // 左外扩 2px 内沿
  CHECK(out[196 * 200 + 122] == 255);   // 右外扩 2px 内沿
  CHECK(out[196 * 200 + 77] == 1);      // 外扩外保持不变
  CHECK(out[196 * 200 + 123] == 1);
  CHECK(out[148 * 200 + 100] == 255);   // 上外扩 2px 内沿
  CHECK(out[147 * 200 + 100] == 1);     // 上外扩外
  CHECK(out[198 * 200 + 100] == 1);     // 下外扩外
  CHECK(out[40 * 200 + 30] == 1);       // pose 框不擦

  // 无有效 det -> 零拷贝返回原指针
  std::vector<Det> none;
  CHECK(nav_erase_det_boxes(v, none, 255, &buf) == v.mask);
  std::vector<Det> pose_only;
  pose_only.push_back(pose);
  CHECK(nav_erase_det_boxes(v, pose_only, 255, &buf) == v.mask);
}

// ── 5) 连线校验:直行带内通过;带外目标失败;障碍截断 ──
static void test_line_check() {
  NavLineParams p;
  p.band_half = 0.03f;
  p.stride_rows = 2;
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 80, 100, 120, 199, 1);  // 走廊 x=80..120
  auto v = id_view(m, 200, 200);

  // 竖直连线(锚点 (0.5,1.0) -> 目标 (0.5,0.6)):全在带内
  auto r = nav_line_check(v, {}, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
  CHECK(r.ok && r.connected && r.obstacle_free);
  CHECK(near(r.angle_deg, 0.f));
  CHECK(r.rows_total > 0 && r.rows_fail == 0);
  CHECK(r.margin_min >= 0.03f);

  // 目标在带外(走廊右缘 0.6):连线点越出走廊 -> 不连通
  auto r2 = nav_line_check(v, {}, 1, 0.5f, 1.0f, 0.7f, 0.6f, p);
  CHECK(!r2.ok && !r2.connected);
  CHECK(r2.angle_deg > 10.f);

  // 障碍 bbox 穿过连线 -> obstacle_free=false,block_cls 记录
  std::vector<Det> dets;
  dets.push_back(mk_det(90, 140, 110, 180, 2.0f, 3));
  auto r3 = nav_line_check(v, dets, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
  CHECK(!r3.ok && r3.connected && !r3.obstacle_free);
  CHECK(r3.block_cls == 3);

  // 障碍在连线侧方不截断
  std::vector<Det> side;
  side.push_back(mk_det(130, 140, 150, 180, 2.0f, 3));
  auto r4 = nav_line_check(v, side, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
  CHECK(r4.ok);

  // 窄行(带宽放不下)不再判截断:只要求连线中心落在区域内
  {
    std::vector<uint8_t> m2(200 * 200, 2);
    fill_rect(m2, 200, 80, 150, 120, 199, 1);  // 近端宽
    fill_rect(m2, 200, 99, 100, 101, 149, 1);  // 远端只有 2px
    auto v2 = id_view(m2, 200, 200);
    auto rn = nav_line_check(v2, {}, 1, 0.5f, 1.0f, 0.5f, 0.5f, p);
    CHECK(rn.ok && rn.connected && rn.rows_fail == 0);
  }

  // 连通容忍(fail_ratio_tol):小占比失败行当掩码噪声忽略,不算截断;
  // tol=0 = 旧行为(每行都必须落在线内);大占比失败仍是真截断
  {
    std::vector<uint8_t> m3(200 * 200, 2);
    fill_rect(m3, 200, 80, 100, 120, 199, 1);
    fill_rect(m3, 200, 100, 135, 100, 136, 2);  // 1px 宽×2 行缺口:~2.5% 校验点
    auto v3 = id_view(m3, 200, 200);
    auto rt = nav_line_check(v3, {}, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
    CHECK(rt.connected && rt.ok);  // 默认 tol 15%:小缺口忽略
    p.fail_ratio_tol = 0.f;
    auto rt0 = nav_line_check(v3, {}, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
    CHECK(!rt0.connected);  // tol 0 = 旧行为:1 行断即截断
    p.fail_ratio_tol = 0.15f;
    fill_rect(m3, 200, 95, 150, 105, 199, 2);  // 近端整段挖掉:~62% 校验点失败
    auto rt2 = nav_line_check(v3, {}, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
    CHECK(!rt2.connected);  // 大占比:真截断,仍触发偏移提示
  }
}

// ── 6) 固定锚点区域锁定:与底部中心半圆有交集的连通域即当前可行区域 ──
static void test_region_lock() {
  AnchorSpec a;
  a.cx = 0.5f;
  a.cy = 1.0f;
  a.radius = 0.05f;
  std::vector<uint8_t> region;
  std::vector<int> stack;

  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 60, 100, 140, 199, 1);  // 主区域:与半圆相交
  fill_rect(m, 200, 10, 100, 40, 199, 1);   // 左侧孤立区域:不与半圆相交
  auto v = id_view(m, 200, 200);
  auto rl = nav_lock_region(v, 1, a, &region, &stack);
  CHECK(rl.found && rl.overlap_px > 0);
  CHECK(rl.anchor_px > 0 && rl.overlap_px <= rl.anchor_px);
  CHECK(rl.region_px > 0);
  CHECK(region[(size_t)150 * 200 + 100] == 1);  // 主区域被锁定
  CHECK(region[(size_t)150 * 200 + 20] == 0);   // 孤立区域不锁

  // 半圆内无交集 -> 不锁定任何区域
  std::vector<uint8_t> m2(200 * 200, 2);
  fill_rect(m2, 200, 10, 100, 40, 199, 1);
  auto v2 = id_view(m2, 200, 200);
  auto rl2 = nav_lock_region(v2, 1, a, &region, &stack);
  CHECK(!rl2.found);
}

// ── 7) 固定锚点引导:目标 = 锁定区域最深点;廊道在域内且角度不超限 → 保持执行;
//        角度超限或廊道被截断 → 提示偏移 ──
static void test_guide_select() {
  NavLineParams p;
  p.band_half = 0.03f;
  p.stride_rows = 2;
  p.min_reach_y = 0.10f;
  AnchorSpec a;  // 固定锚点:画面底部中心小半圆
  a.cx = 0.5f;
  a.cy = 1.0f;
  a.radius = 0.05f;
  std::vector<uint8_t> region;
  std::vector<int> stack;
  auto guide = [&](std::vector<uint8_t>& m, const std::vector<Det>& dets, int check_min = 2) {
    auto v = id_view(m, 200, 200);
    nav_lock_region(v, 1, a, &region, &stack);
    PathMaskView vr = v;
    vr.mask = region.data();
    const auto c = nav_corridor_scan(vr, kRegionClass, 0.5f, 1.0f, 3, check_min);
    return nav_guide_select(vr, dets, c, a, p);
  };

  // 宽直走廊 x=60..140:目标 = 区域最深行中线点(0.5,0.5),廊道在域内 → 保持执行
  {
    std::vector<uint8_t> m(200 * 200, 2);
    fill_rect(m, 200, 60, 100, 140, 199, 1);
    auto g = guide(m, {});
    CHECK(g.corridor_ok && g.line_ok && !g.truncated);
    CHECK(g.picked_row == 9);
    CHECK(near(g.offset_norm, 0.f));
    CHECK(near(g.target_x_norm, 0.5f));
    CHECK(near(g.target_y_norm, 0.5f, 3e-3f));
  }

  // 走廊只到 row 133:目标 = 该最远有效行中线点,绝不外推
  {
    std::vector<uint8_t> m(200 * 200, 2);
    fill_rect(m, 200, 60, 130, 140, 199, 1);
    auto g = guide(m, {});
    CHECK(g.line_ok && !g.truncated);
    CHECK(near(g.target_y_norm, 0.6667f, 3e-3f));
    CHECK(near(g.target_x_norm, 0.5f));
  }

  // 障碍柱(90..110, rows 120..160)截断廊道 → 提示偏移;目标仍是区域最深点(不偷偷退化),
  // 画出来的廊道和判定提示的是同一条
  {
    std::vector<uint8_t> m(200 * 200, 2);
    fill_rect(m, 200, 60, 100, 140, 199, 1);
    std::vector<Det> dets;
    dets.push_back(mk_det(90, 120, 110, 160, 2.0f, 3));
    auto g = guide(m, dets);
    CHECK(g.corridor_ok && g.line_ok);
    CHECK(g.truncated && g.blocked);
    CHECK(g.picked_row == 9);
    CHECK(near(g.target_y_norm, 0.5f, 3e-3f));
    CHECK(near(g.target_x_norm, 0.5f));
  }

  // 斜廊道(中线随行左→右漂移):目标 = 最深中线点,角度 11° 未超限 → 保持执行
  {
    std::vector<uint8_t> m(200 * 200, 2);
    for (int y = 100; y <= 199; ++y) {  // 中心 100 -> 120,行宽 20
      const int ctr = 100 + (199 - y) * 20 / 99;
      fill_rect(m, 200, ctr - 10, y, ctr + 10, y, 1);
    }
    auto g = guide(m, {});
    CHECK(g.corridor_ok && g.line_ok && !g.truncated);
    CHECK(g.offset_norm > 0.05f);
    CHECK(g.angle_deg > 5.f && g.angle_deg < 45.f);
    CHECK(near(g.target_x_norm, 0.6f, 2e-2f));
    CHECK(near(g.target_y_norm, 0.5f, 3e-3f));
  }

  // 陡斜廊道(中心 100 -> 180,rows 124..199):廊道仍在域内,原始方向角 > 45°
  //(角度是否触发提示由 nav_stage 的 EMA 角 + 横向下限判定,guide 只报几何量)
  {
    std::vector<uint8_t> m(200 * 200, 2);
    for (int y = 124; y <= 199; ++y) {
      const int ctr = 100 + (199 - y) * 80 / 75;
      fill_rect(m, 200, ctr - 10, y, ctr + 10, y, 1);
    }
    auto g = guide(m, {});
    CHECK(g.corridor_ok && g.line_ok);
    CHECK(!g.truncated);
    CHECK(g.angle_deg > 45.f);
    CHECK(g.offset_norm > 0.2f);
  }

  // 全幅宽障碍(60..140, rows 120..199)压到锚点行:廊道被障碍截断 → 提示偏移,
  // 目标仍是区域最深点(照实画截断的廊道)
  {
    std::vector<uint8_t> m(200 * 200, 2);
    fill_rect(m, 200, 60, 100, 140, 199, 1);
    std::vector<Det> dets;
    dets.push_back(mk_det(60, 120, 140, 199, 2.0f, 3));
    auto g = guide(m, dets);
    CHECK(g.corridor_ok && g.line_ok);
    CHECK(g.truncated && g.blocked);
    CHECK(near(g.offset_norm, 0.f));
    CHECK(near(g.target_x_norm, 0.5f));
    CHECK(near(g.target_y_norm, 0.5f, 3e-3f));
  }

  // 区域太浅(最深行离锚点不足 min_reach_y):无目标可画 → truncated+无 picked_row,
  // nav_stage 据此给出 Shallow 原因;目标回锚点
  {
    std::vector<uint8_t> m(200 * 200, 2);
    fill_rect(m, 200, 60, 190, 140, 199, 1);
    auto g = guide(m, {}, 1);  // 只有最近一行有效(放宽 k-of-n 便于构造)
    CHECK(g.corridor_ok && !g.line_ok);
    CHECK(g.truncated && g.picked_row < 0);
    CHECK(near(g.target_x_norm, 0.5f));
    CHECK(near(g.target_y_norm, 1.0f));
  }
}

// ── 决策辅助 ──
static NavPerception perc(int64_t t_us, float offset, bool corridor = true) {
  NavPerception p;
  p.valid = true;
  p.t_us = t_us;
  p.frame_seq = t_us / 33333;  // 模拟每个 seg 周期一个新观测序号
  p.corridor_found = corridor;
  p.offset_norm = corridor ? offset : 0.f;
  return p;
}

static NavObstacle mk_ob(float dist, NavSide side, float block) {
  NavObstacle o;
  o.dist_m = dist;
  o.side = side;
  o.block_ratio = block;
  o.cls = 0;
  return o;
}

static NavConfig base_cfg() {
  NavConfig c;
  c.event_min_interval_ms = 0;  // 单测默认关全局节流,单独用例覆盖
  c.straight_repeat_ms = 0;     // 单测默认关直行周期播报,单独用例覆盖
  c.prompt_blocked_obs = 1;     // 单测默认强制偏移即时(1 个新观测);证据计数单独用例覆盖
  c.prompt_slow_obs = 1;
  return c;
}

// ── 提示偏移:廊道被截断/角度超限时绕过死区强制播报偏移;方向不明时不强制 ──
static void test_decision_offset_prompt() {
  NavConfig c = base_cfg();
  NavEvent ev;
  {
    NavDecision d(c);
    NavPerception p = perc(0, 0.01f);  // 死区(0.03)内,正常应直行
    p.prompt_reason = PromptReason::Truncated;
    CHECK(d.update(p, &ev));
    CHECK(ev.state == NavState::VeerRight && ev.side == NavSide::Right);
    CHECK(ev.urgency == NavUrgency::Warn);
  }
  {
    NavDecision d(c);
    NavPerception p = perc(0, -0.01f);
    p.prompt_reason = PromptReason::Angle;
    CHECK(d.update(p, &ev));
    CHECK(ev.state == NavState::VeerLeft && ev.side == NavSide::Left);
  }
  {
    // 区域正前方被截断(偏移方向不明):fail-closed,必须 STOP,绝不回 Straight
    NavDecision d(c);
    NavPerception p = perc(0, 0.f);
    p.prompt_reason = PromptReason::Truncated;
    CHECK(d.update(p, &ev));
    CHECK(ev.state == NavState::Stop && ev.urgency == NavUrgency::Critical);
    CHECK(ev.reason == PromptReason::Truncated);
    CHECK(d.state() == NavState::Stop);
  }
}

// ── 21) 安全 fail-closed:Blocked/Truncated/Shallow 小偏移不得退回 Straight ──
static void test_decision_prompt_fail_closed() {
  const PromptReason reasons[] = {PromptReason::Blocked, PromptReason::Truncated,
                                  PromptReason::Shallow};
  for (PromptReason reason : reasons) {
    NavConfig c = base_cfg();
    NavDecision d(c);
    NavEvent ev;
    NavPerception p = perc(0, 0.001f);  // 方向不可判别(<0.005)
    p.prompt_reason = reason;
    CHECK(d.update(p, &ev));
    CHECK(ev.state == NavState::Stop);
    CHECK(ev.urgency == NavUrgency::Critical);
    CHECK(ev.reason == reason);
    CHECK(d.state() == NavState::Stop);
  }
}

// ── 22) 几何质量门失败:立即进入非前进状态,不等 lost_enter_ms;安全横幅非空 ──
static void test_decision_geometry_bad() {
  NavConfig c = base_cfg();
  NavDecision d(c);
  NavEvent ev;
  for (int i = 0; i < 5; ++i) d.update(perc(i * 33333, 0.f), &ev);
  CHECK(d.state() == NavState::Straight);

  NavPerception p = perc(1000000, 0.f);
  p.geometry_ok = false;  // NavStage 信任确认后的区域质量失败
  CHECK(d.update(p, &ev));
  CHECK(ev.state == NavState::CorridorLost);
  CHECK(ev.urgency == NavUrgency::Warn);
  CHECK(d.state() == NavState::CorridorLost);
  CHECK(std::strlen(nav_banner_text_zh(NavState::CorridorLost)) > 0);
  CHECK(std::strlen(nav_banner_text_zh(NavState::SensorWarn)) > 0);
  CHECK(std::strlen(nav_banner_text(NavState::SensorWarn)) > 0);

  // 恢复由 NavStage 连续好观测确认后直接回正常,decision 不再加固定滞回
  NavPerception q = perc(1033333, 0.f);
  CHECK(d.update(q, &ev));
  CHECK(ev.state == NavState::Straight);
  CHECK(d.state() == NavState::Straight);
}

// ── 23) 区域质量门:极小碎片/小宽度/低交叠/小面积均拒绝 ──
static void test_region_quality_gate() {
  RegionLock rl;
  rl.found = true;
  rl.anchor_px = 400;
  rl.overlap_px = 100;  // 0.25
  rl.region_px = 5000;  // 0.05 (100x100 mask)
  CorridorResult c;
  c.found = true;
  c.anchor_lo = 0.4f;
  c.anchor_hi = 0.6f;  // width 0.2
  auto q = nav_check_region_quality(rl, c, 100, 100, 0.06f, 0.04f, 0.01f);
  CHECK(q.ok && near(q.overlap_frac, 0.25f) && near(q.region_frac, 0.5f));

  auto tiny_w = c;
  tiny_w.anchor_lo = 0.48f;
  tiny_w.anchor_hi = 0.52f;  // 0.04 < 0.06
  CHECK(!nav_check_region_quality(rl, tiny_w, 100, 100, 0.06f, 0.04f, 0.01f).ok);

  RegionLock low_ov = rl;
  low_ov.overlap_px = 10;  // 0.025 < 0.04
  CHECK(!nav_check_region_quality(low_ov, c, 100, 100, 0.06f, 0.04f, 0.01f).ok);

  RegionLock tiny_reg = rl;
  tiny_reg.region_px = 50;  // 0.005 < 0.01
  CHECK(!nav_check_region_quality(tiny_reg, c, 100, 100, 0.06f, 0.04f, 0.01f).ok);

  RegionLock not_found;
  CHECK(!nav_check_region_quality(not_found, c, 100, 100, 0.06f, 0.04f, 0.01f).ok);
  CorridorResult no_c;
  CHECK(!nav_check_region_quality(rl, no_c, 100, 100, 0.06f, 0.04f, 0.01f).ok);
}

// ── 24) 走廊断口:连续失败采样点必须截断,不能被 fail_tol 掩盖 ──
static void test_line_check_consecutive_gap() {
  NavLineParams p;
  p.band_half = 0.03f;
  p.stride_rows = 2;
  p.fail_ratio_tol = 0.15f;
  p.max_fail_run = 1;
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 80, 100, 120, 199, 1);
  // 挖掉 rows 134..139 -> stride=2 采到 134,136,138 连续 3 个采样点失败
  fill_rect(m, 200, 99, 134, 101, 139, 2);
  auto v = id_view(m, 200, 200);
  auto r = nav_line_check(v, {}, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
  CHECK(!r.connected && !r.ok);
  CHECK(r.rows_fail <= p.fail_ratio_tol * r.rows_total);  // 总占比仍 <=15%
  CHECK(r.max_fail_run_seen >= 2);
  p.max_fail_run = 3;  // 放宽连续上限后才通过(验证是连续判据生效)
  auto r2 = nav_line_check(v, {}, 1, 0.5f, 1.0f, 0.5f, 0.6f, p);
  CHECK(r2.connected);
}

// ── 24b) 分割置信质量:只统计锁定区域内采样点;缺失/低 margin 返回 -1/低值 ──
static void test_seg_margin_quality() {
  std::vector<uint8_t> mask(8 * 8, 1);
  auto v = id_view(mask, 8, 8);
  std::vector<uint8_t> region(8 * 8, 0);
  fill_rect(region, 8, 0, 0, 3, 3, 1);  // 只覆盖网格左上 2x2 点(stride=4 => x0,4,y0,4)
  const int gw = 2, gh = 2;
  std::vector<uint8_t> margin = {200, 100, 80, 60};  // (0,0)=200, (1,0)=100,(0,1)=80,(1,1)=60
  int cells = 0;
  float mean = nav_seg_margin_mean(margin.data(), gw, gh, 4, v, region.data(), &cells);
  CHECK(cells == 1 && near(mean, 200.f, 1e-3f));  // 只有 (0,0) 落在 region 内
  fill_rect(region, 8, 0, 0, 7, 7, 1);
  mean = nav_seg_margin_mean(margin.data(), gw, gh, 4, v, region.data(), &cells);
  CHECK(cells == 4 && near(mean, 110.f, 1e-3f));
  CHECK(nav_seg_margin_mean(nullptr, gw, gh, 4, v, region.data(), &cells) < 0.f);
}

// ── 20c) 锚点右移标定:anchor_cx≠0.5 时 off 与角度顶点整体平移(安装偏置;
//         右镜腿摄像头实测正常行走 off 中位数 +0.091,右移后才是真偏离) ──
static void test_anchor_bias_trim() {
  NavTargetSmoother s;
  GuideResult g;
  g.line_ok = true;
  g.target_x_norm = 0.591f;
  g.target_y_norm = 0.6f;
  s.update(g, 0.f);  // alpha=0:逐帧取原始值,聚焦平移语义
  CHECK(near(s.offset(0.5f), 0.091f));            // 未标定锚点:正常行走 off=+0.091
  CHECK(near(s.offset(0.591f), 0.f, 1e-4f));      // 锚点右移 0.591 后 ≈0 → 死区内不误报
  CHECK(near(s.angle_deg(0.591f, 1.0f, 1920, 1080), 0.f, 1e-3f));  // 角度顶点随锚点平移
  CHECK(s.angle_deg(0.5f, 1.0f, 1920, 1080) > 5.f);                // 未标定存在虚角
  // 分类随锚点联动:标定后 Angle 不再触发,真实侧偏(目标 0.85)照常
  CHECK(nav_prompt_classify(g, s.angle_deg(0.591f, 1.0f, 1920, 1080), s.offset(0.591f), 45.f,
                            0.056f) == PromptReason::None);
  GuideResult side = g;
  side.target_x_norm = 0.85f;  // 深 0.4 处需 dx>0.225 才过 45°:0.85-0.591=0.259 ✓
  s.reset();
  s.update(side, 0.f);
  CHECK(s.angle_deg(0.591f, 1.0f, 1920, 1080) > 45.f);
  CHECK(nav_prompt_classify(side, s.angle_deg(0.591f, 1.0f, 1920, 1080), s.offset(0.591f), 45.f,
                            0.056f) == PromptReason::Angle);
}

// ── 20d) exit_ratio 可配:施密特退出阈值 = ratio×deadband ──
static void test_decision_exit_ratio() {
  NavConfig c = base_cfg();
  c.deadband = 0.056f;
  c.veer_exit_ratio = 0.5f;  // 退出阈值 0.028 ≈ 1σ_robust
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 10; ++i, t += 33333) d.update(perc(t, 0.07f), &e);
  CHECK(d.state() == NavState::VeerRight);
  // 0.030 >= 0.028:噪声级回落不提前退出
  for (int i = 0; i < 10; ++i, t += 33333) CHECK(!d.update(perc(t, 0.030f), &e));
  CHECK(d.state() == NavState::VeerRight);
  // 0.020 < 0.028:真实回正 → 回直行
  bool got = false;
  for (int i = 0; i < 5 && !got; ++i, t += 33333) got = d.update(perc(t, 0.020f), &e);
  CHECK(got && e.state == NavState::Straight);
}

// ── 强制偏移证据:Blocked 2 个新观测 / Angle 等 3 个新观测;退出即时 ──
static void test_decision_prompt_tiers() {
  NavConfig c = base_cfg();
  c.prompt_blocked_obs = 2;
  c.prompt_slow_obs = 3;
  NavEvent e;
  // Angle 慢档:3 个新观测才播 VeerRight(off 在死区内,只有强制路径能触发)
  {
    NavDecision d(c);
    int64_t t = 0;
    bool got = false;
    int obs_at_emit = 0;
    for (int i = 0; i < 10 && !got; ++i, t += 33333) {
      auto p = perc(t, 0.02f);
      p.prompt_reason = PromptReason::Angle;
      got = d.update(p, &e);
      if (got) {
        obs_at_emit = d.prompt_obs();
        CHECK(e.state == NavState::VeerRight && e.urgency == NavUrgency::Warn);
      }
    }
    CHECK(got && obs_at_emit == 3);
  }
  // Blocked 快档:2 个新观测即播
  {
    NavDecision d(c);
    int64_t t = 0;
    bool got = false;
    int obs_at_emit = 0;
    for (int i = 0; i < 10 && !got; ++i, t += 33333) {
      auto p = perc(t, 0.01f);
      p.prompt_reason = PromptReason::Blocked;
      got = d.update(p, &e);
      if (got) obs_at_emit = d.prompt_obs();
    }
    CHECK(got && obs_at_emit == 2 && e.state == NavState::VeerRight);
  }
  // 退出即时:reason 消失后下一个新观测马上交回正常仲裁(死区内小偏移 -> 直行)
  {
    NavDecision d(c);
    int64_t t = 0;
    for (int i = 0; i < 6; ++i, t += 33333) {
      auto p = perc(t, 0.02f);
      p.prompt_reason = PromptReason::Angle;
      d.update(p, &e);
    }
    CHECK(d.state() == NavState::VeerRight);
    bool back = false;
    for (int i = 0; i < 5 && !back; ++i, t += 33333) back = d.update(perc(t, 0.001f), &e);
    CHECK(back && e.state == NavState::Straight);
  }
}

// ── 7) 双阈值:强偏/轻偏都播"向左前方偏移";直行无事件 ──
static void test_decision_levels() {
  {
    NavDecision d(base_cfg());
    NavEvent e;
    CHECK(d.update(perc(0, -0.08f), &e));
    CHECK(e.state == NavState::VeerLeft && e.side == NavSide::Left);
    CHECK(e.urgency == NavUrgency::Warn);
    CHECK(std::strcmp(nav_event_text(e), "向左前方偏移") == 0);
  }
  {
    NavDecision d(base_cfg());
    NavEvent e;
    CHECK(d.update(perc(0, -0.03f), &e));
    CHECK(e.state == NavState::VeerLeft && e.urgency == NavUrgency::Info);
  }
  {
    NavDecision d(base_cfg());
    NavEvent e;
    CHECK(d.update(perc(0, 0.08f), &e));
    CHECK(e.state == NavState::VeerRight && e.urgency == NavUrgency::Warn);
    CHECK(std::strcmp(nav_event_text(e), "向右前方偏移") == 0);
  }
  {
    NavDecision d(base_cfg());
    NavEvent e;
    for (int i = 0; i < 10; ++i) CHECK(!d.update(perc(i * 33333, 0.001f), &e));
    CHECK(d.state() == NavState::Straight);
  }
}

// ── 8) 走廊丢失:NavStage 确认后 decision 立即进 CorridorLost;确认恢复即回正常 ──
static void test_decision_lost_hysteresis() {
  NavConfig c = base_cfg();
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 10; ++i, t += 33333) CHECK(!d.update(perc(t, 0.f), &e));

  CHECK(d.update(perc(t, 0.f, false), &e));
  CHECK(e.state == NavState::CorridorLost && e.urgency == NavUrgency::Warn);
  CHECK(d.state() == NavState::CorridorLost);

  t += 33333;
  CHECK(d.update(perc(t, 0.f), &e));
  CHECK(e.state == NavState::Straight);
  CHECK(d.state() == NavState::Straight);
}

// ── 9) STOP 滞回:近距阻挡 200ms 进(CRITICAL),解除需 600ms ──
static void test_decision_stop() {
  NavConfig c = base_cfg();
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  bool stopped = false;
  for (int i = 0; i < 30 && !stopped; ++i, t += 33333) {
    auto p = perc(t, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(1.0f, NavSide::Center, 0.f);
    if (d.update(p, &e)) {
      stopped = true;
      CHECK(e.state == NavState::Stop && e.urgency == NavUrgency::Critical);
      CHECK(near(e.dist_m, 1.0f));
    }
  }
  CHECK(stopped);

  // 无障碍:hold 窗 400ms + 退出 600ms 后解除
  const int64_t clear_start = t;
  for (int i = 0; i < 45 && !(t - clear_start >= 1000000); ++i, t += 33333) {
    d.update(perc(t, 0.f), &e);
    if (t - clear_start < 1000000) CHECK(d.state() == NavState::Stop);
  }
  d.update(perc(t, 0.f), &e);
  CHECK(d.state() == NavState::Straight);

  // 低占道比侧向障碍不 STOP:交给偏移播报绕行
  NavDecision d2(c);
  auto p = perc(0, 0.f);
  p.obstacle_count = 1;
  p.obstacles[0] = mk_ob(1.2f, NavSide::Left, 0.2f);
  bool got = false;
  for (int i = 0; i < 30; ++i) got = d2.update(p, &e) || got, p.t_us += 33333;
  CHECK(!got && d2.state() == NavState::Straight);

  // 远障碍(dist > stop_dist)不触发
  NavDecision d3(c);
  auto q = perc(0, 0.f);
  q.obstacle_count = 1;
  q.obstacles[0] = mk_ob(c.stop_dist_m + 1.0f, NavSide::Center, 1.f);
  for (int i = 0; i < 30; ++i) {
    CHECK(!d3.update(q, &e));
    q.t_us += 33333;
  }
  CHECK(d3.state() == NavState::Straight);
}

// ── 9a) stop_block:占道比过半的侧向宽障碍算挡路(窄人行道上的车辆) ──
static void test_decision_stop_block() {
  NavConfig c = base_cfg();
  // 右侧 3.2m、占道 0.76 的车辆:按中心线判是侧向,按占道比必须 STOP
  {
    NavDecision d(c);
    NavEvent e;
    auto p = perc(0, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(3.2f, NavSide::Right, 0.76f);
    bool got = false;
    for (int i = 0; i < 30 && !got; ++i, p.t_us += 33333) got = d.update(p, &e);
    CHECK(got && e.state == NavState::Stop);
    CHECK(e.side == NavSide::Right && near(e.dist_m, 3.2f));
    CHECK(std::strcmp(nav_event_text(e), "停止,右侧有障碍") == 0);
  }
  // 占道 0.4(< 0.5):不挡路
  {
    NavDecision d(c);
    NavEvent e;
    auto p = perc(0, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(3.2f, NavSide::Right, 0.4f);
    for (int i = 0; i < 30; ++i, p.t_us += 33333) CHECK(!d.update(p, &e));
    CHECK(d.state() == NavState::Straight);
  }
  // 远距(> stop_dist)即使全占道也不算
  {
    NavDecision d(c);
    NavEvent e;
    auto p = perc(0, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(c.stop_dist_m + 0.5f, NavSide::Right, 1.f);
    for (int i = 0; i < 30; ++i, p.t_us += 33333) CHECK(!d.update(p, &e));
    CHECK(d.state() == NavState::Straight);
  }
}

// ── 9b) stop_hold:深度 ~4fps 抖动,hold 窗内短暂远读不清零进入计时/不启动退出 ──
static void test_decision_stop_hold() {
  NavConfig c = base_cfg();
  c.stop_hold_ms = 400;
  c.stop_enter_ms = 200;
  c.stop_exit_ms = 600;
  auto near_p = [&](int64_t t) {
    auto p = perc(t, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(3.2f, NavSide::Center, 0.9f);
    return p;
  };

  // 进入期:5 帧近距(166ms) -> 1 帧远读(hold 内) -> 继续近距:STOP 在 200ms 准时进入
  {
    NavDecision d(c);
    NavEvent e;
    int64_t t = 0;
    for (int i = 0; i < 5; ++i, t += 33333) CHECK(!d.update(near_p(t), &e));
    CHECK(!d.update(perc(t, 0.f), &e));  // 远读,hold 内
    t += 33333;
    bool got = false;
    for (int i = 0; i < 6 && !got; ++i, t += 33333) got = d.update(near_p(t), &e);
    CHECK(got && e.state == NavState::Stop);
    CHECK(t <= 300000);  // 若远读清零进入计时,此处会推迟 ~33ms 以上
  }

  // 单帧阻挡后障碍消失:stop_hold 不得凭上次快照把进入计时拖成新 STOP
  {
    NavDecision d(c);
    NavEvent e;
    int64_t t = 0;
    CHECK(!d.update(near_p(t), &e));
    t += 33333;
    for (int i = 0; i < 30; ++i, t += 33333) {
      CHECK(!d.update(perc(t, 0.f), &e));
      CHECK(d.state() != NavState::Stop);
    }
  }

  // 退出期:STOP 后 12 帧远读(400ms,hold 内)保持 STOP;之后才开始 600ms 退出计时
  {
    NavDecision d(c);
    NavEvent e;
    int64_t t = 0;
    for (int i = 0; i < 30; ++i, t += 33333) d.update(near_p(t), &e);
    CHECK(d.state() == NavState::Stop);
    const int64_t last_near = t - 33333;
    int n_ev = 0;
    for (int i = 0; i < 12; ++i, t += 33333) {
      if (d.update(perc(t, 0.f), &e)) ++n_ev;
      CHECK(d.state() == NavState::Stop);  // hold 窗内不退
    }
    CHECK(n_ev == 0);
    bool exited = false;
    for (int i = 0; i < 40 && !exited; ++i, t += 33333) {
      if (d.update(perc(t, 0.f), &e)) {
        exited = true;
        CHECK(t - last_near >= 1000000);  // hold 400ms + 退出 600ms
        CHECK(e.state == NavState::Straight);
      }
    }
    CHECK(exited);
  }
}

// ── 9b) 左偏专用阈值:left_deadband 只影响 off<0,右偏仍用 deadband ──
static void test_decision_left_deadband() {
  NavConfig c = base_cfg();
  c.deadband = 0.062f;
  c.left_deadband = 0.08f;
  c.strong = 0.124f;
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 10; ++i, t += 33333) d.update(perc(t, -0.070f), &e);
  CHECK(d.state() == NavState::Straight);  // -0.070 越过旧 0.062,未到新 0.08
  bool got = false;
  for (int i = 0; i < 10 && !got; ++i, t += 33333) got = d.update(perc(t, -0.085f), &e);
  CHECK(got && e.state == NavState::VeerLeft && e.side == NavSide::Left);
  NavDecision dr(c);
  t = 0;
  got = false;
  for (int i = 0; i < 10 && !got; ++i, t += 33333) got = dr.update(perc(t, 0.070f), &e);
  CHECK(got && e.state == NavState::VeerRight && e.side == NavSide::Right);
}

// ── 10) 感知无效 2s -> 只发一次 SENSOR_WARN;恢复后回正常 ──
static void test_decision_sensor_warn() {
  NavConfig c = base_cfg();
  NavDecision d(c);
  NavEvent e;
  int n = 0;
  for (int i = 0; i < 80; ++i) {  // NavStage 确认故障后持续无效
    NavPerception p;
    p.valid = false;
    p.t_us = i * 33333;
    if (d.update(p, &e)) {
      ++n;
      CHECK(e.state == NavState::SensorWarn && e.urgency == NavUrgency::Warn);
    }
    CHECK(d.state() == NavState::SensorWarn);
  }
  CHECK(n == 1);  // 一个故障段只播一次

  // 恢复由 NavStage 2 好观测确认,decision 收到 valid 即回正常
  NavPerception p = perc(80 * 33333, 0.f);
  CHECK(d.update(p, &e));
  CHECK(e.state == NavState::Straight);
  CHECK(d.state() == NavState::Straight);
}

// ── 10b) 浅区方向不明 STOP:下一个接受观测恢复健康即回 Straight(无额外恢复惩罚) ──
static void test_decision_prompt_stop_recovery() {
  NavConfig c = base_cfg();
  NavDecision d(c);
  NavEvent e;
  NavPerception p = perc(0, 0.f);
  p.prompt_reason = PromptReason::Shallow;
  CHECK(d.update(p, &e));
  CHECK(e.state == NavState::Stop && e.reason == PromptReason::Shallow);
  NavPerception q = perc(33333, 0.f);
  CHECK(d.update(q, &e));
  CHECK(e.state == NavState::Straight);
  CHECK(d.state() == NavState::Straight);
}

// ── 11) 施密特触发:进入偏移用 deadband,回直行要降到 0.6*deadband ──
static void test_decision_veer_schmitt() {
  NavDecision d(base_cfg());
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 30; ++i, t += 33333) d.update(perc(t, 0.035f), &e);
  CHECK(d.state() == NavState::VeerRight);

  int n = 0;
  for (int i = 0; i < 60; ++i, t += 33333)
    if (d.update(perc(t, 0.025f), &e)) ++n;
  CHECK(n == 0);
  CHECK(d.state() == NavState::VeerRight);

  bool got = false;
  for (int i = 0; i < 60 && !got; ++i, t += 33333)
    got = d.update(perc(t, 0.010f), &e);
  CHECK(got && e.state == NavState::Straight);
}

// ── 12) STOP 重入必播:节流窗口内被抑制的中间状态,不能让下一次 STOP 静默 ──
static void test_decision_stop_reentry() {
  NavConfig c = base_cfg();
  c.event_min_interval_ms = 1800;
  c.stop_repeat_ms = 3000;
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  auto with_ob = [&](int64_t tt) {
    auto p = perc(tt, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(1.0f, NavSide::Center, 0.f);
    return p;
  };

  bool first = false;
  for (int i = 0; i < 30 && !first; ++i, t += 33333) first = d.update(with_ob(t), &e);
  CHECK(first && e.state == NavState::Stop);
  const int64_t t_stop = t - 33333;

  // 障碍消失 >1s:退出 STOP 回直行,但直行事件被 1.8s 节流抑制(不播)
  for (int i = 0; i < 45; ++i, t += 33333) d.update(perc(t, 0.f), &e);
  CHECK(d.state() == NavState::Straight);

  // 再次遇阻:必须立刻播 STOP,不能等 stop_repeat_ms(3s)兜底
  bool second = false;
  for (int i = 0; i < 30 && !second; ++i, t += 33333) second = d.update(with_ob(t), &e);
  CHECK(second && e.state == NavState::Stop);
  CHECK(t - t_stop < 3000000);
}

// ── 13) 抖动抑制:死区内来回摆 -> 状态不翻、零事件 ──
static void test_decision_no_flap() {
  NavDecision d(base_cfg());
  NavEvent e;
  int n = 0;
  for (int i = 0; i < 300; ++i) {
    const float off = (i & 1) ? 0.005f : -0.005f;
    if (d.update(perc(i * 33333, off), &e)) ++n;
  }
  CHECK(n == 0);
  CHECK(d.state() == NavState::Straight);
}

// ── 14) 全局节流:1.8s 内的非 CRITICAL 事件抑制,超时后恢复 ──
static void test_decision_throttle() {
  NavConfig c = base_cfg();
  c.event_min_interval_ms = 1800;
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 10; ++i, t += 33333) d.update(perc(t, 0.f), &e);

  CHECK(d.update(perc(t, 0.f, false), &e));
  CHECK(e.state == NavState::CorridorLost);
  const int64_t t_emit_lost = t;
  t += 33333;
  // 状态立即回 Straight,但非安全事件被 1.8s 节流,延迟补播
  bool emitted = d.update(perc(t, 0.f), &e);
  CHECK(!emitted);
  CHECK(d.state() == NavState::Straight);
  bool got = false;
  for (int i = 0; i < 80 && !got; ++i, t += 33333) got = d.update(perc(t, 0.f), &e);
  CHECK(got);
  CHECK(t - t_emit_lost >= 1800000);
  CHECK(e.state == NavState::Straight);
}

// ── 15) 直行周期播报:首个直行帧立即播,随后按 straight_repeat_ms 重播 ──
static void test_decision_straight_repeat() {
  NavConfig c;
  c.event_min_interval_ms = 0;
  c.straight_repeat_ms = 1000;
  NavDecision d(c);
  NavEvent e;
  CHECK(d.update(perc(0, 0.f), &e));
  CHECK(e.state == NavState::Straight && e.urgency == NavUrgency::Info);
  CHECK(std::strcmp(nav_event_text(e), "保持直行") == 0);

  int64_t t = 0;
  int n = 0;
  for (int i = 0; i < 90; ++i) {
    t += 33333;
    if (d.update(perc(t, 0.f), &e)) {
      CHECK(e.state == NavState::Straight);
      ++n;
    }
  }
  CHECK(n >= 2 && n <= 4);  // ~3s 内重播 2~3 次

  NavDecision d2(c);
  CHECK(d2.update(perc(0, -0.06f), &e));
  CHECK(e.state == NavState::VeerLeft);
  int extra = 0;
  for (int i = 0; i < 90; ++i) {
    t += 33333;
    if (d2.update(perc(t, -0.06f), &e)) ++extra;
  }
  CHECK(extra == 0);
}

// ── 16) 障碍底边行的走廊区间(任意 y;底边被遮挡时向上探) ──
static void test_row_span() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 80, 0, 120, 199, 1);
  auto v = id_view(m, 200, 200);
  auto s = nav_row_span(v, 1, 0.8f);
  CHECK(s.found);
  CHECK(near(s.lo_norm, 80.f / 200.f) && near(s.hi_norm, 120.f / 200.f));
  CHECK(near(s.center_norm(), 0.5f));
  CHECK(near(s.width_norm(), 40.f / 200.f));

  // 底边行被障碍自身像素遮挡(连续 6 行无道路类)-> 向上探到可见行
  std::vector<uint8_t> mo = m;
  fill_rect(mo, 200, 0, 194, 199, 199, 2);
  auto vo = id_view(mo, 200, 200);
  auto so = nav_row_span(vo, 1, 1.0f);
  CHECK(so.found);
  CHECK(near(so.center_norm(), 0.5f));

  // 连通段:同行的远处零散路面不把走廊撑宽;参考点落在那段时才取那段
  std::vector<uint8_t> mc(200 * 200, 0);
  fill_rect(mc, 200, 80, 0, 120, 199, 1);
  fill_rect(mc, 200, 0, 0, 30, 199, 1);
  auto vc = id_view(mc, 200, 200);
  auto sc = nav_row_span(vc, 1, 1.0f);
  CHECK(sc.found);
  CHECK(near(sc.lo_norm, 0.4f) && near(sc.hi_norm, 0.6f));
  CHECK(near(sc.width_norm(), 0.2f));
  auto sr = nav_row_span(vc, 1, 1.0f, 0.1f);
  CHECK(sr.found);
  CHECK(near(sr.lo_norm, 0.f) && near(sr.hi_norm, 0.15f));
}

// ── 17) 障碍融合:侧向 / block_ratio / 深度排序 / 过滤 / pose 跳过 ──
static void test_fuse_obstacles() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 60, 0, 140, 199, 1);  // 走廊 x=60..140
  auto v = id_view(m, 200, 200);
  auto c = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(c.found);

  std::vector<Det> dets;
  dets.push_back(mk_det(80, 150, 120, 195, 1.2f, 1));   // 正前方,block=(0.6-0.4)/0.4
  dets.push_back(mk_det(150, 150, 190, 195, 1.4f, 2));  // 右侧贴边,无交叠 -> 过滤
  dets.push_back(mk_det(20, 150, 180, 195, 2.5f, 3));   // 宽障碍横断,block 封顶 1
  dets.push_back(mk_det(120, 150, 170, 195, 0.9f, 4));  // 右偏但占道 0.25
  dets.push_back(mk_det(80, 150, 120, 195, -1.f, 5));   // 无深度 -> 排最后
  dets.push_back(mk_det(80, 150, 120, 195, 1.0f, 6));
  dets.back().nk = 1;  // pose 关键点框跳过

  NavObstacle obs[4];
  const int n = nav_fuse_obstacles(v, 1, dets, c, 0.08f, obs, 4);
  CHECK(n == 4);
  CHECK(near(obs[0].dist_m, 0.9f) && obs[0].side == NavSide::Right);
  CHECK(near(obs[0].block_ratio, 0.25f));
  CHECK(near(obs[1].dist_m, 1.2f) && obs[1].side == NavSide::Center);
  CHECK(near(obs[1].block_ratio, 0.5f));
  CHECK(near(obs[2].dist_m, 2.5f) && obs[2].side == NavSide::Center);
  CHECK(near(obs[2].block_ratio, 1.f));
  CHECK(obs[3].dist_m < 0.f && obs[3].side == NavSide::Center);

  std::vector<Det> none;
  CHECK(nav_fuse_obstacles(v, 1, none, c, 0.08f, obs, 4) == 0);
}

// ── 17b) 障碍在另一片可行区(路侧停车):以脚下走廊为准,不算挡路 ──
static void test_fuse_other_region() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 80, 0, 120, 199, 1);  // 脚下走廊
  fill_rect(m, 200, 0, 0, 30, 199, 1);    // 与其不连通的另一片可行类区域
  auto v = id_view(m, 200, 200);
  auto c = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(c.found);
  std::vector<Det> dets;
  dets.push_back(mk_det(0, 150, 30, 195, 3.0f, 5));  // 停在那片区域的车
  NavObstacle obs[4];
  CHECK(nav_fuse_obstacles(v, 1, dets, c, 0.08f, obs, 4) == 0);
}

// ── 17c) 未知距离 fail-closed:中心/高占道比无距离框也要 STOP;窄侧障碍不误停 ──
static void test_unknown_distance_blocking() {
  NavConfig c = base_cfg();
  NavEvent e;
  {
    NavDecision d(c);
    NavPerception p = perc(0, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(-1.f, NavSide::Center, 0.6f);  // 高占道比未知距离 -> STOP
    bool got = false;
    for (int i = 0; i < 30 && !got; ++i, p.t_us += 33333) got = d.update(p, &e);
    CHECK(got && e.state == NavState::Stop && e.urgency == NavUrgency::Critical);
    CHECK(e.dist_m < 0.f);
  }
  {
    NavDecision d(c);
    NavPerception p = perc(0, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(-1.f, NavSide::Center, 0.3f);  // 中心但低占道:不靠深度误停
    for (int i = 0; i < 30; ++i, p.t_us += 33333) d.update(p, &e);
    CHECK(d.state() == NavState::Straight);
  }
  {
    NavDecision d(c);
    NavPerception p = perc(0, 0.f);
    p.obstacle_count = 1;
    p.obstacles[0] = mk_ob(-1.f, NavSide::Right, 0.2f);  // 非中心且低占道
    for (int i = 0; i < 30; ++i, p.t_us += 33333) d.update(p, &e);
    CHECK(d.state() == NavState::Straight);
  }
}

// ── 17d) 障碍槽位:未知距离中心阻挡框不得被远处已知框挤出前 4 ──
static void test_fuse_unknown_slot_priority() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 60, 0, 140, 199, 1);
  auto v = id_view(m, 200, 200);
  auto c = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(c.found);
  std::vector<Det> dets;
  dets.push_back(mk_det(80, 150, 120, 195, 5.f, 1));
  dets.push_back(mk_det(80, 150, 120, 195, 6.f, 2));
  dets.push_back(mk_det(80, 150, 120, 195, 7.f, 3));
  dets.push_back(mk_det(80, 150, 120, 195, 8.f, 4));
  dets.push_back(mk_det(80, 150, 120, 195, -1.f, 5));  // 未知距离中心框
  NavObstacle obs[4];
  const int n = nav_fuse_obstacles(v, 1, dets, c, 0.08f, obs, 4, 0.5f);
  CHECK(n == 4);
  bool found_unknown = false;
  for (int i = 0; i < n; ++i)
    if (obs[i].dist_m < 0.f && obs[i].side == NavSide::Center) found_unknown = true;
  CHECK(found_unknown);
}

// ── 18) 融合 -> 决策闭环:正前方 1.2m 触发 STOP;低占道侧向障碍不触发 ──
static void test_fuse_stop_integration() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 60, 0, 140, 199, 1);
  auto v = id_view(m, 200, 200);
  auto c = nav_corridor_scan(v, 1, 0.5f, 1.0f, 3, 2);

  std::vector<Det> dets;
  dets.push_back(mk_det(80, 150, 120, 195, 1.2f, 1));
  NavPerception p = perc(0, 0.f);
  p.obstacle_count = nav_fuse_obstacles(v, 1, dets, c, 0.08f, p.obstacles, 4);
  CHECK(p.obstacle_count == 1);
  NavDecision d(base_cfg());
  NavEvent e;
  bool got = false;
  for (int i = 0; i < 30 && !got; ++i, p.t_us += 33333) got = d.update(p, &e);
  CHECK(got && e.state == NavState::Stop && e.urgency == NavUrgency::Critical);
  CHECK(near(e.dist_m, 1.2f) && e.side == NavSide::Center);
  CHECK(std::strcmp(nav_event_text(e), "停止,前方有障碍") == 0);

  // 右侧占道 0.25 的近障碍(0.9m):侧向且窄,不满足挡路 -> 不 STOP
  std::vector<Det> side_only;
  side_only.push_back(mk_det(120, 150, 170, 195, 0.9f, 2));
  p = perc(0, 0.f);
  p.obstacle_count = nav_fuse_obstacles(v, 1, side_only, c, 0.08f, p.obstacles, 4);
  CHECK(p.obstacle_count == 1 && p.obstacles[0].side == NavSide::Right);
  NavDecision d2(base_cfg());
  for (int i = 0; i < 60; ++i, p.t_us += 33333) CHECK(!d2.update(p, &e));
  CHECK(d2.state() == NavState::Straight);
}

// ── 19) LK 光流:合成纹理平移(tx,ty)恢复;大位移/无特征判无效 ──
static void make_luma(std::vector<uint8_t>& buf, int w, int h, int shift_x, int shift_y) {
  buf.assign((size_t)w * h, 0);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int sx = std::clamp(x - shift_x, 0, w - 1);
      const int sy = std::clamp(y - shift_y, 0, h - 1);
      uint32_t v = (uint32_t)sx * 1949u + (uint32_t)sy * 1973u + (uint32_t)(sx * sy) * 17u;
      v ^= v >> 13;
      v *= 2654435761u;
      v ^= v >> 16;
      buf[(size_t)y * w + x] = (uint8_t)(v >> 24);
    }
  }
}

static void test_flow_lk() {
  FlowParams fp;
  fp.scale = 2;
  fp.levels = 3;
  fp.inlier_min = 0.3f;
  const int w = 160, h = 120;

  LkFlow flow;
  flow.configure(fp);
  std::vector<uint8_t> a, b;
  make_luma(a, w, h, 0, 0);
  make_luma(b, w, h, 4, -2);
  CHECK(!flow.compute(a.data(), w, h, w).ok);  // 首帧只建基准
  const FlowMotion m = flow.compute(b.data(), w, h, w);
  CHECK(m.ok);
  CHECK(std::fabs(m.dx - 4.f) <= 1.f);
  CHECK(std::fabs(m.dy + 2.f) <= 1.f);
  CHECK(m.points >= 8 && m.inlier >= 0.3f);

  LkFlow big;
  big.configure(fp);
  std::vector<uint8_t> c;
  make_luma(c, w, h, 60, 0);
  CHECK(!big.compute(a.data(), w, h, w).ok);
  CHECK(!big.compute(c.data(), w, h, w).ok);

  LkFlow flat;
  flat.configure(fp);
  std::vector<uint8_t> gray(w * h, 120);
  CHECK(!flat.compute(gray.data(), w, h, w).ok);
  CHECK(!flat.compute(a.data(), w, h, w).ok);
}

// ── 20) 浅目标角度放大与横向下限:头动误报的几何复现与闸门 ──
static void test_angle_floor() {
  // 16:9(1920x1080),锚点(0.5,1.0)。角度超限 ⇔ |off| > reach·H/W:
  // 最浅前视 reach≈0.111 时 45° 只需 |off|>6.25% 幅宽——小于直行死区 10%,
  // 旧逻辑会绕过死区强制播偏移(头动误报的精确复现点)
  const float ty = 1.0f - 0.111f;
  const float ang = nav_angle_deg(0.5f + 0.065f, ty, 0.5f, 1.0f, 1920, 1080);
  CHECK(ang > 45.f);
  GuideResult g;
  g.line_ok = true;  // 廊道连通且无障碍
  // 横向下限 0.10(与死区同量级):6.5% < 10% → 不当证据,不强制偏移
  CHECK(nav_prompt_classify(g, ang, 0.065f, 45.f, 0.10f) == PromptReason::None);
  // 真实急弯:深目标+大横向(off 0.20,reach 0.30 → ang≈59°)→ Angle 照常
  const float ang2 = nav_angle_deg(0.70f, 0.70f, 0.5f, 1.0f, 1920, 1080);
  CHECK(ang2 > 45.f);
  CHECK(nav_prompt_classify(g, ang2, 0.20f, 45.f, 0.10f) == PromptReason::Angle);
  // 截断路径分级:障碍/出域/浅区域不受横向下限约束
  GuideResult tb = g;
  tb.truncated = true;
  tb.blocked = true;
  CHECK(nav_prompt_classify(tb, 0.f, 0.f, 45.f, 0.10f) == PromptReason::Blocked);
  GuideResult tt = g;
  tt.truncated = true;
  CHECK(nav_prompt_classify(tt, 0.f, 0.f, 45.f, 0.10f) == PromptReason::Truncated);
  GuideResult sh;  // line_ok=false + truncated = 区域过浅
  sh.truncated = true;
  CHECK(nav_prompt_classify(sh, 0.f, 0.f, 45.f, 0.10f) == PromptReason::Shallow);
  // 角度公式本身:深目标同一横向偏差角度显著变小(放大效应随深度衰减)
  CHECK(nav_angle_deg(0.565f, 0.5f, 0.5f, 1.0f, 1920, 1080) < 20.f);
}

// ── 20b) 目标点 EMA(唯一平滑源):单帧尖峰只吸收 α,持续变化才收敛 ──
static void test_smoother_spike() {
  NavTargetSmoother s;
  GuideResult c0;  // 直走廊:目标居中
  c0.line_ok = true;
  c0.target_x_norm = 0.5f;
  c0.target_y_norm = 0.6f;
  s.update(c0, 0.25f);
  CHECK(s.init && near(s.offset(0.5f), 0.f));

  GuideResult spike = c0;  // 单帧头动:目标突跳到侧向(off 0.30)
  spike.target_x_norm = 0.8f;
  s.update(spike, 0.25f);
  CHECK(near(s.offset(0.5f), 0.075f));  // 只吸收 25%:够不到 0.10 横向下限
  CHECK(nav_prompt_classify(spike, s.angle_deg(0.5f, 1.0f, 1920, 1080), s.offset(0.5f), 45.f,
                            0.10f) == PromptReason::None);

  // 丢失/闪变帧不调 update:保持不重置
  CHECK(s.init && near(s.offset(0.5f), 0.075f));

  // 持续同向:收敛到真实目标,Angle 照常成为证据(真实偏离不被永久压制)
  for (int i = 0; i < 20; ++i) s.update(spike, 0.25f);
  CHECK(near(s.offset(0.5f), 0.30f, 1e-3f));
  const float ang = s.angle_deg(0.5f, 1.0f, 1920, 1080);
  CHECK(ang > 45.f);
  CHECK(nav_prompt_classify(spike, ang, s.offset(0.5f), 45.f, 0.10f) == PromptReason::Angle);
}

// ── 21) 导航几何元素:隐藏不画 / 参考点颜色分级(直行绿/强偏橙红/轻偏琥珀/停止红) /
//         虚拟连线/廊道 / 固定锚点半圆。
//         原"底部方向指示器"长方形面板已移除(状态/触发数值改由 rga_sink 左上角信息条
//         显示),面板位置不再画任何内容 —— 用底部中央透明断言锁定该行为。 ──
static void test_nav_indicator() {
  const int w = 1280, h = 720;
  std::vector<uint8_t> buf((size_t)w * h * 4, 0);
  RgbaView v{buf.data(), w, h, w};
  auto at = [&](int x, int y) { return *(const Bgra*)(buf.data() + ((size_t)y * w + x) * 4); };
  auto count_if = [&](bool (*pred)(Bgra), int xl, int xr) {
    int n = 0;
    for (int y = 0; y < h; ++y)
      for (int x = xl; x < xr; ++x)
        if (pred(at(x, y))) ++n;
    return n;
  };
  auto is_green = [](Bgra c) { return c.b < 120 && c.g > 180 && c.r < 120; };
  auto is_orange = [](Bgra c) { return c.b < 90 && c.g > 90 && c.g < 170 && c.r > 220; };
  auto is_amber = [](Bgra c) { return c.b < 60 && c.g > 160 && c.g < 215 && c.r > 220; };
  auto is_red = [](Bgra c) { return c.r > 200 && c.g < 90 && c.b < 90; };
  auto is_white = [](Bgra c) { return c.r > 225 && c.g > 225 && c.b > 225; };
  const double S = h / 1080.0;
  auto px = [&](double v) { return (int)std::lround(v * S); };
  const int x0 = (w - px(900)) / 2, y0 = h - px(40) - px(150);
  const int cx = x0 + px(900) / 2;
  const int span_x = (int)std::lround(0.40f * (w - 1)),
            span_y = std::min((int)std::lround(0.5f * (h - 1)), h - 1 - px(11));  // 区间线主行

  rgba_draw_nav_indicator(v, NavIndicator{});
  size_t nz = 0;
  for (uint8_t b : buf) nz += b != 0;
  CHECK(nz == 0);

  NavIndicator ni;
  ni.show = true;
  ni.state = NavState::Straight;
  ni.offset = 0.01f;
  ni.point_valid = true;
  ni.point_x = 0.5f;
  ni.point_y = 0.5f;
  ni.row_lo = 0.40f;
  ni.row_hi = 0.60f;
  rgba_draw_nav_indicator(v, ni);
  CHECK(at(cx, y0 + 50).a == 0);            // 长方形面板已删除:底部中央不再画
  CHECK(is_white(at(w / 2, span_y)));       // 参考点靶标白芯
  CHECK(is_green(at(span_x, span_y)));      // 直行:区间线/靶标绿
  CHECK(count_if(is_green, 0, w) > 500);

  std::fill(buf.begin(), buf.end(), 0);
  ni.state = NavState::VeerRight;
  ni.offset = 0.12f;  // > strong:强偏
  rgba_draw_nav_indicator(v, ni);
  CHECK(is_orange(at(span_x, span_y)));     // 强偏:参考点橙红
  CHECK(count_if(is_green, 0, w) < 100);

  std::fill(buf.begin(), buf.end(), 0);
  ni.state = NavState::VeerLeft;
  ni.offset = -0.03f;  // <= strong:轻偏
  rgba_draw_nav_indicator(v, ni);
  CHECK(is_amber(at(span_x, span_y)));      // 轻偏:琥珀
  CHECK(count_if(is_orange, 0, w) == 0);

  std::fill(buf.begin(), buf.end(), 0);
  ni.state = NavState::Stop;
  rgba_draw_nav_indicator(v, ni);
  CHECK(is_red(at(span_x, span_y)));        // 停止:红
  CHECK(count_if(is_green, 0, w) == 0);

  // 虚拟连线/廊道(半透明灰):line_ok 时画中线 + ±band_half 边线
  std::fill(buf.begin(), buf.end(), 0);
  ni.state = NavState::Straight;
  ni.line_ok = true;
  ni.anchor_x = 0.5f;
  ni.anchor_y = 1.0f;
  ni.band_half = 0.03f;
  ni.point_valid = true;
  ni.point_x = 0.5f;
  ni.point_y = 0.5f;
  rgba_draw_nav_indicator(v, ni);
  // 覆盖层存预乘色:中线 α=120 -> 150*120/255=71;边线 α=80 -> 47
  auto is_mid = [](Bgra c) { return c.r == 71 && c.g == 71 && c.b == 71 && c.a == 120; };
  auto is_edge = [](Bgra c) { return c.r == 47 && c.g == 47 && c.b == 47 && c.a == 80; };
  const int mid_x = w / 2, mid_y = (int)std::lround(0.75f * (h - 1));  // 连线中段
  const int bw = std::max(1, (int)std::lround(ni.band_half * (w - 1)));
  CHECK(is_mid(at(mid_x, mid_y)));
  CHECK(is_edge(at(mid_x - bw, mid_y)));  // 左廊道边线
  CHECK(is_edge(at(mid_x + bw, mid_y)));  // 右廊道边线
  CHECK(count_if(is_mid, 0, w) > 200);

  // 固定锚点半圆:圆心贴底边,填充 α=40(预乘 24)+ 弧线 α=120(预乘 71)
  std::fill(buf.begin(), buf.end(), 0);
  ni.anchor_radius = 0.05f;
  rgba_draw_nav_indicator(v, ni);
  const int ar = std::max(2, (int)std::lround(ni.anchor_radius * (w - 1)));
  const int acx = (int)std::lround(ni.anchor_x * (w - 1)), acy = h - 1;
  auto is_fill = [](Bgra c) { return c.r == 24 && c.g == 24 && c.b == 24 && c.a == 40; };
  CHECK(is_fill(at(acx, acy - ar / 2)));       // 半圆内部
  CHECK(is_mid(at(acx, acy - ar)));            // 弧顶
  CHECK(!is_fill(at(acx - ar - 4, acy - 2)));  // 半圆外不画
  ni.anchor_radius = 0.f;
}

int main() {
  test_corridor_scan();
  test_corridor_letterbox();
  test_corridor_kofn();
  test_corridor_connected_region();
  test_erase_det_boxes();
  test_line_check();
  test_line_check_consecutive_gap();
  test_region_lock();
  test_region_quality_gate();
  test_guide_select();
  test_decision_levels();
  test_decision_offset_prompt();
  test_decision_prompt_fail_closed();
  test_decision_geometry_bad();
  test_decision_prompt_tiers();
  test_decision_lost_hysteresis();
  test_decision_stop();
  test_decision_stop_block();
  test_decision_stop_hold();
  test_decision_left_deadband();
  test_decision_sensor_warn();
  test_decision_prompt_stop_recovery();
  test_decision_veer_schmitt();
  test_decision_stop_reentry();
  test_decision_no_flap();
  test_decision_throttle();
  test_decision_straight_repeat();
  test_row_span();
  test_fuse_obstacles();
  test_fuse_other_region();
  test_fuse_unknown_slot_priority();
  test_unknown_distance_blocking();
  test_fuse_stop_integration();
  test_flow_lk();
  test_angle_floor();
  test_smoother_spike();
  test_seg_margin_quality();
  test_anchor_bias_trim();
  test_decision_exit_ratio();
  test_nav_indicator();
  std::puts("test_nav OK");
  return 0;
}
