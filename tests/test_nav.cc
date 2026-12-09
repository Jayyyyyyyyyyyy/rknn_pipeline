// nav 单测:走廊行扫描(letterbox/k-of-n/内容区裁剪) + 障碍融合(侧向/占道比)
// + 决策状态机(双阈值/时间基滞回/STOP 仲裁/告警/节流/不抖动)。
// 全部 header-only(nav_types/path_scan/obstacle_fuse/decision),x86 免链接直接跑。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "decision.h"
#include "flow_lk.h"
#include "nav_indicator.h"
#include "nav_types.h"
#include "obstacle_fuse.h"
#include "offset_stab.h"
#include "path_scan.h"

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

// ── 1) 居中 / 左偏 / 宽度(identity letterbox) ──
static void test_scan_center_shift() {
  std::vector<uint8_t> m(200 * 200, 2);     // 背景类 2
  fill_rect(m, 200, 80, 100, 120, 199, 1);  // 类 1 = 道路(测试非 0 类别)
  auto v = id_view(m, 200, 200);
  auto r = nav_scan_path(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(r.corridor_found);
  CHECK(r.rows_valid == 10);
  CHECK(near(r.offset_norm, 0.f));
  CHECK(near(r.width_norm, 41.f / 200.f));
  // 参考点原始值:区间中点/端点/采样行
  CHECK(near(r.center_norm, 0.5f));
  CHECK(near(r.lo_norm, 0.4f));
  CHECK(near(r.hi_norm, 0.6f));
  CHECK(near(r.near_y_norm, 1.f));

  std::vector<uint8_t> ml(200 * 200, 2);
  fill_rect(ml, 200, 40, 100, 80, 199, 1);
  auto vl = id_view(ml, 200, 200);
  auto rl = nav_scan_path(vl, 1, 0.5f, 1.0f, 3, 2);
  CHECK(rl.corridor_found);
  CHECK(near(rl.offset_norm, -0.2f));  // 中心 60 -> 60/200-0.5
  CHECK(near(rl.center_norm, 0.3f));

  // 用错类别扫描 -> 找不到
  auto r0 = nav_scan_path(v, 0, 0.5f, 1.0f, 3, 2);
  CHECK(!r0.corridor_found);
}

// ── 2) letterbox:1920x1080 -> 640x640,内容区 rows 140..499,偏移按原图归一化 ──
static void test_scan_letterbox() {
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
  auto r = nav_scan_path(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(r.corridor_found);
  CHECK(near(r.offset_norm, 0.f));                 // 中心 320 -> 原图 960 = 画面中心
  CHECK(near(r.width_norm, 141.f * 3.f / 1920.f));  // mask 141px / (1/3) = 423 原图像素
  CHECK(near(r.center_norm, 0.5f));
  CHECK(near(r.lo_norm, 750.f / 1920.f, 2e-4f));   // (250-0)*3/1920
  CHECK(near(r.hi_norm, 1170.f / 1920.f, 2e-4f));  // (390)*3/1920

  // 只在 padding 里画道路 -> 内容区扫描应忽略
  std::vector<uint8_t> mp(640 * 640, 0);
  fill_rect(mp, 640, 0, 0, 639, 139, 1);  // 顶部 padding 带
  PathMaskView vp;
  vp.mask = mp.data();
  vp.w = vp.h = 640;
  vp.lb = lb;
  auto rp = nav_scan_path(vp, 1, 0.5f, 1.0f, 3, 2);
  CHECK(!rp.corridor_found);
}

// ── 3) k-of-n:单行(最底部)缺失不判丢失;两行缺失判丢失 ──
static void test_scan_kofn() {
  std::vector<uint8_t> a(200 * 200, 0);
  fill_rect(a, 200, 80, 0, 120, 190, 1);  // 有效行止于 190:采样行 199 无效,189/178 有效
  auto va = id_view(a, 200, 200);
  auto ra = nav_scan_path(va, 1, 0.5f, 1.0f, 3, 2);
  CHECK(ra.corridor_found);
  CHECK(ra.rows_valid >= 2);
  CHECK(ra.near_row == 1);  // 最近有效行是 i=1(row 189)
  CHECK(near(ra.near_y_norm, 17.f / 18.f, 3e-3f));  // 1.0 - 0.5/9

  std::vector<uint8_t> b(200 * 200, 0);
  fill_rect(b, 200, 80, 0, 120, 180, 1);  // 采样行 199/189 无效,178 有效 -> k-of-n 失败
  auto vb = id_view(b, 200, 200);
  auto rb = nav_scan_path(vb, 1, 0.5f, 1.0f, 3, 2);
  CHECK(!rb.corridor_found);
}

// ── 3b) 连通域吸附:绿化带对面的零散路面不参与区间/误差 ──
static void test_scan_connected_region() {
  std::vector<uint8_t> m(200 * 200, 0);
  fill_rect(m, 200, 80, 0, 120, 199, 1);  // 脚下主走廊(中心 100)
  fill_rect(m, 200, 10, 0, 30, 199, 1);   // 远处另一块可行区,与主走廊断开
  auto v = id_view(m, 200, 200);
  auto r = nav_scan_path(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(r.corridor_found);
  CHECK(r.rows_valid == 10);         // 每行都能吸到主走廊
  CHECK(near(r.center_norm, 0.5f));  // 不被 10..30 拉偏
  CHECK(near(r.offset_norm, 0.f));
  CHECK(near(r.lo_norm, 0.4f) && near(r.hi_norm, 0.6f));
  CHECK(near(r.width_norm, 41.f / 200.f));

  // 底行多段时按画面中心选种子:取"脚下"那块
  std::vector<uint8_t> ms(200 * 200, 0);
  fill_rect(ms, 200, 20, 0, 50, 199, 1);    // 左远块(中心 35)
  fill_rect(ms, 200, 120, 0, 160, 199, 1);  // 脚下块(中心 140)
  auto vs = id_view(ms, 200, 200);
  auto rs = nav_scan_path(vs, 1, 0.5f, 1.0f, 3, 2);
  CHECK(rs.corridor_found);
  CHECK(near(rs.center_norm, 0.7f));
  CHECK(near(rs.lo_norm, 0.6f) && near(rs.hi_norm, 0.8f));
}

// ── 决策辅助 ──
static NavPerception perc(int64_t t_us, float offset, bool corridor = true) {
  NavPerception p;
  p.valid = true;
  p.t_us = t_us;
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
  return c;
}

// ── 4) 双阈值:强偏/轻偏都播"向左前方偏移";直行无事件 ──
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
    CHECK(std::strcmp(nav_event_text(e), "向左前方偏移") == 0);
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

// ── 5) 走廊丢失滞回:500ms 才报丢失;恢复 300ms 才解除 ──
static void test_decision_lost_hysteresis() {
  NavConfig c = base_cfg();
  c.lost_enter_ms = 500;
  c.lost_exit_ms = 300;
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 10; ++i, t += 33333) CHECK(!d.update(perc(t, 0.f), &e));

  const int64_t lost_start = t;
  bool got = false;
  for (int i = 0; i < 40 && !got; ++i, t += 33333) {
    got = d.update(perc(t, 0.f, false), &e);
    if (got) {
      CHECK(t - lost_start >= 500000);  // 未到 500ms 不许报
      CHECK(e.state == NavState::CorridorLost && e.urgency == NavUrgency::Warn);
    }
  }
  CHECK(got);

  const int64_t found_start = t;
  bool recovered = false;
  for (int i = 0; i < 40 && !recovered; ++i, t += 33333) {
    if (d.update(perc(t, 0.f), &e)) {
      recovered = true;
      CHECK(t - found_start >= 300000);  // 恢复需满 300ms
      CHECK(e.state == NavState::Straight);
    } else if (t - found_start < 300000) {
      CHECK(d.state() == NavState::CorridorLost);  // 恢复期内保持丢失状态
    }
  }
  CHECK(recovered);
}

// ── 6) STOP 滞回:近距阻挡 200ms 进(CRITICAL),解除需 600ms ──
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

  const int64_t clear_start = t;
  for (int i = 0; i < 40 && !(t - clear_start >= 600000); ++i, t += 33333) {
    d.update(perc(t, 0.f), &e);  // 无障碍:退出需满 600ms,期间保持 STOP
    if (t - clear_start < 600000) CHECK(d.state() == NavState::Stop);
  }
  d.update(perc(t, 0.f), &e);
  CHECK(d.state() == NavState::Straight);

  // 侧向障碍(即使 block_ratio 很高)不 STOP:交给偏移播报绕行
  NavDecision d2(c);
  auto p = perc(0, 0.f);
  p.obstacle_count = 1;
  p.obstacles[0] = mk_ob(1.2f, NavSide::Left, 0.9f);
  bool got = false;
  for (int i = 0; i < 30; ++i) got = d2.update(p, &e) || got, p.t_us += 33333;
  CHECK(!got && d2.state() == NavState::Straight);

  // 远障碍(dist > stop_dist)不触发
  NavDecision d3(c);
  auto q = perc(0, 0.f);
  q.obstacle_count = 1;
  q.obstacles[0] = mk_ob(c.stop_dist_m + 1.0f, NavSide::Center, 0.f);
  for (int i = 0; i < 30; ++i) {
    CHECK(!d3.update(q, &e));
    q.t_us += 33333;
  }
  CHECK(d3.state() == NavState::Straight);
}

// ── 7) 感知无效 2s -> 只发一次 SENSOR_WARN,且状态切到告警态;恢复后回正常 ──
static void test_decision_sensor_warn() {
  NavConfig c = base_cfg();
  NavDecision d(c);
  NavEvent e;
  int n = 0;
  for (int i = 0; i < 80; ++i) {  // ~2.6s 无效
    NavPerception p;
    p.valid = false;
    p.t_us = i * 33333;
    if (d.update(p, &e)) {
      ++n;
      CHECK(e.state == NavState::SensorWarn && e.urgency == NavUrgency::Warn);
    }
    CHECK(d.state() == NavState::SensorWarn);  // 横幅/指示器读 state(),必须同步
  }
  CHECK(n == 1);

  // 感知恢复:回到正常状态并播报一次,不卡在告警态
  bool recovered = false;
  for (int i = 0; i < 10 && !recovered; ++i) {
    NavPerception p = perc((80 + i) * 33333, 0.f);
    if (d.update(p, &e)) {
      recovered = true;
      CHECK(e.state == NavState::Straight);
    }
  }
  CHECK(recovered);
  CHECK(d.state() == NavState::Straight);
}

// ── 8b) 施密特触发:进入偏移用 deadband,回直行要降到 0.6*deadband ──
static void test_decision_veer_schmitt() {
  NavDecision d(base_cfg());
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 30; ++i, t += 33333) d.update(perc(t, 0.035f), &e);
  CHECK(d.state() == NavState::VeerRight);

  // 回落到 0.025:低于 deadband(0.03)但高于退出阈值(0.018) -> 保持偏移,零事件
  int n = 0;
  for (int i = 0; i < 60; ++i, t += 33333)
    if (d.update(perc(t, 0.025f), &e)) ++n;
  CHECK(n == 0);
  CHECK(d.state() == NavState::VeerRight);

  // 回到 0.010:跌破退出阈值 -> 直行并播报
  bool got = false;
  for (int i = 0; i < 60 && !got; ++i, t += 33333)
    got = d.update(perc(t, 0.010f), &e);
  CHECK(got && e.state == NavState::Straight);
}

// ── 9c) STOP 重入必播:节流窗口内被抑制的中间状态,不能让下一次 STOP 静默 ──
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

  // 障碍消失 ~1s:退出 STOP 回直行,但直行事件被 1.8s 节流抑制(不播)
  for (int i = 0; i < 30; ++i, t += 33333) d.update(perc(t, 0.f), &e);
  CHECK(d.state() == NavState::Straight);

  // 再次遇阻:必须立刻播 STOP,不能等 stop_repeat_ms(3s)兜底
  bool second = false;
  for (int i = 0; i < 30 && !second; ++i, t += 33333) second = d.update(with_ob(t), &e);
  CHECK(second && e.state == NavState::Stop);
  CHECK(t - t_stop < 3000000);
}

// ── 8) 抖动抑制:死区内来回摆 -> 状态不翻、零事件 ──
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

// ── 9) 全局节流:1.8s 内的非 CRITICAL 事件抑制,超时后恢复 ──
static void test_decision_throttle() {
  NavConfig c = base_cfg();
  c.event_min_interval_ms = 1800;
  c.lost_enter_ms = 500;
  c.lost_exit_ms = 300;
  NavDecision d(c);
  NavEvent e;
  int64_t t = 0;
  for (int i = 0; i < 10; ++i, t += 33333) d.update(perc(t, 0.f), &e);

  // 丢失并播报(~500ms 后)
  bool lost_ev = false;
  for (int i = 0; i < 40 && !lost_ev; ++i, t += 33333) lost_ev = d.update(perc(t, 0.f, false), &e);
  CHECK(lost_ev);

  // 恢复:状态解除但事件被节流抑制
  const int64_t t_emit_lost = t - 33333;
  bool suppressed = true;
  for (int i = 0; i < 40; ++i, t += 33333) {
    if (d.update(perc(t, 0.f), &e)) {
      // 恢复事件若在 1.8s 窗口内出现即为节流失效
      CHECK(t - t_emit_lost >= 1800000);
      suppressed = false;
      break;
    }
  }
  CHECK(!suppressed || d.state() == NavState::Straight);
}

// ── 9b) 直行周期播报:首个直行帧立即播,随后按 straight_repeat_ms 重播;
//       偏移状态播"向左/右前方偏移",veer 期间不重播直行 ──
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
  CHECK(std::strcmp(nav_event_text(e), "向左前方偏移") == 0);
  int extra = 0;
  for (int i = 0; i < 90; ++i) {
    t += 33333;
    if (d2.update(perc(t, -0.06f), &e)) ++extra;
  }
  CHECK(extra == 0);  // 偏移持续时去重后静默
}

// ── 10) 障碍底边行的走廊区间(任意 y;底边被遮挡时向上探) ──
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

  // 连通段:同行的远处零散路面不把 corridor 撑宽;参考点落在那段时才取那段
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

// ── 11) 障碍融合:侧向 / block_ratio / 深度排序 / 过滤 / pose 跳过 ──
static void test_fuse_obstacles() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 60, 0, 140, 199, 1);  // 走廊 x=60..140
  auto v = id_view(m, 200, 200);
  auto scan = nav_scan_path(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(scan.corridor_found);

  std::vector<Det> dets;
  dets.push_back(mk_det(80, 150, 120, 195, 1.2f, 1));   // 正前方,block=(0.6-0.4)/0.4
  dets.push_back(mk_det(150, 150, 190, 195, 1.4f, 2));  // 右侧贴边,无交叠 -> 过滤
  dets.push_back(mk_det(20, 150, 180, 195, 2.5f, 3));   // 宽障碍横断,block 封顶 1
  dets.push_back(mk_det(120, 150, 170, 195, 0.9f, 4));  // 右偏但占道 0.25
  dets.push_back(mk_det(80, 150, 120, 195, -1.f, 5));   // 无深度 -> 排最后
  dets.push_back(mk_det(80, 150, 120, 195, 1.0f, 6));
  dets.back().nk = 1;  // pose 关键点框跳过

  NavObstacle obs[4];
  const int n = nav_fuse_obstacles(v, 1, dets, scan, 0.08f, obs, 4);
  CHECK(n == 4);
  CHECK(near(obs[0].dist_m, 0.9f) && obs[0].side == NavSide::Right);
  CHECK(near(obs[0].block_ratio, 0.25f));
  CHECK(near(obs[1].dist_m, 1.2f) && obs[1].side == NavSide::Center);
  CHECK(near(obs[1].block_ratio, 0.5f));
  CHECK(near(obs[2].dist_m, 2.5f) && obs[2].side == NavSide::Center);
  CHECK(near(obs[2].block_ratio, 1.f));
  CHECK(obs[3].dist_m < 0.f && obs[3].side == NavSide::Center);

  // 空探测列表 / 无效视图兜底
  std::vector<Det> none;
  CHECK(nav_fuse_obstacles(v, 1, none, scan, 0.08f, obs, 4) == 0);
}

// ── 11b) 障碍在另一片可行区(路侧停车):以脚下走廊为准,不算挡路 ──
static void test_fuse_other_region() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 80, 0, 120, 199, 1);  // 脚下走廊
  fill_rect(m, 200, 0, 0, 30, 199, 1);    // 与其不连通的另一片可行类区域
  auto v = id_view(m, 200, 200);
  auto scan = nav_scan_path(v, 1, 0.5f, 1.0f, 3, 2);
  CHECK(scan.corridor_found);
  std::vector<Det> dets;
  dets.push_back(mk_det(0, 150, 30, 195, 3.0f, 5));  // 停在那片区域的车
  NavObstacle obs[4];
  CHECK(nav_fuse_obstacles(v, 1, dets, scan, 0.08f, obs, 4) == 0);
}

// ── 12) 融合 -> 决策闭环:正前方 1.2m 触发 STOP;右侧占道 0.25m 不触发 ──
static void test_fuse_stop_integration() {
  std::vector<uint8_t> m(200 * 200, 2);
  fill_rect(m, 200, 60, 0, 140, 199, 1);
  auto v = id_view(m, 200, 200);
  auto scan = nav_scan_path(v, 1, 0.5f, 1.0f, 3, 2);

  std::vector<Det> dets;
  dets.push_back(mk_det(80, 150, 120, 195, 1.2f, 1));
  NavPerception p = perc(0, 0.f);
  p.obstacle_count = nav_fuse_obstacles(v, 1, dets, scan, 0.08f, p.obstacles, 4);
  CHECK(p.obstacle_count == 1);
  NavDecision d(base_cfg());
  NavEvent e;
  bool got = false;
  for (int i = 0; i < 30 && !got; ++i, p.t_us += 33333) got = d.update(p, &e);
  CHECK(got && e.state == NavState::Stop && e.urgency == NavUrgency::Critical);
  CHECK(near(e.dist_m, 1.2f) && e.side == NavSide::Center);
  CHECK(std::strcmp(nav_event_text(e), "停止,前方有障碍") == 0);

  // 右侧占道 0.25 的近障碍(0.9m):侧向+窄,不满足挡路 -> 不 STOP
  std::vector<Det> side_only;
  side_only.push_back(mk_det(120, 150, 170, 195, 0.9f, 2));
  p = perc(0, 0.f);
  p.obstacle_count = nav_fuse_obstacles(v, 1, side_only, scan, 0.08f, p.obstacles, 4);
  CHECK(p.obstacle_count == 1 && p.obstacles[0].side == NavSide::Right);
  NavDecision d2(base_cfg());
  for (int i = 0; i < 60; ++i, p.t_us += 33333) CHECK(!d2.update(p, &e));
  CHECK(d2.state() == NavState::Straight);
}

// ── 13) LK 光流:合成纹理平移(tx,ty)恢复;大位移/无特征判无效 ──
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
  CHECK(std::fabs(m.dx - 4.f) <= 1.f);   // 源帧像素
  CHECK(std::fabs(m.dy + 2.f) <= 1.f);
  CHECK(m.points >= 8 && m.inlier >= 0.3f);

  // 大位移(> max_disp_norm*帧宽)判无效
  LkFlow big;
  big.configure(fp);
  std::vector<uint8_t> c;
  make_luma(c, w, h, 60, 0);
  CHECK(!big.compute(a.data(), w, h, w).ok);
  CHECK(!big.compute(c.data(), w, h, w).ok);

  // 基准帧无角点(纯色)-> 下一帧无法跟踪
  LkFlow flat;
  flat.configure(fp);
  std::vector<uint8_t> gray(w * h, 120);
  CHECK(!flat.compute(gray.data(), w, h, w).ok);
  CHECK(!flat.compute(a.data(), w, h, w).ok);
}

// ── 14) 偏移稳定器:光流外推 / 单次跳变抑制 / 连续跳变接受 / 抖动收敛 ──
static void test_offset_stab() {
  OffsetStab s;
  s.configure(0.06f, 0.6f);
  s.on_seg(0.10f);
  CHECK(near(s.offset(), 0.10f));
  for (int i = 0; i < 5; ++i) s.on_frame(true, 0.01f);
  CHECK(near(s.offset(), 0.15f));  // 光流外推 5 帧
  s.on_seg(0.15f);                 // 与预测一致:保持
  CHECK(near(s.offset(), 0.15f));

  // 单次大跳变(掩码闪变):只小步修正,不跟随
  s.on_seg(-0.20f);
  CHECK(s.offset() > 0.0f);
  // 连续第二次大偏差:真实变化,直接接受
  s.on_seg(-0.20f);
  CHECK(near(s.offset(), -0.20f));

  // 光流失效时不外推
  OffsetStab f;
  f.configure(0.06f, 0.6f);
  f.on_seg(0.10f);
  f.on_frame(false, 0.05f);
  CHECK(near(f.offset(), 0.10f));

  // 抖动抑制:原始值交替 ±0.02,输出幅度显著缩小(稳态约 0.43 倍)
  OffsetStab j;
  j.configure(0.06f, 0.6f);
  j.on_seg(0.f);
  float max_out = 0.f;
  for (int i = 0; i < 40; ++i) {
    j.on_seg((i & 1) ? 0.02f : -0.02f);
    if (i >= 10) max_out = std::max(max_out, std::fabs(j.offset()));
  }
  CHECK(max_out < 0.012f);
}

// ── 15) 导航指示器:隐藏不画 / 直行绿箭头 / 偏移侧倾 + 颜色分级 / 停止暂停图标 ──
static void test_nav_indicator() {
  const int w = 1280, h = 720;  // S=2/3 → 面板 600x100,底边距 27px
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
  const int cx = x0 + px(900) / 2, bar_y = y0 + px(150) - px(26);

  // 隐藏:一个像素都不画
  rgba_draw_nav_indicator(v, NavIndicator{});
  size_t nz = 0;
  for (uint8_t b : buf) nz += b != 0;
  CHECK(nz == 0);

  // 直行:箭头立正为绿色,游标贴中心;附参考点(区间线 + 白芯靶标)
  NavIndicator ni;
  ni.show = true;
  ni.state = NavState::Straight;
  ni.offset = 0.01f;  // 死区内:箭头仍回正
  ni.point_valid = true;
  ni.point_x = 0.5f;
  ni.point_y = 0.5f;
  ni.row_lo = 0.40f;
  ni.row_hi = 0.60f;
  rgba_draw_nav_indicator(v, ni);
  CHECK(is_green(at(cx, y0 + 50 - 1 - 18)));  // 箭杆(中心上方)
  CHECK(is_white(at(cx, bar_y + 1)));         // 游标白芯在中心
  CHECK(is_white(at(w / 2, h / 2)));          // 参考点白芯
  CHECK(is_green(at((int)std::lround(0.40f * (w - 1)), h / 2)));  // 区间线左端
  CHECK(count_if(is_orange, 0, w) == 0);
  CHECK(count_if(is_green, 0, w) > 500);

  // 右偏强(>strong):箭头右倾 + 橙红,游标明显在中心右侧
  std::fill(buf.begin(), buf.end(), 0);
  ni.point_valid = false;
  ni.state = NavState::VeerRight;
  ni.offset = 0.12f;
  rgba_draw_nav_indicator(v, ni);
  const int nR = count_if(is_orange, cx, w), nL = count_if(is_orange, 0, cx);
  CHECK(nR > 100 && nR > nL * 2);
  const int kx_r = cx + (int)std::lround(0.12f / 0.15f * (px(900) / 2 - px(56)));
  CHECK(is_white(at(kx_r, bar_y + 1)));
  CHECK(count_if(is_green, 0, w) < 100);  // 仅死区绿带,不再有绿色箭头

  // 左偏轻(deadband~strong):琥珀色,游标在中心左侧
  std::fill(buf.begin(), buf.end(), 0);
  ni.state = NavState::VeerLeft;
  ni.offset = -0.03f;
  rgba_draw_nav_indicator(v, ni);
  const int kx_l = cx - (int)std::lround(0.03f / 0.15f * (px(900) / 2 - px(56)));
  CHECK(is_amber(at(kx_l - 6, bar_y + 1)));  // 游标外圈(白芯半径内缩)
  CHECK(is_white(at(kx_l, bar_y + 1)));
  CHECK(count_if(is_orange, 0, w) == 0);

  // 停止:红色暂停圆 + 白竖杠
  std::fill(buf.begin(), buf.end(), 0);
  ni.state = NavState::Stop;
  rgba_draw_nav_indicator(v, ni);
  const int cy = y0 + 50 - 3;
  CHECK(is_red(at(cx, cy)));
  CHECK(is_white(at(cx - 6, cy)));
  CHECK(is_white(at(cx + 6, cy)));
  CHECK(count_if(is_green, 0, w) == 0);  // 停止不画绿色箭头
}

int main() {
  test_scan_center_shift();
  test_scan_letterbox();
  test_scan_kofn();
  test_scan_connected_region();
  test_decision_levels();
  test_decision_lost_hysteresis();
  test_decision_stop();
  test_decision_sensor_warn();
  test_decision_no_flap();
  test_decision_veer_schmitt();
  test_decision_throttle();
  test_decision_stop_reentry();
  test_decision_straight_repeat();
  test_row_span();
  test_fuse_obstacles();
  test_fuse_other_region();
  test_fuse_stop_integration();
  test_flow_lk();
  test_offset_stab();
  test_nav_indicator();
  std::puts("test_nav OK");
  return 0;
}
