// nav 单测:走廊行扫描(letterbox/k-of-n/内容区裁剪) + 决策状态机
// (双阈值/时间基滞回/STOP 仲裁/告警/节流/不抖动)。
// 全部 header-only(nav_types/path_scan/decision),x86 免链接直接跑。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "decision.h"
#include "nav_types.h"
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

  std::vector<uint8_t> ml(200 * 200, 2);
  fill_rect(ml, 200, 40, 100, 80, 199, 1);
  auto vl = id_view(ml, 200, 200);
  auto rl = nav_scan_path(vl, 1, 0.5f, 1.0f, 3, 2);
  CHECK(rl.corridor_found);
  CHECK(near(rl.offset_norm, -0.2f));  // 中心 60 -> 60/200-0.5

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

  std::vector<uint8_t> b(200 * 200, 0);
  fill_rect(b, 200, 80, 0, 120, 180, 1);  // 采样行 199/189 无效,178 有效 -> k-of-n 失败
  auto vb = id_view(b, 200, 200);
  auto rb = nav_scan_path(vb, 1, 0.5f, 1.0f, 3, 2);
  CHECK(!rb.corridor_found);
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
  return c;
}

// ── 4) 双阈值:强偏 -> TURN(Warn),轻偏 -> 稍偏(Info),直行无事件 ──
static void test_decision_levels() {
  {
    NavDecision d(base_cfg());
    NavEvent e;
    CHECK(d.update(perc(0, -0.05f), &e));
    CHECK(e.state == NavState::VeerLeft && e.side == NavSide::Left);
    CHECK(e.urgency == NavUrgency::Warn);
    CHECK(std::strcmp(nav_event_text(e), "向左转") == 0);
  }
  {
    NavDecision d(base_cfg());
    NavEvent e;
    CHECK(d.update(perc(0, -0.012f), &e));
    CHECK(e.state == NavState::VeerLeft && e.urgency == NavUrgency::Info);
    CHECK(std::strcmp(nav_event_text(e), "稍向左") == 0);
  }
  {
    NavDecision d(base_cfg());
    NavEvent e;
    CHECK(d.update(perc(0, 0.05f), &e));
    CHECK(e.state == NavState::VeerRight && e.urgency == NavUrgency::Warn);
    CHECK(std::strcmp(nav_event_text(e), "向右转") == 0);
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

  // 宽障碍:bbox 中心偏出正前方,但 block_ratio 达标 -> 也 STOP
  NavDecision d2(c);
  auto p = perc(0, 0.f);
  p.obstacle_count = 1;
  p.obstacles[0] = mk_ob(1.2f, NavSide::Left, 0.6f);
  bool got = false;
  for (int i = 0; i < 30 && !got; ++i) got = d2.update(p, &e), p.t_us += 33333;
  CHECK(got && e.state == NavState::Stop);

  // 远障碍(dist > stop_dist)不触发
  NavDecision d3(c);
  auto q = perc(0, 0.f);
  q.obstacle_count = 1;
  q.obstacles[0] = mk_ob(3.0f, NavSide::Center, 0.f);
  for (int i = 0; i < 30; ++i) {
    CHECK(!d3.update(q, &e));
    q.t_us += 33333;
  }
  CHECK(d3.state() == NavState::Straight);
}

// ── 7) 感知无效 2s -> 只发一次 SENSOR_WARN ──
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
  }
  CHECK(n == 1);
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

int main() {
  test_scan_center_shift();
  test_scan_letterbox();
  test_scan_kofn();
  test_decision_levels();
  test_decision_lost_hysteresis();
  test_decision_stop();
  test_decision_sensor_warn();
  test_decision_no_flap();
  test_decision_throttle();
  std::puts("test_nav OK");
  return 0;
}
