// NavStage 统一信任预算/观测证据单测:正常更新、单帧坏帧 coasting、
// 持续坏观测确认故障、连续好观测确认恢复、accepted_seg_seq 冻结。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "aggregator/aggregator.h"
#include "nav_types.h"
#include "nav_stage.h"

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

void fill_road_mask(std::vector<uint8_t>& mask, int w, int h) {
  mask.assign((size_t)w * h, 1);  // 1 = 非可行走背景
  const int cy0 = 140, cy1 = 499;  // 1920x1080 letterbox 到 640x640
  for (int y = cy0; y <= cy1; ++y) {
    const float yn = (float)(y - cy0) / (float)(cy1 - cy0);
    const float cx = (0.591f + 0.035f * std::sin(yn * 2.4f)) * (float)w;
    const float half = (0.085f + 0.055f * yn) * (float)w;
    const int x0 = std::max(0, (int)std::lround(cx - half));
    const int x1 = std::min(w - 1, (int)std::lround(cx + half));
    std::memset(mask.data() + (size_t)y * w + x0, 0, (size_t)(x1 - x0 + 1));
  }
}

NavConfig make_cfg() {
  NavConfig c;
  c.enable = true;
  c.model = "seg";
  c.path_class = 0;
  c.row_top = 0.50f;
  c.row_bottom = 1.00f;
  c.check_rows = 3;
  c.check_min = 2;
  c.deadband = 0.062f;
  c.left_deadband = 0.08f;
  c.strong = 0.124f;
  c.event_min_interval_ms = 0;
  c.stop_repeat_ms = 0;
  c.straight_repeat_ms = 0;
  c.evidence_obs = 2;
  c.median_window = 3;
  c.trust_hold_ms = 200;
  c.obs_jump_max = 0.08f;
  c.obs_drop_ratio = 0.5f;
  c.prompt_blocked_obs = 2;
  c.prompt_slow_obs = 3;
  c.stop_enter_ms = 200;
  c.stop_exit_ms = 600;
  c.stop_hold_ms = 400;
  c.stop_dist_m = 4.0f;
  c.stop_block = 0.5f;
  c.obstacle_side_thresh = 0.08f;
  c.max_result_age_ms = 1000;
  c.seg_min_margin = 120.f;
  c.det_max_age_ms = 500;
  c.det_pair_wait_ms = 80;
  c.line.anchor_cx = 0.591f;
  c.line.anchor_radius = 0.025f;
  c.line.max_angle_deg = 45.f;
  c.line.band_half = 0.015f;
  c.line.stride_rows = 2;
  c.line.min_reach_y = 0.05f;
  c.line.ema_alpha = 0.25f;
  c.line.fail_tol = 0.05f;
  c.line.max_fail_run = 1;
  c.line.min_anchor_width = 0.02f;
  c.line.min_overlap_frac = 0.04f;
  c.line.min_region_frac = 0.0005f;
  c.line.angle_min_offset = 0.062f;
  return c;
}

}  // namespace

int main() {
  const int mw = 640, mh = 640;
  const int mst = SegPost::kMarginStride;
  const int gw = SegPost::margin_grid_dim(mw, mst);
  const int gh = SegPost::margin_grid_dim(mh, mst);
  std::vector<uint8_t> road;
  fill_road_mask(road, mw, mh);
  std::vector<uint8_t> blank((size_t)mw * mh, 1);

  NavConfig cfg = make_cfg();
  NavStage nav;
  std::string err;
  CHECK(nav.setup(cfg, &err));

  int64_t t_us = 100000000;
  long seq = 0;
  auto feed = [&](const std::vector<uint8_t>& mask, uint8_t margin_val, int64_t dt_us,
                  bool check_new_obs = true) {
    t_us += dt_us;
    const long fs = check_new_obs ? seq : seq - 1;
    JoinedFrame j;
    j.frame_seq = fs;
    Result seg;
    seg.kind = ModelKind::Segmentation;
    seg.model_name = "seg";
    seg.frame_seq = fs;
    seg.t_capture_ns = (t_us - 10000) * 1000LL;  // 10ms age
    seg.ok = true;
    seg.data.mask = mask;
    seg.data.mask_w = mw;
    seg.data.mask_h = mh;
    seg.data.num_classes = 5;
    seg.data.seg_margin_w = gw;
    seg.data.seg_margin_h = gh;
    seg.data.seg_margin_stride = mst;
    seg.data.seg_margin.assign((size_t)gw * gh, margin_val);
    j.by_model["seg"] = std::move(seg);
    NavEvent ev;
    const bool emitted = nav.update(j, 1920, 1080, t_us, &ev, check_new_obs);
    if (check_new_obs) ++seq;
    return std::make_pair(emitted, ev);
  };

  // 1) 正常序列:接受态推进
  auto r = feed(road, 240, 66666);
  (void)r;
  CHECK(nav.accepted_seg_seq() == 0);
  CHECK(nav.display_state() == NavState::Straight);
  for (int i = 1; i <= 3; ++i) feed(road, 240, 66666);
  CHECK(nav.accepted_seg_seq() == 3);
  CHECK(!nav.coasting());

  // 2) 单帧空白:不触发 CorridorLost,沿用上次接受态(coasting),overlay seq 冻结
  const long frozen = nav.accepted_seg_seq();
  feed(blank, 240, 66666);
  CHECK(nav.coasting());
  CHECK(nav.accepted_seg_seq() == frozen);
  CHECK(nav.display_state() == NavState::Straight);
  feed(road, 240, 66666);
  CHECK(!nav.coasting());
  CHECK(nav.accepted_seg_seq() == seq - 1);
  CHECK(nav.display_state() == NavState::Straight);

  // 3) 单帧低 margin:同样只 coasting,不闪 SensorWarn
  feed(road, 10, 66666);
  CHECK(nav.coasting());
  CHECK(nav.display_state() != NavState::SensorWarn);
  feed(road, 240, 66666);
  CHECK(!nav.coasting());
  CHECK(nav.display_state() == NavState::Straight);

  // 4) 连续坏帧超信任预算 -> 确认 CorridorLost
  feed(blank, 240, 66666);
  CHECK(nav.coasting());
  feed(blank, 240, 66666);
  CHECK(nav.coasting());
  feed(blank, 240, 33333, false);
  feed(blank, 240, 33333, false);  // 距上次接受观测 ~198ms,仍 <=200ms
  CHECK(nav.coasting());
  feed(blank, 240, 33333, false);  // > 200ms,信任预算耗尽
  CHECK(!nav.coasting());
  CHECK(nav.display_state() == NavState::CorridorLost);
  CHECK(nav.perception().fault == NavFaultReason::GeometryLost);

  // 5) 单帧好观测不够恢复;连续第 2 个好观测确认恢复
  feed(road, 240, 66666);
  CHECK(nav.display_state() == NavState::CorridorLost);
  feed(road, 240, 66666);
  CHECK(nav.display_state() == NavState::Straight);
  CHECK(nav.accepted_seg_seq() == seq - 1);

  // 6) 单帧低 margin 持续 -> SensorWarn(LowMargin)
  feed(road, 10, 66666);
  feed(road, 10, 66666);
  feed(road, 10, 33333, false);
  feed(road, 10, 33333, false);
  feed(road, 10, 33333, false);
  CHECK(nav.display_state() == NavState::SensorWarn);
  CHECK(nav.perception().fault == NavFaultReason::LowMargin);
  feed(road, 240, 66666);
  feed(road, 240, 66666);
  CHECK(nav.display_state() == NavState::Straight);

  std::puts("test_trust OK");
  return 0;
}
