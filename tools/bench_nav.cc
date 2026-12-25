// 离线 NavStage 微基准:固定合成道路/障碍输入,测 NavStage::update / input_changed=false /
// NavDecision::update 的单帧 CPU 耗时。只用于版本间耗时对比,不进入产品热路径。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "aggregator/aggregator.h"
#include "decision.h"
#include "nav_stage.h"
#include "nav_types.h"

namespace {

int64_t now_us() {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

struct Stats {
  double mean = 0, p50 = 0, p95 = 0;
};

Stats summarize(std::vector<double>& v) {
  if (v.empty()) return {};
  std::sort(v.begin(), v.end());
  double sum = 0;
  for (double x : v) sum += x;
  Stats s;
  s.mean = sum / (double)v.size();
  s.p50 = v[v.size() * 50 / 100];
  s.p95 = v[std::min(v.size() - 1, v.size() * 95 / 100)];
  return s;
}

void fill_road_mask(std::vector<uint8_t>& mask, int w, int h) {
  mask.assign((size_t)w * h, 1);  // 1 = 非可行走背景
  // 模拟 1920x1080 letterbox 到 640x640:内容行 140..499,横向无 padding
  const int cy0 = 140, cy1 = 499;
  for (int y = cy0; y <= cy1; ++y) {
    const float yn = (float)(y - cy0) / (float)(cy1 - cy0);  // 0 远 -> 1 近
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
  c.strong = 0.124f;
  c.veer_exit_ratio = 0.5f;
  c.evidence_obs = 2;
  c.trust_hold_ms = 200;
  c.stop_enter_ms = 200;
  c.stop_exit_ms = 600;
  c.stop_hold_ms = 400;
  c.prompt_blocked_obs = 2;
  c.prompt_slow_obs = 3;
  c.event_min_interval_ms = 1800;
  c.stop_repeat_ms = 3000;
  c.straight_repeat_ms = 4000;
  c.stop_dist_m = 4.0f;
  c.stop_block = 0.5f;
  c.obstacle_side_thresh = 0.08f;
  c.max_result_age_ms = 1000;
  c.seg_min_margin = 150.f;
  c.line.anchor_cx = 0.591f;
  c.line.anchor_radius = 0.025f;
  c.line.max_angle_deg = 45.f;
  c.line.band_half = 0.015f;
  c.line.stride_rows = 2;
  c.line.min_reach_y = 0.05f;
  c.line.ema_alpha = 0.25f;
  c.line.fail_tol = 0.15f;
  c.line.angle_min_offset = 0.062f;
  return c;
}

Det make_det(float x1, float y1, float x2, float y2, float dist) {
  Det d{};
  d.x1 = x1; d.y1 = y1; d.x2 = x2; d.y2 = y2;
  d.score = 0.8f;
  d.cls = 0;
  d.dist = dist;
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::max(100, atoi(argv[1])) : 2000;
  const int warmup = std::max(50, iters / 20);

  // 固定 1920x1080 -> 640x640 letterbox 掩码 + 一帧障碍框
  const int mw = 640, mh = 640;
  const int fw = 1920, fh = 1080;
  std::vector<uint8_t> mask;
  fill_road_mask(mask, mw, mh);

  NavConfig cfg = make_cfg();
  NavStage nav;
  std::string err;
  if (!nav.setup(cfg, &err)) {
    std::fprintf(stderr, "setup failed: %s\n", err.c_str());
    return 1;
  }
  auto make_frame = [&](int64_t t_us, long seq, JoinedFrame& j) {
    j = JoinedFrame{};
    j.frame_seq = seq;
    j.t_capture = t_us * 1000;
    Result seg;
    seg.kind = ModelKind::Segmentation;
    seg.model_name = "seg";
    seg.frame_seq = seq;
    seg.t_capture_ns = t_us * 1000 - 10000000;  // 10ms age,保持 fresh
    seg.ok = true;
    seg.data.mask = mask;
    seg.data.mask_w = mw;
    seg.data.mask_h = mh;
    seg.data.num_classes = 5;
    const int mst = SegPost::kMarginStride;
    seg.data.seg_margin_w = SegPost::margin_grid_dim(mw, mst);
    seg.data.seg_margin_h = SegPost::margin_grid_dim(mh, mst);
    seg.data.seg_margin_stride = mst;
    seg.data.seg_margin.assign((size_t)seg.data.seg_margin_w * seg.data.seg_margin_h, 255);
    j.by_model["seg"] = std::move(seg);
    Result det;
    det.kind = ModelKind::Detection;
    det.model_name = "det";
    det.frame_seq = seq;
    det.t_capture_ns = seg.t_capture_ns;
    det.ok = true;
    det.data.dets.push_back(make_det(0.52f * fw, 0.48f * fh, 0.58f * fw, 0.78f * fh, 6.5f));
    det.data.dets.push_back(make_det(0.28f * fw, 0.40f * fh, 0.36f * fw, 0.62f * fh, 9.0f));
    j.by_model["det"] = std::move(det);
  };

  int64_t t_us = 100000000;
  JoinedFrame frame;
  make_frame(t_us, 1, frame);

  // 1) NavStage 全量路径
  for (int i = 0; i < warmup; ++i) {
    t_us += 33333;
    make_frame(t_us, i + 2, frame);
    NavEvent ev;
    nav.update(frame, fw, fh, t_us, &ev, true);
  }
  std::vector<double> full_us;
  full_us.reserve((size_t)iters);
  for (int i = 0; i < iters; ++i) {
    t_us += 33333;
    make_frame(t_us, 1000 + i, frame);
    const int64_t t0 = now_us();
    NavEvent ev;
    nav.update(frame, fw, fh, t_us, &ev, true);
    full_us.push_back((double)(now_us() - t0));
  }
  const Stats sfull = summarize(full_us);

  // 2) input_changed=false 复用几何路径
  NavStage nav_skip;
  if (!nav_skip.setup(cfg, &err)) {
    std::fprintf(stderr, "setup failed: %s\n", err.c_str());
    return 1;
  }
  make_frame(t_us, 5000, frame);
  NavEvent ev;
  nav_skip.update(frame, fw, fh, t_us, &ev, true);
  std::vector<double> skip_us;
  skip_us.reserve((size_t)iters);
  for (int i = 0; i < iters; ++i) {
    t_us += 33333;
    // 保持结果 fresh,但模拟没有新模型结果
    frame.by_model["seg"].t_capture_ns = t_us * 1000 - 10000000;
    frame.by_model["det"].t_capture_ns = frame.by_model["seg"].t_capture_ns;
    const int64_t t0 = now_us();
    nav_skip.update(frame, fw, fh, t_us, &ev, false);
    skip_us.push_back((double)(now_us() - t0));
  }
  const Stats sskip = summarize(skip_us);

  // 3) 决策状态机单独测(高迭代数便于看到亚微秒级改动)
  NavDecision dec(cfg);
  NavPerception p;
  p.valid = true;
  p.corridor_found = true;
  p.line_ok = true;
  p.point_valid = true;
  p.offset_norm = 0.02f;
  p.angle_deg = 2.f;
  p.prompt_reason = PromptReason::None;
  int64_t dt_us = 0;
  for (int i = 0; i < 2000; ++i) {
    dt_us += 33333;
    p.t_us = 200000000LL + dt_us;
    p.frame_seq = i;
    NavEvent dev;
    dec.update(p, &dev);
  }
  const int diters = std::max(20000, iters * 10);
  std::vector<double> dec_us;
  dec_us.reserve((size_t)diters);
  for (int i = 0; i < diters; ++i) {
    dt_us += 33333;
    p.t_us = 200000000LL + dt_us;
    p.frame_seq = 10000 + i;
    const int64_t t0 = now_us();
    NavEvent dev;
    dec.update(p, &dev);
    dec_us.push_back((double)(now_us() - t0));
  }
  const Stats sdec = summarize(dec_us);

  std::printf("iters=%d nav_full mean=%.1fus p50=%.1fus p95=%.1fus | "
              "nav_skip mean=%.1fus p50=%.1fus p95=%.1fus | "
              "decision mean=%.2fus p50=%.2fus p95=%.2fus\n",
              iters, sfull.mean, sfull.p50, sfull.p95, sskip.mean, sskip.p50, sskip.p95,
              sdec.mean, sdec.p50, sdec.p95);
  return 0;
}
