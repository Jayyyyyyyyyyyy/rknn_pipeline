#pragma once
// NavStage:把聚合结果里的 seg 类别图喂给锚点区域锁定 + 连线引导 + 决策,产出播报事件。
// 数据流(每帧):
//   det 合并(多模型) -> 类别图擦除 det 框
//   -> nav_lock_region(固定锚点半圆锁定可行走连通域) -> nav_corridor_scan(锁定区域行扫描)
//   -> nav_guide_select(区域最深点 + 廊道校验,逐帧原始几何量)
//   -> 目标点向量 EMA(唯一平滑源;丢失/闪变期保持不重置)
//   -> 由 EMA 目标统一派生 angle/offset/prompt_reason —— 判定与显示是同一条线
//   -> nav_fuse_obstacles(原始类别图,占道比/侧向) -> NavDecision(滞回状态机)
// 光流不参与决策(已降级为诊断线程,见 pipeline flow_loop);nav 不感知光流存在。
// 在 decode_loop 内联调用(纯 CPU);时间戳由调用方注入,便于单测。
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "corridor.h"
#include "decision.h"
#include "guide.h"
#include "nav_types.h"
#include "obstacle.h"
#include "target_ema.h"
#include "../core/types.h"  // JoinedFrame / Result / ModelKind

class NavStage {
 public:
  bool setup(const NavConfig& c, std::string* err) {
    cfg_ = c;
    if (cfg_.path_class < 0 || cfg_.path_class > 255) {
      if (err) *err = "nav.path_class 越界(0~255)";
      return false;
    }
    if (cfg_.row_top >= cfg_.row_bottom) {
      if (err) *err = "nav.rows: top 必须小于 bottom";
      return false;
    }
    dec_ = std::make_unique<NavDecision>(cfg_);
    smoother_.reset();
    return true;
  }

  // 每帧调用。返回 true = 产生新播报事件(*ev 有效)
  // input_changed=false:本帧没有任何模型新结果(聚合快照与上帧相同),跳过
  // 擦除/区域锁定/扫描/引导的重复 CPU 计算,沿用缓存的几何量,仍更新决策滞回时间基
  bool update(const JoinedFrame& j, int frame_w, int frame_h, int64_t now_us, NavEvent* ev,
              bool input_changed = true) {
    const bool dbg = std::getenv("RKNN_NAV_DEBUG") != nullptr;
    const Result* r = find_seg(j);
    const int64_t cap_us = r && r->t_capture_ns > 0 ? r->t_capture_ns / 1000 : 0;
    const bool fresh =
        r && r->ok && !r->data.mask.empty() && r->data.mask_w > 0 && r->data.mask_h > 0 &&
        cap_us > 0 && now_us - cap_us <= (int64_t)cfg_.max_result_age_ms * 1000;
    if (!fresh) {
      perc_ = NavPerception{};
      perc_.t_us = now_us;
      geom_valid_ = false;
    } else if (!input_changed && geom_valid_) {
      perc_.t_us = now_us;
      perc_.seg_age_ms = (int)((now_us - cap_us) / 1000);
    } else {
      perc_ = NavPerception{};
      perc_.t_us = now_us;
      perc_.seg_age_ms = (int)((now_us - cap_us) / 1000);
      PathMaskView v;
      v.mask = r->data.mask.data();
      v.w = r->data.mask_w;
      v.h = r->data.mask_h;
      v.lb = nav_mask_letterbox(frame_w, frame_h, v.w, v.h);
      const PathMaskView v_raw = v;

      // det 合并(多模型,Segmentation/Depth 除外),先于擦除与融合
      scratch_.clear();
      for (auto& kv : j.by_model) {
        const Result& dres = kv.second;
        if (!dres.ok || dres.kind == ModelKind::Segmentation || dres.kind == ModelKind::Depth)
          continue;
        scratch_.insert(scratch_.end(), dres.data.dets.begin(), dres.data.dets.end());
      }

      // seg 会把车辆大侧面误判为可行类:走廊扫描与连线校验用擦除 det 框后的类别图,
      // 障碍融合必须用原始图(障碍占住的地面要算进走廊宽)
      const uint8_t fill = cfg_.path_class == 255 ? 254 : 255;
      v.mask = nav_erase_det_boxes(v, scratch_, fill, &mask_erased_);

      AnchorSpec as;
      as.cx = cfg_.line.anchor_cx;
      as.cy = 1.0f;
      as.radius = cfg_.line.anchor_radius;

      CorridorResult c;
      GuideResult g;
      RegionLock rl = nav_lock_region(v, cfg_.path_class, as, &region_buf_, &flood_stack_,
                                       &region_visited_);
      if (rl.found) {
        PathMaskView vr = v;
        vr.mask = region_buf_.data();
        c = nav_corridor_scan(vr, kRegionClass, cfg_.row_top, cfg_.row_bottom, cfg_.check_rows,
                              cfg_.check_min);
        NavLineParams lp;
        lp.band_half = cfg_.line.band_half;
        lp.stride_rows = cfg_.line.stride_rows;
        lp.min_reach_y = cfg_.line.min_reach_y;
        lp.fail_ratio_tol = std::clamp(cfg_.line.fail_tol, 0.f, 1.f);
        const PathMaskBounds mb = nav_mask_bounds(v);
        lp.anchor_skip_px = (int)std::lround(as.radius * mb.src_w * mb.sx);
        g = nav_guide_select(vr, scratch_, c, as, lp);
      }

      // 目标点向量 EMA:唯一平滑源(丢失/闪变期保持不重置,替代旧跳变抑制);
      // 判定量统一从 EMA 目标派生(显示画的和决策判的是同一条线)。
      // 测量与几何共用同一锚点:安装偏置标定直接右移 anchor_cx(yaml,实测 +0.091),
      // off/角度/区域锁定/连线/绘制全在一个中心上
      if (g.line_ok) smoother_.update(g, cfg_.line.ema_alpha);
      const float off = smoother_.offset(as.cx);
      const float ang = smoother_.angle_deg(as.cx, as.cy, frame_w > 0 ? frame_w : 1,
                                            frame_h > 0 ? frame_h : 1);

      perc_.valid = true;
      perc_.frame_seq = r->frame_seq;
      perc_.corridor_found = c.found;
      perc_.width_norm = c.found ? c.anchor_hi - c.anchor_lo : 0.f;
      perc_.line_ok = g.line_ok;
      perc_.offset_norm = off;
      perc_.angle_deg = ang;
      perc_.raw_angle_deg = g.angle_deg;
      perc_.point_valid = smoother_.init;
      perc_.point_x = smoother_.init ? smoother_.px : as.cx;
      perc_.point_y = smoother_.init ? smoother_.py : as.cy;
      perc_.row_lo = g.lo_norm;
      perc_.row_hi = g.hi_norm;

      // 强制偏移原因分级(decision 按 reason 双档计时;几何含义见 target_ema.h)
      perc_.prompt_reason = nav_prompt_classify(g, ang, off, cfg_.line.max_angle_deg,
                                                cfg_.line.angle_min_offset);
      const PromptReason reason = perc_.prompt_reason;

      perc_.obstacle_count =
          nav_fuse_obstacles(v_raw, cfg_.path_class, scratch_, c, cfg_.obstacle_side_thresh,
                             perc_.obstacles, 4);

      if (dbg) {
        fprintf(stderr,
                "[nvd] seq=%lld age=%dms region=%d overlap=%d px=%d found=%d "
                "w=%.3f far_y=%.3f\n",
                (long long)perc_.frame_seq, perc_.seg_age_ms, rl.found ? 1 : 0, rl.overlap_px,
                rl.region_px, c.found ? 1 : 0, perc_.width_norm, c.far_y);
        fprintf(stderr,
                "[nvl] ok=%d reason=%s trunc=%d blocked=%d row=%d raw_ang=%.1f ema_ang=%.1f "
                "off=%+.4f tgt=(%.3f,%.3f) band=[%.3f,%.3f] prompt_ms=%lld\n",
                g.line_ok ? 1 : 0, nav_prompt_reason_name(reason), g.truncated ? 1 : 0,
                g.blocked ? 1 : 0, g.picked_row, g.angle_deg, ang, off, perc_.point_x,
                perc_.point_y, g.lo_norm, g.hi_norm,
                (long long)(dec_ ? dec_->prompt_streak_ms(now_us) : 0));
        for (int i = 0; i < perc_.obstacle_count; ++i) {
          const NavObstacle& o = perc_.obstacles[i];
          fprintf(stderr, "[nvo] i=%d side=%s dist=%.2f block=%.2f cx=%.3f cls=%d\n", i,
                  nav_side_name(o.side), o.dist_m, o.block_ratio, o.cx_norm, o.cls);
        }
      }
      geom_valid_ = true;
    }
    const bool emitted = dec_->update(perc_, ev);
    if (dbg && emitted)
      fprintf(stderr, "[nvs] seq=%lld st=%s side=%s off=%.4f reason=%s dist=%.2f cls=%d\n",
              (long long)ev->frame_seq, nav_state_name(ev->state), nav_side_name(ev->side),
              ev->offset_norm, nav_prompt_reason_name(perc_.prompt_reason), ev->dist_m, ev->cls);
    return emitted;
  }

  NavState display_state() const { return dec_ ? dec_->state() : NavState::Straight; }
  const NavPerception& perception() const { return perc_; }

 private:
  const Result* find_seg(const JoinedFrame& j) const {
    if (!cfg_.model.empty()) {
      auto it = j.by_model.find(cfg_.model);
      if (it != j.by_model.end()) return &it->second;
    }
    for (auto& kv : j.by_model)
      if (kv.second.kind == ModelKind::Segmentation) return &kv.second;
    return nullptr;
  }

  NavConfig cfg_;
  std::unique_ptr<NavDecision> dec_;
  NavPerception perc_;
  std::vector<Det> scratch_;      // 多模型 det 合并缓冲(复用,避免每帧分配)
  std::vector<uint8_t> mask_erased_;  // 擦除 det 框后的类别图副本(复用)
  std::vector<uint8_t> region_buf_;   // 锚点半圆锁定的连通域(1=锁定区域)
  std::vector<int> flood_stack_;      // 连通域展开栈(复用)
  std::vector<int> region_visited_;   // 上次锁定展开访问过的行段 (y,x0,x1) 三元组(增量清理/转换)
  bool geom_valid_ = false;           // perc_ 里的几何量是否可复用
  NavTargetSmoother smoother_;        // 目标点 EMA(唯一平滑源)
};
