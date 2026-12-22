#pragma once
// NavStage:把聚合结果里的 seg 类别图喂给锚点区域锁定 + 连线引导 + 决策,产出播报事件。
// 数据流(每帧):
//   det 合并(多模型) -> 类别图擦除 det 框(guide/corridor 用)
//   -> nav_lock_region(固定锚点半圆锁定可行走连通域) -> nav_corridor_scan(锁定区域行扫描)
//   -> nav_guide_select(区域最深点 + 廊道校验,角度超限/截断提示偏移)
//   -> nav_fuse_obstacles(原始类别图,占道比/侧向) -> NavDecision(滞回状态机)
// 在 decode_loop 内联调用(纯 CPU);时间戳由调用方注入,便于单测。
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "corridor.h"
#include "decision.h"
#include "flow_lk.h"  // FlowMotion
#include "guide.h"
#include "nav_types.h"
#include "obstacle.h"
#include "offset_stab.h"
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
    stab_.configure(cfg_.stab.jump, cfg_.stab.accept);
    if (!cfg_.stab.enable) stab_.reset();
    last_seg_seq_ = -1;
    return true;
  }

  // 每帧调用;flow 可为空(稳像关闭或无光流)。返回 true = 产生新播报事件(*ev 有效)
  bool update(const JoinedFrame& j, int frame_w, int frame_h, int64_t now_us,
              const FlowMotion* flow, NavEvent* ev) {
    const bool dbg = std::getenv("RKNN_NAV_DEBUG") != nullptr;
    const Result* r = find_seg(j);
    const bool fresh =
        r && r->ok && !r->data.mask.empty() && r->data.mask_w > 0 && r->data.mask_h > 0 &&
        r->t_capture_ns > 0 &&
        now_us - r->t_capture_ns / 1000 <= (int64_t)cfg_.max_result_age_ms * 1000;
    perc_ = NavPerception{};
    perc_.t_us = now_us;
    if (fresh) {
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
      RegionLock rl;
      if (cfg_.line.enable) {
        // 固定锚点半圆锁定可行走连通域;目标点与廊道都只在这块区域里取
        rl = nav_lock_region(v, cfg_.path_class, as, &region_buf_, &flood_stack_);
        if (rl.found) {
          PathMaskView vr = v;
          vr.mask = region_buf_.data();
          c = nav_corridor_scan(vr, kRegionClass, cfg_.row_top, cfg_.row_bottom,
                                cfg_.check_rows, cfg_.check_min);
          NavLineParams lp;
          lp.band_half = cfg_.line.band_half;
          lp.stride_rows = cfg_.line.stride_rows;
          lp.min_reach_y = cfg_.line.min_reach_y;
          lp.max_angle_deg = cfg_.line.max_angle_deg;
          lp.fail_ratio_tol = std::clamp(cfg_.line.fail_tol, 0.f, 1.f);
          const PathMaskBounds mb = nav_mask_bounds(v);
          lp.anchor_skip_px = (int)std::lround(as.radius * mb.src_w * mb.sx);
          g = nav_guide_select(vr, scratch_, c, as, lp);
        }
        perc_.offset_norm = g.offset_norm;
        perc_.line_ok = g.line_ok;
        perc_.line_blocked = g.blocked;
        perc_.offset_prompt = g.offset_prompt;
        perc_.line_truncated = g.truncated;
        perc_.prompt_offset = g.prompt_offset;
        perc_.angle_deg = g.angle_deg;
        perc_.point_valid = g.line_ok;
        perc_.point_x = g.target_x_norm;
        perc_.point_y = g.target_y_norm;
        perc_.row_lo = g.lo_norm;
        perc_.row_hi = g.hi_norm;
        perc_.anchor_x = as.cx;
        perc_.anchor_y = as.cy;
        perc_.anchor_radius = as.radius;
      } else {
        c = nav_corridor_scan(v, cfg_.path_class, cfg_.row_top, cfg_.row_bottom, cfg_.check_rows,
                              cfg_.check_min);
        // 退化:近端行走廊中点相对画面中心的偏移
        perc_.offset_norm = c.anchor_x - 0.5f;
        perc_.point_valid = c.found;
        perc_.point_x = c.anchor_x;
        perc_.point_y = c.anchor_y;
        perc_.row_lo = c.anchor_lo;
        perc_.row_hi = c.anchor_hi;
        perc_.anchor_x = c.anchor_x;
        perc_.anchor_y = c.anchor_y;
      }
      perc_.valid = true;
      perc_.frame_seq = r->frame_seq;
      perc_.corridor_found = c.found;
      perc_.width_norm = c.found ? c.anchor_hi - c.anchor_lo : 0.f;

      // 视觉目标点 EMA:分割逐帧变动时连线不抖;决策侧 offset 仍走下方稳像
      if (cfg_.line.enable && g.line_ok) {
        if (!ema_init_) {
          ema_px_ = g.target_x_norm;
          ema_py_ = g.target_y_norm;
          ema_init_ = true;
        } else if (cfg_.line.ema_alpha > 0.f) {
          const float a = std::min(1.f, cfg_.line.ema_alpha);
          ema_px_ += (g.target_x_norm - ema_px_) * a;
          ema_py_ += (g.target_y_norm - ema_py_) * a;
        }
        perc_.point_x = ema_px_;
        perc_.point_y = ema_py_;
      } else {
        ema_init_ = false;
      }

      // 稳像:同一 seg 结果在间隙帧上用光流外推;新结果融合并抑制跳变
      if (cfg_.stab.enable) {
        if (r->frame_seq != last_seg_seq_) {
          last_seg_seq_ = r->frame_seq;
          if (c.found)
            stab_.on_seg(perc_.offset_norm);
          else
            stab_.on_lost();
        } else if (flow && flow->ok && frame_w > 0) {
          stab_.on_frame(true, flow->dx / (float)frame_w);
        }
        if (c.found) perc_.offset_norm = stab_.offset();
      }

      perc_.obstacle_count =
          nav_fuse_obstacles(v_raw, cfg_.path_class, scratch_, c, cfg_.obstacle_side_thresh,
                             perc_.obstacles, 4);

      if (dbg) {
        fprintf(stderr,
                "[nvd] seq=%lld region=%d overlap=%d px=%d found=%d anchor=(%.3f,%.3f) "
                "w=%.3f far_y=%.3f\n",
                (long long)perc_.frame_seq, rl.found ? 1 : 0, rl.overlap_px, rl.region_px,
                c.found ? 1 : 0, perc_.anchor_x, perc_.anchor_y, perc_.width_norm, c.far_y);
        if (cfg_.line.enable)
          fprintf(stderr,
                  "[nvl] ok=%d prompt=%d trunc=%d blocked=%d row=%d ang=%.1f off=%.4f "
                  "tgt=(%.3f,%.3f) band=[%.3f,%.3f]\n",
                  g.line_ok ? 1 : 0, g.offset_prompt ? 1 : 0, g.truncated ? 1 : 0,
                  g.blocked ? 1 : 0, g.picked_row, g.angle_deg, g.offset_norm, g.target_x_norm,
                  g.target_y_norm, g.lo_norm, g.hi_norm);
        for (int i = 0; i < perc_.obstacle_count; ++i) {
          const NavObstacle& o = perc_.obstacles[i];
          fprintf(stderr, "[nvo] i=%d side=%s dist=%.2f block=%.2f cx=%.3f cls=%d\n", i,
                  nav_side_name(o.side), o.dist_m, o.block_ratio, o.cx_norm, o.cls);
        }
      }
    }
    const bool emitted = dec_->update(perc_, ev);
    if (dbg && emitted)
      fprintf(stderr, "[nvs] seq=%lld st=%s side=%s off=%.4f dist=%.2f cls=%d\n",
              (long long)ev->frame_seq, nav_state_name(ev->state), nav_side_name(ev->side),
              ev->offset_norm, ev->dist_m, ev->cls);
    return emitted;
  }

  NavState display_state() const { return dec_ ? dec_->state() : NavState::Straight; }
  float ema_offset() const { return dec_ ? dec_->ema_offset() : 0.f; }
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
  OffsetStab stab_;
  int64_t last_seg_seq_ = -1;
  std::vector<Det> scratch_;      // 多模型 det 合并缓冲(复用,避免每帧分配)
  std::vector<uint8_t> mask_erased_;  // 擦除 det 框后的类别图副本(复用)
  std::vector<uint8_t> region_buf_;   // 锚点半圆锁定的连通域(1=锁定区域)
  std::vector<int> flood_stack_;      // 连通域展开栈(复用)
  float ema_px_ = 0.f, ema_py_ = 0.f;  // 视觉目标点 EMA 状态
  bool ema_init_ = false;
};
