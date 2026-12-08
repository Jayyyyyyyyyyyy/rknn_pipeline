#pragma once
// NavStage:把聚合结果里的 seg 类别图喂给走廊扫描 + 决策,产出播报事件与横幅文本。
// 在 decode_loop 内联调用(纯 CPU,<0.2ms);时间戳由调用方注入,便于单测。
#include <memory>
#include <string>

#include "decision.h"
#include "flow_lk.h"  // FlowMotion
#include "nav_types.h"
#include "obstacle_fuse.h"
#include "offset_stab.h"
#include "path_scan.h"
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
      const PathScanResult s = nav_scan_path(v, cfg_.path_class, cfg_.row_top, cfg_.row_bottom,
                                             cfg_.check_rows, cfg_.check_min);
      perc_.valid = true;
      perc_.frame_seq = r->frame_seq;
      perc_.corridor_found = s.corridor_found;
      perc_.offset_norm = s.offset_norm;
      perc_.width_norm = s.width_norm;
      perc_.point_valid = s.corridor_found;
      perc_.point_x = s.center_norm;
      perc_.point_y = s.near_y_norm;
      perc_.row_lo = s.lo_norm;
      perc_.row_hi = s.hi_norm;
      // M3:同一 seg 结果在间隙帧上用光流外推;新结果融合并抑制跳变
      if (cfg_.stab.enable) {
        if (r->frame_seq != last_seg_seq_) {
          last_seg_seq_ = r->frame_seq;
          if (s.corridor_found)
            stab_.on_seg(s.offset_norm);
          else
            stab_.on_lost();
        } else if (flow && flow->ok && frame_w > 0) {
          stab_.on_frame(true, flow->dx / (float)frame_w);
        }
        if (s.corridor_found) perc_.offset_norm = stab_.offset();
      }
      // M2:障碍融合(Det::dist 由 annotate_depth 在聚合后填入)
      scratch_.clear();
      for (auto& kv : j.by_model) {
        const Result& dres = kv.second;
        if (!dres.ok || dres.kind == ModelKind::Segmentation || dres.kind == ModelKind::Depth)
          continue;
        scratch_.insert(scratch_.end(), dres.data.dets.begin(), dres.data.dets.end());
      }
      perc_.obstacle_count = nav_fuse_obstacles(v, cfg_.path_class, scratch_, s,
                                                cfg_.obstacle_side_thresh, perc_.obstacles, 4);
    }
    return dec_->update(perc_, ev);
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
  std::vector<Det> scratch_;  // 多模型 det 合并缓冲(复用,避免每帧分配)
};
