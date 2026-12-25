#pragma once
// NavStage:把聚合结果里的 seg 类别图喂给锚点区域锁定 + 连线引导 + 决策,产出播报事件。
// 统一时间尺度(Trust-Budget / Evidence):
//   seg 新帧 + 同采集帧 det -> 候选观测(区域/走廊/引导/质量/margin)
//   -> 2-of-3 中位数离群门控 -> 接受态 + 目标 EMA
//   -> 单帧缺测/离群:信任预算(trust_hold_ms)内沿用上次接受态(coasting),不报错
//   -> 连续坏观测超预算才确认故障(GeometryLost->CorridorLost / LowMargin/Stale->SensorWarn)
//   -> 连续 evidence_obs 个好观测确认恢复
//   -> NavDecision(证据计数 + 障碍危险旁路)
// 光流不参与决策(已降级为诊断线程,见 pipeline flow_loop);nav 不感知光流存在。
// 在 decode_loop 内联调用(纯 CPU);时间戳由调用方注入,便于单测。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "corridor.h"
#include "decision.h"
#include "guide.h"
#include "nav_types.h"
#include "obstacle.h"
#include "seg_quality.h"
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
    reset_tracking();
    smoother_.reset();
    return true;
  }

  // 每帧调用。返回 true = 产生新播报事件(*ev 有效)
  bool update(const JoinedFrame& j, int frame_w, int frame_h, int64_t now_us, NavEvent* ev,
              bool input_changed = true) {
    (void)input_changed;  // 是否处理由 seg 帧号/信任状态决定,避免 det 错帧触发闪烁
    const bool dbg = std::getenv("RKNN_NAV_DEBUG") != nullptr;
    const Result* r = find_seg(j);
    const int64_t cap_us = r && r->t_capture_ns > 0 ? r->t_capture_ns / 1000 : 0;
    const bool fresh =
        r && r->ok && !r->data.mask.empty() && r->data.mask_w > 0 && r->data.mask_h > 0 &&
        cap_us > 0 && now_us - cap_us <= (int64_t)cfg_.max_result_age_ms * 1000;

    // 检测结果新鲜度 + 同采集帧配对检查(det/seg 的 t_capture_ns 来自同一 Frame::share)
    bool det_ok = true;
    bool have_det = false;
    bool have_det_same = false;
    for (auto& kv : j.by_model) {
      const Result& dres = kv.second;
      if (dres.kind != ModelKind::Detection && dres.kind != ModelKind::SmallObject) continue;
      have_det = true;
      if (r && r->t_capture_ns > 0 && dres.t_capture_ns == r->t_capture_ns)
        have_det_same = true;
      const int64_t age_us =
          dres.t_capture_ns > 0 ? now_us - dres.t_capture_ns / 1000
                                : (int64_t)cfg_.det_max_age_ms + 1;
      if (!dres.ok || dres.t_capture_ns <= 0 ||
          age_us > (int64_t)cfg_.det_max_age_ms * 1000 ||
          age_us < -(int64_t)cfg_.det_max_age_ms * 1000) {
        det_ok = false;
      }
    }

    const int64_t trust_us = (int64_t)std::max(0, cfg_.trust_hold_ms) * 1000;
    const int ev_n = std::max(1, cfg_.evidence_obs);
    if (!started_ && !fault_active_ && !accepted_valid_) {
      if (first_update_us_ == 0) first_update_us_ = now_us;
      if ((!fresh || !det_ok) && now_us - first_update_us_ <= trust_us) {
        perc_.t_us = now_us;  // 启动等待首个模型结果,不在 frame=-1 误报 SensorWarn
        return false;
      }
    }

    auto enter_fault = [&](NavFaultReason reason, float fault_margin, int fault_cells) {
      fault_active_ = true;
      accepted_valid_ = false;
      recovery_good_obs_ = 0;
      bad_obs_ = 0;
      last_bad_reason_ = reason;
      hist_n_ = 0;
      pending_valid_ = false;
      smoother_.reset();
      NavPerception np{};
      np.t_us = now_us;
      np.seg_age_ms = (int)age_from_cap(cap_us, now_us);
      np.frame_seq = r ? r->frame_seq : last_seg_seq_;
      np.fault = reason;
      np.coasting = false;
      np.fresh_ok = fresh;
      np.det_ok = det_ok;
      if (reason == NavFaultReason::GeometryLost) {
        // 区域/走廊质量失败:decision 走 CorridorLost
        np.valid = true;
        np.geometry_ok = false;
        np.corridor_found = false;
        np.margin_ok = true;
      } else {
        // 低置信/观测离群/过期:decision 走 SensorWarn
        np.valid = false;
        np.margin_ok = reason != NavFaultReason::LowMargin;
        if (reason == NavFaultReason::LowMargin) {
          np.seg_margin_mean = fault_margin;
          np.seg_margin_cells = fault_cells;
        }
        if (reason == NavFaultReason::SegStale) np.fresh_ok = false;
        if (reason == NavFaultReason::DetStale) np.det_ok = false;
      }
      perc_ = np;
      if (dbg)
        fprintf(stderr, "[nvh] seq=%lld age=%dms fault=%s\n", (long long)np.frame_seq,
                np.seg_age_ms, nav_fault_reason_name(reason));
    };

    auto coast_hold = [&](NavFaultReason reason) {
      if (!accepted_valid_) return;
      perc_ = accepted_perc_;
      perc_.t_us = now_us;
      perc_.seg_age_ms = (int)age_from_cap(cap_us, now_us);
      perc_.coasting = true;
      perc_.fault = reason;
      perc_.fresh_ok = fresh;
      perc_.det_ok = det_ok;
      if (dbg)
        fprintf(stderr, "[nvh] seq=%lld age=%dms hold=coast reason=%s\n",
                (long long)perc_.frame_seq, perc_.seg_age_ms, nav_fault_reason_name(reason));
    };

    auto reject_obs = [&](NavFaultReason reason, float fault_margin = -1.f, int fault_cells = 0) {
      if (fault_active_) {
        recovery_good_obs_ = 0;
        last_bad_reason_ = reason;
        perc_.t_us = now_us;
        if (cap_us > 0) perc_.seg_age_ms = (int)age_from_cap(cap_us, now_us);
        return;
      }
      if (!accepted_valid_) {
        enter_fault(reason, fault_margin, fault_cells);
        return;
      }
      ++bad_obs_;
      last_bad_reason_ = reason;
      if (now_us - last_good_us_ <= trust_us)
        coast_hold(reason);
      else
        enter_fault(reason, fault_margin, fault_cells);
    };

    bool waited_det = false;
    const bool new_seg = r && (!started_ || r->frame_seq != last_seg_seq_);
    if (!fresh || !det_ok) {
      const NavFaultReason reason =
          !fresh ? NavFaultReason::SegStale : NavFaultReason::DetStale;
      if (fault_active_) {
        recovery_good_obs_ = 0;
        last_bad_reason_ = reason;
        perc_.t_us = now_us;
        if (cap_us > 0) perc_.seg_age_ms = (int)age_from_cap(cap_us, now_us);
        perc_.fresh_ok = fresh;
        perc_.det_ok = det_ok;
        perc_.fault = reason;
        if (dbg)
          fprintf(stderr, "[nvh] seq=%lld age=%dms hold=fault reason=%s\n",
                  (long long)perc_.frame_seq, perc_.seg_age_ms, nav_fault_reason_name(reason));
      } else if (accepted_valid_ && now_us - last_good_us_ <= trust_us) {
        coast_hold(reason);
      } else {
        enter_fault(reason, -1.f, 0);
      }
    } else if (!new_seg) {
      // 同一 seg 帧:det/depth 后到不重算几何,避免跨帧组合反复触发丢路
      perc_.t_us = now_us;
      if (cap_us > 0) perc_.seg_age_ms = (int)age_from_cap(cap_us, now_us);
    } else {
      // seg 新帧:等同一采集帧的 det 结果一个短窗口,超时才退化用最近 det
      bool wait_det = false;
      if (have_det && !have_det_same && started_ && !fault_active_ && accepted_valid_) {
        const int64_t wait_us = (int64_t)std::max(0, cfg_.det_pair_wait_ms) * 1000;
        if (pending_seg_t_cap_ns_ != r->t_capture_ns) {
          pending_seg_t_cap_ns_ = r->t_capture_ns;
          pending_seg_t0_us_ = now_us;
        }
        if (now_us - pending_seg_t0_us_ < wait_us) wait_det = true;
      }
      if (wait_det) {
        waited_det = true;
        perc_.t_us = now_us;
        if (cap_us > 0) perc_.seg_age_ms = (int)age_from_cap(cap_us, now_us);
        if (dbg)
          fprintf(stderr, "[nvh] seq=%lld age=%dms wait=det_pair\n", (long long)r->frame_seq,
                  perc_.seg_age_ms);
      } else {
        pending_seg_t_cap_ns_ = 0;
        last_seg_seq_ = r->frame_seq;
        started_ = true;

        PathMaskView v;
        v.mask = r->data.mask.data();
        v.w = r->data.mask_w;
        v.h = r->data.mask_h;
        v.lb = nav_mask_letterbox(frame_w, frame_h, v.w, v.h);
        const PathMaskView v_raw = v;

        // det 合并(多模型,Segmentation/Depth 除外);同帧配对成功时只取同帧 det
        scratch_.clear();
        const bool only_same_det = have_det && have_det_same;
        for (auto& kv : j.by_model) {
          const Result& dres = kv.second;
          if (!dres.ok || dres.kind == ModelKind::Segmentation || dres.kind == ModelKind::Depth)
            continue;
          if (only_same_det && dres.t_capture_ns != r->t_capture_ns) continue;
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
        RegionQuality q;
        RegionLock rl = nav_lock_region(v, cfg_.path_class, as, &region_buf_, &flood_stack_,
                                         &region_visited_);
        if (rl.found) {
          PathMaskView vr = v;
          vr.mask = region_buf_.data();
          c = nav_corridor_scan(vr, kRegionClass, cfg_.row_top, cfg_.row_bottom, cfg_.check_rows,
                                cfg_.check_min);
          q = nav_check_region_quality(rl, c, v.w, v.h, cfg_.line.min_anchor_width,
                                       cfg_.line.min_overlap_frac, cfg_.line.min_region_frac);
        }
        float margin_mean = -1.f;
        int margin_cells = 0;
        bool margin_ok = true;
        if (q.ok) {
          margin_mean = nav_seg_margin_mean(r->data.seg_margin.data(), r->data.seg_margin_w,
                                            r->data.seg_margin_h, r->data.seg_margin_stride,
                                            v, region_buf_.data(), &margin_cells, 1);
          if (cfg_.seg_min_margin > 0.f)
            margin_ok = margin_cells > 0 && margin_mean >= cfg_.seg_min_margin;
        }
        const bool basic_ok = q.ok && margin_ok;
        if (basic_ok) {
          PathMaskView vr = v;
          vr.mask = region_buf_.data();
          NavLineParams lp;
          lp.band_half = cfg_.line.band_half;
          lp.stride_rows = cfg_.line.stride_rows;
          lp.min_reach_y = cfg_.line.min_reach_y;
          lp.fail_ratio_tol = std::clamp(cfg_.line.fail_tol, 0.f, 1.f);
          lp.max_fail_run = cfg_.line.max_fail_run;
          const PathMaskBounds mb = nav_mask_bounds(v);
          lp.anchor_skip_px = (int)std::lround(as.radius * mb.src_w * mb.sx);
          g = nav_guide_select(vr, scratch_, c, as, lp);
        }

        ObsMetrics cand{};
        if (basic_ok) {
          cand.tx = g.target_x_norm;
          cand.ty = g.target_y_norm;
          cand.width = c.found ? c.anchor_hi - c.anchor_lo : 0.f;
          cand.area = q.region_frac;
          cand.margin = margin_mean;
          cand.far_y = c.far_y;
        }

        auto accept_candidate = [&](bool from_recovery) {
          if (g.line_ok)
            smoother_.update(g, cfg_.line.ema_alpha);
          else
            smoother_.reset();
          const float off = smoother_.offset(as.cx);
          const float ang = smoother_.angle_deg(as.cx, as.cy, frame_w > 0 ? frame_w : 1,
                                                frame_h > 0 ? frame_h : 1);
          NavPerception np{};
          np.t_us = now_us;
          np.seg_age_ms = (int)age_from_cap(cap_us, now_us);
          np.valid = true;
          np.fresh_ok = true;
          np.det_ok = true;
          np.margin_ok = true;
          np.seg_margin_mean = margin_mean;
          np.seg_margin_cells = margin_cells;
          np.frame_seq = r->frame_seq;
          np.geometry_ok = true;
          np.corridor_found = c.found;
          np.width_norm = c.found ? c.anchor_hi - c.anchor_lo : 0.f;
          np.line_ok = g.line_ok;
          np.offset_norm = off;
          np.angle_deg = ang;
          np.raw_angle_deg = g.angle_deg;
          np.point_valid = smoother_.init;
          np.point_x = smoother_.init ? smoother_.px : as.cx;
          np.point_y = smoother_.init ? smoother_.py : as.cy;
          np.row_lo = g.lo_norm;
          np.row_hi = g.hi_norm;
          const float angle_floor =
              std::max(cfg_.line.angle_min_offset, cfg_.deadband_for(off));
          np.prompt_reason =
              nav_prompt_classify(g, ang, off, cfg_.line.max_angle_deg, angle_floor);
          np.obstacle_count =
              nav_fuse_obstacles(v_raw, cfg_.path_class, scratch_, c,
                                 cfg_.obstacle_side_thresh, np.obstacles, 4, cfg_.stop_block);
          np.fault = NavFaultReason::None;
          np.coasting = false;

          perc_ = np;
          accepted_perc_ = np;
          accepted_valid_ = true;
          fault_active_ = false;
          recovery_good_obs_ = 0;
          bad_obs_ = 0;
          last_good_us_ = now_us;
          last_bad_reason_ = NavFaultReason::None;
          pending_valid_ = false;
          hist_[0] = hist_[1];
          hist_[1] = cand;
          if (hist_n_ < 2) ++hist_n_;
          (void)from_recovery;

          if (dbg) {
            fprintf(stderr,
                    "[nvd] seq=%lld age=%dms region=%d overlap=%d px=%d found=%d "
                    "w=%.3f far_y=%.3f qual=%d qw=%.3f qov=%.3f qpx=%.3f margin=%.1f mcells=%d mok=%d\n",
                    (long long)np.frame_seq, np.seg_age_ms, rl.found ? 1 : 0, rl.overlap_px,
                    rl.region_px, c.found ? 1 : 0, np.width_norm, c.far_y, q.ok ? 1 : 0,
                    q.anchor_width, q.overlap_frac, q.region_frac, margin_mean, margin_cells,
                    margin_ok ? 1 : 0);
            fprintf(stderr,
                    "[nvl] ok=%d reason=%s trunc=%d blocked=%d row=%d raw_ang=%.1f ema_ang=%.1f "
                    "off=%+.4f tgt=(%.3f,%.3f) band=[%.3f,%.3f] prompt_obs=%d\n",
                    g.line_ok ? 1 : 0, nav_prompt_reason_name(np.prompt_reason),
                    g.truncated ? 1 : 0, g.blocked ? 1 : 0, g.picked_row, g.angle_deg, ang, off,
                    np.point_x, np.point_y, g.lo_norm, g.hi_norm,
                    dec_ ? dec_->prompt_obs() : 0);
            for (int i = 0; i < np.obstacle_count; ++i) {
              const NavObstacle& o = np.obstacles[i];
              fprintf(stderr, "[nvo] i=%d side=%s dist=%.2f block=%.2f cx=%.3f cls=%d\n", i,
                      nav_side_name(o.side), o.dist_m, o.block_ratio, o.cx_norm, o.cls);
            }
          }
        };

        if (!basic_ok) {
          pending_valid_ = false;
          const NavFaultReason reason =
              q.ok ? NavFaultReason::LowMargin : NavFaultReason::GeometryLost;
          if (dbg)
            fprintf(stderr,
                    "[nvh] seq=%lld age=%dms qual=%d qw=%.3f qpx=%.4f margin=%.1f mcells=%d mok=%d reject=%s\n",
                    (long long)r->frame_seq, (int)age_from_cap(cap_us, now_us), q.ok ? 1 : 0,
                    q.anchor_width, q.region_frac, margin_mean, margin_cells, margin_ok ? 1 : 0,
                    nav_fault_reason_name(reason));
          reject_obs(reason, margin_mean, margin_cells);
        } else {
          bool outlier = false;
          if (!fault_active_ && accepted_valid_ && hist_n_ >= 2 && cfg_.median_window >= 3)
            outlier = obs_outlier(cand, hist_, cfg_);
          if (!outlier) {
            if (fault_active_) {
              ++recovery_good_obs_;
              if (recovery_good_obs_ < ev_n) {
                // 恢复证据未满:保持故障感知,只更新时间/年龄(不更新接受态)
                perc_.t_us = now_us;
                perc_.seg_age_ms = (int)age_from_cap(cap_us, now_us);
                if (dbg)
                  fprintf(stderr, "[nvh] seq=%lld hold=recover %d/%d\n",
                          (long long)r->frame_seq, recovery_good_obs_, ev_n);
              } else {
                accept_candidate(true);
              }
            } else {
              accept_candidate(false);
            }
          } else {
            // 单帧离群:与上一离群候选一致(连续 2 帧)视为真实变化,否则消耗信任预算
            if (pending_valid_ && obs_close(cand, pending_obs_, cfg_)) {
              pending_valid_ = false;
              accept_candidate(false);
            } else {
              pending_obs_ = cand;
              pending_valid_ = true;
              if (dbg)
                fprintf(stderr,
                        "[nvh] seq=%lld age=%dms reject=outlier tx=%.3f ty=%.3f w=%.3f qpx=%.4f\n",
                        (long long)r->frame_seq, (int)age_from_cap(cap_us, now_us), cand.tx, cand.ty,
                        cand.width, cand.area);
              reject_obs(NavFaultReason::Outlier, margin_mean, margin_cells);
            }
          }
        }
      }
    }

    // 信任预算检查:已接受状态超过 trust_hold 没有任何新接受观测 -> 确认故障
    if (accepted_valid_ && !fault_active_ && !waited_det && now_us - last_good_us_ > trust_us) {
      const NavFaultReason reason = last_bad_reason_ != NavFaultReason::None
                                        ? last_bad_reason_
                                        : NavFaultReason::SegStale;
      enter_fault(reason, -1.f, 0);
    }

    const bool emitted = dec_->update(perc_, ev);
    if (dbg && emitted)
      fprintf(stderr, "[nvs] seq=%lld st=%s side=%s off=%.4f reason=%s dist=%.2f cls=%d\n",
              (long long)ev->frame_seq, nav_state_name(ev->state), nav_side_name(ev->side),
              ev->offset_norm, nav_prompt_reason_name(ev->reason), ev->dist_m, ev->cls);
    return emitted;
  }

  NavState display_state() const { return dec_ ? dec_->state() : NavState::Straight; }
  const NavPerception& perception() const { return perc_; }
  long accepted_seg_seq() const { return accepted_perc_.frame_seq; }
  bool coasting() const { return perc_.coasting; }
  NavFaultReason fault_reason() const { return perc_.fault; }

 private:
  struct ObsMetrics {
    float tx = 0.f, ty = 0.f, width = 0.f, area = 0.f, margin = 0.f, far_y = 0.f;
  };

  static int64_t age_from_cap(int64_t cap_us, int64_t now_us) {
    if (cap_us <= 0) return 0;
    return std::min<int64_t>(100000, std::max<int64_t>(0, (now_us - cap_us) / 1000));
  }
  static float median3(float a, float b, float c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
  }
  static bool obs_outlier(const ObsMetrics& c, const ObsMetrics h[2], const NavConfig& cfg) {
    const float mtx = median3(h[0].tx, h[1].tx, c.tx);
    const float ma = median3(h[0].area, h[1].area, c.area);
    const float mm = median3(h[0].margin, h[1].margin, c.margin);
    const float jmax = std::max(0.001f, cfg.obs_jump_max);
    // 只对横向目标跳变做门控;ty/far_y 在浅区↔正常间可自然跨过 ~0.11,
    // 面积/宽度/质量门已覆盖真实几何骤变
    if (std::fabs(c.tx - mtx) > jmax) return true;
    const float drop = std::clamp(cfg.obs_drop_ratio, 0.f, 0.95f);
    // 宽度会随窄颈/透视自然变化,不作为单帧离群;用区域面积承接真正缩小/碎片
    if (ma > 1e-5f && c.area < ma * (1.f - drop)) return true;
    if (cfg.seg_min_margin > 0.f && mm > 1.f && c.margin < mm * 0.6f) return true;
    return false;
  }
  static bool obs_close(const ObsMetrics& a, const ObsMetrics& b, const NavConfig& cfg) {
    const float jmax = std::max(0.001f, cfg.obs_jump_max);
    return std::fabs(a.tx - b.tx) <= jmax;
  }

  const Result* find_seg(const JoinedFrame& j) const {
    if (!cfg_.model.empty()) {
      auto it = j.by_model.find(cfg_.model);
      if (it != j.by_model.end()) return &it->second;
    }
    for (auto& kv : j.by_model)
      if (kv.second.kind == ModelKind::Segmentation) return &kv.second;
    return nullptr;
  }

  void reset_tracking() {
    perc_ = NavPerception{};
    accepted_perc_ = NavPerception{};
    accepted_valid_ = false;
    started_ = false;
    fault_active_ = false;
    recovery_good_obs_ = 0;
    bad_obs_ = 0;
    last_good_us_ = 0;
    last_seg_seq_ = -1;
    hist_[0] = ObsMetrics{};
    hist_[1] = ObsMetrics{};
    hist_n_ = 0;
    pending_obs_ = ObsMetrics{};
    pending_valid_ = false;
    last_bad_reason_ = NavFaultReason::None;
    pending_seg_t_cap_ns_ = 0;
    pending_seg_t0_us_ = 0;
    first_update_us_ = 0;
  }

  NavConfig cfg_;
  std::unique_ptr<NavDecision> dec_;
  NavPerception perc_;
  NavPerception accepted_perc_;     // 上次接受态(信任预算内沿用)
  bool accepted_valid_ = false;
  bool started_ = false;            // 已处理过首个 seg 观测
  bool fault_active_ = false;
  int recovery_good_obs_ = 0;       // 故障后连续好观测计数
  int bad_obs_ = 0;                 // 当前连续坏观测(诊断)
  int64_t last_good_us_ = 0;        // 最近接受观测时刻(信任预算起点)
  int64_t last_seg_seq_ = -1;       // 已处理的 seg 帧号
  ObsMetrics hist_[2];              // 最近 2 个接受观测(2-of-3 中位数)
  int hist_n_ = 0;
  ObsMetrics pending_obs_;          // 单帧离群候选(连续 2 次一致则接受)
  bool pending_valid_ = false;
  NavFaultReason last_bad_reason_ = NavFaultReason::None;
  int64_t pending_seg_t_cap_ns_ = 0;  // 等待同帧 det 的 seg 采集时间戳
  int64_t pending_seg_t0_us_ = 0;     // 等待起点
  int64_t first_update_us_ = 0;       // 启动首个 update 时刻(首帧模型结果前静默)
  std::vector<Det> scratch_;          // 多模型 det 合并缓冲(复用,避免每帧分配)
  std::vector<uint8_t> mask_erased_;  // 擦除 det 框后的类别图副本(复用)
  std::vector<uint8_t> region_buf_;   // 锚点半圆锁定的连通域(1=锁定区域)
  std::vector<int> flood_stack_;      // 连通域展开栈(复用)
  std::vector<int> region_visited_;   // 上次锁定展开访问过的行段 (y,x0,x1) 三元组
  NavTargetSmoother smoother_;        // 目标点 EMA(唯一平滑源)
};
