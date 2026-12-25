#pragma once
// 决策状态机:NavPerception -> NavEvent。
// 统一时间尺度后,NavStage 已完成观测一致性/信任预算/故障确认:
//   - p.valid=false -> SensorWarn; p.geometry_ok=false -> CorridorLost(不再有 ms 进入计时)
//   - 故障恢复由 NavStage 连续 evidence_obs 个好观测确认后直接回到正常状态
//   - 强制偏移按「新接受观测序号」计证据(Blocked 快档 / Angle/Trunc/Shallow 慢档)
//   - 障碍 STOP 保留独立危险旁路(stop_enter/stop_exit/stop_hold,深度 3Hz 异步)
//   - 双阈值(死区/强偏)+ 施密特退出;事件去重 + 周期重播 + 全局最小间隔仅影响播报
// 判定与显示同源:offset/angle 全部来自 NavStage 共享的 EMA 目标。
#include <cmath>
#include <cstdint>

#include "nav_types.h"

class NavDecision {
 public:
  explicit NavDecision(const NavConfig& c) : cfg_(c) {}

  // 喂入一帧感知;需要播报时填充 *ev 并返回 true。时间以 p.t_us 为准(可注入)。
  bool update(const NavPerception& p, NavEvent* ev) {
    // ── 确认的感知故障:立即显示 SensorWarn,一个故障段只播一次 ──
    if (!p.valid) {
      state_ = NavState::SensorWarn;
      prompt_reason_cur_ = PromptReason::None;
      prompt_obs_ = 0;
      if (!invalid_active_) {
        invalid_active_ = true;
        last_emit_us_ = p.t_us;
        last_emitted_state_ = NavState::SensorWarn;
        last_emitted_side_ = NavSide::None;
        last_emitted_cls_ = -1;
        *ev = NavEvent{};
        ev->state = NavState::SensorWarn;
        ev->urgency = NavUrgency::Warn;
        ev->t_us = p.t_us;
        ev->frame_seq = p.frame_seq;
        return true;
      }
      return false;
    }
    invalid_active_ = false;
    const NavState prev_state = state_;

    // ── 走廊/几何故障:NavStage 只有在质量/信任确认后才会置 false ──
    const bool corridor_lost = !p.geometry_ok || !p.corridor_found;

    // ── 近距阻挡危险旁路(进入快/退出慢,独立于普通证据策略) ──
    const NavObstacle* blocker = primary_stop(p);
    const bool raw_near = blocker != nullptr;
    const bool held =
        near_streak_ && !raw_near && p.t_us - last_near_us_ <= ms_to_us(cfg_.stop_hold_ms);
    if (raw_near) {
      last_near_us_ = p.t_us;
      last_near_ob_ = *blocker;
      has_last_near_ = true;
      if (!near_streak_) {
        near_streak_ = true;
        near_t0_ = p.t_us;
      }
      clear_streak_ = false;
    } else if (!held) {
      if (!clear_streak_) {
        clear_streak_ = true;
        clear_t0_ = p.t_us;
      }
      near_streak_ = false;
    }
    const NavObstacle* ob = blocker ? blocker : (held && has_last_near_ ? &last_near_ob_ : nullptr);
    const bool stop_enter =
        raw_near && near_streak_ && p.t_us - near_t0_ >= ms_to_us(cfg_.stop_enter_ms);
    bool stop;
    if (state_ == NavState::Stop && stop_was_obstacle_)
      stop = !(clear_streak_ && p.t_us - clear_t0_ >= ms_to_us(cfg_.stop_exit_ms));
    else
      stop = stop_enter;

    // ── 强制偏移证据:只在新的接受观测(frame_seq 变化)时累计 ──
    if (p.frame_seq != last_prompt_seq_) {
      last_prompt_seq_ = p.frame_seq;
      if (p.prompt_reason != PromptReason::None) {
        if (p.prompt_reason == prompt_reason_cur_)
          ++prompt_obs_;
        else {
          prompt_reason_cur_ = p.prompt_reason;
          prompt_obs_ = 1;
        }
      } else {
        prompt_reason_cur_ = PromptReason::None;
        prompt_obs_ = 0;
      }
    }
    const int need_obs =
        p.prompt_reason == PromptReason::Blocked ? std::max(1, cfg_.prompt_blocked_obs)
                                                 : std::max(1, cfg_.prompt_slow_obs);
    const bool prompt_held = p.prompt_reason != PromptReason::None &&
                             prompt_reason_cur_ == p.prompt_reason && prompt_obs_ >= need_obs;

    // ── 状态仲裁 ──
    const float off = p.offset_norm;
    const float prompt_dir = off;
    const bool force_veer = prompt_held && std::fabs(prompt_dir) >= kPromptDirMin;
    NavState new_state;
    NavSide new_side = NavSide::None;
    NavUrgency urg = NavUrgency::Info;
    int cls = -1;
    float dist = -1.f;
    bool new_stop_obstacle = false;
    if (corridor_lost) {
      new_state = NavState::CorridorLost;
      urg = NavUrgency::Warn;
    } else if (stop) {
      new_state = NavState::Stop;
      urg = NavUrgency::Critical;
      new_stop_obstacle = true;
      if (ob) {
        cls = ob->cls;
        dist = ob->dist_m;
        new_side = ob->side;
      }
    } else if (prompt_held && p.prompt_reason != PromptReason::None &&
               p.prompt_reason != PromptReason::Angle && !force_veer) {
      // 安全 fail-closed:阻挡/截断/过浅且方向不可判别时,绝不退回 Straight
      new_state = NavState::Stop;
      urg = NavUrgency::Critical;
    } else if (force_veer) {
      new_state = prompt_dir < 0 ? NavState::VeerLeft : NavState::VeerRight;
      new_side = prompt_dir < 0 ? NavSide::Left : NavSide::Right;
      urg = NavUrgency::Warn;
    } else if (std::fabs(off) < veer_threshold(prev_state, off)) {
      new_state = NavState::Straight;
    } else if (off < 0) {
      new_state = NavState::VeerLeft;
      new_side = NavSide::Left;
      urg = std::fabs(off) > cfg_.strong ? NavUrgency::Warn : NavUrgency::Info;
    } else {
      new_state = NavState::VeerRight;
      new_side = NavSide::Right;
      urg = std::fabs(off) > cfg_.strong ? NavUrgency::Warn : NavUrgency::Info;
    }
    stop_was_obstacle_ = new_state == NavState::Stop && new_stop_obstacle;
    state_ = new_state;

    // ── 事件:状态变化 / STOP 周期重播 / 全局节流 ──
    const bool entered_stop = new_state == NavState::Stop && prev_state != NavState::Stop;
    const bool changed =
        entered_stop ||
        new_state != last_emitted_state_ ||
        (new_state == NavState::Stop && ob && cls != last_emitted_cls_) ||
        ((new_state == NavState::VeerLeft || new_state == NavState::VeerRight) &&
         new_side != last_emitted_side_);
    bool stop_repeat = false;
    if (!changed && new_state == NavState::Stop && ob && cfg_.stop_repeat_ms > 0 &&
        last_stop_emit_us_ != 0 &&
        p.t_us - last_stop_emit_us_ >= ms_to_us(cfg_.stop_repeat_ms))
      stop_repeat = true;
    bool straight_repeat = false;
    if (!changed && new_state == NavState::Straight && cfg_.straight_repeat_ms > 0 &&
        (last_straight_emit_us_ < 0 ||
         p.t_us - last_straight_emit_us_ >= ms_to_us(cfg_.straight_repeat_ms)))
      straight_repeat = true;
    if (!changed && !stop_repeat && !straight_repeat) return false;

    const bool safety_state =
        new_state == NavState::CorridorLost || new_state == NavState::SensorWarn;
    if (!safety_state && urg != NavUrgency::Critical && throttled(p.t_us)) return false;

    last_emit_us_ = p.t_us;
    if (new_state == NavState::Stop) last_stop_emit_us_ = p.t_us;
    if (new_state == NavState::Straight) last_straight_emit_us_ = p.t_us;
    last_emitted_state_ = new_state;
    last_emitted_side_ = new_side;
    last_emitted_cls_ = cls;

    *ev = NavEvent{};
    ev->state = new_state;
    ev->side = new_side;
    ev->urgency = urg;
    ev->offset_norm = off;
    ev->dist_m = dist;
    ev->cls = cls;
    ev->reason = (new_state == NavState::Stop || new_state == NavState::VeerLeft ||
                  new_state == NavState::VeerRight)
                     ? p.prompt_reason
                     : PromptReason::None;
    ev->t_us = p.t_us;
    ev->frame_seq = p.frame_seq;
    return true;
  }

  NavState state() const { return state_; }
  int prompt_obs() const { return prompt_obs_; }

 private:
  static int64_t ms_to_us(int ms) { return (int64_t)ms * 1000; }

  float veer_threshold(NavState prev, float off) const {
    const bool was_veer = prev == NavState::VeerLeft || prev == NavState::VeerRight;
    const float db = cfg_.deadband_for(off);
    return was_veer ? db * cfg_.veer_exit_ratio : db;
  }
  static constexpr float kPromptDirMin = 0.005f;

  bool throttled(int64_t t_us) const {
    return cfg_.event_min_interval_ms > 0 && last_emit_us_ != 0 &&
           t_us - last_emit_us_ < ms_to_us(cfg_.event_min_interval_ms);
  }

  static bool is_blocking(const NavObstacle& o, const NavConfig& c) {
    const bool central_or_wide =
        o.side == NavSide::Center || (c.stop_block > 0.f && o.block_ratio >= c.stop_block);
    if (o.dist_m < 0.f) return c.stop_block > 0.f && o.block_ratio >= c.stop_block;
    if (o.dist_m > c.stop_dist_m) return false;
    return central_or_wide;
  }

  const NavObstacle* primary_stop(const NavPerception& p) const {
    const NavObstacle* best = nullptr;
    for (int i = 0; i < p.obstacle_count && i < 4; ++i) {
      const NavObstacle& o = p.obstacles[i];
      if (!is_blocking(o, cfg_)) continue;
      if (!best || o.dist_m < best->dist_m) best = &o;
    }
    return best;
  }

  NavConfig cfg_;
  NavState state_ = NavState::Straight;

  bool stop_was_obstacle_ = false;
  bool near_streak_ = false;
  int64_t near_t0_ = 0;
  bool clear_streak_ = false;
  int64_t clear_t0_ = 0;
  int64_t last_near_us_ = 0;
  NavObstacle last_near_ob_;
  bool has_last_near_ = false;

  PromptReason prompt_reason_cur_ = PromptReason::None;
  int prompt_obs_ = 0;
  int64_t last_prompt_seq_ = -1;

  bool invalid_active_ = false;
  int64_t last_emit_us_ = 0;
  int64_t last_stop_emit_us_ = 0;
  int64_t last_straight_emit_us_ = -1;
  NavState last_emitted_state_ = NavState::Straight;
  NavSide last_emitted_side_ = NavSide::None;
  int last_emitted_cls_ = -1;
};
