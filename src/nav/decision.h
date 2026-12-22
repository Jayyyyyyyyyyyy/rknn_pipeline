#pragma once
// 决策状态机:NavPerception -> NavEvent。
// 语义移植自 yolo_deploy/nav (v4) 并经 x86 单测锁定:
//   - 时间基滞回(进入快/退出慢,与帧率、every_n 无关)
//   - EMA 偏移 + 双阈值(死区/强偏,帧宽归一化)
//   - 仲裁 LOST > STOP > VEER/STRAIGHT
//   - 事件去重 + STOP/直行周期重播 + 全局最小间隔(CRITICAL 豁免)
//   - 感知连续无效 -> 一次 SENSOR_WARN
// 与旧实现的差异:STOP 距离改用深度米制(旧版是 bbox 底边 y 比例)。
#include <cmath>
#include <cstdint>

#include "nav_types.h"

class NavDecision {
 public:
  explicit NavDecision(const NavConfig& c) : cfg_(c) {}

  // 喂入一帧感知;需要播报时填充 *ev 并返回 true。时间以 p.t_us 为准(可注入)。
  bool update(const NavPerception& p, NavEvent* ev) {
    // ── 感知无效:保留导航状态,连续超时发一次告警 ──
    if (!p.valid) {
      // 显示层立刻反映"感知异常"(横幅/指示器读 state()),恢复后再回正常状态
      state_ = NavState::SensorWarn;
      prompt_streak_ = false;  // 无效期间不累积强制偏移,恢复后重新计时
      if (!invalid_streak_) {
        invalid_streak_ = true;
        invalid_t0_ = p.t_us;
        invalid_warned_ = false;
      }
      if (!invalid_warned_ && p.t_us - invalid_t0_ >= ms_to_us(cfg_.invalid_warn_ms)) {
        if (throttled(p.t_us)) return false;
        invalid_warned_ = true;
        last_emit_us_ = p.t_us;
        last_emitted_state_ = NavState::SensorWarn;
        last_emitted_side_ = NavSide::None;
        last_emitted_cls_ = -1;
        *ev = NavEvent{};
        ev->state = NavState::SensorWarn;
        ev->urgency = NavUrgency::Warn;
        ev->t_us = p.t_us;
        return true;
      }
      return false;
    }
    invalid_streak_ = false;
    const NavState prev_state = state_;  // 上一帧实际状态(施密特/STOP 重入判定用)

    // ── 走廊丢失滞回 ──
    const bool raw_lost = !p.corridor_found;
    if (raw_lost) {
      if (!lost_streak_) {
        lost_streak_ = true;
        lost_t0_ = p.t_us;
      }
      found_streak_ = false;
    } else {
      if (!found_streak_) {
        found_streak_ = true;
        found_t0_ = p.t_us;
      }
      lost_streak_ = false;
    }
    bool corridor_lost;
    if (state_ == NavState::CorridorLost)
      corridor_lost = !(found_streak_ && p.t_us - found_t0_ >= ms_to_us(cfg_.lost_exit_ms));
    else
      corridor_lost = lost_streak_ && p.t_us - lost_t0_ >= ms_to_us(cfg_.lost_enter_ms);

    // ── 近距阻挡滞回(进入快/退出慢,偏保守)──
    // 深度模型 ~4fps:一次有效近距读数后 stop_hold_ms 宽限窗内,短暂的远读/无效
    // 不清零 STOP 进入计时也不启动退出计时,避免 3m 级障碍因读数抖动漏报
    const NavObstacle* blocker = primary_stop(p);
    const bool raw_near = blocker != nullptr;
    const bool held = near_streak_ && !raw_near && p.t_us - last_near_us_ <= ms_to_us(cfg_.stop_hold_ms);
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
    bool stop;
    if (state_ == NavState::Stop)
      stop = !(clear_streak_ && p.t_us - clear_t0_ >= ms_to_us(cfg_.stop_exit_ms));
    else
      stop = near_streak_ && p.t_us - near_t0_ >= ms_to_us(cfg_.stop_enter_ms);

    // ── 偏移 EMA(丢失时保持旧值,避免被脏数据污染)──
    if (p.corridor_found) {
      if (!ema_init_) {
        ema_offset_ = p.offset_norm;
        ema_init_ = true;
      } else {
        ema_offset_ = cfg_.ema_alpha * p.offset_norm + (1.f - cfg_.ema_alpha) * ema_offset_;
      }
    }

    // ── 状态仲裁 ──
    // 提示偏移方向:优先用 EMA 偏移,过小时退回原始偏移;方向不明(区域正前方被截断)
    // 时不强制,交回死区仲裁,由障碍融合的 STOP 兜底
    float prompt_dir = p.prompt_offset;  // 区域(最深目标)所在侧最稳,退化点方向噪声大
    if (std::fabs(prompt_dir) < kPromptDirMin) prompt_dir = ema_offset_;
    if (std::fabs(prompt_dir) < kPromptDirMin) prompt_dir = p.offset_norm;
    // 强制偏移滞回:offset_prompt(廊道截断/角度超限)是逐帧瞬时值,走路摇晃/掩码闪变
    // 会单帧触发并绕过死区直接播偏移。持续 ≥ veer_prompt_enter_ms 才算真截断;
    // 退出即时(截断消失马上交回正常仲裁,安全优先)
    if (p.offset_prompt) {
      if (!prompt_streak_) {
        prompt_streak_ = true;
        prompt_t0_ = p.t_us;
      }
    } else {
      prompt_streak_ = false;
    }
    const bool prompt_held =
        prompt_streak_ && p.t_us - prompt_t0_ >= ms_to_us(cfg_.veer_prompt_enter_ms);
    const bool force_veer = prompt_held && std::fabs(prompt_dir) >= kPromptDirMin;
    NavState new_state;
    NavSide new_side = NavSide::None;
    NavUrgency urg = NavUrgency::Info;
    int cls = -1;
    float dist = -1.f;
    if (corridor_lost) {
      new_state = NavState::CorridorLost;
      urg = NavUrgency::Warn;
    } else if (stop) {
      new_state = NavState::Stop;
      urg = NavUrgency::Critical;
      if (ob) {
        cls = ob->cls;
        dist = ob->dist_m;
        new_side = ob->side;  // 供播报区分左/右/正前方
      }
    } else if (force_veer) {
      // 廊道被截断或角度超限:强制播报偏移(绕过死区)
      new_state = prompt_dir < 0 ? NavState::VeerLeft : NavState::VeerRight;
      new_side = prompt_dir < 0 ? NavSide::Left : NavSide::Right;
      urg = NavUrgency::Warn;
    } else if (std::fabs(ema_offset_) < veer_threshold(prev_state)) {
      new_state = NavState::Straight;
    } else if (ema_offset_ < 0) {
      new_state = NavState::VeerLeft;
      new_side = NavSide::Left;
      urg = std::fabs(ema_offset_) > cfg_.strong ? NavUrgency::Warn : NavUrgency::Info;
    } else {
      new_state = NavState::VeerRight;
      new_side = NavSide::Right;
      urg = std::fabs(ema_offset_) > cfg_.strong ? NavUrgency::Warn : NavUrgency::Info;
    }
    state_ = new_state;

    // ── 事件:状态变化 / STOP 周期重播 / 全局节流 ──
    // 进入 STOP 无条件算事件:被节流抑制的中间状态不会更新 last_emitted_state_,
    // 若只靠 stop_repeat_ms 兜底,最危险的那次 STOP 可能静默 ~3s。
    // STOP 的类别变化只在"确实有障碍快照"时算事件:滞回退出期 blocker 已消失,
    // 此时 cls 跳变(多目标交替/清空)不代表新障碍,不应重播。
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
    // 直行周期播报:首个有效直行帧立即播,之后按 straight_repeat_ms 重播
    bool straight_repeat = false;
    if (!changed && new_state == NavState::Straight && cfg_.straight_repeat_ms > 0 &&
        (last_straight_emit_us_ < 0 ||
         p.t_us - last_straight_emit_us_ >= ms_to_us(cfg_.straight_repeat_ms)))
      straight_repeat = true;
    if (!changed && !stop_repeat && !straight_repeat) return false;

    if (urg != NavUrgency::Critical && throttled(p.t_us)) {
      // 状态保持"未播报":状态若持续,节流窗口结束后补播;若已回到原状态则自然取消
      return false;
    }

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
    ev->offset_norm = ema_offset_;
    ev->dist_m = dist;
    ev->cls = cls;
    ev->t_us = p.t_us;
    ev->frame_seq = p.frame_seq;
    return true;
  }

  NavState state() const { return state_; }
  float ema_offset() const { return ema_init_ ? ema_offset_ : 0.f; }
  bool has_offset() const { return ema_init_; }

 private:
  static int64_t ms_to_us(int ms) { return (int64_t)ms * 1000; }

  // 施密特触发:进入偏移用 deadband,已偏移时回直行要降到 0.6*deadband ——
  // 否则在死区边界来回摆会反复刷"偏移/直行"事件和提示音
  float veer_threshold(NavState prev) const {
    const bool was_veer = prev == NavState::VeerLeft || prev == NavState::VeerRight;
    return was_veer ? cfg_.deadband * kVeerExitRatio : cfg_.deadband;
  }
  static constexpr float kVeerExitRatio = 0.6f;
  static constexpr float kPromptDirMin = 0.005f;  // 提示偏移方向的最小可判别偏移

  bool throttled(int64_t t_us) const {
    return cfg_.event_min_interval_ms > 0 && last_emit_us_ != 0 &&
           t_us - last_emit_us_ < ms_to_us(cfg_.event_min_interval_ms);
  }

  static bool is_blocking(const NavObstacle& o, const NavConfig& c) {
    if (o.dist_m < 0.f || o.dist_m > c.stop_dist_m) return false;
    // 正前方(行走中心线附近)必 STOP;占道比过高的宽障碍(窄人行道上偏向一侧的
    // 车辆/行人实占走廊大半)也算挡路 —— 只按中心线判会漏 STOP
    return o.side == NavSide::Center ||
           (c.stop_block > 0.f && o.block_ratio >= c.stop_block);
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

  bool lost_streak_ = false;
  int64_t lost_t0_ = 0;
  bool found_streak_ = false;
  int64_t found_t0_ = 0;
  bool prompt_streak_ = false;  // 强制偏移(offset_prompt)连续成立计时
  int64_t prompt_t0_ = 0;
  bool near_streak_ = false;
  int64_t near_t0_ = 0;
  bool clear_streak_ = false;
  int64_t clear_t0_ = 0;
  int64_t last_near_us_ = 0;   // 最近一次有效近距读数时刻
  NavObstacle last_near_ob_;   // 该读数的障碍快照(hold 窗内播报/重播用)
  bool has_last_near_ = false;

  float ema_offset_ = 0.f;
  bool ema_init_ = false;

  int64_t last_emit_us_ = 0;
  int64_t last_stop_emit_us_ = 0;
  int64_t last_straight_emit_us_ = -1;  // -1 = 尚未播报过直行

  bool invalid_streak_ = false;
  int64_t invalid_t0_ = 0;
  bool invalid_warned_ = false;

  NavState last_emitted_state_ = NavState::Straight;
  NavSide last_emitted_side_ = NavSide::None;
  int last_emitted_cls_ = -1;
};
