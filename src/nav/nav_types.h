#pragma once
// 盲道导航决策层核心类型。
// 架构(单一平滑源):seg 类别图 → 锚点区域锁定 → 区域内走廊扫描 → 连线引导目标
// → 目标点向量 EMA(唯一平滑点)→ 角度/偏移/强制偏移原因统一由 EMA 目标派生
// → NavDecision 状态机(施密特死区 + 双档计时 + STOP 独立仲裁,无二次平滑)。
// 判定与显示是同一条线:decision、overlay、info 条消费同一份 EMA 派生量。
#include <cstdint>
#include <string>

struct NavConfig {
  bool enable = false;
  std::string model = "seg";  // seg 模型名(从聚合结果取)
  int path_class = 0;         // 盲道类别 id(可行道路,默认 class 0)

  // 中心线采样行带(原图归一化 y,底部=1.0);眼镜相机前视,近场从画面中部起
  float row_top = 0.50f, row_bottom = 1.00f;
  // 走廊存在判定:最近 check_rows 个采样行中至少 check_min 行命中
  int check_rows = 3, check_min = 2;

  // 转向阈值(帧宽归一化,作用于 EMA 目标派生的 offset):
  // |offset| < deadband 直行;deadband~strong 轻偏;> strong 强偏
  float deadband = 0.03f;
  float strong = 0.05f;
  float veer_exit_ratio = 0.5f;  // 施密特退出系数:已处于偏移态时,回直行需
                                 // |off| < ratio×deadband。数据推导 ≈1σ_robust:
                                 // 噪声不提前退出,真实回正立即回直行

  // 时间基滞回(ms):进入快/退出慢,与帧率、every_n 无关
  int lost_enter_ms = 500, lost_exit_ms = 300;
  int stop_enter_ms = 200, stop_exit_ms = 600;
  int stop_hold_ms = 400;  // 一次近距读数的宽限窗:深度 ~4fps,窗口内短暂远读
                           // 不清零 STOP 进入计时,避免 3m 级障碍因读数抖动漏报
  // 强制偏移双档计时:prompt_reason 类信号是逐帧瞬时值,走路摇晃/掩码闪变会单帧
  // 触发。Blocked(det 障碍截断廊道)安全相关走快档;角度超限/廊道出域/区域过浅
  // 是头动误报的主要来源,走慢档要求更长持续证据;退出都即时(安全优先)
  int veer_prompt_blocked_ms = 300;
  int veer_prompt_angle_ms = 600;

  // 固定锚点 + 区域锁定:锚点是画面底部中心的固定小半圆(圆心/半径为常量,
  // 逐帧不动),与它有交集的可行走连通域即当前可行区域;目标点 = 该区域最深点,
  // 过 EMA 后统一派生角度/偏移/提示(见文件头架构注释)。
  struct LineCfg {
    float anchor_cx = 0.5f;      // 锚点半圆圆心 x(原图归一化):区域锁定/连线/off/角度/
                                 // 绘制共用同一中心。安装/佩戴偏置直接右移此值标定
                                 // (右镜腿摄像头实测正常行走 off 中位数 +0.091 →
                                 // 0.591;标定:tools/nav_off_stats.py)
    float anchor_radius = 0.05f; // 锚点半圆半径(帧宽归一化,固定)
    float max_angle_deg = 45.f;  // EMA 目标方向角上限,超过提示偏移
    float band_half = 0.03f;     // 目标行处带宽半宽(帧宽归一化,仅用于 overlay 画带)
    int stride_rows = 2;         // 连线校验的 mask 行采样步长
    float min_reach_y = 0.10f;   // 目标点最小前视深度(锚点 y 差,原图归一化;更近不选)
    float ema_alpha = 0.5f;      // 目标点 EMA(唯一平滑源;0=不平滑,逐帧取原始值)
    float fail_tol = 0.15f;      // 廊道连通判定的失败行占比容忍(0~1):小占比截断
                                 // 当噪声忽略,不算"前方走不通";0=每行必检
    float angle_min_offset = 0.10f;  // 角度路径的横向下限(帧宽归一化):浅目标会放大
                                     // 角度灵敏度(16:9 下最浅前视时 45° 仅需 5.6%
                                     // 幅宽,低于死区),角度超限还须 |offset| ≥ 此值
                                     // 才强制偏移(与死区同量级);截断/障碍路径不受此限
  } line;

  // 播报节奏(ms)
  int event_min_interval_ms = 1800;  // 全局最小事件间隔(CRITICAL 豁免;0=关闭)
  int stop_repeat_ms = 3000;         // STOP 周期重播(0=关闭)
  int straight_repeat_ms = 4000;     // 直行周期重播(0=关闭;首个有效直行帧立即播报)
  int invalid_warn_ms = 2000;        // 感知连续无效超时 -> 一次告警

  // STOP 判据(障碍融合填充 obstacles):正前方近距障碍,或占道比过半的宽障碍停止;
  // 其余侧向障碍只参与偏移播报(绕行)
  float stop_dist_m = 4.0f;          // 障碍距离 <= 此值才算近距(起步 4m,联调校准)
  float stop_block = 0.5f;           // 占道比 >= 此值也算挡路:窄人行道上偏向一侧的
                                     // 车辆/行人实占走廊大半,只按中心线判会漏 STOP
  float obstacle_side_thresh = 0.08f;  // |障碍中心-走廊中心| ≤ 帧宽*此值 → 正前方

  // seg 结果最大新鲜度(ms),超过视为感知无效
  int max_result_age_ms = 1000;
};

enum class NavState { Straight = 0, VeerLeft, VeerRight, Stop, CorridorLost, SensorWarn };
enum class NavSide { None = 0, Left, Center, Right };
enum class NavUrgency { Info = 0, Warn, Critical };

// 强制偏移(绕过死区播报偏移)的触发原因:决策层按它分档计时,日志/info 条用它归因
enum class PromptReason {
  None = 0,   // 无强制偏移(正常死区仲裁)
  Angle,      // EMA 目标方向角超限(且过横向下限)
  Truncated,  // 连线离开锁定区域(掩码断裂超容忍)
  Blocked,    // 连线撞 det 障碍(安全相关,快档)
  Shallow,    // 锁定区域过浅,无可用前视目标(低头/远端截断)
};

inline const char* nav_prompt_reason_name(PromptReason r) {
  switch (r) {
    case PromptReason::None: return "none";
    case PromptReason::Angle: return "angle";
    case PromptReason::Truncated: return "trunc";
    case PromptReason::Blocked: return "blocked";
    case PromptReason::Shallow: return "shallow";
  }
  return "?";
}

struct NavObstacle {
  NavSide side = NavSide::None;
  float dist_m = -1.f;      // 距离(米,深度众数);<0 = 未知
  float block_ratio = 0.f;  // 障碍底边行:bbox 与走廊交叠宽 / 走廊宽
  float cx_norm = 0.f;      // bbox 中心 x(帧宽归一化),STOP 原因日志用
  int cls = 0;
};

struct NavPerception {
  bool valid = false;
  int64_t t_us = 0;  // CLOCK_MONOTONIC 微秒(决策滞回时间基)
  int64_t frame_seq = -1;
  int seg_age_ms = 0;  // seg 结果年龄(采集→决策,诊断)
  bool corridor_found = false;
  float offset_norm = 0.f;   // 横向偏移(帧宽归一化,右正)= EMA 目标 x - 锚点 x
  float width_norm = 0.f;    // 锚点行走廊宽(帧宽归一化,诊断)
  float angle_deg = 0.f;     // EMA 目标方向角(右正)——决策值
  float raw_angle_deg = 0.f; // 逐帧原始方向角(诊断对照,不参与决策)
  PromptReason prompt_reason = PromptReason::None;  // ≠None → 强制偏移路径
  bool line_ok = false;      // 有目标廊道可画(截断也照实画,提示与画面一致)
  // 引导目标点(EMA 后,判定与显示同一点),overlay 可视化用
  bool point_valid = false;
  float point_x = 0.f, point_y = 0.f;   // 目标点(原图归一化)
  float row_lo = 0.f, row_hi = 0.f;     // 目标行处带宽区间(原图归一化 x)
  int obstacle_count = 0;
  NavObstacle obstacles[4];  // obstacle.h 填充,按距离近->远
};

struct NavEvent {
  NavState state = NavState::Straight;
  NavSide side = NavSide::None;
  NavUrgency urgency = NavUrgency::Info;
  float offset_norm = 0.f;
  float dist_m = -1.f;  // STOP 时主要障碍距离
  int cls = 0;
  int64_t t_us = 0;
  int64_t frame_seq = -1;
};

inline const char* nav_state_name(NavState s) {
  switch (s) {
    case NavState::Straight: return "straight";
    case NavState::VeerLeft: return "veer_left";
    case NavState::VeerRight: return "veer_right";
    case NavState::Stop: return "stop";
    case NavState::CorridorLost: return "corridor_lost";
    case NavState::SensorWarn: return "sensor_warn";
  }
  return "?";
}

inline const char* nav_side_name(NavSide s) {
  switch (s) {
    case NavSide::None: return "none";
    case NavSide::Left: return "left";
    case NavSide::Center: return "center";
    case NavSide::Right: return "right";
  }
  return "?";
}

inline const char* nav_urgency_name(NavUrgency u) {
  switch (u) {
    case NavUrgency::Info: return "info";
    case NavUrgency::Warn: return "warn";
    case NavUrgency::Critical: return "critical";
  }
  return "?";
}

// overlay 横幅 ASCII 版(无 CJK 字库时回退)
inline const char* nav_banner_text(NavState s) {
  switch (s) {
    case NavState::Straight: return "GO STRAIGHT";
    case NavState::VeerLeft: return "KEEP LEFT";
    case NavState::VeerRight: return "KEEP RIGHT";
    case NavState::Stop: return "STOP";
    case NavState::CorridorLost: return "NO PATH";
    case NavState::SensorWarn: return "";
  }
  return "";
}

// overlay 横幅中文版(字库含 CJK 时使用)
inline const char* nav_banner_text_zh(NavState s) {
  switch (s) {
    case NavState::Straight: return "保持直行";
    case NavState::VeerLeft: return "向左前方偏移";
    case NavState::VeerRight: return "向右前方偏移";
    case NavState::Stop: return "停止";
    case NavState::CorridorLost: return "无盲道";
    case NavState::SensorWarn: return "";
  }
  return "";
}

// 终端播报文本(中文)
inline const char* nav_event_text(const NavEvent& e) {
  switch (e.state) {
    case NavState::Straight: return "保持直行";
    case NavState::VeerLeft: return "向左前方偏移";
    case NavState::VeerRight: return "向右前方偏移";
    case NavState::Stop:
      if (e.side == NavSide::Left) return "停止,左侧有障碍";
      if (e.side == NavSide::Right) return "停止,右侧有障碍";
      return "停止,前方有障碍";
    case NavState::CorridorLost: return "未检测到盲道,请小心";
    case NavState::SensorWarn: return "感知异常,请检查摄像头与模型";
  }
  return "?";
}
