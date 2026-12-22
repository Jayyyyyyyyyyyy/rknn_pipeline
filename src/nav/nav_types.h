#pragma once
// 盲道导航决策层核心类型。
// M1:走廊感知(seg 类别图行扫描)+ 转向决策;障碍/深度字段已预留(M2 融合填充)。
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

  // 转向阈值(帧宽归一化):|offset| < deadband 直行;deadband~strong 轻偏;>strong 强偏
  float deadband = 0.03f;  // 直行区放宽:原 0.02 的 1.5 倍
  float strong = 0.05f;
  float ema_alpha = 0.35f;

  // 时间基滞回(ms):进入快/退出慢,与帧率、every_n 无关
  int lost_enter_ms = 500, lost_exit_ms = 300;
  int stop_enter_ms = 200, stop_exit_ms = 600;
  int stop_hold_ms = 400;  // 一次近距读数的宽限窗:深度 ~4fps,窗口内短暂远读
                           // 不清零 STOP 进入计时,避免 3m 级障碍因读数抖动漏报
  int veer_prompt_enter_ms = 0;  // 强制偏移(廊道截断/角度超限)持续时间滞回:
                                 // 逐帧瞬时判定会被走路摇晃/掩码闪变单帧触发,
                                 // 持续 ≥ 此值才算真截断;0 = 关闭(旧行为,单测用)

  // 固定锚点 + 区域锁定方案:锚点是画面底部中心的固定小半圆(圆心/半径为常量,
  // 逐帧不动),与它有交集的可行走连通域即当前可行区域;目标点 = 该区域最深点。
  // 廊道(锚点→目标)连线中心全程留在锁定区域内且 |偏离直行方向角| ≤ max_angle_deg → 保持执行;
  // 角度超限或廊道被截断 → 提示偏移(截断的廊道照实画,提示与画面是同一条)。
  // enable=false 退回近端行中心扫描。
  struct LineCfg {
    bool enable = false;
    float anchor_cx = 0.5f;      // 锚点半圆圆心 x(原图归一化,固定)
    float anchor_radius = 0.05f; // 锚点半圆半径(帧宽归一化,固定)
    float max_angle_deg = 45.f;  // 目标连线方向角上限,超过提示偏移
    float band_half = 0.03f;     // 目标行处带宽半宽(帧宽归一化,仅用于 overlay 画带)
    int stride_rows = 2;         // 连线校验的 mask 行采样步长
    float min_reach_y = 0.10f;   // 目标点最小前视深度(锚点 y 差,原图归一化)
    float ema_alpha = 0.5f;      // 目标点视觉 EMA(帧间平滑连线,0=关闭)
    float fail_tol = 0.15f;      // 廊道连通判定的失败行占比容忍(0~1):小占比截断
                                 // 当噪声忽略,不算"前方走不通";0=旧行为(零容忍)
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

  // M3 LK 光流稳像:seg 更新间隙按帧间全局位移外推走廊偏移,并抑制单次跳变
  struct StabCfg {
    bool enable = true;
    int scale = 4;                // Y 下采样倍数(LK 输入 = 帧/scale)
    int levels = 3;               // 金字塔层数
    float inlier_min = 0.40f;     // 内点率下限,低于视为位移不可信(本帧不外推)
    float max_disp_norm = 0.25f;  // 单帧位移上限(帧宽比例),超限视为无效
    float jump = 0.06f;           // |原始-预测| 超过此值视为可疑跳变
    float accept = 0.6f;          // 正常融合增益(0~1)
  } stab;
};

enum class NavState { Straight = 0, VeerLeft, VeerRight, Stop, CorridorLost, SensorWarn };
enum class NavSide { None = 0, Left, Center, Right };
enum class NavUrgency { Info = 0, Warn, Critical };

struct NavObstacle {
  NavSide side = NavSide::None;
  float dist_m = -1.f;      // 距离(米,深度众数);<0 = 未知
  float block_ratio = 0.f;  // 障碍底边行:bbox 与走廊交叠宽 / 走廊宽
  float cx_norm = 0.f;      // bbox 中心 x(帧宽归一化),STOP 原因日志用
  int cls = -1;
};

struct NavPerception {
  bool valid = false;
  int64_t t_us = 0;  // CLOCK_MONOTONIC 微秒(决策滞回时间基)
  int64_t frame_seq = -1;
  bool corridor_found = false;
  float offset_norm = 0.f;  // 转向横向量(帧宽归一化,右正):连线模式=目标x-锚点x
  float width_norm = 0.f;   // 锚点行走廊宽(帧宽归一化)
  // 连线模式诊断(overlay/日志)
  bool line_ok = false;       // 有目标廊道可画(截断也照实画)
  bool line_blocked = false;  // 截断由 det 障碍造成
  bool offset_prompt = false; // 角度超限或廊道被截断 → 决策层强制播报偏移
  bool line_truncated = false;  // 廊道被截断(离开锁定区域或撞障碍)
  float angle_deg = 0.f;      // 采用目标的方向角(右正)
  float prompt_offset = 0.f;  // 提示偏移方向量(最深目标 x - 锚点 x)
  // 引导参考点(未过稳像;连线模式视觉目标点过 EMA),overlay 可视化用
  bool point_valid = false;
  float point_x = 0.f, point_y = 0.f;   // 目标/参考点(原图归一化)
  float row_lo = 0.f, row_hi = 0.f;     // 该行走廊/带宽区间(原图归一化 x)
  float anchor_x = 0.5f, anchor_y = 1.f;  // 固定锚点半圆圆心(原图归一化)
  float anchor_radius = 0.f;            // 锚点半圆半径(帧宽归一化)
  int obstacle_count = 0;
  NavObstacle obstacles[4];  // obstacle.h 填充,按距离近->远
};

struct NavEvent {
  NavState state = NavState::Straight;
  NavSide side = NavSide::None;
  NavUrgency urgency = NavUrgency::Info;
  float offset_norm = 0.f;
  float dist_m = -1.f;  // STOP 时主要障碍距离
  int cls = -1;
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
