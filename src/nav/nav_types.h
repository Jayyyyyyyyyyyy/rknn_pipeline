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

  // 播报节奏(ms)
  int event_min_interval_ms = 1800;  // 全局最小事件间隔(CRITICAL 豁免;0=关闭)
  int stop_repeat_ms = 3000;         // STOP 周期重播(0=关闭)
  int straight_repeat_ms = 4000;     // 直行周期重播(0=关闭;首个有效直行帧立即播报)
  int invalid_warn_ms = 2000;        // 感知连续无效超时 -> 一次告警

  // STOP 判据(M2 障碍融合填充 obstacles):仅正前方近距障碍停止;
  // 侧向障碍只参与偏移播报(绕行),block_ratio 仅记录在日志里
  float stop_dist_m = 4.0f;          // 障碍距离 <= 此值才算近距(起步 4m,联调校准)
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
  float offset_norm = 0.f;  // 近端中心线相对画面中心(帧宽归一化,右正)
  float width_norm = 0.f;   // 近端走廊宽(帧宽归一化)
  // 近端参考点原始值(未过稳像/EMA),overlay 可视化用
  bool point_valid = false;
  float point_x = 0.f, point_y = 0.f;   // 区间中点(原图归一化)
  float row_lo = 0.f, row_hi = 0.f;     // 该行走廊区间(原图归一化 x)
  int obstacle_count = 0;
  NavObstacle obstacles[4];  // obstacle_fuse.h 填充,按距离近->远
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
