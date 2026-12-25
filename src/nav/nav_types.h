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
  float left_deadband = 0.f;  // 左偏(off<0)专用进入阈值;<=0 同 deadband。右偏仍用 deadband
  float strong = 0.05f;
  float veer_exit_ratio = 0.5f;  // 施密特退出系数:已处于偏移态时,回直行需
                                 // |off| < ratio×deadband。数据推导 ≈1σ_robust:
                                 // 噪声不提前退出,真实回正立即回直行
  float deadband_for(float off) const {
    return off < 0.f && left_deadband > 0.f ? left_deadband : deadband;
  }

  // 统一时间尺度/证据策略(seg 观测级,不再按状态各写 ms 滞回):
  int evidence_obs = 2;        // 连续观测确认数(坏观测确认故障/好观测确认恢复)
  int median_window = 3;       // 特征一致性中位数窗口(2-of-3;内部只存最近2接受观测)
  int trust_hold_ms = 200;     // 信任预算:缺测/离群时沿用上次接受态的最长时间(~3 seg周期)
  float obs_jump_max = 0.08f;  // 目标点单帧跳变离群门限(帧宽/高归一化)
  float obs_drop_ratio = 0.5f; // 面积/宽度单帧骤降比例门限(相对中位数)
  int prompt_blocked_obs = 2;  // Blocked 强制偏移需连续新接受观测数(~132ms@15Hz)
  int prompt_slow_obs = 3;     // Angle/Truncated/Shallow 需连续新接受观测数(~200ms)

  // 障碍危险旁路(深度 3Hz 异步,独立于上面的观测证据策略):
  int stop_enter_ms = 200, stop_exit_ms = 600;
  int stop_hold_ms = 400;  // 一次近距读数的宽限窗:深度 ~4fps,窗口内短暂远读
                           // 不清零 STOP 进入计时,避免 3m 级障碍因读数抖动漏报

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
    float min_reach_y = 0.05f;   // 目标点最小前视深度(锚点 y 差,原图归一化;更近不选)
    float ema_alpha = 0.5f;      // 目标点 EMA(唯一平滑源;0=不平滑,逐帧取原始值)
    float fail_tol = 0.05f;      // 廊道连通判定的失败行占比容忍(0~1):仅容忍零星
                                 // 噪声;连续断口由 max_fail_run 单独拦截;0=每行必检
    int max_fail_run = 1;        // 连续失败采样行上限:1=只容忍孤立单点,连续>=2
                                 // 个采样点失败即判截断(窄障碍/坑洞不得被占比掩盖)
    float min_anchor_width = 0.02f;   // 锚点行走廊最小宽度(帧宽归一化):防极小碎片
                                      // (0.06 会拒绝 0.05~0.07 的正常窄人行道)
    float min_overlap_frac = 0.04f;   // 锚点半圆最小交叠比例(overlap/anchor):防擦边锁定
    float min_region_frac = 0.0005f;  // 锁定连通域最小面积占 mask 比例:防碎片区域
    float angle_min_offset = 0.10f;  // 角度路径的横向下限(帧宽归一化):浅目标会放大
                                     // 角度灵敏度(16:9 下最浅前视时 45° 仅需 5.6%
                                     // 幅宽,低于死区),角度超限还须 |offset| ≥ 此值
                                     // 才强制偏移(与死区同量级);截断/障碍路径不受此限
  } line;

  // 播报节奏(ms)
  int event_min_interval_ms = 1800;  // 全局最小事件间隔(CRITICAL 豁免;0=关闭)
  int stop_repeat_ms = 3000;         // STOP 周期重播(0=关闭)
  int straight_repeat_ms = 4000;     // 直行周期重播(0=关闭;首个有效直行帧立即播报)

  // STOP 判据(障碍融合填充 obstacles):正前方近距障碍,或占道比过半的宽障碍停止;
  // 其余侧向障碍只参与偏移播报(绕行)
  float stop_dist_m = 4.0f;          // 障碍距离 <= 此值才算近距(起步 4m,联调校准)
  float stop_block = 0.5f;           // 占道比 >= 此值也算挡路:窄人行道上偏向一侧的
                                     // 车辆/行人实占走廊大半,只按中心线判会漏 STOP
  float obstacle_side_thresh = 0.08f;  // |障碍中心-走廊中心| ≤ 帧宽*此值 → 正前方

  // seg 结果最大新鲜度(ms),超过视为感知无效
  int max_result_age_ms = 1000;
  // seg 质量门:锁定区域内采样 top1-top2 margin 均值下限(0..255;0=关闭)。
  // 低于阈值视为感知不可靠 -> SensorWarn/停止,不沿用旧目标。
  float seg_min_margin = 120.f;
  // 深度-检测时间窗:采集时间差与当前结果年龄超过此值即判未知距离(不再用 1s 旧深度)
  int depth_sync_max_ms = 700;
  // 检测结果最大新鲜度(ms):过期不再用于障碍/擦框,视为感知无效 fail-closed
  int det_max_age_ms = 500;
  // seg 新帧到达后,等待同采集时间戳 det 结果的最长时间(ms);超时才退化用最近结果
  int det_pair_wait_ms = 80;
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

enum class NavFaultReason {
  None = 0,
  LowMargin,      // 锁定区域 margin 均值低置信
  Outlier,        // 观测特征跳变/离群且持续超出信任预算
  SegStale,       // seg 过期/长时间无新接受观测
  DetStale,       // det 过期
  GeometryLost,   // 区域/走廊质量失败(无路)
  Shallow,        // 区域过浅方向不明(诊断保留)
};

inline const char* nav_fault_reason_name(NavFaultReason r) {
  switch (r) {
    case NavFaultReason::None: return "none";
    case NavFaultReason::LowMargin: return "low_margin";
    case NavFaultReason::Outlier: return "outlier";
    case NavFaultReason::SegStale: return "seg_stale";
    case NavFaultReason::DetStale: return "det_stale";
    case NavFaultReason::GeometryLost: return "geometry_lost";
    case NavFaultReason::Shallow: return "shallow";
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
  bool geometry_ok = true;  // 区域锁定/走廊质量门是否通过;false=不可信,决策立即非前进
  bool margin_ok = true;    // seg 置信质量门是否通过(诊断/信息条)
  float seg_margin_mean = -1.f;  // 锁定区域 margin 均值(诊断/信息条)
  int seg_margin_cells = 0;
  bool fresh_ok = true;     // 输入新鲜度(seg/det 年龄)是否通过
  bool det_ok = true;
  bool coasting = false;    // 当前帧处于信任预算内(沿用上次接受态)
  NavFaultReason fault = NavFaultReason::None;  // 最近故障原因(确认/暂态诊断)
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
  PromptReason reason = PromptReason::None;  // 触发原因(供日志/后续语音)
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
    case NavState::CorridorLost: return "NO PATH - STOP";
    case NavState::SensorWarn: return "SENSOR FAIL - STOP";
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
    case NavState::CorridorLost: return "无盲道，请停止";
    case NavState::SensorWarn: return "感知异常，请停止";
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
      if (e.reason == PromptReason::Shallow) return "停止,区域过浅无法判别方向";
      if (e.reason == PromptReason::Truncated) return "停止,廊道截断方向不明";
      if (e.reason == PromptReason::Blocked) return "停止,前方有障碍";
      if (e.side == NavSide::Left) return "停止,左侧有障碍";
      if (e.side == NavSide::Right) return "停止,右侧有障碍";
      return "停止,前方有障碍";
    case NavState::CorridorLost: return "未检测到盲道,请小心";
    case NavState::SensorWarn: return "感知异常,请检查摄像头与模型";
  }
  return "?";
}
