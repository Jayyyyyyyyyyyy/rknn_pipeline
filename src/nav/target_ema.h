#pragma once
// 目标点 EMA(全链路唯一平滑源)+ 判定量派生:角度/偏移/强制偏移原因分级。
// 从 NavStage 抽出以便纯 CPU 单测(不依赖 core/types.h);判定与显示共用这里的
// 派生量——旧实现"判定用逐帧原始角、显示用 EMA 目标"的分裂是头动误报难修的根源。
// 头动误报几何:角度按原图像素 atan2(dx·W, dy·H),角度超限 ⇔ |off| > reach·H/W;
// 16:9 下最浅前视(reach=min_reach_y=0.10)时 45° 仅需 |off|>5.6% 幅宽,远低于
// 死区——所以角度路径必须配横向下限 angle_min_offset(调到与死区同量级)。
#include <algorithm>
#include <cmath>

#include "guide.h"      // GuideResult / nav_angle_deg
#include "nav_types.h"  // PromptReason

struct NavTargetSmoother {
  float px = 0.f, py = 0.f;  // EMA 目标点(原图归一化)
  bool init = false;

  void reset() {
    init = false;
    px = py = 0.f;
  }

  // 用 guide 的原始目标更新 EMA(仅 line_ok 帧调用;丢失/闪变期不调用 = 保持)。
  // 首帧用原始值初始化,避免从默认值缓慢爬升;alpha<=0 = 不平滑(逐帧取原始值)
  void update(const GuideResult& g, float alpha) {
    if (!init) {
      px = g.target_x_norm;
      py = g.target_y_norm;
      init = true;
    } else if (alpha > 0.f) {
      const float a = std::min(1.f, alpha);
      px += (g.target_x_norm - px) * a;
      py += (g.target_y_norm - py) * a;
    } else {
      px = g.target_x_norm;
      py = g.target_y_norm;
    }
  }

  float offset(float ax_norm) const { return init ? px - ax_norm : 0.f; }
  float angle_deg(float ax_norm, float ay_norm, int src_w, int src_h) const {
    return init ? nav_angle_deg(px, py, ax_norm, ay_norm, src_w, src_h) : 0.f;
  }
};

// 强制偏移原因分级(decision 按它双档计时,日志/info 条按它归因):
//   Blocked=连线撞 det 障碍(安全相关,快档);Truncated=连线离开锁定区域;
//   Shallow=区域过浅无可用前视目标(低头/远端截断);
//   Angle=EMA 角度超限且过横向下限——浅目标把同一横向偏差的角度放大,
//   横向不足下限时不当证据(头动误报的主要闸门),只留日志
inline PromptReason nav_prompt_classify(const GuideResult& g, float ema_angle_deg,
                                        float ema_offset, float max_angle_deg,
                                        float angle_min_offset) {
  if (g.line_ok) {
    if (g.truncated) return g.blocked ? PromptReason::Blocked : PromptReason::Truncated;
    if (std::fabs(ema_angle_deg) > max_angle_deg && std::fabs(ema_offset) >= angle_min_offset)
      return PromptReason::Angle;
    return PromptReason::None;
  }
  if (g.truncated) return PromptReason::Shallow;  // guide 里仅"区域过浅"是该组合
  return PromptReason::None;
}
