#pragma once
// 走廊偏移稳定器(M3):seg 往往 every_n 触发(如 15Hz),原始 offset 是阶梯式更新,
// 且掩码在相邻次之间会闪变。这里做两件事:
//   1) seg 更新间隙用 LK 全局位移外推走廊偏移 -> 决策输入逐帧连续;
//   2) 新结果按"跳变抑制"融合:单次大偏差只做小修正(疑似掩码闪变),
//      连续两次同向大偏差视为真实变化直接接受。
#include <algorithm>
#include <cmath>

class OffsetStab {
 public:
  void configure(float jump_norm, float accept) {
    jump_ = std::max(0.f, jump_norm);
    accept_ = std::clamp(accept, 0.f, 1.f);
  }
  void reset() {
    init_ = false;
    out_ = pred_ = 0.f;
    jump_cnt_ = 0;
  }

  // 新的 seg 走廊偏移(帧宽归一化,右正)
  void on_seg(float raw) {
    if (!init_) {
      init_ = true;
      out_ = pred_ = raw;
      jump_cnt_ = 0;
      return;
    }
    const float err = raw - pred_;
    if (std::fabs(err) > jump_) {
      if (++jump_cnt_ >= 2) {
        out_ = raw;  // 连续两次大偏差:真实变化,消除滞后
        jump_cnt_ = 0;
      } else {
        out_ = pred_ + 0.25f * err;  // 单次跳变:先小步修正
      }
    } else {
      jump_cnt_ = 0;
      out_ = pred_ + accept_ * err;
    }
    pred_ = out_;
  }

  // 无新 seg 的帧:内容位移 dxn(帧宽归一化,右正)外推到走廊偏移
  void on_frame(bool flow_ok, float dxn) {
    if (!init_ || !flow_ok) return;
    pred_ = std::clamp(pred_ + dxn, -0.5f, 0.5f);
    out_ = pred_;
  }

  void on_lost() { jump_cnt_ = 0; }

  bool init() const { return init_; }
  float offset() const { return out_; }

 private:
  float jump_ = 0.06f;
  float accept_ = 0.6f;
  float out_ = 0.f, pred_ = 0.f;
  bool init_ = false;
  int jump_cnt_ = 0;
};
