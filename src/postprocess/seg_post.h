#pragma once
// 语义分割后处理:对 [C,H,W] 的 logits 沿通道取 argmax,得到 H*W 的 uint8 类别索引图。
//   - 并列时取最小的通道下标(与 numpy.argmax 一致)
//   - INT8 输出直接比较 int8 值即可(逐张量仿射量化保序,scale>0),不必反量化
//   - FP16 输出把 half 的位模式映射成可按有符号整数比较的 key,不依赖 FP16 算术指令
//   - 提供标量版与 NEON 版,便于对比速度与验证结果一致
#include <cstdint>
#include <string>
#include "yolo26_post.h"   // TensorMeta / QTensor / DType

enum class SegImpl { AUTO, SCALAR, NEON };

class SegPost {
 public:
  // m:模型唯一输出 (1,C,H,W);要求 H、W 等于模型输入尺寸(全分辨率 logits)
  bool setup(const TensorMeta& m, int in_w, int in_h, std::string* err);
  void run(const QTensor& t, uint8_t* mask, SegImpl impl = SegImpl::AUTO) const;
  // 同时输出采样网格的 top1-top2 logit margin(0..255,越高越可信):
  // 不改变 mask 内容;只按 stride 采样读少量位置,避免全图浮点缓冲。
  void run_with_margin(const QTensor& t, uint8_t* mask, uint8_t* margin, int stride,
                       SegImpl impl = SegImpl::AUTO) const;
  static constexpr int kMarginStride = 8;
  static int margin_grid_dim(int n, int stride) { return (n + stride - 1) / stride; }
  int num_classes() const { return nc_; }
  int height() const { return h_; }
  int width() const { return w_; }
  static bool neon_compiled();                 // 本次编译是否带 NEON(aarch64 默认带)
  static const char* impl_name(SegImpl impl);  // AUTO 会解析成实际使用的实现

 private:
  int nc_ = 0, h_ = 0, w_ = 0;
};

// 直接调用内核(基准 / 测试用)。mask 为紧凑的 h*w。
void argmax_channels(const QTensor& t, int nc, int h, int w, uint8_t* mask, SegImpl impl);
