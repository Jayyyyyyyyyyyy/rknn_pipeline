#pragma once
// RKNN 检测模型封装:零拷贝 IO。
//  输入:rknn_create_mem2(NON_CACHEABLE) 分配的 dma-buf,RGA 直接写入,NPU 直接读取(不 memcpy)
//  输出:rknn_set_io_mem 绑定的 INT8 NCHW 张量(只用于后处理读取)
#include <cstdint>
#include <string>
#include <vector>
#include "rknn_api.h"
#include "yolo26_post.h"

class RknnDetector {
 public:
  RknnDetector() = default;
  ~RknnDetector();
  RknnDetector(const RknnDetector&) = delete;
  RknnDetector& operator=(const RknnDetector&) = delete;

  // core_mask: rknn_core_mask 的整数值(0=AUTO, 1=CORE0, 2=CORE1, 4=CORE2, 3=CORE0_1, 7=ALL)
  bool init(const std::string& model_path, int core_mask, std::string* err);
  // init() 只负责建立 IO,不校验输出类型;print_info() 之后再调用 check_outputs() 校验
  bool check_outputs(std::string* err) const;
  bool run();                 // rknn_run + 输出 cache 同步
  bool run_ctx(rknn_context ctx);  // 用 dup 出来的 ctx 跑(IO mem 仍共享)
  bool sync_out();
  rknn_context& ctx() { return ctx_; }
  void fill_input(uint8_t v); // 用于 letterbox 的 padding 区域(只需在启动时调用一次)
  void print_info() const;

  int in_w = 0, in_h = 0, in_c = 3, in_wstride = 0;
  size_t in_size = 0;
  int in_fd = -1;
  uint8_t* in_virt = nullptr;
  std::vector<TensorMeta> metas;
  std::vector<QTensor> outs;

 private:
  rknn_context ctx_ = 0;
  rknn_tensor_mem* in_mem_ = nullptr;
  std::vector<rknn_tensor_mem*> out_mems_;
  std::vector<rknn_tensor_attr> out_attrs_;
  rknn_tensor_attr in_attr_{};
  rknn_sdk_version ver_{};
  bool sync_warned_ = false;
  std::string unsupported_;   // 不支持的输出布局描述(空 = 全部支持)
};
