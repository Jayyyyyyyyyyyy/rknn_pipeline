#pragma once
// RGA 一次完成:NV12(dma-buf,MPP 解码输出) -> 缩放 + letterbox -> RGB888(NPU 输入 dma-buf)。
// 全程不经过 CPU,不 memcpy。padding 区域由 RknnDetector::fill_input(114) 在启动时填一次。
#include <cstddef>
#include <map>
#include <string>
#include "rga.h"      // RK_FORMAT_* 像素格式枚举定义在这里(部分 librga 版本的 im2d.hpp 不会自动包含)
#include "im2d.hpp"
#include "yolo26_post.h"

class RgaLetterbox {
 public:
  ~RgaLetterbox();
  bool init(int src_w, int src_h, int dst_w, int dst_h, int dst_fd, int dst_wstride, size_t dst_size,
            std::string* err);
  bool run(int src_fd, int src_wstride, int src_hstride);
  const Letterbox& info() const { return lb_; }

 private:
  rga_buffer_handle_t src_handle(int fd, size_t size);
  Letterbox lb_{};
  int src_w_ = 0, src_h_ = 0, dst_w_ = 0, dst_h_ = 0, dst_ws_ = 0;
  rga_buffer_handle_t dst_handle_ = 0;
  im_rect srect_{}, drect_{};
  std::map<int, rga_buffer_handle_t> src_handles_;  // MPP 解码 buffer 池固定,按 fd 缓存 import 结果
  bool checked_ = false;
};
