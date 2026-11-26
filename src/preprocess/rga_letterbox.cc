#include "rga_letterbox.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include "../utils/common.h"

RgaLetterbox::~RgaLetterbox() {
  for (auto& kv : src_handles_) releasebuffer_handle(kv.second);
  if (dst_handle_) releasebuffer_handle(dst_handle_);
}

bool RgaLetterbox::init(int sw, int sh, int dw, int dh, int dst_fd, int dst_wstride, size_t dst_size,
                        std::string* err) {
  src_w_ = sw; src_h_ = sh; dst_w_ = dw; dst_h_ = dh; dst_ws_ = dst_wstride;
  // 保持宽高比缩放,宽高、偏移都取偶数(RGA 对 YUV / 对齐更友好)
  float s = std::min((float)dw / sw, (float)dh / sh);
  int nw = std::max(2, (int)std::lround(sw * s) & ~1);
  int nh = std::max(2, (int)std::lround(sh * s) & ~1);
  int px = ((dw - nw) / 2) & ~1, py = ((dh - nh) / 2) & ~1;
  lb_.sx = (float)nw / sw; lb_.sy = (float)nh / sh;
  lb_.pad_x = px; lb_.pad_y = py;
  lb_.src_w = sw; lb_.src_h = sh; lb_.dst_w = dw; lb_.dst_h = dh;
  srect_ = {0, 0, sw, sh};
  drect_ = {px, py, nw, nh};

  dst_handle_ = importbuffer_fd(dst_fd, (int)dst_size);
  if (dst_handle_ == 0) { if (err) *err = "RGA importbuffer_fd(dst) 失败"; return false; }
  LOGI("letterbox: %dx%d -> %dx%d  scale=(%.4f,%.4f) pad=(%d,%d) content=%dx%d\n", sw, sh, dw, dh, lb_.sx, lb_.sy,
       px, py, nw, nh);
  return true;
}

rga_buffer_handle_t RgaLetterbox::src_handle(int fd, size_t size) {
  auto it = src_handles_.find(fd);
  if (it != src_handles_.end()) return it->second;
  rga_buffer_handle_t h = importbuffer_fd(fd, (int)size);
  if (h != 0) {
    src_handles_[fd] = h;
    if (src_handles_.size() == 8 || src_handles_.size() == 16 || src_handles_.size() == 32)
      LOGI("[letterbox] src_handles_=%zu (fd 轮换? 输出 buffer 可能没回组)\n", src_handles_.size());
  }
  return h;
}

bool RgaLetterbox::run(int src_fd, int src_wstride, int src_hstride) {
  // MPP 解码 buffer 是「stride 对齐 + UV 平面」的 NV12,大小 = wstride * hstride * 3/2;
  // 不能用模型输入的 size_with_stride 去估计源大小。
  rga_buffer_handle_t hs = src_handle(src_fd, (size_t)src_wstride * src_hstride * 3 / 2);
  if (hs == 0) { LOGI("RGA importbuffer_fd(src fd=%d) 失败\n", src_fd); return false; }

  rga_buffer_t src = wrapbuffer_handle(hs, src_w_, src_h_, RK_FORMAT_YCbCr_420_SP);
  src.wstride = src_wstride; src.hstride = src_hstride;
  rga_buffer_t dst = wrapbuffer_handle(dst_handle_, dst_w_, dst_h_, RK_FORMAT_RGB_888);
  dst.wstride = dst_ws_; dst.hstride = dst_h_;
  rga_buffer_t pat; std::memset(&pat, 0, sizeof(pat));
  im_rect prect; std::memset(&prect, 0, sizeof(prect));

  if (!checked_) {
    IM_STATUS cs = imcheck(src, dst, srect_, drect_);
    if (cs != IM_STATUS_NOERROR && cs != IM_STATUS_SUCCESS) {
      LOGI("imcheck 失败: %s\n", imStrError(cs));
      return false;
    }
    checked_ = true;
  }
  IM_STATUS st = improcess(src, dst, pat, srect_, drect_, prect, IM_SYNC);
  if (st != IM_STATUS_SUCCESS) { LOGI("improcess 失败: %s\n", imStrError(st)); return false; }
  return true;
}
