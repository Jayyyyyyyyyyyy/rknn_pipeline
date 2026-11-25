#pragma once
// Sink:把 JoinedFrame 画到 NV12 拷贝上,写 mp4 / 裸流。
// 汇聚的 det/pose 画框,seg 用最近邻放大叠加。
// 不引入字体库,标签沿用 M0 的 3x5 数字。
#include <memory>
#include <string>
#include <vector>

#include "../aggregator/aggregator.h"
#include "../source/mpp_decoder.h"
#include "nv12_draw.h"
#include "output_utils.h"
#include "seg_overlay.h"
class Sink {
 public:
  bool open_mp4(const std::string& path, int w, int h, double fps) {
    // 用 ffmpeg 命令行,输入 NV12
    std::string cmd = "ffmpeg -y -loglevel error -f rawvideo -pixel_format nv12 "
                      "-video_size " +
                      std::to_string(w) + "x" + std::to_string(h) + " -framerate " +
                      std::to_string(fps) + " -i - -c:v libx264 -preset veryfast -pix_fmt yuv420p '" +
                      path + "'";
    pipe_ = popen(cmd.c_str(), "w");
    return pipe_ != nullptr;
  }
  bool open_stdout() {
    pipe_ = stdout;
    return true;
  }
  void prepare(int w, int h) { packed_.resize((size_t)w * h * 3 / 2); }

  void write(const Frame& f, const JoinedFrame& j) {
    if (!pipe_) return;
    const DecodedFrame& df = f.raw();
    Mp4MppDecoder::cpu_begin(df);
    Nv12View src{(uint8_t*)df.ptr, df.width, df.height, df.hor_stride, df.ver_stride};
    pack_nv12(src, packed_);
    Mp4MppDecoder::cpu_end(df);
    Nv12View im{(uint8_t*)packed_.data(), df.width, df.height, df.width, df.height};
    // det / pose
    for (auto& kv : j.by_model) {
      const Result& r = kv.second;
      if (r.kind == ModelKind::Segmentation) {
        // 最近邻放大叠加
        draw_seg_overlay(im, r.data.mask.data(), r.data.mask_w, r.data.mask_h,
                         letterbox_for(f, r), -1, 115);
      } else {
        draw_dets(im, r.data.dets, 0.25f);
      }
    }
    fwrite(packed_.data(), 1, packed_.size(), pipe_);
  }

  void close() {
    if (pipe_ && pipe_ != stdout) {
      int rc = pclose(pipe_);
      if (rc != 0) LOGI("[warn] ffmpeg 退出码 %d\n", rc);
    }
    pipe_ = nullptr;
  }

 private:
  Letterbox letterbox_for(const Frame& f, const Result& r) {
    // 与 RgaLetterbox 同一套几何:原图 -> 640 letterbox
    Letterbox lb;
    const int dw = r.data.mask_w, dh = r.data.mask_h;
    const float sc = std::min((float)dw / f.width(), (float)dh / f.height());
    const int nw = std::max(2, (int)std::lround(f.width() * sc) & ~1);
    const int nh = std::max(2, (int)std::lround(f.height() * sc) & ~1);
    lb.sx = (float)nw / f.width();
    lb.sy = (float)nh / f.height();
    lb.pad_x = ((dw - nw) / 2) & ~1;
    lb.pad_y = ((dh - nh) / 2) & ~1;
    lb.src_w = f.width();
    lb.src_h = f.height();
    lb.dst_w = dw;
    lb.dst_h = dh;
    return lb;
  }
  FILE* pipe_ = nullptr;
  std::vector<uint8_t> packed_;
};
