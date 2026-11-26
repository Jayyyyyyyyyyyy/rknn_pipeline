#pragma once
// MP4 -> (FFmpeg 只做解封装 + Annex-B 转换) -> Rockchip MPP 硬解 -> NV12 dma-buf(不拷贝)。
#include <deque>
#include <string>
#include <rk_mpi.h>

#include "frame_source.h"

struct AVFormatContext;
struct AVBSFContext;
struct AVPacket;

struct DecodedFrame {
  MppFrame frame = nullptr;   // 持有引用,用完必须 release()
  MppBuffer buf = nullptr;
  int fd = -1;
  uint8_t* ptr = nullptr;     // CPU 映射地址(仅画框/输出时访问,访问前后调用 cpu_begin/cpu_end)
  int width = 0, height = 0, hor_stride = 0, ver_stride = 0;
  long seq = 0;
};

class Mp4MppDecoder : public FrameSource {
 public:
  ~Mp4MppDecoder() override;
  bool open(const std::string& path, std::string* err);
  bool next(DecodedFrame& out) override;          // false = 视频结束
  void release(DecodedFrame& f) override;
  static void cpu_begin(const DecodedFrame& f);  // CPU 读写前:cache 同步
  static void cpu_end(const DecodedFrame& f);    // CPU 写完后
  double fps() const override { return fps_; }
  int width() const override { return width_; }
  int height() const override { return height_; }

 private:
  bool feed_one();
  bool put(const uint8_t* data, size_t size, bool eos);
  void drain();

  AVFormatContext* fmt_ = nullptr;
  AVBSFContext* bsf_ = nullptr;
  AVPacket* pkt_ = nullptr;
  AVPacket* bpkt_ = nullptr;
  int vstream_ = -1;
  bool demux_done_ = false, eos_sent_ = false, eos_got_ = false;

  MppCtx ctx_ = nullptr;
  MppApi* mpi_ = nullptr;
  std::deque<DecodedFrame> q_;
  long seq_ = 0, pts_ = 0;
  double fps_ = 30.0;
  int width_ = 0, height_ = 0;
};
