#pragma once
// 解帧源统一接口:MP4 文件(Mp4MppDecoder)与 UVC 摄像头(UvcMjpegDecoder)共用。
// Frame 引用计数归零时回调 owner_->release(DecodedFrame&) 归还解码 buffer。
#include <string>

struct DecodedFrame;

class FrameSource {
 public:
  virtual ~FrameSource() = default;
  virtual bool next(DecodedFrame& out) = 0;   // false = 源结束(EOF / 停止)
  virtual void release(DecodedFrame& f) = 0;  // Frame 引用归零时归还 buffer
  virtual double fps() const = 0;
  virtual int width() const = 0;
  virtual int height() const = 0;
  virtual void request_stop() {}              // UVC:提前停止;文件源 EOF 自然结束
  void set_stop_flag(volatile int* p) { ext_stop_ = p; }

 protected:
  bool stop_requested() const {
    if (stop_) return true;
    return ext_stop_ && *ext_stop_ != 0;
  }
  volatile int* ext_stop_ = nullptr;
  bool stop_ = false;
};
