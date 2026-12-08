#pragma once
// UVC 摄像头源:/dev/videoX MJPG 采集 → Rockchip MPP MJPEG 硬解 → NV12 dma-buf。
//
// 为什么走底层 task 接口(mpp issue #963 / 官方文档 PR #964 / gst-mpp mppjpegdec):
// 旧版 MPP 的 MJPEG 输入任务池只有 1 个,且被 EOS 预留逻辑抽干,
// decode_put_packet 会永久返回 MPP_ERR_BUFFER_FULL(-1012);
// 同时 MJPEG 必须由调用方通过 KEY_OUTPUT_FRAME 提供输出帧。
// 流程:poll INPUT → 挂 packet+frame → enqueue → poll OUTPUT → 取帧。
// 输入/输出缓冲均为 DRM dma-buf(普通内存会被内核 mpp_service 拒绝)。
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <deque>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/videodev2.h>

#include <rockchip/rk_mpi.h>
#include <rockchip/rk_type.h>
#include <rockchip/mpp_task.h>
#include <rockchip/mpp_meta.h>

#include "frame_source.h"
#include "mpp_decoder.h"
#include "../utils/logging.h"
#include "../utils/common.h"

class UvcMjpegDecoder : public FrameSource {
 public:
  ~UvcMjpegDecoder() override { close(); }

  bool open(const std::string& dev, int w, int h, int fps, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    fd_ = ::open(dev.c_str(), O_RDWR);
    if (fd_ < 0) return fail("打开摄像头失败: " + dev + " (" + strerror(errno) + ")");

    v4l2_capability cap{};
    if (xioctl(VIDIOC_QUERYCAP, &cap) != 0) return fail("VIDIOC_QUERYCAP 失败");
    if (!(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE) || !(cap.capabilities & V4L2_CAP_STREAMING))
      return fail("设备不支持流式采集: " + dev);

    // 请求 MJPG + 目标分辨率(驱动会把不支持的值调整成最近档,S_FMT 回读实际值)
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.width = w;
    fmt.fmt.pix.height = h;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(VIDIOC_S_FMT, &fmt) != 0) return fail("S_FMT(MJPG) 失败");
    width_ = (int)fmt.fmt.pix.width;
    height_ = (int)fmt.fmt.pix.height;

    // 帧率
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe = {1, (unsigned)fps};
    if (xioctl(VIDIOC_S_PARM, &parm) == 0 && parm.parm.capture.timeperframe.denominator > 0)
      fps_ = (double)parm.parm.capture.timeperframe.denominator /
             (double)parm.parm.capture.timeperframe.numerator;
    else
      fps_ = 30.0;

    // 采集缓冲区(5 个:帧在流水线里最多滞后几帧)
    v4l2_requestbuffers req{};
    req.count = 5;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(VIDIOC_REQBUFS, &req) != 0 || req.count < 3) return fail("REQBUFS 失败");
    nbuf_ = (int)req.count;
    for (int i = 0; i < nbuf_; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = (unsigned)i;
      if (xioctl(VIDIOC_QUERYBUF, &b) != 0) return fail("QUERYBUF 失败");
      void* m = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
      if (m == MAP_FAILED) return fail("mmap 摄像头缓冲失败");
      bufs_.push_back({(uint8_t*)m, (size_t)b.length});
      if (qbuf(i) != 0) return fail("QBUF 失败");
    }
    v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(VIDIOC_STREAMON, &t) != 0) return fail("STREAMON 失败");

    // MPP MJPEG:必须 task 接口 + 调用方提供输出帧(见文件头注释)
    if (mpp_create(&ctx_, &mpi_) != MPP_OK) return fail("mpp_create 失败");
    if (mpp_init(ctx_, MPP_CTX_DEC, MPP_VIDEO_CodingMJPEG) != MPP_OK) return fail("mpp_init(MJPEG) 失败");

    // DRM 内部组:MPP 自己分配 dma-buf(普通内存会被内核拒绝)
    if (mpp_buffer_group_get_internal(&pkt_grp_, MPP_BUFFER_TYPE_DRM) != MPP_OK)
      return fail("packet DRM 组失败");
    if (mpp_buffer_group_get_internal(&frm_grp_, MPP_BUFFER_TYPE_DRM) != MPP_OK)
      return fail("frame DRM 组失败");
    // 输出帧绑定外部组 → 解码后的 dma-buf 由我们持有,下游 RGA 直接用 fd
    if (mpi_->control(ctx_, MPP_DEC_SET_EXT_BUF_GROUP, frm_grp_) != MPP_OK)
      return fail("绑定输出缓冲组失败");

    // JPEG 可能 420/422,输出缓冲按 2x 对齐尺寸预留(官方 demo 同款)
    hor_ = MPP_ALIGN(width_, 16);
    ver_ = MPP_ALIGN(height_, 16);
    out_size_ = (size_t)hor_ * ver_ * 2;
    if (mpp_buffer_get(pkt_grp_, &pkt_buf_, kInBufSize) != MPP_OK) return fail("packet buffer 失败");
    if (mpp_packet_init_with_buffer(&pkt_, pkt_buf_) != MPP_OK) return fail("packet 失败");
    if (mpp_frame_init(&out_frame_) != MPP_OK) return fail("输出 frame 失败");
    mpp_frame_set_width(out_frame_, width_);
    mpp_frame_set_height(out_frame_, height_);
    mpp_frame_set_hor_stride(out_frame_, hor_);
    mpp_frame_set_ver_stride(out_frame_, ver_);
    mpp_frame_set_fmt(out_frame_, MPP_FMT_YUV420SP);

    LOGI("uvc: %s MJPG %dx%d %.0ffps(task 接口 DRM dma-buf 硬解 NV12)\n",
         dev.c_str(), width_, height_, fps_);

    if (!raw_path_.empty()) {
      rawf_ = fopen(raw_path_.c_str(), "wb");
      if (!rawf_) {
        LOGE("[uvc] 原流录制打开失败,继续无原片: %s (%s)\n", raw_path_.c_str(), strerror(errno));
      } else {
        setvbuf(rawf_, nullptr, _IOFBF, 4 << 20);
        LOGI("[uvc] 原流录制 -> %s (MJPG 直存,收尾自动封装同名 .mp4)\n", raw_path_.c_str());
      }
    }
    return true;
  }

  bool next(DecodedFrame& out) override {
    for (;;) {
      if (stop_requested()) return false;
      if (!q_.empty()) {
        out = q_.front();
        q_.pop_front();
        out.seq = seq_++;
        return true;
      }
      if (eos_got_) return false;
      // 顺手收解码输出(上一帧可能已就绪)
      collect_output();
      if (!q_.empty()) continue;

      // 等一帧 MJPG
      pollfd pfd{fd_, POLLIN, 0};
      int r = ::poll(&pfd, 1, 500);
      if (r < 0) { if (errno == EINTR) continue; return false; }
      if (r == 0) continue;  // 超时重查 stop 标志
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      if (xioctl(VIDIOC_DQBUF, &b) != 0) {
        if (errno == EAGAIN) continue;
        return false;
      }
      const int idx = (int)b.index;
      const size_t bytes = b.bytesused;
      if (bytes == 0 || bytes > kInBufSize) {
        qbuf(idx);
        continue;
      }
      // 原视频录制:摄像头原始 MJPG 帧直存(零转码零损失);写失败只停录制,不断管线
      if (rawf_) {
        if (fwrite(bufs_[idx].data, 1, bytes, rawf_) == bytes) {
          ++raw_frames_;
          raw_bytes_ += (long long)bytes;
        } else {
          LOGE("[uvc] 原流写盘失败,停止录制(已录 %ld 帧): %s\n", raw_frames_, strerror(errno));
          fclose(rawf_);
          rawf_ = nullptr;
        }
      }
      memcpy(mpp_buffer_get_ptr(pkt_buf_), bufs_[idx].data, bytes);
      if (qbuf(idx) != 0) return false;  // 摄像头缓冲归还失败,别再继续

      // 提交解码任务:poll INPUT → 挂 packet+frame → enqueue
      MppTask task = nullptr;
      if (mpi_->poll(ctx_, MPP_PORT_INPUT, (MppPollType)200) != MPP_OK ||
          mpi_->dequeue(ctx_, MPP_PORT_INPUT, &task) != MPP_OK || !task) {
        LOGI("[uvc] INPUT 无任务\n");
        continue;
      }
      mpp_packet_set_pos(pkt_, mpp_buffer_get_ptr(pkt_buf_));
      mpp_packet_set_length(pkt_, bytes);
      mpp_packet_set_pts(pkt_, pts_++);

      // 每帧一块输出 DRM dma-buf + 一个新 MppFrame(生命周期跟 DecodedFrame 走)
      MppBuffer ob = nullptr;
      if (mpp_buffer_get(frm_grp_, &ob, out_size_) != MPP_OK) {
        mpi_->enqueue(ctx_, MPP_PORT_INPUT, task);
        continue;
      }
      MppFrame of = nullptr;
      if (mpp_frame_init(&of) != MPP_OK) {
        mpp_buffer_put(ob);
        mpi_->enqueue(ctx_, MPP_PORT_INPUT, task);
        continue;
      }
      mpp_frame_set_width(of, width_);
      mpp_frame_set_height(of, height_);
      mpp_frame_set_hor_stride(of, hor_);
      mpp_frame_set_ver_stride(of, ver_);
      mpp_frame_set_fmt(of, MPP_FMT_YUV420SP);
      mpp_frame_set_buffer(of, ob);  // +1 buffer 引用,deinit 时 put
      mpp_buffer_put(ob);            // 持有移交给 frame
      mpp_task_meta_set_packet(task, KEY_INPUT_PACKET, pkt_);
      mpp_task_meta_set_frame(task, KEY_OUTPUT_FRAME, of);
      if (mpi_->enqueue(ctx_, MPP_PORT_INPUT, task) != MPP_OK) {
        LOGI("[uvc] enqueue INPUT 失败\n");
        mpp_frame_deinit(&of);  // 连带 put buffer
        continue;
      }
      collect_output();
    }
  }

  void release(DecodedFrame& f) override {
    // frame 拥有 buffer 引用(set_buffer 时 +1,deinit 时 put)。
    // 不能再 put(f.buf),否则计数多减,组提前复用正在 RGA 用的 dma-buf。
    if (f.frame) mpp_frame_deinit(&f.frame);
    f = DecodedFrame();
  }

  void request_stop() override { stop_ = true; }

  // 原视频录制:UVC 采集的 MJPG 帧原样落盘,close() 时用 ffmpeg -c copy 封装成 mp4
  void set_raw_out(const std::string& p) { raw_path_ = p; }

  double fps() const override { return fps_; }
  int width() const override { return width_; }
  int height() const override { return height_; }

 private:
  struct CamBuf { uint8_t* data; size_t len; };

  long xioctl(unsigned long cmd, void* arg) {
    long r;
    do { r = ioctl(fd_, cmd, arg); } while (r < 0 && errno == EINTR);
    return r;
  }
  int qbuf(int idx) {
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    b.index = (unsigned)idx;
    return (int)xioctl(VIDIOC_QBUF, &b);
  }

  void collect_output() {
    // poll OUTPUT → dequeue → 从 meta 取回我们挂的输出 frame
    if (mpi_->poll(ctx_, MPP_PORT_OUTPUT, (MppPollType)0) != MPP_OK) return;
    MppTask task = nullptr;
    if (mpi_->dequeue(ctx_, MPP_PORT_OUTPUT, &task) != MPP_OK || !task) return;
    MppFrame fr = nullptr;
    if (mpp_task_meta_get_frame(task, KEY_OUTPUT_FRAME, &fr) != MPP_OK || !fr) {
      mpi_->enqueue(ctx_, MPP_PORT_OUTPUT, task);
      return;
    }
    // 任务还回 OUTPUT 口(内部回收 INPUT 任务用)
    mpi_->enqueue(ctx_, MPP_PORT_OUTPUT, task);

    // 错误路径必须 deinit,否则 4MB dma-buf 被 frame 永久持有
    if (mpp_frame_get_eos(fr)) { eos_got_ = true; mpp_frame_deinit(&fr); return; }
    if (mpp_frame_get_errinfo(fr) || mpp_frame_get_discard(fr)) {
      mpp_frame_deinit(&fr);
      return;
    }
    MppBuffer b = mpp_frame_get_buffer(fr);
    if (!b) { mpp_frame_deinit(&fr); return; }
    const MppFrameFormat fmt = mpp_frame_get_fmt(fr);
    if ((fmt & MPP_FRAME_FBC_MASK) || (fmt & MPP_FRAME_FMT_MASK) != MPP_FMT_YUV420SP) {
      LOGI("[uvc] 不支持的解码输出格式 0x%x(需要 8bit NV12)\n", (unsigned)fmt);
      mpp_frame_deinit(&fr);
      return;
    }
    DecodedFrame d;
    d.frame = fr;                   // frame 拥有 buffer,release 时 deinit
    d.buf = b;                      // 仅作 fd/ptr 便捷访问,不再单独 put
    d.fd = mpp_buffer_get_fd(b);
    d.ptr = (uint8_t*)mpp_buffer_get_ptr(b);
    d.width = width_;
    d.height = height_;
    d.hor_stride = hor_;
    d.ver_stride = ver_;
    q_.push_back(d);
  }

  // 收尾:裸 MJPG 流封装成同名 mp4(-c:v copy,不重编码、不损画质)
  void finalize_raw() {
    const long frames = raw_frames_;
    const long long bytes = raw_bytes_;
    raw_frames_ = 0;
    raw_bytes_ = 0;
    if (frames <= 0) {
      LOGI("[uvc] 原流未录到帧,跳过封装\n");
      return;
    }
    std::string mp4 = raw_path_;
    const auto dot = mp4.find_last_of('.');
    std::string ext = dot == std::string::npos ? "" : mp4.substr(dot + 1);
    for (auto& c : ext) c = (char)std::tolower((unsigned char)c);
    if (ext == "mjpg" || ext == "mjpeg")
      mp4 = mp4.substr(0, dot) + ".mp4";
    else
      mp4 += ".mp4";
    const double fps = fps_ > 1 ? fps_ : 30.0;
    char cmd[1600];
    snprintf(cmd, sizeof(cmd),
             "ffmpeg -y -loglevel warning -framerate %.3f -f mjpeg -i '%s' -c:v copy '%s'",
             fps, raw_path_.c_str(), mp4.c_str());
    if (raw_path_.find('\'') != std::string::npos || mp4.find('\'') != std::string::npos) {
      LOGE("[uvc] 路径含单引号,跳过自动封装;手动: %s\n", cmd);
      return;
    }
    LOGI("[uvc] 原流收尾: %ld 帧 %.1fMB,封装 -> %s\n", frames,
         (double)bytes / (1024.0 * 1024.0), mp4.c_str());
    const int rc = system(cmd);
    if (rc != 0)
      LOGE("[uvc] 原流封装失败 rc=%d;手动重试: %s\n", rc, cmd);
    else
      LOGI("[uvc] 原视频已保存: %s\n", mp4.c_str());
  }

  void close() {
    if (rawf_) {
      fflush(rawf_);
      fclose(rawf_);
      rawf_ = nullptr;
      finalize_raw();
    }
    if (fd_ >= 0) {
      v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      ioctl(fd_, VIDIOC_STREAMOFF, &t);
      for (auto& c : bufs_) if (c.data) munmap(c.data, c.len);
      v4l2_requestbuffers req{};
      req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      req.memory = V4L2_MEMORY_MMAP;
      ioctl(fd_, VIDIOC_REQBUFS, &req);  // count=0 释放
      ::close(fd_);
      fd_ = -1;
    }
    bufs_.clear();
    for (auto& f : q_) if (f.frame) mpp_frame_deinit(&f.frame);
    q_.clear();
    if (pkt_) { mpp_packet_deinit(&pkt_); pkt_ = nullptr; }
    if (out_frame_) { mpp_frame_deinit(&out_frame_); out_frame_ = nullptr; }
    if (pkt_buf_) { mpp_buffer_put(pkt_buf_); pkt_buf_ = nullptr; }
    if (pkt_grp_) { mpp_buffer_group_put(pkt_grp_); pkt_grp_ = nullptr; }
    if (frm_grp_) { mpp_buffer_group_put(frm_grp_); frm_grp_ = nullptr; }
    if (ctx_) { mpi_->reset(ctx_); mpp_destroy(ctx_); ctx_ = nullptr; }
  }

  int fd_ = -1;
  int nbuf_ = 0;
  std::vector<CamBuf> bufs_;
  std::deque<DecodedFrame> q_;
  std::string raw_path_;  // 非空 = 原流录制(MJPG 直存)
  FILE* rawf_ = nullptr;
  long raw_frames_ = 0;
  long long raw_bytes_ = 0;
  MppCtx ctx_ = nullptr;
  MppApi* mpi_ = nullptr;
  MppBufferGroup pkt_grp_ = nullptr, frm_grp_ = nullptr;
  MppBuffer pkt_buf_ = nullptr;
  MppPacket pkt_ = nullptr;
  MppFrame out_frame_ = nullptr;
  size_t out_size_ = 0;
  int hor_ = 0, ver_ = 0;
  static constexpr size_t kInBufSize = 4 << 20;  // 1080p MJPG 单帧上限 4MB
  long seq_ = 0, pts_ = 0;
  double fps_ = 30.0;
  int width_ = 0, height_ = 0;
  bool eos_got_ = false;
};
