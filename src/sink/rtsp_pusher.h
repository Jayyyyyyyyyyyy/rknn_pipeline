#pragma once
// RTSP 推流器:进程内 ffmpeg muxer,把 MPP 硬编的 Annex-B H.264 码流
// 推给独立 MediaMTX 服务(推流协议 RTSP ANNOUNCE / RTP over TCP)。
//
// 为什么不进程内起 RTSP 服务器:
//   板上 apt 没有-live555/liblivemedia-dev(需要源码编译,git clone github 失败);
//   MediaMTX 单二进制,吃 RTSP 推流再分发多客户端(RTSP / WebRTC / HLS)。
//   程序侧只需推 rtsp://127.0.0.1:8554/live,延迟 ~0.5-1s(TCP 可靠不花屏)。
//
// 用法:
//   rtsp::Pusher p;
//   p.open("rtsp://127.0.0.1:8554/live", 1920, 1080, 30, sps_pps_annexb, &err);
//   p.write(annexb_frame, pts, is_key);
//   p.close();
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../utils/logging.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
}

namespace rtsp {

class Pusher {
 public:
  ~Pusher() { close(); }

  bool open(const std::string& url, int w, int h, int fps,
            const std::vector<uint8_t>& annexb_hdr, std::string* err) {
    close();
    avformat_network_init();
    AVFormatContext* fmt = nullptr;
    int ret = avformat_alloc_output_context2(&fmt, nullptr, "rtsp", url.c_str());
    if (ret < 0) return fail(err, "alloc context", ret);
    AVStream* st = avformat_new_stream(fmt, nullptr);
    if (!st) { avformat_free_context(fmt); return fail(err, "new stream", 0); }
    st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    st->codecpar->codec_id = AV_CODEC_ID_H264;
    st->codecpar->width = w;
    st->codecpar->height = h;
    st->codecpar->format = AV_PIX_FMT_YUV420P;
    // extradata:Annex-B SPS/PPS(MPP HEADER_MODE_EACH_IDR 的 hdr() 就是这个)
    if (!annexb_hdr.empty()) {
      st->codecpar->extradata = (uint8_t*)av_mallocz(annexb_hdr.size() + AV_INPUT_BUFFER_PADDING_SIZE);
      if (!st->codecpar->extradata) { avformat_free_context(fmt); return fail(err, "extradata alloc", 0); }
      memcpy(st->codecpar->extradata, annexb_hdr.data(), annexb_hdr.size());
      st->codecpar->extradata_size = (int)annexb_hdr.size();
    }
    st->time_base = AVRational{1, fps};
    st->avg_frame_rate = AVRational{fps, 1};
    st->r_frame_rate = AVRational{fps, 1};

    AVDictionary* opts = nullptr;
    // TCP interleaved:内网/WiFi 都不花屏;UDP 在 WiFi 上会马赛克
    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    // 5s 内连不上就放弃,别卡解码线程
    av_dict_set(&opts, "rw_timeout", "5000000", 0);
    ret = avformat_write_header(fmt, &opts);
    av_dict_free(&opts);
    if (ret < 0) { avformat_free_context(fmt); return fail(err, "write header(检查 mediamtx 是否已启动)", ret); }

    fmt_ = fmt;
    st_ = st;
    fps_ = fps;
    url_ = url;
    quit_ = false;
    th_ = std::thread([this] { worker_loop(); });
    return true;
  }

  // data: 完整 Annex-B NAL(可能含 SPS/PPS+IDR);pts: 帧号(1/fps)
  // 仅入队(拷贝码流),网络阻塞/抖动只影响独立推送线程,不拖住 sink/解码/推理
  bool write(const uint8_t* data, size_t len, int64_t pts, bool is_key) {
    if (!fmt_ || !st_ || !data || len == 0) return false;
    Pkt p;
    p.data.assign(data, data + len);
    p.pts = pts;
    p.key = is_key;
    {
      std::lock_guard<std::mutex> lk(qmu_);
      if (quit_) return false;
      if (q_.size() >= kMaxQueue) {
        // 长时间网络卡顿:关键帧到来则丢掉旧队列从新 GOP 开始,否则丢当前帧
        if (is_key) {
          q_.clear();
        } else {
          ++dropped_;
          return false;
        }
      }
      q_.push_back(std::move(p));
    }
    qcv_.notify_one();
    return true;
  }

  void close() {
    if (th_.joinable()) {
      {
        std::lock_guard<std::mutex> lk(qmu_);
        quit_ = true;
      }
      qcv_.notify_all();
      th_.join();
    }
    if (fmt_) {
      av_write_trailer(fmt_);
      avformat_free_context(fmt_);
      fmt_ = nullptr;
      st_ = nullptr;
    }
  }

  uint64_t sent() const { return sent_.load(); }
  uint64_t write_fails() const { return fail_writes_.load(); }
  uint64_t dropped() const { return dropped_.load(); }
  const std::string& url() const { return url_; }

 private:
  struct Pkt {
    std::vector<uint8_t> data;
    int64_t pts = 0;
    bool key = false;
  };
  static constexpr size_t kMaxQueue = 64;  // ~4s @15fps 缓冲

  void worker_loop() {
    for (;;) {
      Pkt p;
      {
        std::unique_lock<std::mutex> lk(qmu_);
        qcv_.wait(lk, [&] { return !q_.empty() || quit_; });
        if (q_.empty()) {
          if (quit_) break;
          continue;
        }
        p = std::move(q_.front());
        q_.pop_front();
      }
      write_frame(p.data.data(), p.data.size(), p.pts, p.key);
    }
  }

  void write_frame(const uint8_t* data, size_t len, int64_t pts, bool is_key) {
    if (!fmt_ || !st_) return;
    AVPacket pkt;
    av_init_packet(&pkt);
    pkt.data = const_cast<uint8_t*>(data);
    pkt.size = (int)len;
    pkt.pts = pts;
    pkt.dts = pts;
    pkt.duration = 1;
    pkt.stream_index = st_->index;
    if (is_key) pkt.flags |= AV_PKT_FLAG_KEY;
    av_packet_rescale_ts(&pkt, AVRational{1, fps_}, st_->time_base);
    int ret = av_interleaved_write_frame(fmt_, &pkt);
    if (ret < 0) {
      const uint64_t f = fail_writes_.fetch_add(1) + 1;
      if (f <= 3 || f % 300 == 0)
        LOGI("[rtsp] write_frame 失败 ret=%d (累计 %llu)\n", ret, (unsigned long long)f);
      return;
    }
    sent_.fetch_add(1);
  }

  static bool fail(std::string* err, const char* what, int ret) {
    char buf[64] = {0};
    if (ret) av_strerror(ret, buf, sizeof(buf));
    if (err) *err = std::string(what) + (ret ? ": " + std::string(buf) : "");
    LOGI("[rtsp] %s\n", err ? err->c_str() : what);
    return false;
  }

  AVFormatContext* fmt_ = nullptr;
  AVStream* st_ = nullptr;
  int fps_ = 30;
  std::string url_;
  std::mutex qmu_;
  std::condition_variable qcv_;
  std::deque<Pkt> q_;
  bool quit_ = false;
  std::thread th_;
  std::atomic<uint64_t> sent_{0}, fail_writes_{0}, dropped_{0};
};

}  // namespace rtsp
