#include "mpp_decoder.h"

#include <unistd.h>
#include <cstring>
#include "../utils/common.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
}

Mp4MppDecoder::~Mp4MppDecoder() {
  for (auto& f : q_) if (f.frame) mpp_frame_deinit(&f.frame);
  if (ctx_) { mpi_->reset(ctx_); mpp_destroy(ctx_); }
  if (bpkt_) av_packet_free(&bpkt_);
  if (pkt_) av_packet_free(&pkt_);
  if (bsf_) av_bsf_free(&bsf_);
  if (fmt_) avformat_close_input(&fmt_);
}

bool Mp4MppDecoder::open(const std::string& path, std::string* err) {
  auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
  if (avformat_open_input(&fmt_, path.c_str(), nullptr, nullptr) < 0) return fail("无法打开视频: " + path);
  if (avformat_find_stream_info(fmt_, nullptr) < 0) return fail("avformat_find_stream_info 失败");
  vstream_ = av_find_best_stream(fmt_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (vstream_ < 0) return fail("没有视频流");
  AVStream* st = fmt_->streams[vstream_];
  AVCodecParameters* par = st->codecpar;

  MppCodingType coding;
  const char* bsf_name;
  if (par->codec_id == AV_CODEC_ID_H264) { coding = MPP_VIDEO_CodingAVC; bsf_name = "h264_mp4toannexb"; }
  else if (par->codec_id == AV_CODEC_ID_HEVC) { coding = MPP_VIDEO_CodingHEVC; bsf_name = "hevc_mp4toannexb"; }
  else return fail("只支持 H.264 / H.265 视频");
  width_ = par->width; height_ = par->height;
  if (st->avg_frame_rate.num > 0 && st->avg_frame_rate.den > 0) fps_ = av_q2d(st->avg_frame_rate);

  const AVBitStreamFilter* f = av_bsf_get_by_name(bsf_name);
  if (!f || av_bsf_alloc(f, &bsf_) < 0) return fail("创建 bitstream filter 失败");
  avcodec_parameters_copy(bsf_->par_in, par);
  bsf_->time_base_in = st->time_base;
  if (av_bsf_init(bsf_) < 0) return fail("av_bsf_init 失败");
  pkt_ = av_packet_alloc();
  bpkt_ = av_packet_alloc();

  if (mpp_create(&ctx_, &mpi_) != MPP_OK) return fail("mpp_create 失败");
  if (mpp_init(ctx_, MPP_CTX_DEC, coding) != MPP_OK) return fail("mpp_init 失败");
  int fast = 1;
  mpi_->control(ctx_, MPP_DEC_SET_PARSER_FAST_MODE, &fast);
  LOGI("video: %s %dx%d %.2ffps\n", par->codec_id == AV_CODEC_ID_H264 ? "H.264" : "H.265", width_, height_, fps_);
  return true;
}

bool Mp4MppDecoder::put(const uint8_t* data, size_t size, bool eos) {
  MppPacket p = nullptr;
  mpp_packet_init(&p, (void*)data, size);
  mpp_packet_set_pts(p, pts_++);
  if (eos) mpp_packet_set_eos(p);
  const double t0 = now_ms();
  bool ok = true;
  while (mpi_->decode_put_packet(ctx_, p) != MPP_OK) {
    drain();            // 输入队列满 = 输出 buffer 没人取,先把帧取出来
    usleep(500);
    if (now_ms() - t0 > 5000) { LOGI("decode_put_packet 超时\n"); ok = false; break; }
  }
  mpp_packet_deinit(&p);
  return ok;
}

void Mp4MppDecoder::drain() {
  for (;;) {
    MppFrame f = nullptr;
    MPP_RET r = mpi_->decode_get_frame(ctx_, &f);
    if (r != MPP_OK || !f) return;
    if (mpp_frame_get_info_change(f)) {
      LOGI("mpp info change: %dx%d stride %dx%d fmt=0x%x\n", mpp_frame_get_width(f), mpp_frame_get_height(f),
           mpp_frame_get_hor_stride(f), mpp_frame_get_ver_stride(f), (unsigned)mpp_frame_get_fmt(f));
      mpi_->control(ctx_, MPP_DEC_SET_INFO_CHANGE_READY, nullptr);
      mpp_frame_deinit(&f);
      continue;
    }
    const bool is_eos = mpp_frame_get_eos(f) != 0;
    MppBuffer b = mpp_frame_get_buffer(f);
    if (is_eos) eos_got_ = true;
    if (!b || mpp_frame_get_errinfo(f) || mpp_frame_get_discard(f)) { mpp_frame_deinit(&f); continue; }
    const MppFrameFormat fmt = mpp_frame_get_fmt(f);
    if ((fmt & MPP_FRAME_FBC_MASK) || (fmt & MPP_FRAME_FMT_MASK) != MPP_FMT_YUV420SP) {
      LOGI("不支持的解码输出格式 0x%x(需要 8bit NV12,非 AFBC)\n", (unsigned)fmt);
      mpp_frame_deinit(&f);
      continue;
    }
    DecodedFrame d;
    d.frame = f; d.buf = b;
    d.fd = mpp_buffer_get_fd(b);
    d.ptr = (uint8_t*)mpp_buffer_get_ptr(b);
    d.width = (int)mpp_frame_get_width(f); d.height = (int)mpp_frame_get_height(f);
    d.hor_stride = (int)mpp_frame_get_hor_stride(f); d.ver_stride = (int)mpp_frame_get_ver_stride(f);
    q_.push_back(d);
  }
}

bool Mp4MppDecoder::feed_one() {
  for (;;) {
    int r = av_bsf_receive_packet(bsf_, bpkt_);
    if (r == 0) {
      bool ok = put(bpkt_->data, (size_t)bpkt_->size, false);
      av_packet_unref(bpkt_);
      return ok;
    }
    if (r == AVERROR_EOF) {
      put(nullptr, 0, true);
      eos_sent_ = true;
      return true;
    }
    if (demux_done_) return false;
    int rr = av_read_frame(fmt_, pkt_);
    if (rr < 0) { av_bsf_send_packet(bsf_, nullptr); demux_done_ = true; continue; }
    if (pkt_->stream_index != vstream_) { av_packet_unref(pkt_); continue; }
    av_bsf_send_packet(bsf_, pkt_);  // 接管 pkt_ 的引用
  }
}

bool Mp4MppDecoder::next(DecodedFrame& out) {
  double eos_wait_start = 0;
  for (;;) {
    if (!q_.empty()) {
      out = q_.front(); q_.pop_front();
      out.seq = seq_++;
      return true;
    }
    drain();
    if (!q_.empty()) continue;
    if (eos_got_) return false;
    if (eos_sent_) {
      if (eos_wait_start == 0) eos_wait_start = now_ms();
      if (now_ms() - eos_wait_start > 3000) return false;
      usleep(1000);
      continue;
    }
    if (!feed_one()) return false;
  }
}

void Mp4MppDecoder::release(DecodedFrame& f) {
  if (f.frame) mpp_frame_deinit(&f.frame);
  f = DecodedFrame();
}

void Mp4MppDecoder::cpu_begin(const DecodedFrame& f) {
#ifdef HAVE_MPP_SYNC
  mpp_buffer_sync_begin(f.buf);
#else
  (void)f;
#endif
}
void Mp4MppDecoder::cpu_end(const DecodedFrame& f) {
#ifdef HAVE_MPP_SYNC
  mpp_buffer_sync_end(f.buf);
#else
  (void)f;
#endif
}
