#pragma once
// MPP 硬件 H.264 编码器:1:1 移植官方 mpi_enc_test 的初始化与编码循环
// (mpi_enc_test 在本机已验证能出 SPS/PPS/IDR/P;此头文件照抄其流程)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_packet.h>
#include <rockchip/mpp_meta.h>
#include <rockchip/mpp_rc_api.h>
#include <rockchip/rk_mpi.h>
#include <rockchip/rk_mpi_cmd.h>
#include <rockchip/rk_venc_cfg.h>
#include <rockchip/rk_venc_ref.h>
#include <rockchip/rk_type.h>

#ifndef MPP_ALIGN
#define MPP_ALIGN(x, a) (((x) + (a)-1) & ~((a)-1))
#endif

class MppEncoder {
 public:
  ~MppEncoder() { close(); }

  bool init(int w, int h, int wstride, int hstride, int fps, std::string* err) {
    w_ = w; h_ = h; ws_ = wstride; hs_ = hstride; fps_ = fps;
    // pkt_buf 装输出码流(编码后远小于此);md_info 尺寸照抄 demo get_mdinfo_size(RK3588)
    const size_t pkt_size = (size_t)MPP_ALIGN(ws_, 64) * MPP_ALIGN(hs_, 64) * 3 / 2;
    md_size_ = (size_t)(MPP_ALIGN((RK_U32)ws_, 64) >> 6) * (MPP_ALIGN((RK_U32)hs_, 64) >> 6) * 32;

    MPP_RET ret = mpp_create(&ctx_, &mpi_);
    if (ret) { if (err) *err = "mpp_create 失败 " + std::to_string(ret); return false; }
    RK_S64 block = MPP_POLL_BLOCK;
    mpi_->control(ctx_, MPP_SET_OUTPUT_TIMEOUT, &block);
    ret = mpp_init(ctx_, MPP_CTX_ENC, MPP_VIDEO_CodingAVC);
    if (ret) { if (err) *err = "mpp_init(enc) 失败 " + std::to_string(ret); return false; }

    // demo: DRM 内部组(pkt_buf + md_info)+ 外部 EXT_DMA 组(输入帧零拷贝导入)
    ret = mpp_buffer_group_get_internal(&grp_, MPP_BUFFER_TYPE_DRM);
    if (ret) { if (err) *err = "buffer_group 失败 " + std::to_string(ret); return false; }
    ret = mpp_buffer_group_get_external(&ext_grp_, MPP_BUFFER_TYPE_EXT_DMA);
    if (ret) { if (err) *err = "ext buffer_group 失败 " + std::to_string(ret); return false; }
    ret = mpp_buffer_get(grp_, &pkt_buf_, pkt_size);
    if (ret) { if (err) *err = "pkt_buf 失败"; return false; }
    ret = mpp_buffer_get(grp_, &md_buf_, md_size_);
    if (ret) { if (err) *err = "md_buf 失败"; return false; }

    ret = mpp_enc_cfg_init(&cfg_);
    if (ret) { if (err) *err = "cfg_init 失败"; return false; }
    mpi_->control(ctx_, MPP_ENC_GET_CFG, cfg_);
    mpp_enc_cfg_set_s32(cfg_, "codec:type", MPP_VIDEO_CodingAVC);
    mpp_enc_cfg_set_s32(cfg_, "prep:width", w_);
    mpp_enc_cfg_set_s32(cfg_, "prep:height", h_);
    mpp_enc_cfg_set_s32(cfg_, "prep:hor_stride", ws_);
    mpp_enc_cfg_set_s32(cfg_, "prep:ver_stride", hs_);
    mpp_enc_cfg_set_s32(cfg_, "prep:format", MPP_FMT_YUV420SP);
    mpp_enc_cfg_set_s32(cfg_, "prep:range", MPP_FRAME_RANGE_JPEG);
    mpp_enc_cfg_set_s32(cfg_, "prep:mirroring", 0);
    mpp_enc_cfg_set_s32(cfg_, "prep:rotation", 0);
    mpp_enc_cfg_set_s32(cfg_, "prep:flip", 0);
    mpp_enc_cfg_set_s32(cfg_, "rc:mode", MPP_ENC_RC_MODE_CBR);
    mpp_enc_cfg_set_u32(cfg_, "rc:max_reenc_times", 0);
    mpp_enc_cfg_set_u32(cfg_, "rc:super_mode", 0);
    mpp_enc_cfg_set_u32(cfg_, "rc:drop_mode", MPP_ENC_RC_DROP_FRM_DISABLED);
    mpp_enc_cfg_set_u32(cfg_, "rc:drop_thd", 20);
    mpp_enc_cfg_set_u32(cfg_, "rc:drop_gap", 1);
    mpp_enc_cfg_set_s32(cfg_, "rc:fps_in_flex", 0);
    mpp_enc_cfg_set_s32(cfg_, "rc:fps_in_num", fps_);
    mpp_enc_cfg_set_s32(cfg_, "rc:fps_in_denom", 1);
    mpp_enc_cfg_set_s32(cfg_, "rc:fps_out_flex", 0);
    mpp_enc_cfg_set_s32(cfg_, "rc:fps_out_num", fps_);
    mpp_enc_cfg_set_s32(cfg_, "rc:fps_out_denom", 1);
    mpp_enc_cfg_set_s32(cfg_, "rc:bps_target", 8'000'000);
    mpp_enc_cfg_set_s32(cfg_, "rc:bps_max", 8'000'000 * 17 / 16);
    mpp_enc_cfg_set_s32(cfg_, "rc:bps_min", 8'000'000 * 15 / 16);
    mpp_enc_cfg_set_s32(cfg_, "rc:qp_init", -1);
    mpp_enc_cfg_set_s32(cfg_, "rc:qp_max", 51);
    mpp_enc_cfg_set_s32(cfg_, "rc:qp_min", 10);
    mpp_enc_cfg_set_s32(cfg_, "rc:qp_max_i", 51);
    mpp_enc_cfg_set_s32(cfg_, "rc:qp_min_i", 10);
    mpp_enc_cfg_set_s32(cfg_, "rc:qp_ip", 2);
    mpp_enc_cfg_set_s32(cfg_, "rc:fqp_min_i", 10);
    mpp_enc_cfg_set_s32(cfg_, "rc:fqp_max_i", 45);
    mpp_enc_cfg_set_s32(cfg_, "rc:fqp_min_p", 10);
    mpp_enc_cfg_set_s32(cfg_, "rc:fqp_max_p", 45);
    mpp_enc_cfg_set_s32(cfg_, "rc:gop", fps_ * 2);
    mpp_enc_cfg_set_s32(cfg_, "h264:profile", 100);
    mpp_enc_cfg_set_s32(cfg_, "h264:level", 40);
    mpp_enc_cfg_set_s32(cfg_, "h264:cabac_en", 1);
    mpp_enc_cfg_set_s32(cfg_, "h264:cabac_idc", 0);
    mpp_enc_cfg_set_s32(cfg_, "h264:trans8x8", 1);
    ret = mpi_->control(ctx_, MPP_ENC_SET_CFG, cfg_);
    if (ret) { if (err) *err = "SET_CFG 失败 " + std::to_string(ret); return false; }
    {
      RcApiBrief brief{};
      brief.name = "default";
      brief.type = MPP_VIDEO_CodingAVC;
      mpi_->control(ctx_, MPP_ENC_SET_RC_API_CURRENT, &brief);
    }
    {
      MppEncSeiMode sei = MPP_ENC_SEI_MODE_DISABLE;
      mpi_->control(ctx_, MPP_ENC_SET_SEI_CFG, &sei);
    }
    {
      MppEncHeaderMode hm = MPP_ENC_HEADER_MODE_EACH_IDR;
      mpi_->control(ctx_, MPP_ENC_SET_HEADER_MODE, &hm);
    }
    // demo:GET_HDR_SYNC 用绑定 pkt_buf 的 packet 取 SPS/PPS
    {
      MppPacket hdr = nullptr;
      mpp_packet_init_with_buffer(&hdr, pkt_buf_);
      mpp_packet_set_length(hdr, 0);
      ret = mpi_->control(ctx_, MPP_ENC_GET_HDR_SYNC, hdr);
      if (ret == MPP_OK) {
        const void* p = mpp_packet_get_pos(hdr);
        size_t len = mpp_packet_get_length(hdr);
        if (p && len) hdr_.assign((const uint8_t*)p, (const uint8_t*)p + len);
      }
      mpp_packet_deinit(&hdr);
      LOGI("[mpp_enc] init OK, hdr=%zu bytes (ret=%d)\n", hdr_.size(), ret);
    }
    return true;
  }

  bool last_packet_is_key() const { return out_is_key_; }
  const std::vector<uint8_t>& hdr() const { return hdr_; }

  // 输入 NV12 dma-buf fd:零拷贝导入(外部 EXT_DMA 组,同 fd 只导入一次)
  bool encode_fd(int fd, size_t buf_size, std::vector<uint8_t>& out, bool eos = false) {
    MppFrame frame = nullptr;
    mpp_frame_init(&frame);
    mpp_frame_set_width(frame, w_);
    mpp_frame_set_height(frame, h_);
    mpp_frame_set_hor_stride(frame, ws_);
    mpp_frame_set_ver_stride(frame, hs_);
    mpp_frame_set_fmt(frame, MPP_FMT_YUV420SP);
    mpp_frame_set_eos(frame, eos ? 1 : 0);
    if (!eos) mpp_frame_set_pts(frame, pts_++);

    // eos 帧不带数据(NULL buffer,demo 同款);数据帧必须零拷贝导入成功
    if (!eos && !(use_buf_ = import_cached(fd, buf_size))) {
      mpp_frame_deinit(&frame);
      ++fail_;
      return false;
    }
    mpp_frame_set_buffer(frame, eos ? nullptr : use_buf_);

    // demo 要求:frame meta 绑定 output packet + motion info
    MppMeta meta = mpp_frame_get_meta(frame);
    MppPacket packet = nullptr;
    mpp_packet_init_with_buffer(&packet, pkt_buf_);
    mpp_packet_set_length(packet, 0);
    mpp_meta_set_packet(meta, KEY_OUTPUT_PACKET, packet);
    mpp_meta_set_buffer(meta, KEY_MOTION_INFO, md_buf_);

    MPP_RET ret = mpi_->encode_put_frame(ctx_, frame);
    if (ret) {
      if (fail_ < 3) LOGI("[mpp_enc] put_frame 失败 ret=%d\n", ret);
      mpp_frame_deinit(&frame);
      mpp_packet_deinit(&packet);
      ++fail_;
      return false;
    }
    mpp_frame_deinit(&frame);

    // demo:do { get_packet } while(!eoi);一帧一次(非分区),eoi 默认 1
    RK_U32 eoi = 1;
    bool got = false;
    do {
      MppPacket out_pkt = nullptr;
      ret = mpi_->encode_get_packet(ctx_, &out_pkt);
      if (ret) { if (fail_ < 3) LOGI("[mpp_enc] get_packet 失败 ret=%d\n", ret); ++fail_; break; }
      if (!out_pkt) break;
      const void* p = mpp_packet_get_pos(out_pkt);
      size_t len = mpp_packet_get_length(out_pkt);
      bool is_eos = mpp_packet_get_eos(out_pkt) != 0;
      if (p && len) {
        // Annex-B: 00 00 01 5x / 00 00 00 01 5x → NAL 类型 5 = IDR
        const uint8_t* b = (const uint8_t*)p;
        bool key = false;
        for (size_t i = 0; i + 4 <= len; ++i) {
          if (b[i] == 0 && b[i+1] == 0 && (b[i+2] == 1 || (b[i+2] == 0 && b[i+3] == 1))) {
            const uint8_t* nal = b[i+2] == 1 ? b + i + 3 : b + i + 4;
            if (nal < b + len && (*nal & 0x1F) == 5) { key = true; break; }
          }
        }
        if (key) out_is_key_ = true;
        out.insert(out.end(), (const uint8_t*)p, (const uint8_t*)p + len);
        got = true;
      }
      eoi = mpp_packet_is_partition(out_pkt) ? (mpp_packet_is_eoi(out_pkt) ? 1u : 0u) : 1u;
      mpp_packet_deinit(&out_pkt);
      if (is_eos) break;
    } while (!eoi);
    mpp_packet_deinit(&packet);
    if (!got) ++empty_;
    return true;
  }
  uint64_t fails() const { return fail_; }
  uint64_t empty_packets() const { return empty_; }

  void close() {
    if (ctx_) {
      mpi_->reset(ctx_);
      mpp_destroy(ctx_);
      ctx_ = nullptr;
    }
    if (imp_buf_) { mpp_buffer_put(imp_buf_); imp_buf_ = nullptr; imp_fd_ = -1; }
    if (pkt_buf_) { mpp_buffer_put(pkt_buf_); pkt_buf_ = nullptr; }
    if (md_buf_) { mpp_buffer_put(md_buf_); md_buf_ = nullptr; }
    if (grp_) { mpp_buffer_group_put(grp_); grp_ = nullptr; }
    if (ext_grp_) { mpp_buffer_group_put(ext_grp_); ext_grp_ = nullptr; }
    if (cfg_) { mpp_enc_cfg_deinit(cfg_); cfg_ = nullptr; }
  }

 private:
  // 零拷贝:外部 EXT_DMA 组导入 nv12 fd(常驻缓存,同 fd 重复使用)
  MppBuffer import_cached(int fd, size_t size) {
    if (imp_fd_ == fd && imp_buf_) return imp_buf_;
    if (imp_buf_) { mpp_buffer_put(imp_buf_); imp_buf_ = nullptr; imp_fd_ = -1; }
    MppBufferInfo info{};
    memset(&info, 0, sizeof(info));
    info.type = MPP_BUFFER_TYPE_EXT_DMA;
    info.fd = fd;
    info.size = size;
    MppBuffer b = nullptr;
    if (mpp_buffer_import_with_tag(ext_grp_, &info, &b, MODULE_TAG, __FUNCTION__) != MPP_OK || !b) {
      LOGI("[mpp_enc] dma-buf 导入失败 fd=%d size=%zu\n", fd, size);
      return nullptr;
    }
    if (!zc_log_) {
      LOGI("[mpp_enc] 零拷贝: dma-buf fd=%d size=%zu 导入成功\n", fd, size);
      zc_log_ = true;
    }
    imp_buf_ = b;
    imp_fd_ = fd;
    return b;
  }
  MppCtx ctx_ = nullptr;
  MppApi* mpi_ = nullptr;
  MppEncCfg cfg_ = nullptr;
  MppBufferGroup grp_ = nullptr;
  MppBufferGroup ext_grp_ = nullptr;
  MppBuffer pkt_buf_ = nullptr, md_buf_ = nullptr;
  MppBuffer imp_buf_ = nullptr;
  MppBuffer use_buf_ = nullptr;
  int imp_fd_ = -1;
  bool zc_log_ = false;
  std::vector<uint8_t> hdr_;
  int w_ = 0, h_ = 0, ws_ = 0, hs_ = 0, fps_ = 30;
  int64_t pts_ = 0;
  bool out_is_key_ = false;
  uint64_t fail_ = 0, empty_ = 0;
  size_t md_size_ = 0;
};
