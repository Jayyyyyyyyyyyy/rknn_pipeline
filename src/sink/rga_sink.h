#pragma once
// RGA 合成 Sink(与你的理解一致的四步链路):
//   1) imcvtcolor: 视频 NV12(dma-buf) -> BGRA(dma-buf)
//   2) CPU 在覆盖层画框/骨架/关键点/分割调色板(透明 BGRA)
//      imblend: 覆盖层(前景) over 上一步 BGRA(背景) -> 原地
//   3) imcvtcolor: BGRA -> NV12(dma-buf)
//   4) fwrite NV12 -> ffmpeg(-pixel_format nv12)
// CPU 不再 pack_nv12;放大与两次混合都在 RGA。任一步 API 失败则 setup 返回 false,
// pipeline 回退到 CPU overlay 路径。
// 覆盖层说明:BGRA(a=0 透明),检测框按类别着色(不写字),pose 骨架+关键点,
// 分割 mask 按调色板展开(a≈43%,浅色半透),由 RGA 双线性放大到原分辨率。
#include <atomic>
#include <cmath>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "../utils/logging.h"
#include "../core/types.h"
#include "../core/thread_pool.h"
#include "../aggregator/aggregator.h"
#include "../source/mpp_decoder.h"
#include "rgba_draw.h"
#include "text_cache.h"
#include "nav_indicator.h"
#include "mpp_encoder.h"
#include "rtsp_pusher.h"
#include "dma_buffer.h"  // DmaBuffer + rk::dma_buf_sync(从本文件拆出,可复用)

class RgaSink {
 public:
  // 首帧调用:已知实际分辨率/stride,分配输出并验证 RGA 两步链路
  bool setup(const Frame& f, std::string* err) {
    w_ = f.width(); h_ = f.height();
    ws_ = f.hor_stride(); hs_ = f.ver_stride();

    // 覆盖层:原图尺寸 BGRA dma-buf(CPU 写 + RGA 读)。
    // 不用 importbuffer_virtualaddr:8MB 的虚拟地址导入在 RGA 侧读不对(实测横幅/框/指示器
    // 全都不显示),dma-buf 路径与 out_/seg_full_ 一致、已验证可靠。
    if (!ov_.alloc((size_t)w_ * h_ * 4, err)) return false;
    ov_handle_ = importbuffer_fd(ov_.fd(), (int)ov_.size());
    if (ov_handle_ == 0) { if (err) *err = "importbuffer(overlay) 失败"; return false; }
    ov_.sync(true);
    memset(ov_.va(), 0, ov_.size());  // 初始全透明
    ov_.sync(false);

    // 输出:BGRA dma-buf(blend 域) + NV12 dma-buf(编码输入)
    if (!out_.alloc((size_t)w_ * h_ * 4, err)) return false;
    out_handle_ = importbuffer_fd(out_.fd(), (int)out_.size());
    if (out_handle_ == 0) { if (err) *err = "importbuffer(out) 失败"; return false; }
    const size_t nbytes = (size_t)ws_ * hs_ * 3 / 2;
    for (int i = 0; i < 2; ++i) {  // 双缓冲:编码线程异步消费,不挡 sink 合成下一帧
      if (!nv12_buf_[i].alloc(nbytes, err)) return false;
      nv12_handle_[i] = importbuffer_fd(nv12_buf_[i].fd(), (int)nbytes);
      if (nv12_handle_[i] == 0) { if (err) *err = "importbuffer(nv12 out) 失败"; return false; }
    }
    // seg 小图放大后的全尺寸 BGRA 层(RGA 写,RGA 读,CPU 不碰)
    if (!seg_full_.alloc((size_t)w_ * h_ * 4, err)) return false;
    seg_full_handle_ = importbuffer_fd(seg_full_.fd(), (int)seg_full_.size());
    if (seg_full_handle_ == 0) { if (err) *err = "importbuffer(seg_full) 失败"; return false; }

    // 绿条修复:NV12 编码按 hs_(1088) 行读取,而 RGA 只写 h_(1080) 行,
    // pad 行(Y 1080..1087 / UV 540..543)若为零 → Y=0+UV=0 渲染成绿色。
    // write() 每帧用最后一行真实像素边缘复制填 pad(CPU 写,sync 后设备读)。

    // 链路自检:cvt + 空层 blend 各来一次
    rga_buffer_handle_t hs = src_handle(f.raw());
    if (hs == 0) { if (err) *err = "importbuffer(src) 失败"; return false; }
    if (!cvt_bgra(hs, f.raw())) { if (err) *err = "imcvtcolor 自检失败"; return false; }
    {
      rga_buffer_t ovb = wrap_ov();
      rga_buffer_t zero; memset(&zero, 0, sizeof(zero));
      rga_buffer_t dstb = wrap_out();
      im_rect r{}; memset(&r, 0, sizeof(r));
      if (!OK(imblend_t(ovb, zero, dstb, IM_ALPHA_BLEND_SRC_OVER, 1))) {
        if (err) *err = "imblend 自检失败"; return false;
      }
    }
    LOGI("[rga_sink] RGA 合成链路 OK: %dx%d NV12->BGRA + blend\n", w_, h_);
    // 标签字库:setup 成功后再初始化;失败只关标签,不挡管线
    if (label_en_) {
      tc_ = std::make_unique<TextCache>();
      tc_->set_alpha_bg(lb_alpha_);
      // 优先中文字体(横幅/标签可用中文),最后回退 DejaVu(仅 ASCII);
      // 可用 RKNN_FONT 环境变量覆盖
      static const char* kFonts[] = {
          "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
      };
      const char* chosen = nullptr;
      if (const char* env = std::getenv("RKNN_FONT"))
        if (tc_->init(env, lb_big_, lb_small_, kNavBannerPx)) chosen = env;
      for (const char* f : kFonts) {
        if (chosen) break;
        if (tc_->init(f, lb_big_, lb_small_, kNavBannerPx)) chosen = f;
      }
      if (chosen) {
        LOGI("[rga_sink] 标签开启: %s %dpx/%dpx 横幅%dpx 中文=%s 底色a=%d\n", chosen, lb_big_,
             lb_small_, kNavBannerPx, tc_->has_cjk() ? "是" : "否", lb_alpha_);
      } else {
        LOGI("[rga_sink] 字体初始化失败,标签关闭\n");
        tc_.reset();
        label_en_ = false;
      }
    }
    return true;
  }

  // MPP 硬编初始化(RTSP / mp4 共用);失败返回 false
  bool init_encoder(double fps) {
    if (fps > 1) fps_ = fps;
    if (enc_inited_) return true;
    std::string err;
    // 四舍五入:29.99fps 不能截断成 29(写进 SPS VUI,mp4 时长会差 3%)
    const int ifps = fps > 1 ? (int)std::lround(fps) : 30;
    if (!enc_.init(w_, h_, ws_, hs_, ifps, &err)) {
      LOGI("[rga_sink] MppEncoder 初始化失败: %s\n", err.c_str());
      return false;
    }
    enc_inited_ = true;
    LOGI("[rga_sink] MPP 硬编就绪 (hdr=%zuB)\n", enc_.hdr().size());
    return true;
  }

  bool open_mp4(const std::string& path, double fps) {
    mp4_path_ = path;
    if (!init_encoder(fps)) return false;
    // MPP 硬编 → H.264 裸流临时文件(每实例唯一,收尾后由 ffmpeg 封装)
    char tmpl[128];
    snprintf(tmpl, sizeof tmpl, "/tmp/rknn_enc_%ld_XXXXXX", (long)getpid());
    const int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    raw_path_ = tmpl;
    rawf_ = fdopen(fd, "wb");
    if (!rawf_) { ::close(fd); unlink(raw_path_.c_str()); return false; }
    setvbuf(rawf_, nullptr, _IOFBF, 1 << 20);  // 1MB 缓冲,减少每帧小写入系统调用
    // 流头(SPS/PPS)写在首个 IDR 前,ffprobe 无告警
    const std::vector<uint8_t>& h = enc_.hdr();
    if (!h.empty()) fwrite(h.data(), 1, h.size(), rawf_);
    start_encoder_thread();
    LOGI("[rga_sink] 裸流 -> %s\n", raw_path_.c_str());
    return true;
  }

  // RTSP 推流(MediaMTX):复用同一个 MPP 编码器,码流同时写文件 + 推网络
  bool open_rtsp(const std::string& url, double fps) {
    if (!init_encoder(fps)) return false;
    std::string err;
    const int ifps = fps > 1 ? (int)std::lround(fps) : 30;
    if (!rtsp_.open(url, w_, h_, ifps, enc_.hdr(), &err)) {
      LOGI("[rtsp] 初始化失败: %s\n", err.c_str());
      return false;
    }
    start_encoder_thread();
    LOGI("[rtsp] 推流中 -> %s\n", url.c_str());
    return true;
  }

  // redraw=false:结果没更新,沿用上一帧 overlay,但仍逐帧编码 ——
  // 输出视频必须与源等长(帧数/时长),不能只在结果更新时出帧。
  // seg_new=false:seg 结果没更新,沿用上一帧调色板(省掉每帧 2MB 的 CPU 写)。
  void write(const Frame& f, const JoinedFrame& j, bool redraw = true, bool seg_new = true,
             bool seg_hide = false) {
    if (!rawf_ && rtsp_.url().empty()) return;
    const int64_t t0 = now_ns();
    const DecodedFrame& df = f.raw();

    // 1) CPU 画图:seg → 小画布(调色板 1:1);det/pose → 全分辨率细线
    bool ov_sync_begin = false;
    if (redraw) {
      const Result* seg_res = nullptr;
      bool has_det = false;
      for (auto& kv : j.by_model) {
        if (kv.second.kind == ModelKind::Segmentation) {
          if (!seg_res) seg_res = &kv.second;
        } else if (kv.second.kind != ModelKind::Depth) {
          has_det = true;  // depth 结果不渲染,只参与聚合测距
        }
      }
      // seg 调色板只在结果更新 / 尺寸变化 / 首次时重写
      if (seg_res && (seg_new || !has_seg_ || seg_res->data.mask_w != seg_mask_w_ ||
                      seg_res->data.mask_h != seg_mask_h_)) {
        ensure_small(f, *seg_res);
        const Letterbox lb = mask_letterbox(f, *seg_res);
        if (ov_small_handle_) {
          ov_small_.sync(true);  // CPU 写窗口
          RgbaView sv{ov_small_.va(), smw_, smh_, smw_};
          rgba_mask_small(sv, seg_res->data.mask.data(), seg_res->data.mask_w,
                          lb.pad_x, lb.pad_y, 110);
          ov_small_.sync(false);  // flush,之后 RGA 读
          seg_mask_w_ = seg_res->data.mask_w;
          seg_mask_h_ = seg_res->data.mask_h;
          ++seg_rebuilds_;
        }
      }
      has_seg_ = seg_res != nullptr && !seg_hide;
      // nav 横幅/指示器和 det 框/标签同属 ov_ 层:任一存在就重画(只清上一帧的脏矩形)
      const bool has_nav = !nav_text_.empty() && tc_ != nullptr;
      const bool has_ind = ind_.show;
      ov_.sync(true);  // CPU 写窗口
      ov_sync_begin = true;
      clear_dirty();
      if (has_det || has_nav || has_ind) {
        RgbaView view{ov_.va(), w_, h_, w_, &dirty_cur_};
        if (has_det) {
          for (auto& kv : j.by_model) {
            if (kv.second.kind != ModelKind::Segmentation && kv.second.kind != ModelKind::Depth) {
              rgba_draw_dets(view, kv.second.data.dets, 0.25f);
              if (label_en_ && tc_)
                rgba_draw_labels(view, kv.second.data.dets, *tc_, kv.second.data.classes);
            }
          }
        }
        if (has_nav) {
          const int lw = tc_->label_w(nav_text_.c_str(), 2);
          tc_->draw_label(view, (w_ - lw) / 2, 12, nav_text_.c_str(), 2);
        }
        if (has_ind) rgba_draw_nav_indicator(view, ind_);
      }
      dirty_prev_.swap(dirty_cur_);
      dirty_cur_.clear();
      has_det_ = has_det || has_nav || has_ind;
    }

    // 导航信息条(左上角):触发条件+数值+帧号。帧号逐帧变,每帧重画;
    // 清除矩形独立记录(与 dirty 机制互不干扰:dirty 只管 redraw 块的内容)
    if (tc_ && (!nav_info_.empty() || info_valid_)) {
      if (!ov_sync_begin) {
        ov_.sync(true);
        ov_sync_begin = true;
      }
      if (info_valid_) {  // 清上一帧信息条
        const int x0 = std::max(0, info_rect_.x0), y0 = std::max(0, info_rect_.y0);
        const int x1 = std::min(w_, info_rect_.x1), y1 = std::min(h_, info_rect_.y1);
        for (int yy = y0; yy < y1; ++yy)
          memset(ov_.va() + ((size_t)yy * w_ + x0) * 4, 0, (size_t)(x1 - x0) * 4);
        info_valid_ = false;
      }
      if (!nav_info_.empty()) {
        RgbaView view{ov_.va(), w_, h_, w_};
        const int lh = tc_->label_h(0);
        int y = 8, maxw = 0;
        for (const char* p = nav_info_.c_str(); *p;) {
          const char* nl = strchr(p, '\n');
          const std::string line = nl ? std::string(p, (size_t)(nl - p)) : std::string(p);
          tc_->draw_label(view, 8, y, line.c_str(), 0);
          maxw = std::max(maxw, tc_->label_w(line.c_str(), 0));
          y += lh;
          if (!nl) break;
          p = nl + 1;
        }
        info_rect_ = {0, 0, std::min(w_, maxw + 16), std::min(h_, y + 4)};
        info_valid_ = true;
      }
    }
    if (ov_sync_begin) ov_.sync(false);  // 合并 sync:redraw + 信息条一次 flush
    const int64_t t1 = now_ns();

    // 2) RGA:视频 NV12 -> BGRA
    rga_buffer_handle_t hs = src_handle(df);
    if (hs == 0) { ++fail_; return; }
    if (!cvt_bgra(hs, df)) { ++fail_; return; }

    // 3) RGA 合成:seg 小图放大层先压,det/pose 细线层后压(均 SRC_OVER)
    if (has_seg_) {
      rga_buffer_t ssmall = wrap_small();
      rga_buffer_t dfull = wrap_seg_full();
      if (!OK(imresize_t(ssmall, dfull, 0, 0, INTER_LINEAR, 1))) { ++fail_; return; }
    }
    {
      rga_buffer_t zero; memset(&zero, 0, sizeof(zero));
      if (has_seg_) {
        rga_buffer_t segb = wrap_seg_full();
        if (!OK(imblend_t(segb, zero, wrap_out(), IM_ALPHA_BLEND_SRC_OVER, 1))) { ++fail_; return; }
      }
      if (has_det_) {
        rga_buffer_t ovb = wrap_ov();
        if (!OK(imblend_t(ovb, zero, wrap_out(), IM_ALPHA_BLEND_SRC_OVER, 1))) { ++fail_; return; }
      }
    }
    const int64_t t2 = now_ns();

    // 4) BGRA -> NV12(双缓冲轮换)+ pad 行边缘复制(修复底部绿条:UV=0 渲染成绿色)
    // 先占用一个空闲 nv12 槽(编码线程在 ~5ms 内用完即释放,不必等)
    int slot = 0;
    {
      std::unique_lock<std::mutex> lk(enc_mu_);
      slot = next_nv12_slot_;
      next_nv12_slot_ ^= 1;
      enc_cv_.wait(lk, [&] { return !enc_slot_busy_[slot]; });
      enc_slot_busy_[slot] = true;
    }
    bool cvt_ok = true;
    {
      rga_buffer_t srcb = wrap_out();
      rga_buffer_t dstn = wrap_nv12(slot);
      im_rect r{}; memset(&r, 0, sizeof(r));
      if (!OK(imcvtcolor_t(srcb, dstn, RK_FORMAT_BGRA_8888, RK_FORMAT_YCbCr_420_SP, IM_COLOR_SPACE_DEFAULT, 1)))
        cvt_ok = false;
      if (cvt_ok) {
        // CPU 把最后一行真实像素复制到 pad 行(在 sync 窗口内,CPU 写后设备读)
        nv12_buf_[slot].sync(true);
        uint8_t* base = nv12_buf_[slot].va();
        for (int y = h_; y < hs_; ++y)
          memcpy(base + (size_t)y * ws_, base + (size_t)(h_ - 1) * ws_, ws_);
        uint8_t* uv = base + (size_t)ws_ * hs_;
        const int uv_real = h_ / 2;
        for (int y = uv_real; y < hs_ / 2; ++y)
          memcpy(uv + (size_t)y * ws_, uv + (size_t)(uv_real - 1) * ws_, ws_);
        nv12_buf_[slot].sync(false);   // flush CPU 写,之后编码器(设备)直接读
      }
    }
    const int64_t t3 = now_ns();
    if (!cvt_ok) {
      { std::lock_guard<std::mutex> lk(enc_mu_); enc_slot_busy_[slot] = false; }
      enc_cv_.notify_all();
      ++fail_;
      return;
    }

    // 5) 交给编码线程(MPP 硬编 + 写裸流/推流异步消费,不阻塞 sink 合成下一帧)
    {
      std::lock_guard<std::mutex> lk(enc_mu_);
      enc_jobs_.push_back({slot, (int64_t)frames_.load()});
    }
    enc_cv_.notify_all();
    const int64_t t4 = now_ns();
    double enc_avg = 0;
    {
      std::lock_guard<std::mutex> lk(enc_mu_);
      enc_avg = enc_ms_;
    }
    ov_ms_ = ov_ms_ * 0.9 + (t1 - t0) / 1e6 * 0.1;
    rga_ms_ = rga_ms_ * 0.9 + (t2 - t1) / 1e6 * 0.1;
    cvt_ms_ = cvt_ms_ * 0.9 + (t3 - t2) / 1e6 * 0.1;
    io_ms_ = io_ms_ * 0.9 + (t4 - t3) / 1e6 * 0.1;
    if (++frames_ % 60 == 0)
      LOGI("[rga_sink] 60帧均值: overlay=%.1fms rga=%.1fms cvt=%.1fms enc=%.1fms(异步) seg重建=%llu\n",
           ov_ms_, rga_ms_, cvt_ms_, enc_avg, (unsigned long long)seg_rebuilds_);
  }

  void close() {
    // 停编码线程:先做完队列里的帧,再发 EOS flush 剩余包(不碰数据,无需 sync)
    stop_encoder_thread(true);
    if (rawf_) {
      fclose(rawf_);
      rawf_ = nullptr;
      // ffmpeg 从裸流文件封装 mp4:裸流无时间戳必须指定帧率;不经 shell(shell 参数
      // 注入面),先写同目录临时 mp4,成功后原子 rename,失败清理,避免半截输出。
      if (!mp4_path_.empty()) {
        char fpsbuf[32];
        snprintf(fpsbuf, sizeof fpsbuf, "%.3f", fps_);
        const std::string tmp_mp4 = mp4_path_ + ".tmp." + std::to_string((long)getpid()) + ".mp4";
        unlink(tmp_mp4.c_str());
        char* argv[] = {const_cast<char*>("ffmpeg"), const_cast<char*>("-y"),
                        const_cast<char*>("-loglevel"), const_cast<char*>("warning"),
                        const_cast<char*>("-framerate"), fpsbuf, const_cast<char*>("-f"),
                        const_cast<char*>("h264"), const_cast<char*>("-i"),
                        const_cast<char*>(raw_path_.c_str()), const_cast<char*>("-c:v"),
                        const_cast<char*>("copy"), const_cast<char*>(tmp_mp4.c_str()), nullptr};
        int rc = -1;
        const pid_t pid = fork();
        if (pid == 0) {
          execvp("ffmpeg", argv);
          _exit(127);
        } else if (pid > 0) {
          int st = 0;
          while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
          if (WIFEXITED(st)) rc = WEXITSTATUS(st);
        }
        if (rc == 0 && rename(tmp_mp4.c_str(), mp4_path_.c_str()) == 0) {
          LOGI("[rga_sink] ffmpeg 封装成功 -> %s\n", mp4_path_.c_str());
          unlink(raw_path_.c_str());
        } else {
          LOGI("[rga_sink] ffmpeg 封装失败 rc=%d (裸流保留 %s)\n", rc, raw_path_.c_str());
          unlink(tmp_mp4.c_str());
        }
      }
    }
    rtsp_.close();
    if (ov_handle_) { releasebuffer_handle(ov_handle_); ov_handle_ = 0; }
    if (out_handle_) { releasebuffer_handle(out_handle_); out_handle_ = 0; }
    for (int i = 0; i < 2; ++i)
      if (nv12_handle_[i]) { releasebuffer_handle(nv12_handle_[i]); nv12_handle_[i] = 0; }
    if (seg_full_handle_) { releasebuffer_handle(seg_full_handle_); seg_full_handle_ = 0; }
    if (ov_small_handle_) { releasebuffer_handle(ov_small_handle_); ov_small_handle_ = 0; }
    for (auto& kv : src_handles_) releasebuffer_handle(kv.second);
    src_handles_.clear();
  }
  uint64_t frames() const { return frames_.load(); }
  uint64_t fails() const { return fail_.load(); }

  // 标签开关(setup 前/后均可调;setup 时才真正初始化字库)
  void enable_labels(bool en, int size_big, int size_small, int alpha_bg) {
    label_en_ = en;
    lb_big_ = size_big;
    lb_small_ = size_small;
    lb_alpha_ = alpha_bg;
    if (!en) { tc_.reset(); }
  }

  // 导航状态横幅(顶部居中;空串 = 不画)。中文需 CJK 字库,见 supports_cjk()
  void set_nav_text(std::string t) { nav_text_ = std::move(t); }
  bool supports_cjk() const { return tc_ && tc_->has_cjk(); }
  // 底部方向指示器(show=false = 不画)
  void set_nav_indicator(const NavIndicator& ni) { ind_ = ni; }
  // 左上角导航信息条(触发条件+数值+帧号,'\n' 多行;空串 = 不画)。
  // 含帧号逐帧变化,write() 里每帧重画,不走 redraw 脏矩形机制
  void set_nav_info(std::string t) { nav_info_ = std::move(t); }

 private:
  static constexpr int kNavBannerPx = 36;  // 导航横幅字号(1080p 可读)
  static bool OK(IM_STATUS s) { return s == IM_STATUS_NOERROR || s == IM_STATUS_SUCCESS; }

  void start_encoder_thread() {
    std::lock_guard<std::mutex> lk(enc_mu_);
    if (enc_th_.joinable()) return;
    enc_stop_ = false;
    enc_eos_ = false;
    enc_slot_busy_[0] = enc_slot_busy_[1] = false;
    enc_jobs_.clear();
    enc_ms_ = 0;
    enc_th_ = std::thread([this] { encoder_loop(); });
  }

  void stop_encoder_thread(bool send_eos) {
    if (!enc_th_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(enc_mu_);
      enc_eos_ = send_eos;
      enc_stop_ = true;
    }
    enc_cv_.notify_all();
    enc_th_.join();
  }

  // 编码线程:排队帧依次 MPP 硬编(零拷贝 dma-buf)+ 写裸流/异步推流
  void encoder_loop() {
    ThreadPool::pin_cpu(5);  // 避开 sink(cpu4) 与 depth 忙等核(cpu7)
    for (;;) {
      EncJob job;
      bool have_job = false;
      {
        std::unique_lock<std::mutex> lk(enc_mu_);
        enc_cv_.wait(lk, [&] { return !enc_jobs_.empty() || enc_stop_; });
        if (!enc_jobs_.empty()) {
          job = enc_jobs_.front();
          enc_jobs_.pop_front();
          have_job = true;
        }
      }
      if (!have_job) break;
      const int64_t te0 = now_ns();
      enc_bs_.clear();
      const bool ok = enc_.encode_fd(nv12_buf_[job.slot].fd(), nv12_buf_[job.slot].size(), enc_bs_);
      {
        std::lock_guard<std::mutex> lk(enc_mu_);
        enc_slot_busy_[job.slot] = false;
      }
      enc_cv_.notify_all();
      if (!ok) {
        const uint64_t f = fail_.fetch_add(1) + 1;
        if (f <= 3) LOGI("[rga_sink] encode_fd 失败(第 %llu 次)\n", (unsigned long long)f);
      } else if (!enc_bs_.empty()) {
        write_packet(enc_bs_, job.pts, enc_.last_packet_is_key());
      }
      double ms = (now_ns() - te0) / 1e6;
      {
        std::lock_guard<std::mutex> lk(enc_mu_);
        enc_ms_ = enc_ms_ * 0.9 + ms * 0.1;
      }
    }
    bool eos = false;
    {
      std::lock_guard<std::mutex> lk(enc_mu_);
      eos = enc_eos_;
    }
    if (eos) {
      std::vector<uint8_t> tail;
      enc_.encode_fd(nv12_buf_[0].fd(), nv12_buf_[0].size(), tail, true);
      if (!tail.empty()) write_packet(tail, (int64_t)frames_.load(), false);
    }
  }

  void write_packet(const std::vector<uint8_t>& bs, int64_t pts, bool is_key) {
    if (!first_pkt_logged_) {
      first_pkt_logged_ = true;
      char hex[64] = {0};
      for (int i = 0; i < 16 && i < (int)bs.size(); ++i)
        snprintf(hex + i * 2, 3, "%02x", bs[i]);
      LOGI("[rga_sink] 首个码流 16B: %s (len=%zu)\n", hex, bs.size());
    }
    if (rawf_) fwrite(bs.data(), 1, bs.size(), rawf_);
    if (!rtsp_.url().empty()) rtsp_.write(bs.data(), bs.size(), pts, is_key);
  }

  // 只清上一帧画过的脏矩形(替代每帧整幅 memset:1080p 约 8MB);
  // 矩形过多(pose 骨架逐段填充)时退回整幅清零,避免小矩形逐个清反而更慢
  void clear_dirty() {
    if (dirty_prev_.empty()) return;
    if (dirty_prev_.size() > 512) {
      memset(ov_.va(), 0, ov_.size());
      dirty_prev_.clear();
      return;
    }
    for (const Ir& r : dirty_prev_) {
      const int x0 = std::max(0, r.x0), y0 = std::max(0, r.y0);
      const int x1 = std::min(w_, r.x1), y1 = std::min(h_, r.y1);
      if (x1 <= x0 || y1 <= y0) continue;
      for (int y = y0; y < y1; ++y)
        memset(ov_.va() + ((size_t)y * w_ + x0) * 4, 0, (size_t)(x1 - x0) * 4);
    }
    dirty_prev_.clear();
  }

  // 视频 NV12 -> out_ BGRA(不含 blend,合成层分开压)
  bool cvt_bgra(rga_buffer_handle_t src_handle, const DecodedFrame& df) {
    rga_buffer_t src = wrapbuffer_handle(src_handle, df.width, df.height, RK_FORMAT_YCbCr_420_SP);
    src.wstride = df.hor_stride; src.hstride = df.ver_stride;
    rga_buffer_t dst = wrap_out();
    im_rect r{}; memset(&r, 0, sizeof(r));
    return OK(imcvtcolor_t(src, dst, RK_FORMAT_YCbCr_420_SP, RK_FORMAT_BGRA_8888, IM_COLOR_SPACE_DEFAULT, 1));
  }

  rga_buffer_handle_t src_handle(const DecodedFrame& df) {
    auto it = src_handles_.find(df.fd);
    if (it == src_handles_.end()) {
      const size_t bytes = (size_t)df.hor_stride * df.ver_stride * 3 / 2;
      rga_buffer_handle_t h = importbuffer_fd(df.fd, (int)bytes);
      if (h == 0) return 0;
      it = src_handles_.emplace(df.fd, h).first;
      if (src_handles_.size() == 8 || src_handles_.size() == 16 || src_handles_.size() == 32)
        LOGI("[rga_sink] src_handles_=%zu (fd 轮换? 输出 buffer 可能没回组)\n", src_handles_.size());
    }
    return it->second;
  }
  rga_buffer_t wrap_ov() {
    rga_buffer_t b = wrapbuffer_handle(ov_handle_, w_, h_, RK_FORMAT_BGRA_8888);
    b.wstride = w_; b.hstride = h_;
    return b;
  }
  rga_buffer_t wrap_out() {
    rga_buffer_t b = wrapbuffer_handle(out_handle_, w_, h_, RK_FORMAT_BGRA_8888);
    b.wstride = w_; b.hstride = h_;
    return b;
  }
  rga_buffer_t wrap_nv12(int slot) {
    rga_buffer_t b = wrapbuffer_handle(nv12_handle_[slot], w_, h_, RK_FORMAT_YCbCr_420_SP);
    b.wstride = ws_; b.hstride = hs_;
    return b;
  }
  rga_buffer_t wrap_seg_full() {
    rga_buffer_t b = wrapbuffer_handle(seg_full_handle_, w_, h_, RK_FORMAT_BGRA_8888);
    b.wstride = w_; b.hstride = h_;
    return b;
  }
  rga_buffer_t wrap_small() {
    rga_buffer_t b = wrapbuffer_handle(ov_small_handle_, smw_, smh_, RK_FORMAT_BGRA_8888);
    b.wstride = smw_; b.hstride = smh_;
    return b;
  }
  // seg 小画布懒分配:尺寸 = mask 内容区 nw×nh(与视频同比例,RGA 整幅放大无变形)
  void ensure_small(const Frame& f, const Result& r) {
    const Letterbox lb = mask_letterbox(f, r);
    const int nw = std::max(2, (int)std::lround(f.width() * lb.sx));
    const int nh = std::max(2, (int)std::lround(f.height() * lb.sy));
    if (smw_ == nw && smh_ == nh && ov_small_handle_ != 0) return;
    if (ov_small_handle_) { releasebuffer_handle(ov_small_handle_); ov_small_handle_ = 0; }
    smw_ = nw; smh_ = nh;
    std::string err;
    // dma-buf(不用 importbuffer_virtualaddr:实测虚拟地址导入的缓冲 RGA 会读到陈旧内容)
    if (!ov_small_.alloc((size_t)smw_ * smh_ * 4, &err)) {
      LOGI("[rga_sink] seg 小画布分配失败: %s\n", err.c_str());
      return;
    }
    ov_small_handle_ = importbuffer_fd(ov_small_.fd(), (int)ov_small_.size());
    if (ov_small_handle_ == 0)
      LOGI("[rga_sink] importbuffer(small) 失败 %dx%d\n", smw_, smh_);
    else
      LOGI("[rga_sink] seg 小画布 %dx%d\n", smw_, smh_);
  }
  Letterbox mask_letterbox(const Frame& f, const Result& r) {
    Letterbox lb;
    const int dw = r.data.mask_w, dh = r.data.mask_h;
    const float sc = std::min((float)dw / f.width(), (float)dh / f.height());
    const int nw = std::max(2, (int)std::lround(f.width() * sc) & ~1);
    const int nh = std::max(2, (int)std::lround(f.height() * sc) & ~1);
    lb.sx = (float)nw / f.width();
    lb.sy = (float)nh / f.height();
    lb.pad_x = ((dw - nw) / 2) & ~1;
    lb.pad_y = ((dh - nh) / 2) & ~1;
    lb.src_w = f.width(); lb.src_h = f.height();
    lb.dst_w = dw; lb.dst_h = dh;
    return lb;
  }

  FILE* rawf_ = nullptr;
  bool enc_inited_ = false;
  std::string raw_path_;
  std::string mp4_path_;
  rtsp::Pusher rtsp_;
  MppEncoder enc_;
  std::vector<uint8_t> enc_bs_;  // 编码线程独享,复用避免每帧分配
  int w_ = 0, h_ = 0, ws_ = 0, hs_ = 0;
  double fps_ = 30.0;  // 封装 mp4 用(裸流无时间戳)
  bool has_det_ = false, has_seg_ = false;  // 上一帧 overlay 是否有对应图层
  std::string nav_text_;                    // 导航横幅(中文或 ASCII)
  NavIndicator ind_;                        // 底部方向指示器状态
  std::string nav_info_;                    // 左上角信息条(触发条件+数值+帧号,逐帧重画)
  Ir info_rect_{0, 0, 0, 0};                // 上一帧信息条矩形(清除用)
  bool info_valid_ = false;
  DmaBuffer out_;
  rga_buffer_handle_t out_handle_ = 0;
  DmaBuffer nv12_buf_[2];
  rga_buffer_handle_t nv12_handle_[2] = {0, 0};
  DmaBuffer ov_;  // 覆盖层(dma-buf,CPU 画 + RGA 混合)
  rga_buffer_handle_t ov_handle_ = 0;
  std::vector<Ir> dirty_prev_, dirty_cur_;  // 上一帧/本帧 ov_ 上画过的矩形
  int seg_mask_w_ = 0, seg_mask_h_ = 0;      // 已展开成调色板的 seg mask 尺寸
  DmaBuffer seg_full_;
  rga_buffer_handle_t seg_full_handle_ = 0;
  DmaBuffer ov_small_;  // seg 调色板小画布(dma-buf,CPU 写 + RGA 读)
  rga_buffer_handle_t ov_small_handle_ = 0;
  int smw_ = 0, smh_ = 0;
  std::map<int, rga_buffer_handle_t> src_handles_;
  // 检测框标签(类别名+置信度,画进 ov_ 随框线一次 blend)
  bool label_en_ = false;
  int lb_big_ = 20, lb_small_ = 14, lb_alpha_ = 180;
  std::unique_ptr<TextCache> tc_;
  std::atomic<uint64_t> frames_{0};
  std::atomic<uint64_t> fail_{0};
  // 异步编码线程:双 nv12 缓冲 + 任务队列
  struct EncJob { int slot; int64_t pts; };
  std::mutex enc_mu_;
  std::condition_variable enc_cv_;
  std::deque<EncJob> enc_jobs_;
  bool enc_slot_busy_[2] = {false, false};
  bool enc_stop_ = false;
  bool enc_eos_ = false;
  int next_nv12_slot_ = 0;
  double enc_ms_ = 0;
  std::thread enc_th_;
  bool first_pkt_logged_ = false;
  uint64_t seg_rebuilds_ = 0;  // seg 调色板重写次数(每 60 帧日志里核对是否还在更新)
  double ov_ms_ = 0, rga_ms_ = 0, cvt_ms_ = 0, io_ms_ = 0;
};
