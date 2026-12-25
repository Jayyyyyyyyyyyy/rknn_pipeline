#pragma once
// 后处理执行器:每模型独立队列 + 加权轮询,防止分割把检测饿死。
// 输出 Result 到 Aggregator。
#include <atomic>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

#include "../aggregator/aggregator.h"
#include "../core/queue.h"
#include "../core/thread_pool.h"
#include "../models/models.h"
#include "../monitor/monitor.h"
#include "../postprocess/half.h"
#include "npu_exec.h"

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define POST_HAVE_NEON 1
#endif

namespace sched {

// FP16 米 -> uint16 厘米(0 = 无效)。aarch64 上一次转 8 个像素;
// 有效条件与标量一致:有限且 > 0(NaN / inf / 负数 / 0 都置 0)
inline void depth_row_f16_to_cm(const uint16_t* src, int w, uint16_t* dst) {
  int x = 0;
#ifdef POST_HAVE_NEON
  const float32x4_t zero = vdupq_n_f32(0.f), big = vdupq_n_f32(3.0e38f);
  const float32x4_t k100 = vdupq_n_f32(100.f), khalf = vdupq_n_f32(0.5f), kmax = vdupq_n_f32(65535.f);
  for (; x + 8 <= w; x += 8) {
    const float16x8_t hv = vld1q_f16(reinterpret_cast<const __fp16*>(src + x));
    const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(hv));
    const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(hv));
    const uint32x4_t ok0 = vandq_u32(vcgtq_f32(f0, zero), vcleq_f32(f0, big));
    const uint32x4_t ok1 = vandq_u32(vcgtq_f32(f1, zero), vcleq_f32(f1, big));
    const float32x4_t c0 = vminq_f32(vaddq_f32(vmulq_f32(f0, k100), khalf), kmax);
    const float32x4_t c1 = vminq_f32(vaddq_f32(vmulq_f32(f1, k100), khalf), kmax);
    const uint16x8_t q = vcombine_u16(vmovn_u32(vcvtq_u32_f32(c0)), vmovn_u32(vcvtq_u32_f32(c1)));
    const uint16x8_t m = vcombine_u16(vmovn_u32(ok0), vmovn_u32(ok1));
    vst1q_u16(dst + x, vbslq_u16(m, q, vdupq_n_u16(0)));
  }
#endif
  for (; x < w; ++x) {
    float v = half_to_float(src[x]);
    uint16_t q = 0;
    if (std::isfinite(v) && v > 0.f) {
      v = v * 100.f + 0.5f;
      q = (uint16_t)(v > 65535.f ? 65535.f : v);
    }
    dst[x] = q;
  }
}

#ifdef POST_HAVE_NEON
// 分割类别直方图(0..N-1):16 字节/次,每类一次 vceqq+vpadalq 累加到 u16 向量,
// 每 4KB 刷入 u64 计数;N 为编译期常量以完全展开,仅统计 <N 的类别
template <int N>
inline void seg_hist_neon_n(const uint8_t* p, size_t n, uint64_t* hist) {
  uint16x8_t acc[N];
  uint8x16_t lit[N];
  for (int c = 0; c < N; ++c) {
    acc[c] = vdupq_n_u16(0);
    lit[c] = vdupq_n_u8((uint8_t)c);
  }
  const uint8x16_t one = vdupq_n_u8(1);
  size_t i = 0;
  while (i + 16 <= n) {
    const uint8x16_t v = vld1q_u8(p + i);
    for (int c = 0; c < N; ++c)
      acc[c] = vpadalq_u8(acc[c], vandq_u8(vceqq_u8(v, lit[c]), one));
    i += 16;
    if ((i & 4095u) == 0) {
      for (int c = 0; c < N; ++c) {
        hist[c] += vaddlvq_u16(acc[c]);
        acc[c] = vdupq_n_u16(0);
      }
    }
  }
  for (int c = 0; c < N; ++c) hist[c] += vaddlvq_u16(acc[c]);
  for (; i < n; ++i)
    if (p[i] < N) ++hist[p[i]];
}

inline void seg_hist_neon(const uint8_t* p, size_t n, int nbins, uint64_t* hist) {
  switch (nbins) {
    case 1: seg_hist_neon_n<1>(p, n, hist); break;
    case 2: seg_hist_neon_n<2>(p, n, hist); break;
    case 3: seg_hist_neon_n<3>(p, n, hist); break;
    case 4: seg_hist_neon_n<4>(p, n, hist); break;
    case 5: seg_hist_neon_n<5>(p, n, hist); break;
    case 6: seg_hist_neon_n<6>(p, n, hist); break;
    case 7: seg_hist_neon_n<7>(p, n, hist); break;
    case 8: seg_hist_neon_n<8>(p, n, hist); break;
    default:
      for (size_t i = 0; i < n; ++i)
        if (p[i] < 16) ++hist[p[i]];
  }
}
#endif

class PostExecutor {
 public:
  explicit PostExecutor(Monitor& mon) : mon_(mon) {}

  bool start(const std::vector<std::shared_ptr<ModelSession>>& sessions,
             BoundedQueue<PostJob>& in,
             Aggregator& agg,
             BoundedQueue<Result>* track_q,  // 非 null = 经 track stage 中转
             int nthreads,
             const int* cpu_ids) {
    in_ = &in;
    agg_ = &agg;
    track_q_ = track_q;
    for (auto& s : sessions) by_id_[s->cfg.id] = s.get();
    running_ = true;
    // 每线程一个 worker,共享输入队列;权重轮询在 NPU->Post 的入队处不好做,
    // 这里按「每模型一个 worker」更直接,线程数 = 模型数,cap 到 nthreads。
    // 简化:单输入队列 + n 线程,靠 NPU 出队顺序自然轮询。
    for (int i = 0; i < nthreads; ++i) {
      const int cpu = cpu_ids ? cpu_ids[i] : -1;
      TraceRing* ring = mon_.make_ring(2048);  // 每 worker 独立 ring(真 SPSC)
      workers_.emplace_back([this, cpu, ring] { worker(cpu, ring); });
    }
    return true;
  }
  void stop() {
    running_ = false;
    in_->stop();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
  }

 private:
    void worker(int cpu_id, TraceRing* ring) {
    if (cpu_id >= 0) ThreadPool::pin_cpu(cpu_id);
    while (running_.load()) {
      PostJob j;
      if (!in_->pop(j)) break;
      ModelSession* s = (ModelSession*)j.session;
      if (!s || !j.infer_ok || !j.snap) {
        if (s) s->release_snap(std::move(j.snap));
        continue;
      }
      TraceRecord r = j.trace;
      r.t_post_start = now_ns();
      Result res;
      res.kind = s->cfg.kind;
      res.model_name = s->cfg.name;
      res.frame_seq = j.frame_seq;
      res.t_capture_ns = j.t_capture;
      res.data.classes = &s->cfg.classes;  // 模型类别名表(渲染层用,空=内置兼容表)
      res.ok = run_post(*s, *j.snap, res.data);
      s->release_snap(std::move(j.snap));
      r.t_post_end = now_ns();
      r.t_result = now_ns();
      r.drop_reason = res.ok ? 0 : 4;  // 失败也推记录,让 monitor 统一计 err
      ring->push(r);
      if (!res.ok) continue;
      // track stage 开启时投递到 track 队列(单写者 tracker 线程),否则直达聚合器
      if (track_q_) {
        if (!track_q_->push(std::move(res))) {
          // track 队满:丢该帧跟踪(记入 monitor drop_q),聚合器拿旧结果
          continue;
        }
      } else {
        agg_->push(std::move(res));
      }
    }
  }

  bool run_post(ModelSession& s, const ModelSession::SnapBuf& snap, DetResult& out) {
    const auto& outs = snap.qs;  // 本 job 独占快照
    if (s.is_depth) {
      // FP16 浮点深度(米) -> uint16 厘米(0 无效),按行跨度读取;
      // letterbox 一并带上,聚合阶段把原图框映射进深度图
      if (outs.empty() || !outs[0].data) return false;
      const QTensor& t = outs[0];
      const int w = t.w, h = t.h, ws = t.w_stride > 0 ? t.w_stride : t.w;
      if (w <= 0 || h <= 0) return false;
      out.depth.resize((size_t)w * h);
      out.depth_w = w;
      out.depth_h = h;
      if (t.dtype == DType::F16) {
        const uint16_t* base = reinterpret_cast<const uint16_t*>(t.data);
        for (int y = 0; y < h; ++y)
          depth_row_f16_to_cm(base + (size_t)y * ws, w, out.depth.data() + (size_t)y * w);
      } else {
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x) {
            float v = qtensor_read(t, (size_t)y * ws + x);
            uint16_t q = 0;
            if (std::isfinite(v) && v > 0.f) {
              v = v * 100.f + 0.5f;
              q = (uint16_t)(v > 65535.f ? 65535.f : v);
            }
            out.depth[(size_t)y * w + x] = q;
          }
      }
      out.lb = s.rga ? s.rga->info() : Letterbox{};
      return true;
    }
    if (s.is_seg) {
      out.mask.resize((size_t)s.segp.width() * s.segp.height());  // argmax 会写满,不必先清零
      const int st = SegPost::kMarginStride;
      const int gw = SegPost::margin_grid_dim(s.segp.width(), st);
      const int gh = SegPost::margin_grid_dim(s.segp.height(), st);
      out.seg_margin.resize((size_t)gw * gh);
      s.segp.run_with_margin(outs[0], out.mask.data(), out.seg_margin.data(), st, SegImpl::AUTO);
      out.mask_w = s.segp.width();
      out.mask_h = s.segp.height();
      out.num_classes = s.segp.num_classes();
      out.seg_margin_w = gw;
      out.seg_margin_h = gh;
      out.seg_margin_stride = st;
      // 类别直方图(前 16 类)
      uint64_t hist[16] = {};
#ifdef POST_HAVE_NEON
      seg_hist_neon(out.mask.data(), out.mask.size(), s.segp.num_classes(), hist);
#else
      for (uint8_t v : out.mask)
        if (v < 16) ++hist[v];
#endif
      memcpy(out.hist, hist, sizeof(hist));
      return true;
    }
    static thread_local std::vector<Det> dets;
    dets.clear();
    s.post.run(outs, s.rga ? s.rga->info() : Letterbox{}, dets);
    out.dets = dets;  // 拷贝;热路径可换成 move + 复用
    return true;
  }

 public:
  std::atomic<bool> running_{false};
  Monitor& mon_;
  BoundedQueue<PostJob>* in_ = nullptr;
  Aggregator* agg_ = nullptr;
  BoundedQueue<Result>* track_q_ = nullptr;
  std::map<uint32_t, ModelSession*> by_id_;
  std::vector<std::thread> workers_;
};

}  // namespace sched
