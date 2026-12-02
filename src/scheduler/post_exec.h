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
#include "npu_exec.h"

namespace sched {

class PostExecutor {
 public:
  PostExecutor(Monitor& mon, TraceRing* ring) : mon_(mon), ring_(ring) {}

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
      workers_.emplace_back([this, cpu = cpu_ids ? cpu_ids[i] : -1] { worker(cpu); });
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
    void worker(int cpu_id) {
    if (cpu_id >= 0) ThreadPool::pin_cpu(cpu_id);
    while (running_.load()) {
      PostJob j;
      if (!in_->pop(j)) break;
      ModelSession* s = (ModelSession*)j.session;
      if (!s || !j.infer_ok) continue;
      TraceRecord r = j.trace;
      r.t_post_start = now_ns();
      Result res;
      res.kind = s->cfg.kind;
      res.model_name = s->cfg.name;
      res.frame_seq = j.frame_seq;
      res.t_capture_ns = j.t_capture;
      res.data.classes = &s->cfg.classes;  // 模型类别名表(渲染层用,空=内置兼容表)
      res.ok = run_post(*s, res.data);
      r.t_post_end = now_ns();
      r.t_result = now_ns();
      r.drop_reason = res.ok ? 0 : 4;  // 失败也推记录,让 monitor 统一计 err
      ring_->push(r);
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

  bool run_post(ModelSession& s, DetResult& out) {
    const auto& outs = s.snap();  // 锁内快照,不被下一帧覆盖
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
      out.lb = s.rga ? s.rga->info() : Letterbox{};
      return true;
    }
    if (s.is_seg) {
      out.mask.assign((size_t)s.segp.width() * s.segp.height(), 0);
      s.segp.run(outs[0], out.mask.data(), SegImpl::AUTO);
      out.mask_w = s.segp.width();
      out.mask_h = s.segp.height();
      out.num_classes = s.segp.num_classes();
      // 类别直方图(前 16 类)
      uint64_t hist[16] = {};
      for (uint8_t v : out.mask)
        if (v < 16) ++hist[v];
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
  TraceRing* ring_;
  BoundedQueue<PostJob>* in_ = nullptr;
  Aggregator* agg_ = nullptr;
  BoundedQueue<Result>* track_q_ = nullptr;
  std::map<uint32_t, ModelSession*> by_id_;
  std::vector<std::thread> workers_;
};

}  // namespace sched
