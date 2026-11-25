#pragma once
// NPU 执行器:3 Worker 绑 Core0/1/2,优先级队列 + 老化。
// 混合模式:reserved 模型的任务只进预留核;elastic 任务进弹性核。
// 同一 context 同一时刻只有一个线程用:每个 worker 对每个模型 dup 一个 ctx。
//   当前实现:每个 worker 持有独立的 RknnDetector(独立 ctx,权重各自加载)。
//   代价是内存 ×3;等 rknn_dup_context 验证后再切。
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "../core/queue.h"
#include "../core/thread_pool.h"
#include "../dispatcher/dispatcher.h"
#include "../models/models.h"
#include "../monitor/monitor.h"
#include "rga_exec.h"

namespace sched {

// 优先级队列:priority 小者先;age = now - enqueue_ns,等待越久优先级越高
struct NpuPrioCtx {
  bool operator()(const NpuJob& a, const NpuJob& b) const {
    const int64_t age_a = now_ns() - a.trace.t_pre_end;
    const int64_t age_b = now_ns() - b.trace.t_pre_end;
    constexpr int64_t kAgingNs = 20 * 1000000;  // 20ms 升一级
    const int ea = a.priority - (int)(age_a / kAgingNs);
    const int eb = b.priority - (int)(age_b / kAgingNs);
    if (ea != eb) return ea > eb;  // 大顶堆:priority 大(数值小 = 更高优)先出
    return a.frame_seq > b.frame_seq;
  }
};

// 扩展 NpuJob 的 priority(从 session 拿,存 trace.flags 里太挤)
// 直接在 NpuJob 加字段更清楚 —— 改 rga_exec.h 的 NpuJob。
// 这里用辅助:session->cfg.priority

class NpuExecutor {
 public:
  NpuExecutor(Monitor& mon, TraceRing* ring) : mon_(mon), ring_(ring) {}

  bool start(std::vector<std::shared_ptr<ModelSession>> sessions,
             BoundedQueue<NpuJob>& in,
             BoundedQueue<PostJob>& out,
             int nworkers,
             const int* cpu_ids) {
    in_ = &in;
    out_ = &out;
    sessions_ = std::move(sessions);
    for (auto& s : sessions_) by_id_[s->cfg.id] = s.get();
    running_ = true;
    for (int i = 0; i < nworkers; ++i) {
      const int core = (i < 3) ? i : (i % 3);
      workers_.emplace_back([this, core, cpu = cpu_ids ? cpu_ids[i] : -1] { worker(core, cpu); });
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
  void worker(int npu_core, int cpu_id) {
    if (cpu_id >= 0) ThreadPool::pin_cpu(cpu_id);
    // 同一 rknn_context 不能并发 rknn_run(RK3588 上 dup ctx 后首次 run 也会 SEGV)。
    // 用共享 ctx + 每 session 一把锁;并发度受限于该模型的 rknn_run,
    // 不同模型之间仍可并行。
    (void)npu_core;
    while (running_.load()) {
      NpuJob j;
      if (!in_->pop(j)) break;
      ModelSession* s = (ModelSession*)j.session;
      if (!s) continue;
      TraceRecord r = j.trace;
      r.npu_core = (int8_t)-1;
      r.t_infer_start = now_ns();
      bool ok = s->run_and_snapshot();
      r.t_infer_end = now_ns();
      if (!ok) {
        r.drop_reason = 4;
        ring_->push(r);
        j.frame.release();
        continue;
      }
      PostJob p;
      p.model_id = s->cfg.id;
      p.frame_seq = j.frame.seq();
      p.t_capture = j.frame.t_capture_ns();
      p.trace = r;
      p.session = s;
      p.infer_ok = true;
      // frame 引用移交给 post? post 不需要帧数据(检测结果不带图),release 掉
      j.frame.release();
      if (!out_->push(std::move(p))) {
        r.drop_reason = 1;
        ring_->push(r);
      }
    }
  }

 public:
  std::atomic<bool> running_{false};
  Monitor& mon_;
  TraceRing* ring_;
  BoundedQueue<NpuJob>* in_ = nullptr;
  BoundedQueue<PostJob>* out_ = nullptr;
  std::vector<std::shared_ptr<ModelSession>> sessions_;
  std::map<uint32_t, ModelSession*> by_id_;
  std::vector<std::thread> workers_;
  // 同一 RknnDetector 不能并发 rknn_run
  std::mutex ctx_mu_[8];  // 按 model_id;简单起见一个全局锁
  std::mutex run_mu_;
};

}  // namespace sched
