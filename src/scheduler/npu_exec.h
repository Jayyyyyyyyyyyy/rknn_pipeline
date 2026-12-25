#pragma once
// NPU 执行器:每模型 1 个专职 worker + 独立输入队列(容量小、满丢最旧)。
// 同一 rknn_context 不能并发 rknn_run;模型间 NPU 并行由 NPU 驱动调度,
// CPU 侧线程各绑不同 A76 核(避开 sink 主线程的 cpu_a76[0]),重模型(depth)
// 的慢推理只阻塞自己的队列,det/seg 始终由各自线程立刻取走最新帧。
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

class NpuExecutor {
 public:
  explicit NpuExecutor(Monitor& mon) : mon_(mon) {}

  bool start(std::vector<std::shared_ptr<ModelSession>> sessions,
             std::map<uint32_t, BoundedQueue<NpuJob>*> in_qs,
             BoundedQueue<PostJob>& out,
             int nworkers,
             const int* cpu_ids) {
    (void)nworkers;
    out_ = &out;
    sessions_ = std::move(sessions);
    in_qs_ = std::move(in_qs);
    for (auto& s : sessions_) by_id_[s->cfg.id] = s.get();
    running_ = true;
    for (size_t i = 0; i < sessions_.size(); ++i) {
      ModelSession* s = sessions_[i].get();
      BoundedQueue<NpuJob>* q = nullptr;
      auto it = in_qs_.find(s->cfg.id);
      if (it != in_qs_.end()) q = it->second;
      // 避开 cpu_ids[0](sink 线程):core 5/6/7 分给各模型专职 worker
      const int cpu = cpu_ids ? cpu_ids[1 + (int)(i % 3)] : -1;
      TraceRing* ring = mon_.make_ring(2048);  // 每 worker 独立 ring(真 SPSC)
      workers_.emplace_back([this, s, q, cpu, ring] { worker(s, q, cpu, ring); });
    }
    return true;
  }
  void stop() {
    running_ = false;
    for (auto& kv : in_qs_)
      if (kv.second) kv.second->stop();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
  }

 private:
  void worker(ModelSession* s, BoundedQueue<NpuJob>* in, int cpu_id, TraceRing* ring) {
    if (cpu_id >= 0) ThreadPool::pin_cpu(cpu_id);
    while (running_.load()) {
      if (!in) break;
      NpuJob j;
      if (!in->pop(j)) break;
      if (!s) continue;
      TraceRecord r = j.trace;
      r.npu_core = (int8_t)-1;
      r.t_infer_start = now_ns();
      auto snap = s->acquire_snap();
      bool ok = s->run_and_snapshot(snap.get());
      r.t_infer_end = now_ns();
      if (!ok) {
        s->release_snap(std::move(snap));
        r.drop_reason = 4;
        ring->push(r);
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
      p.snap = std::move(snap);
      // frame 引用移交给 post? post 不需要帧数据(检测结果不带图),release 掉
      j.frame.release();
      if (!out_->push(std::move(p))) {
        s->release_snap(std::move(p.snap));
        r.drop_reason = 1;
        ring->push(r);
      }
    }
  }

 public:
  std::atomic<bool> running_{false};
  Monitor& mon_;
  BoundedQueue<PostJob>* out_ = nullptr;
  std::map<uint32_t, BoundedQueue<NpuJob>*> in_qs_;
  std::vector<std::shared_ptr<ModelSession>> sessions_;
  std::map<uint32_t, ModelSession*> by_id_;
  std::vector<std::thread> workers_;
};

}  // namespace sched
