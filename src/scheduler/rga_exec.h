#pragma once
// RGA 执行器:每个订阅者一个线程 + RgaLetterbox(绑定该模型的 NPU 输入 fd)。
// 输入:Subscriber 队列;输出:按模型分流的 NPU 独立队列(每模型一个消费线程,
// 互不排队/互不抢同一 context 锁,重模型(depth)不会拖慢 det/seg 的时延)。
// 多个模型尺寸相同也各写各的输入 buffer(不合并,先跑通)。
#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../core/queue.h"
#include "../core/thread_pool.h"
#include "../dispatcher/dispatcher.h"
#include "../infer/rknn_det.h"
#include "../monitor/monitor.h"
#include "../preprocess/rga_letterbox.h"
#include "models.h"

#ifndef LOGI
#define LOGI(...) std::fprintf(stderr, __VA_ARGS__)
#endif

namespace sched {

struct NpuJob {
  uint32_t model_id = 0;
  int priority = 0;
  long frame_seq = -1;
  Frame frame;          // 持引用到 infer 完成
  TraceRecord trace;
  void* session = nullptr;  // ModelSession*
};

struct PostJob {
  uint32_t model_id = 0;
  long frame_seq = -1;
  int64_t t_capture = 0;
  TraceRecord trace;
  void* session = nullptr;
  bool infer_ok = false;
  std::shared_ptr<ModelSession::SnapBuf> snap;  // 本任务独占输出快照所有权
};

class RgaExecutor {
 public:
  explicit RgaExecutor(Monitor& mon) : mon_(mon) {}

  // 每个 subscriber 一个 in-queue;out_qs 是 模型 id -> NPU 队列(由 NpuExecutor 提供)
  bool start(std::vector<Subscriber*> subs,
             const std::vector<std::shared_ptr<ModelSession>>& sessions,
             std::map<uint32_t, BoundedQueue<NpuJob>*> out_qs,
             int nthreads,
             const int* cpu_ids) {
    for (auto& s : sessions) by_id_[s->cfg.id] = s.get();
    (void)nthreads;
    out_qs_ = std::move(out_qs);
    int i = 0;
    for (auto* sub : subs) {
      // RGA 提交/等 fence 线程放 A55 空闲核(cpu_a55[2]/[3]),不抢 A76 的 sink/post/NPU 线程
      const int cpu = cpu_ids ? cpu_ids[2 + (i++ % 2)] : -1;
      TraceRing* ring = mon_.make_ring(2048);  // 每 worker 独立 ring(真 SPSC)
      workers_.emplace_back([this, sub, cpu, ring] {
        ThreadPool::pin_cpu(cpu);
        loop(*sub, ring);
      });
    }
    return true;
  }
  void stop() {
    running_ = false;
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
    pool_.stop();
  }

 private:
  void loop(Subscriber& sub, TraceRing* ring) {
    ModelSession* sess = by_id_[sub.model_id];
    TraceRecord r0;
    r0.model_id = sub.model_id;
    r0.kind = (ModelKindLite)sub.kind;
    while (running_.load()) {
      Frame f;
      if (!sub.q->pop(f)) break;
      TraceRecord r = r0;
      r.frame_seq = f.seq();
      r.t_capture = f.t_capture_ns();
      r.t_dispatch = now_ns();
      if (!sess->rga_ready && !init_rga(*sess, f)) {
        r.drop_reason = 4;
        ring->push(r);
        f.release();
        continue;
      }
      r.t_pre_start = now_ns();
      bool ok = sess->rga->run(f.fd(), f.hor_stride(), f.ver_stride());
      r.t_pre_end = now_ns();
      if (!ok) {
        r.drop_reason = 4;
        ring->push(r);
        f.release();
        continue;
      }
      NpuJob j;
      j.model_id = sub.model_id;
      j.priority = sess->cfg.priority;
      j.frame_seq = f.seq();
      j.frame = f;  // +1,Pre 完成后 RGA 线程的这份 release
      j.trace = r;
      j.session = sess;
      auto it = out_qs_.find(sub.model_id);
      if (it == out_qs_.end() || !it->second || !it->second->push(std::move(j))) {
        r.drop_reason = 1;
        ring->push(r);
        f.release();
        continue;
      }
    }
  }

  bool init_rga(ModelSession& s, const Frame& f) {
    std::string err;
    if (!s.rga) s.rga = std::make_unique<RgaLetterbox>();
    if (!s.rga->init(f.width(), f.height(), s.det->in_w, s.det->in_h, s.det->in_fd,
                     s.det->in_wstride, s.det->in_size, &err)) {
      LOGI("RGA init 失败 [%s]: %s\n", s.cfg.name.c_str(), err.c_str());
      return false;
    }
    s.rga_ready = true;
    return true;
  }

 public:
  std::atomic<bool> running_{true};
  Monitor& mon_;
  ThreadPool pool_;
  std::vector<std::thread> workers_;
  std::map<uint32_t, ModelSession*> by_id_;
  std::map<uint32_t, BoundedQueue<NpuJob>*> out_qs_;
};

}  // namespace sched
