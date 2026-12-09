#pragma once
// RGA 执行器:2 个线程,每个模型一个 RgaLetterbox(绑定该模型的 NPU 输入 fd)。
// 输入:Subscriber 队列;输出:NPU 队列。
// 多个模型尺寸相同也各写各的输入 buffer(不合并,先跑通)。
#include <atomic>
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
};

// NPU 队列的有效优先级:priority 小者先出,每等待 20ms 升一级(防低优任务饿死)
struct NpuJobKey {
  int64_t operator()(const NpuJob& j) const {
    const int64_t age = now_ns() - j.trace.t_pre_end;
    return (int64_t)j.priority - age / (20 * 1000000);
  }
};
using NpuQueue = PrioQueue<NpuJob, NpuJobKey>;

class RgaExecutor {
 public:
  RgaExecutor(Monitor& mon, TraceRing* ring) : mon_(mon), ring_(ring) {}

  // 每个 subscriber 一个 in-queue;out 是统一 NPU 优先级队列(由 NpuExecutor 提供)
  bool start(std::vector<Subscriber*> subs,
             const std::vector<std::shared_ptr<ModelSession>>& sessions,
             NpuQueue& out,
             int nthreads,
             const int* cpu_ids) {
    for (auto& s : sessions) by_id_[s->cfg.id] = s.get();
    (void)nthreads;
    (void)cpu_ids;
    npu_q_ = &out;
    for (auto* sub : subs) workers_.emplace_back([this, sub] { loop(*sub); });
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
  void loop(Subscriber& sub) {
    ThreadPool::pin_cpu(-1);  // 不绑;由外层 start 传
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
        ring_->push(r);
        f.release();
        continue;
      }
      r.t_pre_start = now_ns();
      bool ok = sess->rga->run(f.fd(), f.hor_stride(), f.ver_stride());
      r.t_pre_end = now_ns();
      if (!ok) {
        r.drop_reason = 4;
        ring_->push(r);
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
      if (!npu_q_->push(std::move(j))) {
        r.drop_reason = 1;
        ring_->push(r);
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
  // NpuExecutor 注入
  NpuQueue* npu_q_ = nullptr;
  std::atomic<bool> running_{true};
  Monitor& mon_;
  TraceRing* ring_;
  ThreadPool pool_;
  std::vector<std::thread> workers_;
  std::map<uint32_t, ModelSession*> by_id_;
};

}  // namespace sched
