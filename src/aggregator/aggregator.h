#pragma once
// Result Aggregator:按 frame_seq / 最新值 汇聚多模型结果。
// 两种模式:
//   latest  — 每个模型只留最新结果,Sink 渲染时各取所需(低延迟)
//   window  — 按 frame_seq 等待,超时放弃缺失模型并记一次
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "../core/types.h"
#include "../monitor/monitor.h"

struct JoinedFrame {
  long frame_seq = -1;
  int64_t t_capture = 0;
  std::map<std::string, Result> by_model;  // name -> result
  bool complete = false;                   // window 模式:所有模型到齐
};

class Aggregator {
 public:
  enum Mode { LATEST, WINDOW };

  Aggregator(Monitor& mon) : mon_(mon) {}

  void configure(Mode mode, const std::vector<std::string>& model_names, int join_window_frames = 3,
                 double video_fps = 30.0) {
    std::lock_guard<std::mutex> lk(mu_);
    mode_ = mode;
    names_ = model_names;
    window_frames_ = join_window_frames;
    window_ns_ = (int64_t)(join_window_frames * 1e9 / (video_fps > 1 ? video_fps : 30.0));
  }

  void push(Result&& r) {
    std::lock_guard<std::mutex> lk(mu_);
    if (mode_ == LATEST) {
      // 拒旧:Post 并发完成可能乱序,旧 frame_seq 不得覆盖新结果
      auto it = latest_.find(r.model_name);
      if (it != latest_.end() && r.frame_seq < it->second.frame_seq) return;
      latest_[r.model_name] = std::move(r);
      cv_.notify_all();
      return;
    }
    auto& slot = frames_[r.frame_seq];
    if (slot.frame_seq < 0) {
      slot.frame_seq = r.frame_seq;
      slot.t_capture = r.t_capture_ns;
    }
    slot.by_model[r.model_name] = std::move(r);
    if ((int)slot.by_model.size() >= (int)names_.size()) slot.complete = true;
    // 清理太老的
    const long min_keep = r.frame_seq - window_frames_ - 2;
    for (auto it = frames_.begin(); it != frames_.end();) {
      if (it->first < min_keep) it = frames_.erase(it);
      else ++it;
    }
    cv_.notify_all();
  }

  // latest 模式:快照各模型最新结果(可能来自不同帧)
  JoinedFrame latest_snapshot() {
    std::lock_guard<std::mutex> lk(mu_);
    JoinedFrame j;
    j.frame_seq = -1;
    for (auto& kv : latest_) {
      j.by_model[kv.first] = kv.second;  // 拷贝(mask 可能几百 KB,别在热路径频繁拷)
      if (kv.second.frame_seq > j.frame_seq) {
        j.frame_seq = kv.second.frame_seq;
        j.t_capture = kv.second.t_capture_ns;
      }
    }
    return j;
  }

  // 只在「有比上次更新的结果」时拷出;没有就返回 false,跳过本帧渲染
  bool latest_if_newer(std::map<std::string, uint64_t>& last_ver, JoinedFrame& out) {
    std::lock_guard<std::mutex> lk(mu_);
    bool changed = false;
    for (auto& kv : latest_) {
      auto it = last_ver.find(kv.first);
      uint64_t ver = (uint64_t)kv.second.frame_seq;
      if (it == last_ver.end() || it->second != ver) {
        changed = true;
        last_ver[kv.first] = ver;
        out.by_model[kv.first] = kv.second;
      } else {
        // 保留旧画(不重画未更新的模型);out 里可能已有上一帧内容
        auto o = out.by_model.find(kv.first);
        if (o == out.by_model.end()) out.by_model[kv.first] = kv.second;
      }
      if (kv.second.frame_seq > out.frame_seq) {
        out.frame_seq = kv.second.frame_seq;
        out.t_capture = kv.second.t_capture_ns;
      }
    }
    return changed;
  }

  // window 模式:阻塞等某帧,超时返回 incomplete
  bool wait_frame(long seq, JoinedFrame& out, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
      auto it = frames_.find(seq);
      if (it != frames_.end()) {
        if (it->second.complete || it->second.by_model.size() >= 1) {
          out = it->second;
          // 用完可留可删;留 2 帧供 sink
          return true;
        }
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        // 超时:有什么给什么
        auto it2 = frames_.find(seq);
        if (it2 != frames_.end()) {
          out = it2->second;
          frames_.erase(it2);
          for (auto& kv : out.by_model)
            mon_.bump_counter(0, 3);  // 粒度粗;后续按 model_id
          return true;
        }
        return false;
      }
      cv_.wait_until(lk, deadline);
    }
  }

  void stop() { cv_.notify_all(); }

 private:
  Monitor& mon_;
  Mode mode_ = LATEST;
  std::vector<std::string> names_;
  int window_frames_ = 3;
  int64_t window_ns_ = 100000000;
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<std::string, Result> latest_;
  std::map<long, JoinedFrame> frames_;
};
