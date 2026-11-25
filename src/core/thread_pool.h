#pragma once
// 简单线程池:提交 void() 任务,固定线程数,可选绑核。
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

#include "queue.h"

class ThreadPool {
 public:
  using Job = std::function<void()>;
  ThreadPool() = default;
  ~ThreadPool() { stop(); }

  bool start(int nthreads, const int* cpu_ids = nullptr) {
    stop_.store(false);
    for (int i = 0; i < nthreads; ++i) {
      workers_.emplace_back([this, i, cpu_ids] {
        if (cpu_ids && cpu_ids[i] >= 0) pin_cpu(cpu_ids[i]);
        Job j;
        while (!stop_.load()) {
          if (!q_.pop(j)) break;
          j();
        }
      });
    }
    return true;
  }
  void submit(Job j) { q_.push(std::move(j)); }
  void stop() {
    if (stop_.exchange(true)) return;
    q_.stop();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
  }
  size_t pending() { return q_.size(); }

  static void pin_cpu(int cpu) {
#ifdef __linux__
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
  }

 private:
  BoundedQueue<Job> q_{256, BoundedQueue<Job>::DROP_NEW};
  std::vector<std::thread> workers_;
  std::atomic<bool> stop_{false};
};
