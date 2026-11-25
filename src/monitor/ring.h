#pragma once
// 无锁 SPSC 环形缓冲:生产者 = 各执行器线程(每个线程一个 ring),
// 消费者 = Monitor。满则丢样本并计数,绝不阻塞热路径。
#include <atomic>
#include <cstddef>
#include <vector>

#include "trace.h"

template <typename T>
class SpscRing {
 public:
  explicit SpscRing(size_t capacity_pow2) : buf_(capacity_pow2), mask_(capacity_pow2 - 1) {}
  // capacity 必须是 2 的幂
  bool push(const T& v) {
    const size_t h = head_.load(std::memory_order_relaxed);
    const size_t t = tail_.load(std::memory_order_acquire);
    if (h - t == buf_.size()) {  // 满
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    buf_[h & mask_] = v;
    head_.store(h + 1, std::memory_order_release);
    return true;
  }
  bool pop(T& out) {
    const size_t t = tail_.load(std::memory_order_relaxed);
    const size_t h = head_.load(std::memory_order_acquire);
    if (t == h) return false;
    out = buf_[t & mask_];
    tail_.store(t + 1, std::memory_order_release);
    return true;
  }
  size_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

 private:
  std::vector<T> buf_;
  size_t mask_;
  std::atomic<size_t> head_{0}, tail_{0}, dropped_{0};
};

using TraceRing = SpscRing<TraceRecord>;
