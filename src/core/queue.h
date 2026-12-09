#pragma once
// 有界 MPMC 队列:mutex + cond,满了按策略丢弃(不阻塞生产者)。
// 热路径不加锁的说法只在无锁 ring 上成立;业务队列用 mutex 足够,
// 丢弃策略比锁竞争更重要。
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <vector>

template <typename T>
class BoundedQueue {
 public:
  enum DropPolicy { DROP_NEW, DROP_OLDEST };

  explicit BoundedQueue(size_t cap, DropPolicy pol = DROP_OLDEST)
      : cap_(cap ? cap : 1), pol_(pol) {}

  // 返回 false = 丢了(生产者继续,绝不阻塞)
  bool push(T&& v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.size() >= cap_) {
      if (pol_ == DROP_NEW) return false;
      q_.pop_front();  // DROP_OLDEST
      ++dropped_;
    }
    q_.push_back(std::move(v));
    cv_.notify_one();
    return true;
  }
  bool push(const T& v) { return push(T(v)); }

  // 阻塞推:队满等待(不丢帧,用于输出链路);stop() 后返回 false
  bool push_wait(T&& v) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_not_full_.wait(lk, [&] { return q_.size() < cap_ || stopped_; });
    if (stopped_) return false;
    q_.push_back(std::move(v));
    cv_.notify_one();
    return true;
  }

  // 阻塞取;stop() 后返回 false
  bool pop(T& out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !q_.empty() || stopped_; });
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    cv_not_full_.notify_one();
    return true;
  }
  // 非阻塞
  bool try_pop(T& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    return true;
  }
  // 排空(优雅退出)
  bool pop_all(std::vector<T>& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.empty()) return false;
    out.reserve(out.size() + q_.size());
    for (auto& x : q_) out.push_back(std::move(x));
    q_.clear();
    return true;
  }
  void stop() {
    std::lock_guard<std::mutex> lk(mu_);
    stopped_ = true;
    cv_.notify_all();
    cv_not_full_.notify_all();
  }
  size_t size() {
    std::lock_guard<std::mutex> lk(mu_);
    return q_.size();
  }
  size_t capacity() const { return cap_; }
  uint64_t dropped() {
    std::lock_guard<std::mutex> lk(mu_);
    return dropped_;
  }

 private:
  size_t cap_;
  DropPolicy pol_;
  std::deque<T> q_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable cv_not_full_;
  bool stopped_ = false;
  uint64_t dropped_ = 0;
};

// 优先级队列:Key 返回"有效优先级"(小者先出),可含老化(等待越久越优先)。
// 元素数很小(NPU 队列 <= 16),线性扫描选最优即可,不必堆。
// 队满时丢"最差"的那个(有效优先级数值最大的);新来的更差就直接丢新的。
template <typename T, typename Key>
class PrioQueue {
 public:
  PrioQueue(size_t cap, Key key) : cap_(cap ? cap : 1), key_(key) {}

  bool push(T&& v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.size() >= cap_) {
      size_t worst = 0;
      int64_t wk = key_(q_[0]);
      for (size_t i = 1; i < q_.size(); ++i) {
        const int64_t k = key_(q_[i]);
        if (k > wk) { wk = k; worst = i; }
      }
      ++dropped_;
      if (key_(v) >= wk) return false;
      q_.erase(q_.begin() + (long)worst);
    }
    q_.push_back(std::move(v));
    cv_.notify_one();
    return true;
  }

  // 阻塞取最优;stop() 后返回 false
  bool pop(T& out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !q_.empty() || stopped_; });
    if (q_.empty()) return false;
    size_t best = 0;
    int64_t bk = key_(q_[0]);
    for (size_t i = 1; i < q_.size(); ++i) {
      const int64_t k = key_(q_[i]);
      if (k < bk) { bk = k; best = i; }
    }
    out = std::move(q_[best]);
    q_.erase(q_.begin() + (long)best);
    return true;
  }

  void stop() {
    std::lock_guard<std::mutex> lk(mu_);
    stopped_ = true;
    cv_.notify_all();
  }
  size_t size() {
    std::lock_guard<std::mutex> lk(mu_);
    return q_.size();
  }
  uint64_t dropped() {
    std::lock_guard<std::mutex> lk(mu_);
    return dropped_;
  }

 private:
  size_t cap_;
  Key key_;
  std::vector<T> q_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stopped_ = false;
  uint64_t dropped_ = 0;
};
