#pragma once
// 帧扇出:解码线程只投递一次,各模型按 every_n / best_effort 订阅。
// 每模型入口队列有界,满了丢这个模型的这一帧,绝不阻塞解码。
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "../core/queue.h"
#include "../core/types.h"
#include "../monitor/monitor.h"

struct SubPolicy {
  int every_n = 1;
  int priority = 0;
  size_t q_depth = 4;
  bool drop_oldest = true;  // false = 丢新
};

struct Subscriber {
  std::string name;
  uint32_t model_id = 0;
  ModelKind kind = ModelKind::Detection;
  SubPolicy pol;
  std::shared_ptr<BoundedQueue<Frame>> q;
  std::atomic<uint64_t> seq_counter{0};
};

class FrameDispatcher {
 public:
  explicit FrameDispatcher(Monitor& mon) : mon_(mon) {}

  Subscriber* add(const std::string& name, uint32_t id, ModelKind kind, const SubPolicy& pol) {
    auto s = std::make_shared<Subscriber>();
    s->name = name;
    s->model_id = id;
    s->kind = kind;
    s->pol = pol;
    s->q = std::make_shared<BoundedQueue<Frame>>(pol.q_depth,
                                                pol.drop_oldest ? BoundedQueue<Frame>::DROP_OLDEST
                                                                : BoundedQueue<Frame>::DROP_NEW);
    std::lock_guard<std::mutex> lk(mu_);
    subs_.push_back(s);
    return s.get();
  }

  // 解码线程调用。f 是刚解出的帧(引用计数 = 1)。
  // 每个 subscriber 拷贝一份(引用计数 +1);没人订阅就立即释放。
  void dispatch(Frame f) {
    std::vector<std::shared_ptr<Subscriber>> snapshot;
    {
      std::lock_guard<std::mutex> lk(mu_);
      snapshot = subs_;
    }
    if (snapshot.empty()) {
      f.release();
      return;
    }
    int live = 0;
    for (auto& s : snapshot) {
      const uint64_t n = s->seq_counter.fetch_add(1);
      if (s->pol.every_n > 1 && (n % (uint64_t)s->pol.every_n) != 0) {
        mon_.bump_counter(s->model_id, 2);  // drop_skip
        continue;
      }
      Frame copy = f;  // +1 ref
      if (!s->q->push(std::move(copy))) {
        mon_.bump_counter(s->model_id, 1);  // drop_q
        copy.release();  // DROP_NEW 失败时 copy 还持有引用,必须还
        continue;
      }
      ++live;
    }
    f.release();  // 解码线程的那份
  }

  void stop_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& s : subs_) s->q->stop();
  }

 private:
  std::mutex mu_;
  std::vector<std::shared_ptr<Subscriber>> subs_;
  Monitor& mon_;
};
