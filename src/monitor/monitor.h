#pragma once
// Monitor:每 period_ms 排空各 TraceRing,按 模型×阶段 更新直方图,
// 采样系统状态,输出终端表格 + JSONL。只读,不改系统行为。
#include <array>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef __aarch64__
#include <ucontext.h>
#endif

#include "../core/types.h"
#include "ring.h"
#include "trace.h"

// 对数分桶直方图(1us .. 4096s)
class LogHist {
 public:
  void add(double ms) {
    if (!(ms >= 0)) return;
    int b = 0;
    if (ms > 0) {
      double us = ms * 1000.0;
      std::frexp(us, &b);  // b-1 ≈ log2
      if (b < 0) b = 0;
      if (b >= (int)kBins) b = (int)kBins - 1;
    }
    bins_[(size_t)b].fetch_add(1, std::memory_order_relaxed);
    n_.fetch_add(1, std::memory_order_relaxed);
    {
      double cur = sum_.load(std::memory_order_relaxed);
      while (!sum_.compare_exchange_weak(cur, cur + ms, std::memory_order_relaxed)) {}
    }
    double cur = max_.load(std::memory_order_relaxed);
    while (ms > cur && !max_.compare_exchange_weak(cur, ms, std::memory_order_relaxed)) {}
  }
  struct Snap {
    size_t n = 0;
    double mean = 0, max = 0, p50 = 0, p95 = 0, p99 = 0;
  };
  Snap snapshot() const {
    Snap s;
    s.n = n_.load(std::memory_order_relaxed);
    if (!s.n) return s;
    s.mean = sum_.load(std::memory_order_relaxed) / (double)s.n;
    s.max = max_.load(std::memory_order_relaxed);
    const size_t w50 = (size_t)(0.50 * s.n), w95 = (size_t)(0.95 * s.n), w99 = (size_t)(0.99 * s.n);
    size_t c50 = 0, c95 = 0, c99 = 0;
    for (int b = 0; b < (int)kBins; ++b) {
      const size_t c = bins_[(size_t)b].load(std::memory_order_relaxed);
      if (!c) continue;
      const double vlo = (b <= 1) ? 0.0 : (double)(1ull << (b - 1));
      const double vhi = (b == 0) ? 1.0 : (double)(1ull << b);
      auto take = [&](size_t& acc, size_t want, double& out) {
        if (out > 0 || acc > want) { acc += c; return; }
        if (acc + c >= want) {
          const double frac = (want - acc) / (double)c;
          out = (vlo + (vhi - vlo) * frac) / 1000.0;
        }
        acc += c;
      };
      take(c50, w50, s.p50);
      take(c95, w95, s.p95);
      take(c99, w99, s.p99);
    }
    if (s.p50 <= 0) s.p50 = s.mean;
    if (s.p95 <= 0) s.p95 = s.mean;
    if (s.p99 <= 0) s.p99 = s.max;
    return s;
  }
  void reset() {
    for (auto& b : bins_) b.store(0, std::memory_order_relaxed);
    n_.store(0, std::memory_order_relaxed);
    sum_.store(0, std::memory_order_relaxed);
    max_.store(0, std::memory_order_relaxed);
  }

 private:
  static constexpr int kBins = 32;
  std::array<std::atomic<size_t>, kBins> bins_{};
  std::atomic<size_t> n_{0};
  std::atomic<double> sum_{0}, max_{0};
};

// 阶段:0 pre, 1 infer, 2 post, 3 wait_pre, 4 wait_npu, 5 wait_post, 6 e2e
static constexpr int kStages = 7;
static const char* kStageName[kStages] = {
    "pre", "infer", "post", "wait_pre", "wait_npu", "wait_post", "e2e"};
[[maybe_unused]] static const char* stage_name(int i) { return kStageName[i]; }

struct SysSample {
  double npu_load[3] = {-1, -1, -1};
  double cpu_util[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  double temp_c = -1;
  double npu_freq_mhz = -1, ddr_freq_mhz = -1;
  double mem_used_mb = -1;
};

struct ModelStatsSnap {
  std::string name;
  ModelKind kind = ModelKind::Detection;
  LogHist::Snap stage[kStages];
  uint64_t n_ok = 0, n_drop_q = 0, n_drop_skip = 0, n_timeout = 0, n_err = 0;
  int q_pre = 0, q_npu = 0, q_post = 0;
  double fps = 0;
};

class Monitor {
 public:
  Monitor() = default;
  ~Monitor() { stop(); }

  TraceRing* make_ring(size_t cap = 4096) {
    std::lock_guard<std::mutex> lk(mu_);
    auto* r = new TraceRing(cap);
    rings_.emplace_back(r);
    return r;
  }

  void register_model(uint32_t id, const std::string& name, ModelKind kind) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& m = models_[id];
    m.name = name;
    m.kind = kind;
  }

  void set_period_ms(int ms) { period_ms_ = ms; }
  void set_npu_workers(int n) { npu_workers_ = n; }
  void enable_jsonl(const std::string& path) {
    jsonl_path_ = path;
    jsonl_.open(path, std::ios::app);
  }
  void enable_console(bool v) { console_ = v; }
  void enable_sigsegv() {
#ifdef __aarch64__
    struct sigaction sa{};
    sa.sa_sigaction = [](int, siginfo_t* si, void* uctx) {
      ucontext_t* c = (ucontext_t*)uctx;
      LOGI("SIGSEGV si_addr=%p pc=%llx lr=%llx sp=%llx\n", si->si_addr,
           (unsigned long long)c->uc_mcontext.pc, (unsigned long long)c->uc_mcontext.regs[30],
           (unsigned long long)c->uc_mcontext.sp);
      // 打印更多寄存器 + pc 所在库,方便定位
      LOGI("  x0=%llx x1=%llx x2=%llx x19=%llx x20=%llx\n",
           (unsigned long long)c->uc_mcontext.regs[0], (unsigned long long)c->uc_mcontext.regs[1],
           (unsigned long long)c->uc_mcontext.regs[2], (unsigned long long)c->uc_mcontext.regs[19],
           (unsigned long long)c->uc_mcontext.regs[20]);
      {
        unsigned long long pc = c->uc_mcontext.pc;
        FILE* mf = fopen("/proc/self/maps", "r");
        if (mf) {
          char line[512];
          while (fgets(line, sizeof line, mf)) {
            unsigned long long lo = 0, hi = 0;
            if (sscanf(line, "%llx-%llx", &lo, &hi) == 2 && pc >= lo && pc < hi) {
              char* p = strchr(line, '/');
              LOGI("  pc in [%llx-%llx] %s", lo, hi, p ? p : "anon");
              LOGI("  lib_off=%llx\n", pc - lo);
              break;
            }
          }
          fclose(mf);
        }
      }
      _exit(139);
    };
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
#endif
  }

  void set_queue_depth(uint32_t model_id, int pre, int npu, int post) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = models_.find(model_id);
    if (it == models_.end()) return;
    it->second.q_pre = pre;
    it->second.q_npu = npu;
    it->second.q_post = post;
  }

  void bump_counter(uint32_t model_id, int which, int delta = 1) {
    // which: 0 ok, 1 drop_q, 2 drop_skip, 3 timeout, 4 err
    std::lock_guard<std::mutex> lk(mu_);
    auto it = models_.find(model_id);
    if (it == models_.end()) return;
    switch (which) {
      case 0: it->second.n_ok += delta; break;
      case 1: it->second.n_drop_q += delta; break;
      case 2: it->second.n_drop_skip += delta; break;
      case 3: it->second.n_timeout += delta; break;
      case 4: it->second.n_err += delta; break;
    }
  }

  void start();
  void stop();

  std::vector<ModelStatsSnap> snapshot() {
    std::vector<ModelStatsSnap> out;
    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(models_.size());
    for (auto& kv : models_) {
      ModelStatsSnap s;
      s.name = kv.second.name;
      s.kind = kv.second.kind;
      for (int i = 0; i < kStages; ++i) s.stage[i] = kv.second.stage[i].snapshot();
      s.n_ok = kv.second.n_ok.load(std::memory_order_relaxed);
      s.n_drop_q = kv.second.n_drop_q.load(std::memory_order_relaxed);
      s.n_drop_skip = kv.second.n_drop_skip.load(std::memory_order_relaxed);
      s.n_timeout = kv.second.n_timeout.load(std::memory_order_relaxed);
      s.n_err = kv.second.n_err.load(std::memory_order_relaxed);
      s.q_pre = kv.second.q_pre;
      s.q_npu = kv.second.q_npu;
      s.q_post = kv.second.q_post;
      s.fps = kv.second.fps;
      out.push_back(s);
    }
    return out;
  }

 private:
  struct ModelStats {
    std::string name;
    ModelKind kind = ModelKind::Detection;
    LogHist stage[kStages];
    std::atomic<uint64_t> n_ok{0}, n_drop_q{0}, n_drop_skip{0}, n_timeout{0}, n_err{0};
    std::atomic<int> q_pre{0}, q_npu{0}, q_post{0};
    std::atomic<uint64_t> infer_busy_ns{0};  // 累计推理忙时,NPU 负载估算用
    double fps = 0;
    uint64_t last_ok = 0;
  };

  void drain_once();
  void sample_sys(SysSample& s);
  void emit(const SysSample& s, double period_s);
  static bool read_first_line(const char* path, std::string* out);
  static double read_double_file(const char* path);

  int period_ms_ = 1000;
  bool console_ = true;
  bool running_ = false;
  std::thread th_;
  std::mutex mu_;
  std::map<uint32_t, ModelStats> models_;
  std::vector<std::unique_ptr<TraceRing>> rings_;
  std::ofstream jsonl_;
  std::string jsonl_path_;
  uint64_t prev_cpu[8][2] = {};
  bool have_prev_cpu_ = false;
  int npu_workers_ = 3;
};
