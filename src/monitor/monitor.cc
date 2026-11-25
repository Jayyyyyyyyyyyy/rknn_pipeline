#include "monitor.h"

#include <cctype>
#include <dirent.h>

#include "../core/types.h"

void Monitor::start() {
  running_ = true;
  th_ = std::thread([this] {
    // 等第一次 drain 再 sleep,启动瞬间就能看到第一秒统计
    while (running_) {
      drain_once();
      SysSample s;
      sample_sys(s);
      emit(s, period_ms_ / 1000.0);
      for (int w = 0; w < period_ms_ && running_; w += 20)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  });
}

void Monitor::stop() {
  if (!running_) return;
  running_ = false;
  if (th_.joinable()) th_.join();
  if (jsonl_.is_open()) jsonl_.flush();
}

void Monitor::drain_once() {
  TraceRecord r;
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& ring : rings_) {
    while (ring->pop(r)) {
      auto it = models_.find(r.model_id);
      if (it == models_.end()) {
        it = models_.try_emplace(r.model_id).first;
        it->second.name = "m" + std::to_string(r.model_id);
        it->second.kind = (ModelKind)r.kind;
      }
      ModelStats& m = it->second;
      auto ms = [](int64_t a, int64_t b) { return (b > a) ? (double)(b - a) / 1e6 : -1.0; };
      if (r.drop_reason == 0 && r.t_result > 0) {
        if (r.t_pre_start && r.t_pre_end) m.stage[0].add(ms(r.t_pre_start, r.t_pre_end));
        if (r.t_infer_start && r.t_infer_end) {
          m.stage[1].add(ms(r.t_infer_start, r.t_infer_end));
          m.infer_busy_ns += (uint64_t)(r.t_infer_end - r.t_infer_start);
        }
        if (r.t_post_start && r.t_post_end) m.stage[2].add(ms(r.t_post_start, r.t_post_end));
        if (r.t_dispatch && r.t_pre_start) m.stage[3].add(ms(r.t_dispatch, r.t_pre_start));
        if (r.t_pre_end && r.t_infer_start) m.stage[4].add(ms(r.t_pre_end, r.t_infer_start));
        if (r.t_infer_end && r.t_post_start) m.stage[5].add(ms(r.t_infer_end, r.t_post_start));
        if (r.t_capture && r.t_result) m.stage[6].add(ms(r.t_capture, r.t_result));
        m.n_ok++;
        m.last_ok = (uint64_t)r.t_result;
      } else if (r.drop_reason == 1) {
        m.n_drop_q++;
      } else if (r.drop_reason == 2) {
        m.n_drop_skip++;
      } else if (r.drop_reason == 3) {
        m.n_timeout++;
      } else if (r.drop_reason == 4) {
        m.n_err++;
      }
    }
  }
}

// 简化:用 n_ok 差分算 fps
namespace {
struct FpsPrev {
  uint64_t ok = 0;
  bool have = false;
};
static std::map<uint32_t, FpsPrev> g_fps_prev;
}

void Monitor::emit(const SysSample& s, double period_s) {
  std::vector<ModelStatsSnap> snaps;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : models_) {
      ModelStatsSnap sn;
      sn.name = kv.second.name;
      sn.kind = kv.second.kind;
      for (int i = 0; i < kStages; ++i) sn.stage[i] = kv.second.stage[i].snapshot();
      sn.n_ok = kv.second.n_ok.load();
      sn.n_drop_q = kv.second.n_drop_q.load();
      sn.n_drop_skip = kv.second.n_drop_skip.load();
      sn.n_timeout = kv.second.n_timeout.load();
      sn.n_err = kv.second.n_err.load();
      sn.q_pre = kv.second.q_pre.load();
      sn.q_npu = kv.second.q_npu.load();
      sn.q_post = kv.second.q_post.load();
      auto& prev = g_fps_prev[kv.first];
      if (prev.have && period_s > 0) {
        sn.fps = (double)(sn.n_ok - prev.ok) / period_s;
        kv.second.fps = sn.fps;
      }
      prev.ok = sn.n_ok;
      prev.have = true;
      snaps.push_back(sn);
    }
  }

  // NPU 负载估算:debugfs 读不到(root 才能读)时,用自己的 trace 算忙时占比
  static std::map<uint32_t, uint64_t> g_busy_prev;
  uint64_t busy_win = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : models_) {
      uint64_t& prev = g_busy_prev[kv.first];
      const uint64_t cur = kv.second.infer_busy_ns.load();
      if (cur > prev) busy_win += cur - prev;
      prev = cur;
    }
  }
  double npu_est = -1;
  if (s.npu_load[0] < 0 && period_s > 0 && npu_workers_ > 0)
    npu_est = std::min(1.0, (double)busy_win / ((double)period_s * 1e9 * (double)npu_workers_));

  if (jsonl_.is_open()) {
    char buf[512];
    // 一条 JSON:sys + 每模型关键指标
    jsonl_ << "{\"t\":" << (long long)(now_ns() / 1000000) << ",\"temp\":" << s.temp_c
           << ",\"npu_mhz\":" << s.npu_freq_mhz << ",\"ddr_mhz\":" << s.ddr_freq_mhz
           << ",\"npu_est\":" << npu_est << ",\"models\":[";
    for (size_t i = 0; i < snaps.size(); ++i) {
      const auto& m = snaps[i];
      const auto& pre = m.stage[0], inf = m.stage[1], post = m.stage[2], e2e = m.stage[6];
      jsonl_ << (i ? "," : "") << "{\"name\":\"" << m.name << "\",\"fps\":" << m.fps
             << ",\"n\":" << e2e.n << ",\"pre_p95\":" << pre.p95 << ",\"inf_p95\":" << inf.p95
             << ",\"post_p95\":" << post.p95 << ",\"e2e_p95\":" << e2e.p95 << ",\"inf_mean\":" << inf.mean
             << ",\"drop_q\":" << m.n_drop_q << ",\"drop_skip\":" << m.n_drop_skip
             << ",\"timeout\":" << m.n_timeout << "}";
    }
    jsonl_ << "]}\n";
    jsonl_.flush();
  }

  if (!console_) return;
  std::fprintf(stderr, "\n\x1b[1;36m[monitor] %.1fs\x1b[0m  temp=%.1fC  npu=%.0fMHz  ddr=%.0fMHz  mem=%.0fMB\n",
               period_s, s.temp_c, s.npu_freq_mhz, s.ddr_freq_mhz, s.mem_used_mb);
  if (s.npu_load[0] >= 0) {
    std::fprintf(stderr, "  NPU load: %5.1f%% / %5.1f%% / %5.1f%%    CPU:",
                 s.npu_load[0] * 100, s.npu_load[1] * 100, s.npu_load[2] * 100);
  } else if (npu_est >= 0) {
    std::fprintf(stderr, "  NPU load: est %.1f%% (%d worker, busy/wall)    CPU:",
                 npu_est * 100, npu_workers_);
  } else {
    std::fprintf(stderr, "  NPU load: (-100.0%%) / (-100.0%%) / (-100.0%%)    CPU:");
  }
  for (int i = 0; i < 8; ++i) {
    if (s.cpu_util[i] < 0) std::fprintf(stderr, " %d:  --", i);
    else std::fprintf(stderr, " %d:%3.0f%%", i, s.cpu_util[i] * 100);
  }
  std::fprintf(stderr, "\n");
  std::fprintf(stderr, "  %-12s %6s %8s %8s %8s %8s %8s %8s  %6s %6s %6s\n",
               "model", "fps", "pre_p95", "inf_p95", "post_p95", "inf_mean", "e2e_p95", "e2e_max",
               "dropQ", "skip", "to");
  for (const auto& m : snaps) {
    std::fprintf(stderr, "  %-12s %6.1f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f  %6llu %6llu %6llu\n",
                 m.name.c_str(), m.fps, m.stage[0].p95, m.stage[1].p95, m.stage[2].p95,
                 m.stage[1].mean, m.stage[6].p95, m.stage[6].max, (unsigned long long)m.n_drop_q,
                 (unsigned long long)m.n_drop_skip, (unsigned long long)m.n_timeout);
  }
  std::fflush(stderr);
}

bool Monitor::read_first_line(const char* path, std::string* out) {
  std::ifstream f(path);
  if (!f) return false;
  std::getline(f, *out);
  return true;
}

double Monitor::read_double_file(const char* path) {
  std::ifstream f(path);
  double v;
  if (!(f >> v)) return -1;
  return v;
}

void Monitor::sample_sys(SysSample& s) {
  // NPU load: /sys/kernel/debug/rknpu/load  "0 100@1000000000Hz" 之类,解析失败就 -1
  {
    std::ifstream f("/sys/kernel/debug/rknpu/load");
    std::string line;
    if (f && std::getline(f, line)) {
      // 可能是 "NPU load: x% y% z%" 或 "0 100@1000000000Hz"
      int vals[3] = {-1, -1, -1};
      if (sscanf(line.c_str(), "%d %d@%*dHz %d", &vals[0], &vals[1], &vals[2]) >= 1) {
        for (int i = 0; i < 3; ++i)
          if (vals[i] >= 0) s.npu_load[i] = vals[i] / 100.0;
      } else {
        // 尝试只取第一个百分数
        int p = -1;
        if (sscanf(line.c_str(), "%*[^0-9]%d", &p) == 1 && p >= 0 && p <= 100)
          s.npu_load[0] = p / 100.0;
      }
    }
  }
  // CPU util from /proc/stat
  {
    std::ifstream f("/proc/stat");
    std::string line;
    int cpu_i = 0;
    uint64_t cur[8][2] = {};
    while (cpu_i < 8 && std::getline(f, line)) {
      if (line.rfind("cpu", 0) != 0) continue;
      // 聚合行是 "cpu ..."(cpu 后是空格),每核行是 "cpu0 ...";只要数字开头的核行
      if (line.size() > 3 && !std::isdigit((unsigned char)line[3])) continue;
      unsigned long long user, nice, sys, idle, iowait, irq, softirq, steal;
      if (sscanf(line.c_str(), "cpu%*d %llu %llu %llu %llu %llu %llu %llu %llu", &user, &nice, &sys,
                 &idle, &iowait, &irq, &softirq, &steal) != 8)
        continue;
      cur[cpu_i][0] = user + nice + sys + irq + softirq + steal;
      cur[cpu_i][1] = cur[cpu_i][0] + idle + iowait;
      cpu_i++;
    }
    if (have_prev_cpu_) {
      for (int i = 0; i < 8; ++i) {
        const uint64_t dt = cur[i][1] - prev_cpu[i][1];
        if (dt > 0) s.cpu_util[i] = (double)(cur[i][0] - prev_cpu[i][0]) / (double)dt;
      }
    }
    memcpy(prev_cpu, cur, sizeof(cur));
    have_prev_cpu_ = true;
  }
  // 温度:取最大的
  s.temp_c = -1;
  if (DIR* d = opendir("/sys/class/thermal")) {
    while (dirent* e = readdir(d)) {
      if (strncmp(e->d_name, "thermal_zone", 12) != 0) continue;
      char path[128];
      snprintf(path, sizeof path, "/sys/class/thermal/%s/temp", e->d_name);
      double t = read_double_file(path);
      if (t > 0) {
        t /= 1000.0;
        if (t > s.temp_c) s.temp_c = t;
      }
    }
    closedir(d);
  }
  s.npu_freq_mhz = read_double_file("/sys/class/devfreq/fdab0000.npu/cur_freq") / 1e6;
  s.ddr_freq_mhz = read_double_file("/sys/class/devfreq/dmc/cur_freq") / 1e6;
  {
    std::ifstream f("/proc/meminfo");
    std::string key;
    long kb;
    while (f >> key >> kb) {
      if (key == "MemAvailable:") {
        s.mem_used_mb = 16000.0 - kb / 1024.0;  // 近似 16G
        break;
      }
      f.ignore(4096, '\n');
    }
  }
}
