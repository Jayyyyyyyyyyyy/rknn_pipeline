#pragma once
// 公共工具:计时、统计(mean / P50 / P95 / P99 / max)、日志(全部走 stderr,
// 这样 stdout 可以留给 --raw-out - 输出原始视频流)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#define LOGI(...) std::fprintf(stderr, __VA_ARGS__)

inline double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Stat {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  size_t n() const { return v.size(); }
  double mean() const {
    if (v.empty()) return 0;
    double s = 0;
    for (double x : v) s += x;
    return s / (double)v.size();
  }
  double pct(double p) const {  // p in [0,100], nearest-rank
    if (v.empty()) return 0;
    std::vector<double> t(v);
    std::sort(t.begin(), t.end());
    size_t i = (size_t)std::ceil(p / 100.0 * (double)t.size());
    if (i > 0) --i;
    if (i >= t.size()) i = t.size() - 1;
    return t[i];
  }
  double max() const {
    double m = 0;
    for (double x : v) m = std::max(m, x);
    return m;
  }
};
