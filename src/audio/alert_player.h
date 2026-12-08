#pragma once
// 导航提示音播放器:导航事件 -> 预生成的短 WAV,后台线程串行 fork/exec aplay。
// 为什么走 aplay 子进程:板上没装 alsa 开发头文件;提示音事件低频,进程启动
// 开销(~30-80ms)可接受,且不阻塞解码线程。
// WAV 由 tools/gen_alert_tones.py 生成到 assets/alerts/(可自行替换调音色)。
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

#include "../utils/logging.h"

enum class AlertKind { None = 0, Stop, VeerLeft, VeerRight, Lost, SensorWarn };

class AlertPlayer {
 public:
  ~AlertPlayer() { close(); }

  // dir: WAV 目录;dev: ALSA 设备(如 plughw:CARD=rockchipes8388,DEV=0)。
  // 任一文件缺失返回 false(不启动线程),调用方降级为无声,不影响管线。
  bool open(const std::string& dir, const std::string& dev, std::string* err) {
    const char* names[kKinds + 1] = {"", "stop.wav", "veer_left.wav",
                                     "veer_right.wav", "lost.wav", "sensor_warn.wav"};
    for (int i = 1; i <= kKinds; ++i) {
      paths_[i] = dir + "/" + names[i];
      if (access(paths_[i].c_str(), R_OK) != 0) {
        if (err) *err = "提示音缺失: " + paths_[i];
        return false;
      }
    }
    dev_ = dev.empty() ? "plughw:CARD=rockchipes8388,DEV=0" : dev;
    run_ = true;
    th_ = std::thread([this] { loop(); });
    return true;
  }

  // 非阻塞投递;STOP 优先级最高(清空积压),其余积压满时丢最旧
  void play(AlertKind k) {
    if (!run_ || k == AlertKind::None) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (k == AlertKind::Stop) q_.clear();
      else if (q_.size() >= 3) q_.pop_front();
      q_.push_back(k);
    }
    cv_.notify_one();
  }

  void close() {
    if (!run_.exchange(false)) return;
    cv_.notify_all();
    if (th_.joinable()) th_.join();
  }

 private:
  static constexpr int kKinds = 5;

  void loop() {
    for (;;) {
      AlertKind k = AlertKind::None;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !run_ || !q_.empty(); });
        if (!run_ && q_.empty()) return;
        k = q_.front();
        q_.pop_front();
      }
      play_blocking(k);
    }
  }

  void play_blocking(AlertKind k) {
    LOGI("[audio] %s\n", names()[(int)k]);
    const pid_t pid = fork();
    if (pid == 0) {
      const char* argv[] = {"aplay", "-q", "-D", dev_.c_str(), paths_[(int)k].c_str(), nullptr};
      execvp(argv[0], const_cast<char**>(argv));
      _exit(127);
    }
    if (pid < 0) return;
    int st = 0;
    waitpid(pid, &st, 0);
    if ((!WIFEXITED(st) || WEXITSTATUS(st) != 0) && !warned_.exchange(true))
      LOGE("[audio] aplay 失败(设备 %s),请检查耳机口;后续不再提示\n", dev_.c_str());
  }

  static const char* const* names() {
    static const char* const n[kKinds + 1] = {"", "stop", "veer_left", "veer_right", "lost",
                                              "sensor_warn"};
    return n;
  }

  std::string dev_, paths_[kKinds + 1];
  std::thread th_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<AlertKind> q_;
  std::atomic<bool> run_{false};
  std::atomic<bool> warned_{false};
};
