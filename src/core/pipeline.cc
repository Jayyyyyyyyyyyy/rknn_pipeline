#include "pipeline.h"

#include <cmath>
#include <map>

#ifndef LOGI
#define LOGI(...) std::fprintf(stderr, __VA_ARGS__)
#endif

bool Pipeline::load_yaml(const std::string& path, std::string* err) {
  auto root = mini::parse_file(path, err);
  if (!root) return false;
  cfg_.video = root->str("video", cfg_.video);
  // CLI 传了 --out 就不用 yaml 里的空值覆盖
  std::string yout = root->str("out", "");
  if (!yout.empty()) cfg_.out_mp4 = yout;
  // yaml 里 max_frames 只有正数才覆盖(CLI --max-frames 优先;0/缺省 = 跟随 CLI)
  { int mf = root->int_("max_frames", -1); if (mf > 0) cfg_.max_frames = mf; }
  cfg_.warmup_frames = root->int_("warmup", cfg_.warmup_frames);
  cfg_.pace = root->bool_("pace", cfg_.pace);

  if (auto m = root->get("aggregator")) {
    auto mode = m->str("mode", "latest");
    cfg_.agg_mode = (mode == "window") ? Aggregator::WINDOW : Aggregator::LATEST;
    cfg_.join_window_frames = m->int_("join_window_frames", cfg_.join_window_frames);
  }
  if (auto m = root->get("monitor")) {
    cfg_.monitor_period_ms = m->int_("period_ms", cfg_.monitor_period_ms);
    cfg_.monitor_console = m->bool_("console", true);
    if (auto ex = m->get("export")) {
      cfg_.monitor_jsonl = ex->str("jsonl", "");
    }
  }
  if (auto list = root->get("models")) {
    cfg_.models.clear();
    uint32_t id = 0;
    for (auto& item : list->list) {
      ModelConfig c;
      c.id = id++;
      c.name = item->str("name", "model" + std::to_string(c.id));
      c.path = item->str("path", "");
      auto kind = item->str("kind", "det");
      if (kind == "pose") c.kind = ModelKind::Pose;
      else if (kind == "seg" || kind == "segmentation") c.kind = ModelKind::Segmentation;
      else if (kind == "small") c.kind = ModelKind::SmallObject;
      else c.kind = ModelKind::Detection;
      c.priority = item->int_("priority", 0);
      if (auto t = item->get("trigger")) c.every_n = t->int_("every_n", 1);
      if (auto q = item->get("queue")) {
        c.q_depth = q->int_("depth", 4);
        auto drop = q->str("drop", "oldest");
        c.drop_oldest = (drop != "newest" && drop != "new");
      }
      if (auto n = item->get("npu")) {
        c.npu_policy = n->str("policy", "elastic");
        c.reserved_core = n->int_("core", -1);
      }
      c.conf = item->float_("conf", 0.25f);
      c.every_n = item->int_("every_n", c.every_n);
      cfg_.models.push_back(c);
    }
  }
  return true;
}

bool Pipeline::load_model_sessions(std::string* err) {
  for (auto& c : cfg_.models) {
    auto s = std::make_shared<ModelSession>();
    s->cfg = c;
    LOGI("加载模型 %s (%s) priority=%d every_n=%d\n", c.name.c_str(), model_kind_name(c.kind),
         c.priority, c.every_n);
    if (!s->load(err)) {
      if (err) *err = c.name + ": " + *err;
      return false;
    }
    s->det->print_info();
    sessions_.push_back(s);
    mon_.register_model(c.id, c.name, c.kind);
  }
  return !sessions_.empty();
}

bool Pipeline::setup(std::string* err) {
  if (cfg_.models.empty()) {
    if (err) *err = "没有模型配置";
    return false;
  }
  if (!load_model_sessions(err)) return false;

  // decoder
  if (!cfg_.video.empty()) {
    if (!dec_.open(cfg_.video, err)) return false;
  }

  // subscribers
  subs_.clear();
  for (auto& s : sessions_) {
    SubPolicy pol;
    pol.every_n = s->cfg.every_n;
    pol.priority = s->cfg.priority;
    pol.q_depth = s->cfg.q_depth;
    pol.drop_oldest = s->cfg.drop_oldest;
    subs_.push_back(disp_.add(s->cfg.name, s->cfg.id, s->cfg.kind, pol));
  }

  // monitor rings: 每类执行器一个
  ring_rga_ = mon_.make_ring(2048);
  ring_npu_ = mon_.make_ring(2048);
  ring_post_ = mon_.make_ring(2048);
  // 重新构造执行器(它们在构造时没拿到 ring)
  // 简化:直接用成员 ring 指针,构造函数传的是 nullptr —— 改为 setup 时赋值
  rga_.ring_ = ring_rga_;
  npu_.ring_ = ring_npu_;
  post_.ring_ = ring_post_;

  rga_.npu_q_ = &q_npu_;
  rga_.start(subs_, sessions_, q_npu_, cfg_.rga_threads, cfg_.cpu_a76);
  npu_.start(sessions_, q_npu_, q_post_, cfg_.npu_workers, cfg_.cpu_a76);
  post_.start(sessions_, q_post_, agg_, cfg_.post_threads, cfg_.cpu_a76);

  std::vector<std::string> names;
  for (auto& s : sessions_) names.push_back(s->cfg.name);
  double fps = dec_.fps() > 1 ? dec_.fps() : 30.0;
  agg_.configure(cfg_.agg_mode, names, cfg_.join_window_frames, fps);

  mon_.set_period_ms(cfg_.monitor_period_ms);
  mon_.set_npu_workers(cfg_.npu_workers);
  mon_.enable_console(cfg_.monitor_console);
  if (!cfg_.monitor_jsonl.empty()) mon_.enable_jsonl(cfg_.monitor_jsonl);
  return true;
}

void Pipeline::start() {
  running_ = true;
  mon_.enable_sigsegv();
  mon_.start();
  decode_th_ = std::thread([this] { decode_loop(); });
}

int Pipeline::run() {
  if (!running_) start();
  if (decode_th_.joinable()) decode_th_.join();
  mon_.stop();
  return 0;
}

void Pipeline::decode_loop() {
  ThreadPool::pin_cpu(cfg_.cpu_a55[0]);
  long sent = 0;
  std::map<std::string, uint64_t> last_ver;
  JoinedFrame draw;
  bool sink_ready = false, sink_open = false;
  // 实时节流:按视频帧率 pacing,解码不抢跑(模型跟不上才会丢帧)
  const double src_fps = dec_.fps() > 1 ? dec_.fps() : 30.0;
  const std::chrono::nanoseconds frame_dt{(long long)(1e9 / src_fps)};
  auto next_slot = std::chrono::steady_clock::now();
  while (running_.load()) {
    DecodedFrame df;
    if (!dec_.next(df)) break;
    Frame f = Frame::share(std::move(df), &dec_);
    // sink 要在 dispatch 前多拿一份引用(dispatch 会释放解码线程那份)
    Frame keep;
    const bool want_out = !cfg_.out_mp4.empty();
    if (want_out) keep = f;
    disp_.dispatch(f);  // 内部会 release 解码线程那份;subs 各持一份
    if (want_out) {
      if (!sink_ready) {
        sink_ready = true;
        std::string err;
        if (!rga_sink_.setup(keep, &err)) {
          LOGE("[sink] RGA 合成初始化失败: %s\n", err.c_str());
          keep.release();
          running_ = false;
          break;
        }
        sink_open = rga_sink_.open_mp4(cfg_.out_mp4, dec_.fps());
        if (!sink_open) {
          LOGE("[sink] 编码器/输出文件初始化失败,退出\n");
          keep.release();
          running_ = false;
          break;
        }
        LOGI("[sink] overlay 走 RGA 合成 + MPP 硬编\n");
      }
      // latest 模式:只有结果更新才重画
      if (agg_.latest_if_newer(last_ver, draw)) {
        rga_sink_.write(keep, draw);
      }
      keep.release();
    }
    ++sent;
    if (cfg_.max_frames > 0 && sent >= cfg_.max_frames) break;
    if (cfg_.pace) {
      next_slot += frame_dt;
      std::this_thread::sleep_until(next_slot);
    }
  }
  rga_sink_.close();
  disp_.stop_all();
  // 等 NPU / Post 把剩余 job 做完(最多 5s),否则短跑会丢尾巴
  auto t0 = now_ns();
  while ((q_npu_.size() || q_post_.size()) && now_ns() - t0 < 5000000000LL)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  rga_.stop();
  npu_.stop();
  post_.stop();
  running_ = false;
  LOGI("[summary] frames=%ld npu_q=%zu post_q=%zu\n", sent, q_npu_.size(), q_post_.size());
}

void Pipeline::stop() {
  running_ = false;
  disp_.stop_all();
  rga_.stop();
  npu_.stop();
  post_.stop();
  mon_.stop();
  if (decode_th_.joinable()) decode_th_.join();
}
