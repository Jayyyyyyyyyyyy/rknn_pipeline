#include "pipeline.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <map>

#include "../aggregator/depth_agg.h"

#ifndef LOGI
#define LOGI(...) std::fprintf(stderr, __VA_ARGS__)
#endif

// yaml 顶层并入配置:同名字段只有"CLI 未显式指定"时才被 yaml 覆盖。
// max_frames/warmup 以 -1 表示"CLI 未指定",setup() 归一化为 0。
// (修复 max_frames/warmup/console/jsonl 曾被 yaml 无条件覆盖的残留 ——
//  与 v2.0.0 修过的"yaml 覆盖 CLI"同类坑)
void PipelineConfig::merge_yaml_defaults(const mini::Node* root) {
  if (!root) return;
  std::string yout = root->str("out", "");
  if (!yout.empty() && !out_from_cli) out_mp4 = yout;
  std::string yv = root->str("video", "");
  if (!yv.empty() && !video_from_cli) video = yv;
  std::string yrtsp = root->str("rtsp", "");
  if (!yrtsp.empty() && !rtsp_from_cli) rtsp_url = yrtsp;
  std::string yr = root->str("raw_out", "");
  if (!yr.empty() && !raw_out_from_cli) raw_out = yr;
  int mf = root->int_("max_frames", -1);
  if (mf > 0 && max_frames < 0) max_frames = mf;
  int wf = root->int_("warmup", -1);
  if (wf >= 0 && warmup_frames < 0) warmup_frames = wf;
  pace = root->bool_("pace", pace);
  const int oen = root->int_("out_every_n", 1);
  if (oen > 0) out_every_n = oen;  // 输出隔帧:每 N 帧投 1 帧给 sink(输出 fps = 源 fps/N)
  if (auto m = root->get("monitor")) {
    monitor_period_ms = m->int_("period_ms", monitor_period_ms);
    if (!monitor_console_from_cli) monitor_console = m->bool_("console", monitor_console);
    if (auto ex = m->get("export"); ex && !monitor_jsonl_from_cli)
      monitor_jsonl = ex->str("jsonl", "");
  }
}

bool Pipeline::load_yaml(const std::string& path, std::string* err) {
  auto root = mini::parse_file(path, err);
  if (!root) return false;
  cfg_.merge_yaml_defaults(root.get());

  if (auto m = root->get("aggregator")) {
    auto mode = m->str("mode", "latest");
    cfg_.agg_mode = (mode == "window") ? Aggregator::WINDOW : Aggregator::LATEST;
    cfg_.join_window_frames = m->int_("join_window_frames", cfg_.join_window_frames);
  }
  if (auto m = root->get("label")) {
    cfg_.label_enable = m->bool_("enable", cfg_.label_enable);
    cfg_.label_size = m->int_("size", cfg_.label_size);
    cfg_.label_size_small = m->int_("size_small", cfg_.label_size_small);
    cfg_.label_alpha = m->int_("alpha", cfg_.label_alpha);
  }
  if (auto m = root->get("audio")) {
    cfg_.audio_enable = m->bool_("enable", cfg_.audio_enable);
    cfg_.audio_device = m->str("device", cfg_.audio_device);
    cfg_.audio_dir = m->str("dir", cfg_.audio_dir);
  }
  if (auto m = root->get("track")) {
    cfg_.track_enable = m->bool_("enable", cfg_.track_enable);
    cfg_.track.high = m->float_("high", cfg_.track.high);
    cfg_.track.low = m->float_("low", cfg_.track.low);
    cfg_.track.new_track = m->float_("new", cfg_.track.new_track);
    cfg_.track.confirm_score = m->float_("confirm", cfg_.track.confirm_score);
    cfg_.track.match1 = m->float_("match", cfg_.track.match1);
    cfg_.track.match_unconf = m->float_("match_unconf", cfg_.track.match_unconf);
    cfg_.track.match2 = m->float_("match2", cfg_.track.match2);
    cfg_.track.fps = m->float_("fps", cfg_.track.fps);
    cfg_.track.max_lost_s = m->float_("max_lost_s", cfg_.track.max_lost_s);
    cfg_.track.min_area = m->float_("min_area", cfg_.track.min_area);
    cfg_.track.class_gate = m->bool_("class_gate", cfg_.track.class_gate);
  }
  if (auto m = root->get("nav")) {
    cfg_.nav.enable = m->bool_("enable", cfg_.nav.enable);
    cfg_.nav.model = m->str("model", cfg_.nav.model);
    cfg_.nav.path_class = m->int_("path_class", cfg_.nav.path_class);
    if (auto r = m->get("rows")) {
      cfg_.nav.row_top = r->float_("top", cfg_.nav.row_top);
      cfg_.nav.row_bottom = r->float_("bottom", cfg_.nav.row_bottom);
    }
    if (auto c = m->get("corridor_check")) {
      cfg_.nav.check_rows = c->int_("rows", cfg_.nav.check_rows);
      cfg_.nav.check_min = c->int_("min", cfg_.nav.check_min);
    }
    if (auto o = m->get("offset")) {
      cfg_.nav.deadband = o->float_("deadband", cfg_.nav.deadband);
      cfg_.nav.left_deadband = o->float_("left_deadband", cfg_.nav.left_deadband);
      cfg_.nav.strong = o->float_("strong", cfg_.nav.strong);
      cfg_.nav.veer_exit_ratio = o->float_("exit_ratio", cfg_.nav.veer_exit_ratio);
    }
    if (auto t = m->get("temporal")) {
      cfg_.nav.evidence_obs = t->int_("evidence_obs", cfg_.nav.evidence_obs);
      cfg_.nav.median_window = t->int_("median_window", cfg_.nav.median_window);
      cfg_.nav.trust_hold_ms = t->int_("trust_hold_ms", cfg_.nav.trust_hold_ms);
      cfg_.nav.obs_jump_max = t->float_("jump_max", cfg_.nav.obs_jump_max);
      cfg_.nav.obs_drop_ratio = t->float_("drop_ratio", cfg_.nav.obs_drop_ratio);
      cfg_.nav.prompt_blocked_obs =
          t->int_("prompt_blocked_obs", cfg_.nav.prompt_blocked_obs);
      cfg_.nav.prompt_slow_obs = t->int_("prompt_slow_obs", cfg_.nav.prompt_slow_obs);
    }
    if (auto h = m->get("hysteresis")) {
      cfg_.nav.stop_enter_ms = h->int_("stop_enter_ms", cfg_.nav.stop_enter_ms);
      cfg_.nav.stop_exit_ms = h->int_("stop_exit_ms", cfg_.nav.stop_exit_ms);
      cfg_.nav.stop_hold_ms = h->int_("stop_hold_ms", cfg_.nav.stop_hold_ms);
    }
    if (auto l = m->get("line")) {
      cfg_.nav.line.anchor_cx = l->float_("anchor_cx", cfg_.nav.line.anchor_cx);
      cfg_.nav.line.anchor_radius = l->float_("anchor_radius", cfg_.nav.line.anchor_radius);
      cfg_.nav.line.max_angle_deg = l->float_("max_angle_deg", cfg_.nav.line.max_angle_deg);
      cfg_.nav.line.band_half = l->float_("band_half", cfg_.nav.line.band_half);
      cfg_.nav.line.stride_rows = l->int_("stride_rows", cfg_.nav.line.stride_rows);
      cfg_.nav.line.min_reach_y = l->float_("min_reach_y", cfg_.nav.line.min_reach_y);
      cfg_.nav.line.ema_alpha = l->float_("ema_alpha", cfg_.nav.line.ema_alpha);
      cfg_.nav.line.fail_tol = l->float_("fail_tol", cfg_.nav.line.fail_tol);
      cfg_.nav.line.max_fail_run = l->int_("max_fail_run", cfg_.nav.line.max_fail_run);
      cfg_.nav.line.min_anchor_width =
          l->float_("min_anchor_width", cfg_.nav.line.min_anchor_width);
      cfg_.nav.line.min_overlap_frac =
          l->float_("min_overlap_frac", cfg_.nav.line.min_overlap_frac);
      cfg_.nav.line.min_region_frac =
          l->float_("min_region_frac", cfg_.nav.line.min_region_frac);
      cfg_.nav.line.angle_min_offset =
          l->float_("angle_min_offset", cfg_.nav.line.angle_min_offset);
    }
    if (auto a = m->get("announce")) {
      cfg_.nav.event_min_interval_ms = a->int_("min_interval_ms", cfg_.nav.event_min_interval_ms);
      cfg_.nav.stop_repeat_ms = a->int_("stop_repeat_ms", cfg_.nav.stop_repeat_ms);
      cfg_.nav.straight_repeat_ms = a->int_("straight_repeat_ms", cfg_.nav.straight_repeat_ms);
    }
    cfg_.nav.stop_dist_m = m->float_("stop_dist_m", cfg_.nav.stop_dist_m);
    cfg_.nav.stop_block = m->float_("stop_block", cfg_.nav.stop_block);
    cfg_.nav.obstacle_side_thresh =
        m->float_("obstacle_side_thresh", cfg_.nav.obstacle_side_thresh);
    cfg_.nav.max_result_age_ms = m->int_("max_result_age_ms", cfg_.nav.max_result_age_ms);
    cfg_.nav.seg_min_margin = m->float_("seg_min_margin", cfg_.nav.seg_min_margin);
    cfg_.nav.depth_sync_max_ms =
        m->int_("depth_sync_max_ms", cfg_.nav.depth_sync_max_ms);
    cfg_.nav.det_max_age_ms = m->int_("det_max_age_ms", cfg_.nav.det_max_age_ms);
    cfg_.nav.det_pair_wait_ms = m->int_("det_pair_wait_ms", cfg_.nav.det_pair_wait_ms);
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
      else if (kind == "depth") c.kind = ModelKind::Depth;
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
      c.nms = item->int_("nms", c.nms);
      c.iou = item->float_("iou", c.iou);
      c.topk = item->int_("topk", c.topk);
      c.every_n = item->int_("every_n", c.every_n);
      if (auto cl = item->get("classes"))
        for (auto& n : cl->list) c.classes.push_back(n->scalar);
      cfg_.models.push_back(c);
    }
  }
  return true;
}

bool Pipeline::load_model_sessions(std::string* err) {
  // NPU 3 核静态分配:先占显式 reserved 核,再把剩余核按配置顺序分给 elastic
  // 模型(每模型独占一核)。独占后 det/seg/depth 推理不再互相抢核排队,
  // det p95 从 ~60ms 降到 ~32ms;模型数 >3 时多余模型回退 AUTO。
  int used_cores = 0;
  for (auto& c : cfg_.models)
    if (c.reserved_core >= 0 && c.reserved_core < 3)
      used_cores |= 1 << c.reserved_core;
  int next_free = 0;
  for (auto& c : cfg_.models) {
    ModelConfig mc = c;
    if (mc.reserved_core < 0 || mc.reserved_core >= 3) {
      while (next_free < 3 && (used_cores & (1 << next_free))) ++next_free;
      if (next_free < 3) {
        mc.reserved_core = next_free;
        used_cores |= 1 << next_free;
        ++next_free;
      }
    }
    auto s = std::make_shared<ModelSession>();
    s->cfg = mc;
    LOGI("加载模型 %s (%s) priority=%d every_n=%d npu_core=%d\n", mc.name.c_str(),
         model_kind_name(mc.kind), mc.priority, mc.every_n, mc.reserved_core);
    if (!s->load(err)) {
      if (err) *err = mc.name + ": " + *err;
      return false;
    }
    s->det->print_info();
    sessions_.push_back(s);
    mon_.register_model(c.id, c.name, c.kind);
  }
  return !sessions_.empty();
}

bool Pipeline::setup(std::string* err) {
  if (cfg_.max_frames < 0) cfg_.max_frames = 0;      // CLI/yaml 都未指定
  if (cfg_.warmup_frames < 0) cfg_.warmup_frames = 0;
  if (cfg_.models.empty()) {
    if (err) *err = "没有模型配置";
    return false;
  }
  if (!load_model_sessions(err)) return false;

  if (cfg_.nav.enable) {
    bool found = false;
    for (auto& m : cfg_.models) {
      if (m.kind != ModelKind::Segmentation) continue;
      if (!cfg_.nav.model.empty() && m.name != cfg_.nav.model) continue;
      cfg_.nav.model = m.name;
      found = true;
      break;
    }
    if (!found) {
      if (err)
        *err = "nav: 没有可用的 seg 模型(" +
               std::string(cfg_.nav.model.empty() ? "任意" : cfg_.nav.model) + ")";
      return false;
    }
    if (!nav_.setup(cfg_.nav, err)) return false;
    // 光流已降级为纯诊断(RKNN_FLOW_DEBUG 开启才跑):不参与 nav 决策,
    // 逐帧 [flw] 日志按 seq 与 [nvs]/[nvl] 离线对齐,用于头动误报归因
    flow_diag_ = std::getenv("RKNN_FLOW_DEBUG") != nullptr;
    if (flow_diag_) {
      FlowParams fp;
      flow_.configure(fp);
      LOGI("[nav] 光流诊断开启: scale=%d levels=%d(逐帧 [flw] 日志,不参与决策)\n", fp.scale,
           fp.levels);
    } else {
      flow_.reset();
    }
    LOGI("[nav] 开启: model=%s path_class=%d rows=%.2f~%.2f deadband=%.3f left_deadband=%.3f strong=%.3f\n",
         cfg_.nav.model.c_str(), cfg_.nav.path_class, cfg_.nav.row_top, cfg_.nav.row_bottom,
         cfg_.nav.deadband, cfg_.nav.left_deadband, cfg_.nav.strong);
  }

  // 导航提示音:事件驱动,文件缺失/aplay 失败只降级为无声,不影响管线
  if (cfg_.audio_enable) {
    std::string aerr;
    if (alert_.open(cfg_.audio_dir, cfg_.audio_device, &aerr))
      LOGI("[audio] 提示音就绪: %s (设备 %s)\n", cfg_.audio_dir.c_str(),
           cfg_.audio_device.c_str());
    else
      LOGE("[audio] 提示音未启用: %s\n", aerr.c_str());
  }

  // 解帧源:/dev/video* = UVC 摄像头(MJPG 采集 + MPP 硬解),否则 MP4 文件。
  // by-id 是符号链接(/dev/v4l/by-id/...-video-index0 -> /dev/video0),
  // 必须先 realpath 再判断,否则会被当成 MP4 送进 avformat,报"无法打开视频"
  if (!cfg_.video.empty()) {
    char real_dev[PATH_MAX] = {0};
    const std::string src_path =
        realpath(cfg_.video.c_str(), real_dev) ? std::string(real_dev) : cfg_.video;
    auto starts = [](const std::string& s, const char* pre) { return s.rfind(pre, 0) == 0; };
    if (starts(src_path, "/dev/video") && !starts(src_path, "/dev/video-dec") &&
        !starts(src_path, "/dev/video-enc")) {
      auto uvc = std::make_unique<UvcMjpegDecoder>();
      const int w = cfg_.cam_w > 0 ? cfg_.cam_w : 1920;
      const int h = cfg_.cam_h > 0 ? cfg_.cam_h : 1080;
      const int fps = cfg_.cam_fps > 0 ? cfg_.cam_fps : 30;
      if (!cfg_.raw_out.empty()) uvc->set_raw_out(cfg_.raw_out);
      if (!uvc->open(cfg_.video, w, h, fps, err)) return false;
      uvc->set_stop_flag(cfg_.ext_stop);
      src_ = std::move(uvc);
      LOGI("[pipeline] 输入源: UVC 摄像头 %s\n", cfg_.video.c_str());
    } else {
      if (starts(src_path, "/dev/")) {
        if (err) *err = "设备不是视频节点(未插入摄像头?): " + cfg_.video;
        return false;
      }
      auto mp4 = std::make_unique<Mp4MppDecoder>();
      if (!mp4->open(cfg_.video, err)) return false;
      src_ = std::move(mp4);
      LOGI("[pipeline] 输入源: MP4 文件 %s\n", cfg_.video.c_str());
      if (!cfg_.raw_out.empty())
        LOGI("[pipeline] --raw-out 仅对 UVC 源生效(MP4 源文件本身即原视频)\n");
    }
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

  // monitor rings 由各执行器 start() 为每个 worker 各建一条(确实单生产者)

  q_npu_.clear();
  std::map<uint32_t, BoundedQueue<sched::NpuJob>*> npu_qs;
  for (auto& s : sessions_) {
    auto q = std::make_unique<BoundedQueue<sched::NpuJob>>(
        2, BoundedQueue<sched::NpuJob>::DROP_OLDEST);
    npu_qs[s->cfg.id] = q.get();
    q_npu_.push_back(std::move(q));
  }
  rga_.start(subs_, sessions_, npu_qs, cfg_.rga_threads, cfg_.cpu_a55);
  npu_.start(sessions_, std::move(npu_qs), q_post_, cfg_.npu_workers, cfg_.cpu_a76);
  post_.start(sessions_, q_post_, agg_, cfg_.track_enable ? &q_track_ : nullptr,
              cfg_.post_threads, cfg_.cpu_a76);
  if (cfg_.track_enable) {
    LOGI("[track] ByteTrack 开启: high=%.2f low=%.2f new=%.2f match=%.2f max_lost=%.1fs\n",
         cfg_.track.high, cfg_.track.low, cfg_.track.new_track, cfg_.track.match1,
         cfg_.track.max_lost_s);
  }

  std::vector<std::string> names;
  for (auto& s : sessions_) names.push_back(s->cfg.name);
  double fps = src_ && src_->fps() > 1 ? src_->fps() : 30.0;
  agg_.configure(cfg_.agg_mode, names, cfg_.join_window_frames, fps);

  mon_.set_period_ms(cfg_.monitor_period_ms);
  mon_.set_npu_workers(cfg_.npu_workers);
  mon_.enable_console(cfg_.monitor_console);
  if (!cfg_.monitor_jsonl.empty()) mon_.enable_jsonl(cfg_.monitor_jsonl);
  return true;
}

void Pipeline::start() {
  rga_sink_.enable_labels(cfg_.label_enable, cfg_.label_size, cfg_.label_size_small,
                          cfg_.label_alpha);
  running_ = true;
  mon_.enable_sigsegv();
  mon_.start();
  decode_th_ = std::thread([this] { decode_loop(); });
  // track 线程必须在 running_=true 之后创建:track_loop 入口 while(running_)
  // 若在 setup() 里抢先启动并先执行检查,循环直接退出,消费者永久消失
  // (q_track_ 满仓、聚合器饿死 —— 间歇性复现过的竞态)
  if (cfg_.track_enable)
    track_th_ = std::thread([this] { track_loop(); });
  // 输出链路(overlay + RGA 合成 + MPP 编码)单独一个线程,解码线程不再被编码拖住
  if (!cfg_.out_mp4.empty() || !cfg_.rtsp_url.empty())
    sink_th_ = std::thread([this] { sink_loop(); });
  // 光流诊断线程(仅 RKNN_FLOW_DEBUG):与 dispatch / RGA / NPU 并行,结果只打日志
  if (flow_diag_)
    flow_th_ = std::thread([this] { flow_loop(); });
}

int Pipeline::run() {
  if (!running_) start();
  if (decode_th_.joinable()) decode_th_.join();
  mon_.stop();
  return 0;
}

// 聚合阶段深度标注:用 depth 结果的深度图给每个检测框填 dist(米)。
// depth 推理慢(every_n 触发),按"采集时间差"判过期而不是帧号差 ——
// 丢帧/变速时帧号差不可比。深度图与检测框来自不同帧,双向都要卡:
// 太旧(画面已转走)或太新(深度跑在检测之前)都不可信,直接放弃测距。
static void clear_det_dists(JoinedFrame& draw) {
  for (auto& kv : draw.by_model) {
    Result& r = kv.second;
    if (!r.ok || r.kind == ModelKind::Depth || r.kind == ModelKind::Segmentation) continue;
    for (auto& d : r.data.dets) d.dist = -1.f;
  }
}

static void annotate_depth(JoinedFrame& draw, int64_t max_ns, int64_t now_ns, bool recompute) {
  const Result* dep = nullptr;
  for (auto& kv : draw.by_model)
    if (kv.second.kind == ModelKind::Depth && kv.second.ok && !kv.second.data.depth.empty()) {
      dep = &kv.second;
      break;
    }
  const bool dep_fresh =
      dep && depth_pair_fresh(dep->t_capture_ns, dep->t_capture_ns, now_ns, max_ns);
  if (!dep_fresh) {
    // 深度缺失/过期:清空所有旧距离,禁止旧值跨帧残留(即使没有新模型结果)
    clear_det_dists(draw);
    return;
  }
  if (!recompute) return;  // 无新结果且深度仍新鲜:沿用上次已标注距离
  clear_det_dists(draw);
  const DepthView dv{dep->data.depth.data(), dep->data.depth_w, dep->data.depth_h, dep->data.lb};
  for (auto& kv : draw.by_model) {
    Result& r = kv.second;
    if (&r == dep || !r.ok) continue;
    if (!depth_pair_fresh(r.t_capture_ns, dep->t_capture_ns, now_ns, max_ns)) continue;
    for (auto& d : r.data.dets) d.dist = box_depth_meters(dv, d.x1, d.y1, d.x2, d.y2);
  }
}

void Pipeline::decode_loop() {
  ThreadPool::pin_cpu(cfg_.cpu_a55[0]);
  long sent = 0;
  std::map<std::string, uint64_t> last_ver;
  std::map<std::string, long> sent_seg_seq;  // 已交给 sink 的 seg 帧号(调色板增量重画)
  JoinedFrame draw;
  bool sink_ready = false, sink_open = false;
  // 实时节流:按视频帧率 pacing,解码不抢跑(模型跟不上才会丢帧)
  const double src_fps = src_ && src_->fps() > 1 ? src_->fps() : 30.0;
  const std::chrono::nanoseconds frame_dt{(long long)(1e9 / src_fps)};
  auto next_slot = std::chrono::steady_clock::now();
  // 深度测距的时间窗:可配(默认 700ms,覆盖 depth p95~510ms),过期/错配即未知
  const int64_t depth_sync_ns = (int64_t)std::max(1, cfg_.nav.depth_sync_max_ms) * 1000000LL;
  while (running_.load()) {
    if (cfg_.ext_stop && *cfg_.ext_stop != 0) {
      LOGI("[pipeline] 收到停止信号,收尾...\n");
      break;
    }
    DecodedFrame df;
    if (!src_->next(df)) break;
    Frame f = Frame::share(std::move(df), src_.get());
    // 光流诊断:推帧给独立线程(仅 RKNN_FLOW_DEBUG),nav 不消费其结果
    if (flow_diag_ && f.raw().ptr) {
      FlowJob fj;
      fj.frame = f;  // +1 引用,光流线程算完自己释放
      fj.seq = f.seq();
      q_flow_.push(std::move(fj));
    }
    // sink 要在 dispatch 前多拿一份引用(dispatch 会释放解码线程那份)
    Frame keep;
    // 输出隔帧:只在与 out_every_n 对齐的帧投 sink。sent 与 dispatcher 的 seq_counter
    // 同步推进(都从 0 起),对齐 seg 的 every_n = 只编码分割帧;nav/跟踪仍逐帧跑
    const bool out_frame = cfg_.out_every_n <= 1 || (sent % cfg_.out_every_n) == 0;
    const bool want_out =
        out_frame && (!cfg_.out_mp4.empty() || !cfg_.rtsp_url.empty());
    if (want_out) keep = f;
    disp_.dispatch(f);  // 内部会 release 解码线程那份;subs 各持一份
    // 聚合快照:出图或 nav 任一开启都需要
    bool changed = false;
    if (want_out || cfg_.nav.enable) changed = agg_.latest_if_newer(last_ver, draw);
    // 深度距离每帧检查过期(旧距离不得残留);只有 changed 帧才重算框内深度
    if (want_out || cfg_.nav.enable)
      annotate_depth(draw, depth_sync_ns, now_ns(), changed);
    if (cfg_.nav.enable) {
      NavEvent ev;
      if (nav_.update(draw, src_->width(), src_->height(), now_ns() / 1000, &ev, changed)) {
        if (ev.dist_m >= 0.f)
          LOGI("[nav] %s (state=%s side=%s offset=%+.3f urg=%s reason=%s dist=%.1fm frame=%lld)\n",
               nav_event_text(ev), nav_state_name(ev.state), nav_side_name(ev.side),
               ev.offset_norm, nav_urgency_name(ev.urgency), nav_prompt_reason_name(ev.reason),
               ev.dist_m, (long long)ev.frame_seq);
        else
          LOGI("[nav] %s (state=%s side=%s offset=%+.3f urg=%s reason=%s frame=%lld)\n",
               nav_event_text(ev), nav_state_name(ev.state), nav_side_name(ev.side),
               ev.offset_norm, nav_urgency_name(ev.urgency), nav_prompt_reason_name(ev.reason),
               (long long)ev.frame_seq);
        if (ev.state == NavState::Stop) {
          const NavPerception& np = nav_.perception();
          for (int i = 0; i < np.obstacle_count; ++i) {
            const NavObstacle& o = np.obstacles[i];
            LOGI("[nav]   stop-obs[%d] dist=%.1fm side=%s block=%.2f cx=%.3f cls=%d\n", i,
                 o.dist_m, nav_side_name(o.side), o.block_ratio, o.cx_norm, o.cls);
          }
        }
        switch (ev.state) {
          case NavState::Stop: alert_.play(AlertKind::Stop); break;
          case NavState::VeerLeft: alert_.play(AlertKind::VeerLeft); break;
          case NavState::VeerRight: alert_.play(AlertKind::VeerRight); break;
          case NavState::CorridorLost: alert_.play(AlertKind::Lost); break;
          case NavState::SensorWarn: alert_.play(AlertKind::SensorWarn); break;
          default: break;  // Straight 不提示
        }
      }
    }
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
        // mp4 输出与 RTSP 推流可同时开;编码器共享,谁初始化成功算谁
        // 输出 fps = 源 fps / out_every_n(隔帧投递,时长与源保持一致)
        const double out_fps =
            src_->fps() > 1 ? src_->fps() / std::max(1, cfg_.out_every_n) : 30.0;
        bool ok_any = false;
        if (!cfg_.out_mp4.empty())
          ok_any = rga_sink_.open_mp4(cfg_.out_mp4, out_fps) || ok_any;
        if (!cfg_.rtsp_url.empty())
          ok_any = rga_sink_.open_rtsp(cfg_.rtsp_url, out_fps) || ok_any;
        if (!ok_any) {
          LOGE("[sink] 编码器/输出初始化失败,退出\n");
          keep.release();
          running_ = false;
          break;
        }
        LOGI("[sink] overlay 走 RGA 合成 + MPP 硬编(sink 独立线程)\n");
      }
      // 逐帧编码:输出视频与源等长;结果更新时才重画 overlay(没更新沿用上一帧)
      std::string nav_text;
      std::string nav_info;
      NavIndicator ind;
      if (cfg_.nav.enable) {
        const NavState st = nav_.display_state();
        nav_text = rga_sink_.supports_cjk() ? nav_banner_text_zh(st) : nav_banner_text(st);
        ind.show = st == NavState::Straight || st == NavState::VeerLeft ||
                   st == NavState::VeerRight || st == NavState::Stop;
        ind.state = st;
        const NavPerception& np = nav_.perception();
        ind.offset = np.offset_norm;  // EMA 目标派生偏移(判定与显示同源)
        ind.deadband = cfg_.nav.deadband_for(np.offset_norm);
        ind.strong = cfg_.nav.strong;
        ind.point_valid = np.point_valid;
        ind.point_x = np.point_x;
        ind.point_y = np.point_y;
        ind.row_lo = np.row_lo;
        ind.row_hi = np.row_hi;
        ind.line_ok = np.line_ok;
        ind.anchor_x = cfg_.nav.line.anchor_cx;
        ind.anchor_y = 1.0f;
        ind.anchor_radius = cfg_.nav.line.anchor_radius;
        ind.band_half = cfg_.nav.line.band_half;

        // 左上角信息条:触发条件 + 触发数值 + 帧号(标定/联调时逐帧可查)
        char l0[160], l1[48];
        const float off = np.offset_norm;  // EMA 目标派生偏移(与决策同源)
        if (st == NavState::Stop) {
          // 决策侧 STOP 障碍选择(与 decision.h is_blocking 同判据):近距且
          // 正前方或占道比 >= stop_block;显示它就是本次 STOP 的触发数值
          const NavObstacle* b = nullptr;
          for (int i = 0; i < np.obstacle_count; ++i) {
            const NavObstacle& o = np.obstacles[i];
            const bool wide = cfg_.nav.stop_block > 0.f && o.block_ratio >= cfg_.nav.stop_block;
            if (o.dist_m < 0.f) {
              if (!wide) continue;
            } else {
              if (o.dist_m > cfg_.nav.stop_dist_m) continue;
              if (o.side != NavSide::Center && !wide) continue;
            }
            if (!b || (o.dist_m >= 0.f && o.dist_m < b->dist_m)) b = &o;
          }
          if (b) {
            snprintf(l0, sizeof l0, "停止 dist=%s blk=%.2f cx=%.2f cls=%d",
                     b->dist_m >= 0.f ? std::to_string(b->dist_m).c_str() : "unknown",
                     b->block_ratio, b->cx_norm, b->cls);
          } else if (np.prompt_reason == PromptReason::Shallow) {
            snprintf(l0, sizeof l0, "停止(区域过浅方向不明)");
          } else if (np.prompt_reason == PromptReason::Truncated) {
            snprintf(l0, sizeof l0, "停止(廊道截断方向不明)");
          } else if (np.prompt_reason == PromptReason::Blocked) {
            snprintf(l0, sizeof l0, "停止(廊道被障碍截断)");
          } else {
            snprintf(l0, sizeof l0, "停止(深度宽限窗内)");  // hold 窗:障碍读数暂缺
          }
        } else if (st == NavState::CorridorLost) {
          snprintf(l0, sizeof l0, "无盲道/区域不足，请停止");
        } else if (st == NavState::SensorWarn) {
          if (np.fault == NavFaultReason::LowMargin || !np.margin_ok)
            snprintf(l0, sizeof l0, "感知异常/低置信 margin=%.0f cells=%d",
                     np.seg_margin_mean, np.seg_margin_cells);
          else if (np.fault == NavFaultReason::Outlier)
            snprintf(l0, sizeof l0, "感知异常/观测跳变持续");
          else if (np.fault == NavFaultReason::SegStale || !np.fresh_ok)
            snprintf(l0, sizeof l0, "感知异常/seg过期 age=%dms", np.seg_age_ms);
          else if (np.fault == NavFaultReason::DetStale || !np.det_ok)
            snprintf(l0, sizeof l0, "感知异常/det结果过期");
          else
            snprintf(l0, sizeof l0, "感知异常/结果不可用");
        } else if (st == NavState::Straight) {
          snprintf(l0, sizeof l0, "直行 |off|=%.3f < db %.3f", std::fabs(off),
                   cfg_.nav.deadband_for(off));
        } else if (np.prompt_reason == PromptReason::Blocked ||
                   np.prompt_reason == PromptReason::Truncated) {
          // 强制偏移路径:廊道截断(撞 det 障碍或离开锁定区域),绕过死区
          snprintf(l0, sizeof l0, "%s%s ang=%.1f off=%+.3f",
                   st == NavState::VeerLeft ? "偏左(截断" : "偏右(截断",
                   np.prompt_reason == PromptReason::Blocked ? "/撞障碍)" : ")", np.angle_deg,
                   off);
        } else if (np.prompt_reason == PromptReason::Shallow) {
          snprintf(l0, sizeof l0, "%s(区域过浅) off=%+.3f",
                   st == NavState::VeerLeft ? "偏左" : "偏右", off);
        } else if (np.prompt_reason == PromptReason::Angle) {
          snprintf(l0, sizeof l0, "%s ang=%.1f>%.0f off=%+.3f",
                   st == NavState::VeerLeft ? "偏左(超角" : "偏右(超角",
                   std::fabs(np.angle_deg), cfg_.nav.line.max_angle_deg, off);
        } else {
          // 普通判定路径。注意施密特滞回:状态已处于偏移时,offset 在
          // [exit_ratio*db, db) 区间仍保持偏移——此时写"保持",不写 >= db
          const float db = cfg_.nav.deadband_for(off);
          if (std::fabs(off) < db)
            snprintf(l0, sizeof l0, "%s off=%+.3f 保持(退出<%.3f)",
                     st == NavState::VeerLeft ? "偏左" : "偏右", off,
                     db * cfg_.nav.veer_exit_ratio);
          else
            snprintf(l0, sizeof l0, "%s off=%+.3f >= db %.3f",
                     st == NavState::VeerLeft ? "偏左" : "偏右", off, db);
        }
        if (np.coasting) {
          const size_t used = std::strlen(l0);
          if (used + 16 < sizeof l0)
            snprintf(l0 + used, sizeof l0 - used, " [容错:%s]",
                     nav_fault_reason_name(np.fault));
        }
        snprintf(l1, sizeof l1, "f=%ld", (long)keep.seq());
        nav_info = std::string(l0) + "\n" + l1;
      }
      // seg 调色板:nav 开启时只跟随「导航接受的 seg 帧」,坏帧/coasting 冻结上一接受画布;
      // nav 关闭时保持按最新 seg 帧刷新
      bool seg_new = false;
      const long acc_seq = cfg_.nav.enable ? nav_.accepted_seg_seq() : -1;
      for (auto& kv : draw.by_model) {
        if (kv.second.kind != ModelKind::Segmentation) continue;
        auto it = sent_seg_seq.find(kv.first);
        if (cfg_.nav.enable) {
          if (acc_seq >= 0 && kv.second.frame_seq == acc_seq &&
              (it == sent_seg_seq.end() || it->second != (long)acc_seq)) {
            seg_new = true;
            sent_seg_seq[kv.first] = (long)acc_seq;
          }
        } else if (it == sent_seg_seq.end() || it->second != kv.second.frame_seq) {
          seg_new = true;
          sent_seg_seq[kv.first] = kv.second.frame_seq;
        }
      }
      // 渲染快照:depth 结果不画,不必每帧拷 800KB
      auto snap = std::make_shared<JoinedFrame>();
      snap->frame_seq = draw.frame_seq;
      snap->t_capture = draw.t_capture;
      for (auto& kv : draw.by_model)
        if (kv.second.kind != ModelKind::Depth) snap->by_model[kv.first] = kv.second;

      SinkJob job;
      job.frame = keep;  // 共享引用,解码线程这份随后 release
      job.j = snap;
      job.redraw = changed;
      job.seg_new = seg_new;
      job.seg_hide = cfg_.nav.enable && nav_.display_state() == NavState::CorridorLost &&
                     !nav_.coasting();
      job.nav_text = std::move(nav_text);
      job.nav_info = std::move(nav_info);
      job.ind = ind;
      if (!q_sink_.push_wait(std::move(job))) {  // 收尾阶段:不再接新帧
        keep.release();
        break;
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
  // 等 sink 线程把队列里的帧编完(不丢尾帧),再收尾封装
  q_sink_.stop();
  if (sink_th_.joinable()) sink_th_.join();
  q_flow_.stop();
  if (flow_th_.joinable()) flow_th_.join();
  rga_sink_.close();
  disp_.stop_all();
  // 等 NPU / Post 把剩余 job 做完(最多 5s),否则短跑会丢尾巴
  auto t0 = now_ns();
  auto npu_pending = [this] {
    size_t n = 0;
    for (auto& q : q_npu_) n += q->size();
    return n;
  };
  while ((npu_pending() || q_post_.size()) && now_ns() - t0 < 5000000000LL)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  rga_.stop();
  npu_.stop();
  post_.stop();
  if (track_th_.joinable()) {
    q_track_.stop();
    track_th_.join();
  }
  running_ = false;
  LOGI("[summary] frames=%ld npu_q=%zu post_q=%zu track_q=%zu\n", sent,
       npu_pending(), q_post_.size(), q_track_.size());
}

// tracker 单写者线程:按 (model) 维护独立 ByteTracker。
// Post 并发完成可能乱序,但实测竞争窗口 <1ms:递增到达即处理,
// 乱序/迟到帧直接丢弃计数(tracker 的 dt 用实际帧差,跳帧鲁棒)。
// 不缓存重排 —— 跳帧模型的 frame_seq 是稀疏序列(every_n),
// "exp+1 连续推进"式重排会把结果永久卡死在缓存里(已踩坑)。
void Pipeline::track_loop() {
  ThreadPool::pin_cpu(cfg_.cpu_a55[1]);
  std::map<std::string, std::unique_ptr<track::ByteTracker>> trs;
  std::map<std::string, long> last_seq;
  uint64_t n_late = 0, n_push = 0;
  uint64_t upd_us = 0, upd_n = 0;  // 窗口内单帧 tracker update 耗时累计
  long last_log_push = 0;
  auto t_log = now_ns();
  while (running_.load()) {
    Result r;
    if (!q_track_.pop(r)) break;
    const std::string key = r.model_name;
    // 只跟踪纯检测框(pose 的 Det nk>0 不渲染 tid,不耗 KM);pose/seg 帧
    // 直接透传聚合器 —— 不能丢,否则 sink 拿不到 pose/seg 结果(曾回归)
    size_t n_box = 0;
    for (auto& d : r.data.dets)
      if (d.nk == 0) ++n_box;
    if (n_box == 0) {
      agg_.push(std::move(r));
      continue;
    }
    auto& tr = trs[key];
    if (!tr) tr = std::make_unique<track::ByteTracker>(cfg_.track, key.c_str());
    long& last = last_seq[key];
    if (r.frame_seq <= last) {
      ++n_late;  // 迟到/乱序:丢弃,不回滚 tracker 状态
      continue;
    }
    last = r.frame_seq;
    const auto t0 = now_ns();
    if (n_box != r.data.dets.size()) {
      // pose 混合帧:抽出纯检测框跟踪,再把 tid 写回原 det
      std::vector<Det> boxes;
      boxes.reserve(n_box);
      for (auto& d : r.data.dets)
        if (d.nk == 0) boxes.push_back(d);
      tr->update(boxes, r.frame_seq);
      size_t k = 0;
      for (auto& d : r.data.dets)
        if (d.nk == 0) d.tid = boxes[k++].tid;
    } else {
      tr->update(r.data.dets, r.frame_seq);  // 纯 det 帧:原地跟踪,免拷贝
    }
    upd_us += (uint64_t)((now_ns() - t0) / 1000);
    ++upd_n;
    agg_.push(std::move(r));
    ++n_push;
    // 每 5s 打一次跟踪统计(fps 按实际窗口时长;trk/lost/upd 验证 KM 规模与耗时)
    if (now_ns() - t_log > 5000000000LL) {
      const double el = (double)(now_ns() - t_log) / 1e9;
      size_t ntrk = 0, nlost = 0;
      std::string per;
      for (auto& kv : trs) {
        ntrk += kv.second->total_tracks();
        nlost += kv.second->lost_tracks();
        char b[72];
        std::snprintf(b, sizeof b, " %s{live=%zu,ids=%d}", kv.first.c_str(),
                      kv.second->live_tracks(), kv.second->total_ids());
        per += b;
      }
      const double upd_ms = upd_n ? (double)upd_us / (double)upd_n / 1000.0 : 0.0;
      LOGI("[track] fps=%.1f%s trk=%zu lost=%zu late=%llu q=%zu upd=%.3fms\n",
           (double)(n_push - last_log_push) / el, per.c_str(), ntrk, nlost,
           (unsigned long long)n_late, q_track_.size(), upd_ms);
      last_log_push = n_push;
      t_log = now_ns();
      upd_us = upd_n = 0;
    }
  }
}

void Pipeline::stop() {
  running_ = false;
  disp_.stop_all();
  // 先唤醒解码线程可能阻塞的队列(sink 满/编码卡死),再 join decode;
  // BoundedQueue::stop 仍允许 pop 排空已入队任务,不丢正常尾帧。
  q_sink_.stop();
  q_flow_.stop();
  if (decode_th_.joinable()) decode_th_.join();
  if (sink_th_.joinable()) sink_th_.join();
  if (flow_th_.joinable()) flow_th_.join();
  rga_.stop();
  npu_.stop();
  post_.stop();
  if (track_th_.joinable()) {
    q_track_.stop();
    track_th_.join();
  }
  mon_.stop();
  alert_.close();
}

// 光流诊断线程:金字塔 LK 在这里跑,结果只打日志(逐帧 [flw] + 每秒 [flow] 耗时统计),
// 不参与 nav 决策;离线按 seq 与 [nvs]/[nvl] 对齐做头动归因(调参结束后整体删除)
void Pipeline::flow_loop() {
  ThreadPool::pin_cpu(cfg_.cpu_a55[2]);
  int dbg_n = 0;
  double ms = 0.0, sync_ms = 0.0, comp_ms = 0.0;
  FlowJob job;
  while (q_flow_.pop(job)) {
    const DecodedFrame& raw = job.frame.raw();
    if (raw.ptr) {
      const int64_t t0 = now_ns();
      Mp4MppDecoder::cpu_begin(raw);
      const int64_t t1 = now_ns();
      const FlowMotion m = flow_.compute(raw.ptr, raw.width, raw.height, raw.hor_stride);
      const int64_t t2 = now_ns();
      Mp4MppDecoder::cpu_end(raw);
      sync_ms = sync_ms * 0.9 + (t1 - t0) / 1e6 * 0.1;
      comp_ms = comp_ms * 0.9 + (t2 - t1) / 1e6 * 0.1;
      ms = ms * 0.9 + (now_ns() - t0) / 1e6 * 0.1;
      LOGI("[flw] seq=%ld dx=%+.2f dy=%+.2f inlier=%.2f pts=%d ok=%d\n", job.seq, m.dx, m.dy,
           m.inlier, m.points, m.ok ? 1 : 0);
      if (++dbg_n % 30 == 0)
        LOGI("[flow] avg=%.2fms (sync=%.2f comp=%.2f)\n", ms, sync_ms, comp_ms);
    }
    job.frame.release();
  }
}

// 输出线程:解码线程推什么就画什么、编什么(队列满时解码线程等,不丢帧)
void Pipeline::sink_loop() {
  ThreadPool::pin_cpu(cfg_.cpu_a76[0]);
  SinkJob job;
  while (q_sink_.pop(job)) {
    rga_sink_.set_nav_text(job.nav_text);
    rga_sink_.set_nav_info(job.nav_info);
    rga_sink_.set_nav_indicator(job.ind);
    rga_sink_.write(job.frame, *job.j, job.redraw, job.seg_new, job.seg_hide);
  }
}
