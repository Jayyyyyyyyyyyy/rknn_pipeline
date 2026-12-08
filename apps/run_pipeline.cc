// 多模型并行 pipeline demo:MP4 → MPP → RGA → NPU(3 worker)→ 后处理 → Aggregator
// 用法:
//   run_pipeline --config configs/pipeline.yaml
//   run_pipeline --video x.mp4 --models det=path,pose=path,seg=path [--out out.mp4] [--max-frames N]
//   run_pipeline --info
#include <cmath>
#include <csignal>
#include <cstring>
#include <string>
#include <vector>

#include "core/pipeline.h"
#include "core/types.h"

#ifndef LOGI
#define LOGI(...) std::fprintf(stderr, __VA_ARGS__)
#endif

static void usage() {
  LOGI(
      "用法:\n"
      "  run_pipeline --config configs/pipeline.yaml\n"
      "  run_pipeline --video in.mp4 --model det=models/det.rknn --model pose=models/pose.rknn "
      "[--model seg=models/sem.rknn] [--out out.mp4] [--max-frames N] [--warmup N]\n"
      "  run_pipeline --model models/det.rknn --info\n"
      "模型 kind 用文件名猜:pose / sem|seg / 其他=det\n"
      "选项:\n"
      "  --every-n NAME,N   模型 NAME 隔 N 帧跑一次(默认 det=1 pose=1 seg=2)\n"
      "  --priority NAME,N  越小越优先(默认 det=0 pose=1 seg=2)\n"
      "  --npu-workers N    默认 3\n"
      "  --monitor-jsonl F  统计写 JSONL\n"
      "  --no-monitor       关闭终端表格\n"
      "  --pace              解码按视频帧率节流(完整跑完不丢帧;不带 --out 时推荐加)\n"
      "  --cam-size WxH      UVC 摄像头分辨率(默认 1920x1080)\n"
      "  --cam-fps N         UVC 摄像头帧率(默认 30)\n"
      "  --raw-out FILE      UVC 源同步记录原视频(MJPG 直存,收尾自动封装同名 .mp4)\n"
      "  --rtsp URL          推流到 MediaMTX,如 rtsp://127.0.0.1:8554/live\n");
}

static ModelKind guess_kind(const std::string& path) {
  std::string p = path;
  for (auto& c : p) c = (char)tolower(c);
  if (p.find("pose") != std::string::npos) return ModelKind::Pose;
  if (p.find("sem") != std::string::npos || p.find("seg") != std::string::npos) return ModelKind::Segmentation;
  if (p.find("small") != std::string::npos) return ModelKind::SmallObject;
  return ModelKind::Detection;
}

static volatile sig_atomic_t g_sig_stop = 0;
static void on_sig_stop(int) { g_sig_stop = 1; }

int main(int argc, char** argv) {
  signal(SIGINT, on_sig_stop);
  signal(SIGTERM, on_sig_stop);

  PipelineConfig cfg;
  cfg.ext_stop = &g_sig_stop;
  std::string yaml;
  // CLI 追加模型
  struct CliModel { std::string name, path; int every_n = -1, priority = -1; };
  std::vector<CliModel> cli_models;

  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&](std::string& d) { if (i + 1 >= argc) return false; d = argv[++i]; return true; };
    std::string t;
    if (k == "--config") { if (!val(yaml)) return usage(), 1; }
    else if (k == "--video") { if (!val(cfg.video)) return usage(), 1; cfg.video_from_cli = true; }
    else if (k == "--out") { if (!val(cfg.out_mp4)) return usage(), 1; cfg.out_from_cli = true; }
    else if (k == "--rtsp") { if (!val(cfg.rtsp_url)) return usage(), 1; cfg.rtsp_from_cli = true; }
    else if (k == "--max-frames") { if (i + 1 >= argc) return usage(), 1; cfg.max_frames = atoi(argv[++i]); }
    else if (k == "--warmup") { if (i + 1 >= argc) return usage(), 1; cfg.warmup_frames = atoi(argv[++i]); }
    else if (k == "--npu-workers") { if (i + 1 >= argc) return usage(), 1; cfg.npu_workers = atoi(argv[++i]); }
    else if (k == "--post-threads") { if (i + 1 >= argc) return usage(), 1; cfg.post_threads = atoi(argv[++i]); }
    else if (k == "--monitor-jsonl") { if (!val(cfg.monitor_jsonl)) return usage(), 1; cfg.monitor_jsonl_from_cli = true; }
    else if (k == "--no-monitor") { cfg.monitor_console = false; cfg.monitor_console_from_cli = true; }
    else if (k == "--pace") { cfg.pace = true; }  // 按视频帧率节流解码,完整跑完不丢帧
    else if (k == "--cam-size") {
      if (!val(t)) return usage(), 1;
      auto x = t.find('x');
      if (x == std::string::npos) { LOGI("--cam-size 需要 WxH 格式\n"); return usage(), 1; }
      cfg.cam_w = atoi(t.substr(0, x).c_str());
      cfg.cam_h = atoi(t.substr(x + 1).c_str());
    }
    else if (k == "--cam-fps") { if (i + 1 >= argc) return usage(), 1; cfg.cam_fps = atoi(argv[++i]); }
    else if (k == "--raw-out") { if (!val(cfg.raw_out)) return usage(), 1; cfg.raw_out_from_cli = true; }
    else if (k == "--model") {
      if (!val(t)) return usage(), 1;
      // path 或 name=path
      CliModel m;
      auto eq = t.find('=');
      if (eq != std::string::npos) {
        m.name = t.substr(0, eq);
        m.path = t.substr(eq + 1);
      } else {
        m.path = t;
        // 文件名去后缀
        auto slash = t.find_last_of('/');
        m.name = slash == std::string::npos ? t : t.substr(slash + 1);
        auto dot = m.name.find('.');
        if (dot != std::string::npos) m.name = m.name.substr(0, dot);
      }
      cli_models.push_back(m);
    }
    else if (k == "--every-n") {
      if (!val(t)) return usage(), 1;
      auto eq = t.find(',');
      if (eq != std::string::npos)
        for (auto& m : cli_models)
          if (m.name == t.substr(0, eq)) m.every_n = atoi(t.c_str() + eq + 1);
    }
    else if (k == "--priority") {
      if (!val(t)) return usage(), 1;
      auto eq = t.find(',');
      if (eq != std::string::npos)
        for (auto& m : cli_models)
          if (m.name == t.substr(0, eq)) m.priority = atoi(t.c_str() + eq + 1);
    }
    else if (k == "--info") {
      // 打印第一个 --model 的 info
      if (cli_models.empty()) return usage(), 1;
      RknnDetector d;
      std::string err;
      if (!d.init(cli_models[0].path, 0, &err)) { LOGI("init: %s\n", err.c_str()); return 1; }
      d.print_info();
      return 0;
    }
    else { LOGI("未知参数 %s\n", k.c_str()); return usage(), 1; }
  }

  std::string err;
  if (!yaml.empty()) {
    Pipeline pipe(cfg);
    if (!pipe.load_yaml(yaml, &err)) { LOGI("yaml: %s\n", err.c_str()); return 1; }
    if (!pipe.setup(&err)) { LOGI("setup: %s\n", err.c_str()); return 1; }
    pipe.run();
    pipe.stop();
    return 0;
  }

  if (cfg.video.empty() || cli_models.empty()) { usage(); return 1; }
  uint32_t id = 0;
  int auto_prio = 0;
  for (auto& m : cli_models) {
    ModelConfig c;
    c.id = id++;
    c.name = m.name;
    c.path = m.path;
    c.kind = guess_kind(m.path);
    c.priority = m.priority >= 0 ? m.priority : auto_prio++;
    c.every_n = m.every_n >= 0 ? m.every_n : (c.kind == ModelKind::Segmentation ? 2 : 1);
    if (c.kind == ModelKind::Segmentation) c.npu_policy = "elastic";
    if (c.kind == ModelKind::Detection) { c.npu_policy = "reserved"; c.reserved_core = 0; }
    cfg.models.push_back(c);
  }

  Pipeline pipe(cfg);
  if (!pipe.setup(&err)) { LOGI("setup: %s\n", err.c_str()); return 1; }
  pipe.run();
  pipe.stop();
  return 0;
}
