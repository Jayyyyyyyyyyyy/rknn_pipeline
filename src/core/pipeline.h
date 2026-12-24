#pragma once
// Pipeline:组装 source -> dispatcher -> rga -> npu -> post -> aggregator -> sink
//          + monitor 线程(A55)。
// 生命周期:start() 后 decode 线程驱动;stop() 反向关。
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../aggregator/aggregator.h"
#include "../audio/alert_player.h"
#include "../core/queue.h"
#include "../dispatcher/dispatcher.h"
#include "../models/models.h"
#include "../monitor/monitor.h"
#include "../nav/flow_lk.h"  // 光流诊断线程(不参与 nav 决策;调参结束后随诊断一起删除)
#include "../nav/nav_stage.h"
#include "../sink/rga_sink.h"
#include "../source/mpp_decoder.h"
#include "../source/uvc_decoder.h"
#include "../track/bytetrack.h"
#include "../utils/yaml.h"
#include "scheduler/npu_exec.h"
#include "scheduler/post_exec.h"
#include "scheduler/rga_exec.h"

struct PipelineConfig {
  std::string video;
  std::string out_mp4;   // 空 = 不写视频(纯跑分模式)
  bool video_from_cli = false;  // CLI --video 优先于 yaml
  bool out_from_cli = false;
  bool rtsp_from_cli = false;
  bool monitor_console_from_cli = false;  // CLI --no-monitor 优先于 yaml
  bool monitor_jsonl_from_cli = false;    // CLI --monitor-jsonl 优先于 yaml
  std::string rtsp_url;  // 空 = 不推流;如 rtsp://127.0.0.1:8554/live
  std::string raw_out;   // 非空 = UVC 源原视频录制(MJPG 直存,收尾自动封装同名 .mp4)
  bool raw_out_from_cli = false;
  int max_frames = -1;    // 0=不限帧; -1=CLI 未指定(待 yaml 并入,setup 归一化)
  int warmup_frames = -1;  // -1=CLI 未指定(待 yaml 并入,setup 归一化)
  // cpu 绑核
  int cpu_a55[4] = {0, 1, 2, 3};
  int cpu_a76[4] = {4, 5, 6, 7};
  int rga_threads = 2;
  int npu_workers = 3;
  int post_threads = 2;
  int monitor_cpu = 0;  // A55
  Aggregator::Mode agg_mode = Aggregator::LATEST;
  int join_window_frames = 3;
  int monitor_period_ms = 1000;
  bool monitor_console = true;
  std::string monitor_jsonl;
  bool pace = false;          // true = 解码按视频帧率节流:完整跑完,基本不丢帧
  // 输出隔帧:N>1 时每 N 帧向 sink 投 1 帧(输出/推流 fps = 源 fps/N),N=1 每帧都出。
  // 与 seg 的 every_n 对齐 = 只编码分割帧;决策/跟踪仍逐帧跑,不受影响
  int out_every_n = 1;
  // UVC 摄像头(video 为 /dev/video* 时生效;0 = 默认 1920x1080@30)
  int cam_w = 0, cam_h = 0, cam_fps = 0;
  volatile int* ext_stop = nullptr;  // SIGINT/SIGTERM 停止标志(Ctrl-C 优雅收尾)
  // 检测框标签(类别名+置信度,画进 overlay 层随框线一次 blend)
  bool label_enable = true;
  int label_size = 20, label_size_small = 14, label_alpha = 180;
  // 导航提示音(耳机口):nav 事件 -> assets/alerts/*.wav,后台 aplay,不阻塞管线
  bool audio_enable = false;
  std::string audio_device = "plughw:CARD=rockchipes8388,DEV=0";
  std::string audio_dir = "assets/alerts";
  // ByteTrack 多目标跟踪(Post 之后、Aggregator 之前的单写者 stage)
  bool track_enable = false;
  track::TrackConfig track;
  // 盲道导航决策层(yaml nav 段;M1 走廊+转向,M2 障碍)
  NavConfig nav;
  std::vector<ModelConfig> models;

  // yaml 顶层并入本配置:同名字段只有"CLI 未显式指定"时才被 yaml 覆盖。
  // 优先级单点(--video/--out/--rtsp/--max-frames/--warmup/--pace/
  // --no-monitor/--monitor-jsonl 全收敛到这里)
  void merge_yaml_defaults(const mini::Node* root);
};

class Pipeline {
 public:
  explicit Pipeline(const PipelineConfig& cfg) : cfg_(cfg), mon_(), disp_(mon_), agg_(mon_) {}

  bool load_yaml(const std::string& path, std::string* err);
  bool setup(std::string* err);
  void start();
  // 同步跑完(或 max_frames)
  int run();
  void stop();

  Monitor& monitor() { return mon_; }
  Aggregator& aggregator() { return agg_; }

 private:
  bool load_model_sessions(std::string* err);
  void decode_loop();
  void track_loop();
  void sink_loop();
  void flow_loop();

  // 光流任务:解码线程推帧,光流线程算完自己释放引用
  struct FlowJob {
    Frame frame;
    long seq = -1;
  };

  // 输出链路的活:解码线程只出帧 + 决策,overlay 绘制 / RGA 合成 / MPP 编码全在 sink 线程
  struct SinkJob {
    Frame frame;
    std::shared_ptr<const JoinedFrame> j;  // 渲染快照(不含 depth:不渲染,省拷贝)
    bool redraw = true;
    bool seg_new = true;
    std::string nav_text;
    std::string nav_info;  // 左上角信息条(触发条件+数值+帧号)
    NavIndicator ind;
  };

  PipelineConfig cfg_;
  Monitor mon_;
  FrameDispatcher disp_;
  Aggregator agg_;
  Mp4MppDecoder dec_;
  std::vector<std::shared_ptr<ModelSession>> sessions_;
  std::vector<Subscriber*> subs_;

  // 每模型一个独立 NPU 队列(容量小、满丢最旧):重模型排队不拖累轻模型时延
  std::vector<std::unique_ptr<BoundedQueue<sched::NpuJob>>> q_npu_;
  BoundedQueue<sched::PostJob> q_post_{16, BoundedQueue<sched::PostJob>::DROP_OLDEST};
  BoundedQueue<Result> q_track_{32, BoundedQueue<Result>::DROP_OLDEST};
  BoundedQueue<SinkJob> q_sink_{4, BoundedQueue<SinkJob>::DROP_NEW};  // 满则等,不丢帧
  sched::RgaExecutor rga_{mon_, nullptr};
  sched::NpuExecutor npu_{mon_, nullptr};
  sched::PostExecutor post_{mon_, nullptr};
  std::unique_ptr<FrameSource> src_;
  RgaSink rga_sink_;
  AlertPlayer alert_;
  NavStage nav_;
  // 光流诊断(仅 RKNN_FLOW_DEBUG):结果只打 [flw] 日志,不参与 nav 决策;
  // 调参期结束后连同 flow_lk.h/线程/队列整体删除(见任务清单延后项)
  bool flow_diag_ = false;
  LkFlow flow_;  // flow 诊断线程独占
  BoundedQueue<FlowJob> q_flow_{1, BoundedQueue<FlowJob>::DROP_OLDEST};  // 满则丢最旧,不阻塞解码
  std::thread flow_th_;
  std::thread decode_th_;
  std::thread track_th_;
  std::thread sink_th_;
  std::atomic<bool> running_{false};
  TraceRing* ring_rga_ = nullptr;
  TraceRing* ring_npu_ = nullptr;
  TraceRing* ring_post_ = nullptr;
};
