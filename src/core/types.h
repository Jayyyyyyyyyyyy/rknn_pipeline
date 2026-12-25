#pragma once
// Pipeline 公共类型:ModelKind / Frame / Result / Task / TraceRecord(预留)。
// 热路径约定:Task/TraceRecord 不做堆分配;打点用 now_ns()。
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../source/mpp_decoder.h"
#include "../postprocess/yolo26_post.h"
#include "../postprocess/seg_post.h"
#include "../monitor/trace.h"
#include "../utils/logging.h"

enum class ModelKind { Detection, Pose, Segmentation, SmallObject, Depth };

inline int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline const char* model_kind_name(ModelKind k) {
  switch (k) {
    case ModelKind::Detection: return "det";
    case ModelKind::Pose: return "pose";
    case ModelKind::Segmentation: return "seg";
    case ModelKind::SmallObject: return "small";
    case ModelKind::Depth: return "depth";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// Frame:解码帧 + 引用计数。多个模型订阅同一帧时共享一份解码 buffer。
// 生命周期:Dispatcher 加引用 -> 各消费者 release();计数归零时归还 MPP。
// ---------------------------------------------------------------------------
class Frame {
 public:
  Frame() = default;
  explicit Frame(DecodedFrame&& df) : df_(df) {}
  ~Frame() { release(); }
  Frame(const Frame& o) : df_(o.df_), owner_(o.owner_), refs_(o.refs_),
                          t_capture_ns_(o.t_capture_ns_) {
    add_ref();
  }
  Frame& operator=(const Frame& o) {
    if (this != &o) {
      release();
      df_ = o.df_;
      owner_ = o.owner_;
      refs_ = o.refs_;
      t_capture_ns_ = o.t_capture_ns_;
      add_ref();
    }
    return *this;
  }
  Frame(Frame&& o) noexcept : df_(o.df_), owner_(o.owner_), refs_(std::move(o.refs_)),
                              t_capture_ns_(o.t_capture_ns_) {
    o.df_ = DecodedFrame();
    o.owner_ = nullptr;
    o.t_capture_ns_ = 0;
  }
  Frame& operator=(Frame&& o) noexcept {
    if (this != &o) {
      release();
      df_ = o.df_;
      owner_ = o.owner_;
      refs_ = std::move(o.refs_);
      t_capture_ns_ = o.t_capture_ns_;
      o.df_ = DecodedFrame();
      o.owner_ = nullptr;
      o.t_capture_ns_ = 0;
    }
    return *this;
  }

  int fd() const { return df_.fd; }
  int width() const { return df_.width; }
  int height() const { return df_.height; }
  int hor_stride() const { return df_.hor_stride; }
  int ver_stride() const { return df_.ver_stride; }
  long seq() const { return df_.seq; }
  int64_t t_capture_ns() const { return t_capture_ns_; }
  void set_t_capture(int64_t ns) { t_capture_ns_ = ns; }
  const DecodedFrame& raw() const { return df_; }

  // 消费完调用;引用计数归零才真正 release 解码帧
  void release() {
    if (!owner_) return;
    if (refs_->fetch_sub(1, std::memory_order_acq_rel) == 1) {
      owner_->release(const_cast<DecodedFrame&>(df_));
      owner_ = nullptr;
    }
  }

  // Dispatcher 创建共享帧时调用(内部)
  static Frame share(DecodedFrame df, FrameSource* owner) {
    Frame f(std::move(df));
    f.owner_ = owner;
    f.refs_ = std::make_shared<std::atomic<int>>(1);
    f.t_capture_ns_ = now_ns();
    return f;
  }

 private:
  void add_ref() {
    if (refs_) refs_->fetch_add(1, std::memory_order_relaxed);
  }
  DecodedFrame df_{};
  FrameSource* owner_ = nullptr;
  std::shared_ptr<std::atomic<int>> refs_;
  int64_t t_capture_ns_ = 0;
};

// ---------------------------------------------------------------------------
// Result:某模型对某帧的输出。聚合器按 frame_seq 收集。
// ---------------------------------------------------------------------------
struct DetResult {
  const std::vector<std::string>* classes = nullptr;  // 模型类别名表(渲染用,不拥有)
  std::vector<Det> dets;            // det / pose 共用;pose 的 nk>0
  std::vector<uint8_t> mask;        // seg:argmax 类别图 (640*640)
  int mask_w = 0, mask_h = 0;
  int num_classes = 0;
  // seg 采样质量网格:top1-top2 logit margin(0..255),stride 像素采样
  std::vector<uint8_t> seg_margin;
  int seg_margin_w = 0, seg_margin_h = 0, seg_margin_stride = 0;
  // seg 类别像素数(可选,聚合统计用)
  uint64_t hist[16] = {};
  // depth:原始深度图(模型输出空间)。值 = 距离×100(厘米),0 = 无效
  std::vector<uint16_t> depth;
  int depth_w = 0, depth_h = 0;
  Letterbox lb;  // depth 模型 letterbox:聚合时把原图框映射进深度图
};

struct Result {
  ModelKind kind = ModelKind::Detection;
  std::string model_name;
  long frame_seq = -1;
  int64_t t_capture_ns = 0;
  int64_t t_result_ns = 0;
  DetResult data;
  bool ok = false;
};

// ---------------------------------------------------------------------------
// Task:在三类执行器之间流转的最小单元
// ---------------------------------------------------------------------------
enum class TaskStage : uint8_t { Pre, Infer, Post };

struct Task {
  uint32_t model_id = 0;
  ModelKind kind = ModelKind::Detection;
  int priority = 0;             // 0 最高
  TaskStage stage = TaskStage::Pre;
  Frame frame;                  // Pre 用;Infer/Post 之后可以只留 seq
  long frame_seq = -1;
  TraceRecord trace{};          // 预留,见 monitor/trace.h
  // Pre 输出 / Infer 输入:模型专属上下文(由 ModelSession 持有真实 buffer)
  // 这里只放句柄,真实 IO buffer 在 NpuWorker 的 session 里。
  void* session = nullptr;      // ModelSession*
  void* user = nullptr;
};
