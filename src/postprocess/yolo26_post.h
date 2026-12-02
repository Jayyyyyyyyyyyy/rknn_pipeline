#pragma once
// YOLO26 后处理(纯 CPU,不依赖 RKNN / MPP / RGA,可在 x86 上单测)。
// 支持三种输出布局,由 setup() 根据输出个数/形状自动判断:
//
//  1) SPLIT2  —— rknn_model_zoo yolo26 "truncated" 导出(2 个 3 维输出):
//       cls: (1, nc, 8400)  类别分数(已 sigmoid)
//       box: (1, 4,  8400)  x1,y1,x2,y2(模型输入坐标系,像素)
//  2) CONCAT  —— 1 个 3 维输出 (1, 4+nc, N):前 4 通道是框,后 nc 通道是类别分数。
//       框的格式用 box_format 指定(默认 xyxy)
//  3) BRANCH  —— 6 或 9 个 4 维输出(3 个尺度 × box4 / cls / [sum1]),box 为 l,t,r,b 网格距离
//  4) POSE3   —— yolo26-pose 截断导出(3 个 3 维输出):
//       box: (1, 4,   N)  x1,y1,x2,y2(输入坐标系像素,= /model.23/Mul_2)
//       cls: (1, nc,  N)  分数(已 sigmoid,= /model.23/Sigmoid)
//       kpt: (1, 3*K, N)  两种格式,由 PostConfig::kpt_decoded 指定:
//            decoded(默认):= /model.23/Reshape_10,已解码,每个关键点 (x, y, vis),x/y 为输入坐标系像素、vis 已 sigmoid。
//                          **INT8 输出时不可用**(像素 0~640 与 0~1 共用一个 scale,可见度会被量化成 0),
//                          所以该输出必须在混合量化的 FP16 浮点段里(输出为 FLOAT16)
//            raw:           = /model.23/Concat_2,原始 (dx, dy, vis_logit);CPU 解码
//                          x=(dx+gx+0.5)*stride, y=(dy+gy+0.5)*stride, vis=sigmoid(vis_logit),可 INT8
//     三个输出可以是 INT8 / FLOAT16 / FLOAT32 的任意组合。
//
// YOLO26 是 NMS-free(one2one 头),默认只做 阈值筛选 + Top-K,NMS 为可选兜底。
#include <cstdint>
#include <string>
#include <vector>

enum class DType { I8, F16, F32 };  // 输出张量元素类型(混合量化的浮点段输出是 FP16)

struct TensorMeta { int c = 0, h = 0, w = 0; DType dtype = DType::I8; };  // 3 维 [1,C,N] 记为 c=C, h=1, w=N

struct QTensor {
  const int8_t* data = nullptr;   // 字节指针;dtype 为 F16/F32 时按 uint16_t / float 重解释
  DType dtype = DType::I8;        // 仅 I8 使用 zp/scale
  int c = 0, h = 0, w = 0;
  int w_stride = 0;  // 行跨度(元素数);0 视为 w
  int zp = 0;
  float scale = 1.f;
  int nbytes = 0;    // 实际字节数(rknn size_with_stride),0 = 按 c*h*w 估算
};

static const int kMaxKpts = 17;
// 读取第 i 个元素并转成 float(INT8 反量化 / FP16 / FP32),供诊断工具使用
float qtensor_read(const struct QTensor& t, size_t i);

struct Det {
  float x1, y1, x2, y2, score;
  int cls;
  int tid = -1;                               // ByteTrack 轨迹 id(track 关闭/未匹配 = -1)
  float dist = -1.f;                          // 深度测距(米,聚合阶段填);<0 = 未知
  int nk = 0;                                 // 关键点个数(检测模型为 0)
  float kx[kMaxKpts] = {}, ky[kMaxKpts] = {}, kv[kMaxKpts] = {};  // 原图坐标 + 可见度(sigmoid 后)
};

// letterbox 参数:模型输入坐标 -> 原图坐标
struct Letterbox {
  float sx = 1.f, sy = 1.f;
  int pad_x = 0, pad_y = 0;
  int src_w = 0, src_h = 0, dst_w = 0, dst_h = 0;
};

enum class BoxFormat { XYXY, XYWH, LTRB };  // 仅 CONCAT 布局需要指定;SPLIT2 固定 XYXY,BRANCH 固定 LTRB

struct PostConfig {
  int num_classes = 0;        // 0 = 从模型输出自动推断
  float conf = 0.25f;
  // 以下三项 <0 表示"自动":检测布局 = 无 NMS / Top-K 100 / IoU 0.45;
  //                         POSE3 布局 = 与 ultralytics 一致:NMS 开 / IoU 0.7 / max_det 300
  int topk = -1;              // 最多保留的目标数(max_det)。有 NMS 时是 NMS 之后再截断
  int nms = -1;               // 1=开 0=关
  float nms_iou = -1.f;
  bool cls_sigmoid = false;   // 模型输出的是 logit 时置 true
  bool use_score_sum = true;  // 仅 BRANCH 布局:有 sum 分支时用它做快速跳过
  BoxFormat box_format = BoxFormat::XYXY;
  bool kpt_decoded = true;    // 仅 POSE3:关键点输出是否已解码(Reshape_10)
};

class Yolo26Post {
 public:
  enum class Layout { NONE, BRANCH, SPLIT2, CONCAT, POSE3 };
  bool setup(const std::vector<TensorMeta>& metas, int in_w, int in_h,
             const PostConfig& cfg, std::string* err);   // 同时解析 cfg 中的"自动"项
  // outs 的顺序必须和 setup 时 metas 的顺序一致
  void run(const std::vector<QTensor>& outs, const Letterbox& lb,
           std::vector<Det>& dets) const;
  std::string describe() const;
  Layout layout() const { return layout_; }
  int num_classes() const { return nc_; }
  int num_kpts() const { return nk_; }
  int box_index() const { return flat_box_; }
  int cls_index() const { return flat_cls_; }
  int kpt_index() const { return flat_kpt_; }

 private:
  bool setup_layout(const std::vector<TensorMeta>& metas, int in_w, int in_h, const PostConfig& cfg, std::string* err);
  struct Branch { int box = -1, cls = -1, sum = -1, h = 0, w = 0, stride = 0; };
  void run_branch(const std::vector<QTensor>& outs, std::vector<Det>& cand) const;
  void run_flat(const std::vector<QTensor>& outs, std::vector<Det>& cand) const;

  PostConfig cfg_;
  Layout layout_ = Layout::NONE;
  int nc_ = 0, nk_ = 0;
  std::vector<Branch> branches_;           // BRANCH
  int flat_cls_ = -1, flat_box_ = -1, flat_kpt_ = -1;  // SPLIT2 / CONCAT / POSE3:张量下标
  int cls_ch_off_ = 0, box_ch_off_ = 0;    // 通道偏移(CONCAT 中类别从第 4 通道开始)
  std::vector<int16_t> ax_, ay_;           // LTRB / POSE3 的锚点网格坐标(不含 0.5)
  std::vector<uint8_t> ast_;               // LTRB / POSE3 的锚点 stride
};
