#pragma once
// 模型会话:配置 + RknnDetector + RgaLetterbox + 后处理器 + 私有 NPU 上下文(预留 dup)。
// 一个 ModelSession 对应配置里的一个模型;Infer worker 按 core 持有
// 「每模型每核」的上下文(混合模式),当前先用共享 detector(单 ctx 单核也能跑)。
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../core/types.h"
#include "../infer/rknn_det.h"
#include "../monitor/monitor.h"
#include "../postprocess/seg_post.h"
#include "../postprocess/yolo26_post.h"
#include "../preprocess/rga_letterbox.h"

struct ModelConfig {
  std::string name;
  std::string path;
  ModelKind kind = ModelKind::Detection;
  int priority = 0;
  int every_n = 1;
  int q_depth = 4;
  bool drop_oldest = true;
  // npu
  std::string npu_policy = "elastic";  // reserved | elastic
  int reserved_core = -1;              // policy=reserved 时生效 (0/1/2)
  // post
  float conf = 0.25f;
  int topk = -1;
  int nms = -1;
  float iou = -1.f;
  bool kpt_decoded = true;
  std::string seg_impl = "auto";  // auto | neon | scalar
  uint32_t id = 0;
  // 类别名表(模型属性,渲染层只管画);空 = 用内置 obstacle 15 类兼容表
  std::vector<std::string> classes;
};

struct ModelSession {
  ModelConfig cfg;
  std::unique_ptr<RknnDetector> det;
  std::unique_ptr<RgaLetterbox> rga;
  bool rga_ready = false;
  Yolo26Post post;
  SegPost segp;
  bool is_seg = false;
  bool is_depth = false;  // 深度图模型:无后处理,post 阶段把 FP16 输出转成厘米图
  bool ready = false;
  std::mutex run_mu;  // 同一 ctx 不能并发 rknn_run

  bool load(std::string* err) {
    det = std::make_unique<RknnDetector>();
    // reserved/已分配核:固定单核(避免多模型挤同一核导致时延抖动);
    // 未分配核(模型数 > 3 时的多余 elastic):AUTO
    int core_mask = 0;
    if (cfg.reserved_core >= 0 && cfg.reserved_core < 3)
      core_mask = 1 << cfg.reserved_core;  // RKNN_NPU_CORE_0=1
    if (!det->init(cfg.path, core_mask, err)) return false;
    det->check_outputs(err);
    is_depth = cfg.kind == ModelKind::Depth;
    is_seg = !is_depth && det->metas.size() == 1 && det->metas[0].h == det->in_h &&
             det->metas[0].w == det->in_w && det->metas[0].c >= 2;
    if (is_depth) {
      if (det->metas.size() != 1 || det->metas[0].c != 1 || det->metas[0].h <= 1 ||
          det->metas[0].w <= 1) {
        if (err) *err = "depth 模型输出应为单个 (1,1,H,W) 张量";
        return false;
      }
    } else if (is_seg) {
      if (!segp.setup(det->metas[0], det->in_w, det->in_h, err)) return false;
    } else {
      PostConfig pc;
      pc.conf = cfg.conf;
      pc.topk = cfg.topk;
      pc.nms = cfg.nms;
      pc.nms_iou = cfg.iou;
      pc.kpt_decoded = cfg.kpt_decoded;
      if (!post.setup(det->metas, det->in_w, det->in_h, pc, err)) return false;
    }
    det->fill_input(114);
    // 预分配输出快照
    snap_.assign(det->outs.size(), {});
    snap_q_.resize(det->outs.size());
    for (size_t i = 0; i < det->outs.size(); ++i) {
      size_t n = det->outs[i].nbytes;
      if (!n) n = (size_t)det->outs[i].c * det->outs[i].h * det->outs[i].w *
                  (det->outs[i].dtype == DType::I8 ? 1 : det->outs[i].dtype == DType::F16 ? 2 : 4);
      snap_[i].assign(n, 0);
    }
    ready = true;
    return true;
  }

  // 串行化 rknn_run,并在锁内把输出拷到 snap_(NPU 输出会被下一帧覆盖)
  bool run_and_snapshot() {
    std::lock_guard<std::mutex> lk(run_mu);
    if (!det->run()) return false;
    snapshot_locked();
    return true;
  }

  // 用 worker 自己 dup 出来的 ctx 跑;输出仍快照到本 session
  bool run_with_ctx(rknn_context ctx) {
    std::lock_guard<std::mutex> lk(run_mu);
    if (!det->run_ctx(ctx)) return false;
    snapshot_locked();
    return true;
  }
  const std::vector<QTensor>& snap() const { return snap_q_; }

  rknn_context& ctx() { return det->ctx(); }

 private:
  void snapshot_locked() {
    for (size_t i = 0; i < det->outs.size(); ++i) {
      const QTensor& q = det->outs[i];
      size_t n = q.nbytes ? (size_t)q.nbytes : snap_[i].size();
      if (n > snap_[i].size()) n = snap_[i].size();
      if (!q.data || !n) continue;
      memcpy(snap_[i].data(), q.data, n);
      snap_q_[i] = q;
      snap_q_[i].data = (const int8_t*)snap_[i].data();
    }
  }
  std::vector<std::vector<uint8_t>> snap_;
  std::vector<QTensor> snap_q_;
};
