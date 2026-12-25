#pragma once
// 模型会话:配置 + RknnDetector + RgaLetterbox + 后处理器 + 私有 NPU 上下文(预留 dup)。
// 一个 ModelSession 对应配置里的一个模型;Infer worker 按 core 持有
// 「每模型每核」的上下文(混合模式),当前先用共享 detector(单 ctx 单核也能跑)。
#include <cstring>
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

  // NPU 输出快照(按 PostJob 所有权转移):每个任务拿到自己的 buffer,
  // Post 读取期间下一帧 NPU 可写另一块,彻底消除 snap() 共享裸引用竞争。
  struct SnapBuf {
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<QTensor> qs;
  };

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
    // 输出模板 + 预分配 3 块快照池(常态循环复用,不每帧分配)
    out_meta_.clear();
    out_nbytes_.clear();
    for (size_t i = 0; i < det->outs.size(); ++i) {
      size_t n = det->outs[i].nbytes;
      if (!n) n = (size_t)det->outs[i].c * det->outs[i].h * det->outs[i].w *
                  (det->outs[i].dtype == DType::I8 ? 1 : det->outs[i].dtype == DType::F16 ? 2 : 4);
      QTensor meta = det->outs[i];
      meta.data = nullptr;
      out_meta_.push_back(meta);
      out_nbytes_.push_back(n);
    }
    snap_free_.clear();
    for (int k = 0; k < 3; ++k) {
      auto b = make_buf();
      snap_free_.push_back(std::move(b));
    }
    ready = true;
    return true;
  }

  std::shared_ptr<SnapBuf> acquire_snap() {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (!snap_free_.empty()) {
      auto p = std::move(snap_free_.back());
      snap_free_.pop_back();
      return p;
    }
    return make_buf();
  }
  void release_snap(std::shared_ptr<SnapBuf> p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(snap_mu_);
    snap_free_.push_back(std::move(p));
  }

  // 单模型单 NPU worker 调用;输出拷到传入任务自己的快照
  bool run_and_snapshot(SnapBuf* out) {
    if (!out || !det->run()) return false;
    for (size_t i = 0; i < det->outs.size() && i < out->bufs.size(); ++i) {
      const QTensor& q = det->outs[i];
      auto& buf = out->bufs[i];
      size_t n = q.nbytes ? (size_t)q.nbytes : buf.size();
      if (n > buf.size()) n = buf.size();
      if (!q.data || !n) continue;
      memcpy(buf.data(), q.data, n);
      out->qs[i] = q;
      out->qs[i].data = (const int8_t*)buf.data();
    }
    return true;
  }

  rknn_context& ctx() { return det->ctx(); }

 private:
  std::shared_ptr<SnapBuf> make_buf() {
    auto b = std::make_shared<SnapBuf>();
    b->bufs.resize(out_nbytes_.size());
    b->qs = out_meta_;
    for (size_t i = 0; i < out_nbytes_.size(); ++i) b->bufs[i].assign(out_nbytes_[i], 0);
    return b;
  }
  std::vector<QTensor> out_meta_;
  std::vector<size_t> out_nbytes_;
  std::mutex snap_mu_;
  std::vector<std::shared_ptr<SnapBuf>> snap_free_;
};
