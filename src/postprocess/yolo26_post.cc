#include "yolo26_post.h"
#include "half.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#define YOLO_HAVE_NEON 1
#endif

static inline int quant_thr(float v, float scale, int zp) {
  return (int)std::lround(v / scale + (float)zp);  // 可能超出 int8 范围,由调用方处理
}
static inline float deq(int8_t v, const QTensor& t) { return ((float)v - (float)t.zp) * t.scale; }

// 读取第 i 个元素并转成 float(INT8 反量化 / FP16 / FP32)
static inline float rd(const QTensor& t, size_t i) {
  switch (t.dtype) {
    case DType::F16: return half_to_float(reinterpret_cast<const uint16_t*>(t.data)[i]);
    case DType::F32: return reinterpret_cast<const float*>(t.data)[i];
    default: return ((float)t.data[i] - (float)t.zp) * t.scale;
  }
}

static float iou(const Det& a, const Det& b) {
  float xx1 = std::max(a.x1, b.x1), yy1 = std::max(a.y1, b.y1);
  float xx2 = std::min(a.x2, b.x2), yy2 = std::min(a.y2, b.y2);
  float w = std::max(0.f, xx2 - xx1), h = std::max(0.f, yy2 - yy1);
  float inter = w * h;
  float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return inter / (ua + 1e-9f);
}

// 把模型输入坐标系(letterbox 后)下的 xyxy / 关键点还原到原图坐标并裁剪。
// 裁剪边界与 ultralytics 的 clip_boxes / clip_coords 一致:[0, W] x [0, H](不是 W-1 / H-1)。
// 检测布局丢弃退化框(宽或高 < 1 px);pose 与官方一致,不丢弃。返回 false 表示该目标应丢弃。
// 注意:官方顺序是 阈值 -> NMS(在模型坐标系、未裁剪的框上)-> max_det -> 坐标还原 + 裁剪,
// 所以这里只在 NMS / 截断之后才调用。
static bool restore(Det& d, const Letterbox& lb) {
  const float mx = (float)lb.src_w, my = (float)lb.src_h;
  d.x1 = std::min(std::max((d.x1 - (float)lb.pad_x) / lb.sx, 0.f), mx);
  d.x2 = std::min(std::max((d.x2 - (float)lb.pad_x) / lb.sx, 0.f), mx);
  d.y1 = std::min(std::max((d.y1 - (float)lb.pad_y) / lb.sy, 0.f), my);
  d.y2 = std::min(std::max((d.y2 - (float)lb.pad_y) / lb.sy, 0.f), my);
  if (d.nk == 0 && (d.x2 - d.x1 < 1.f || d.y2 - d.y1 < 1.f)) return false;
  for (int k = 0; k < d.nk; ++k) {
    d.kx[k] = std::min(std::max((d.kx[k] - (float)lb.pad_x) / lb.sx, 0.f), mx);
    d.ky[k] = std::min(std::max((d.ky[k] - (float)lb.pad_y) / lb.sy, 0.f), my);
  }
  return true;
}

float qtensor_read(const QTensor& t, size_t i) { return rd(t, i); }

// ------------------------------------------------------------------ setup
bool Yolo26Post::setup(const std::vector<TensorMeta>& metas, int in_w, int in_h,
                       const PostConfig& cfg, std::string* err) {
  if (!setup_layout(metas, in_w, in_h, cfg, err)) return false;
  const bool pose = layout_ == Layout::POSE3;
  if (cfg_.nms < 0) cfg_.nms = 1;  // 检测/pose 默认开启类别内 NMS(去重复框)
  if (cfg_.nms_iou < 0.f) cfg_.nms_iou = pose ? 0.7f : 0.45f;
  if (cfg_.topk < 0) cfg_.topk = pose ? 300 : 100;
  return true;
}

bool Yolo26Post::setup_layout(const std::vector<TensorMeta>& metas, int in_w, int in_h,
                              const PostConfig& cfg, std::string* err) {
  cfg_ = cfg;
  branches_.clear();
  ax_.clear(); ay_.clear(); ast_.clear();
  layout_ = Layout::NONE;
  flat_cls_ = flat_box_ = flat_kpt_ = -1; cls_ch_off_ = box_ch_off_ = 0; nk_ = 0;
  auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
  if (metas.empty()) return fail("模型没有输出");

  bool all3d = true;
  for (const auto& m : metas) if (m.h != 1) all3d = false;

  // ===================== 3 维输出:SPLIT2 / CONCAT =====================
  if (all3d) {
    if (metas.size() == 1) {
      const int c = metas[0].c;
      int nc = cfg.num_classes > 0 ? cfg.num_classes : c - 4;
      if (nc <= 0 || c != nc + 4)
        return fail("单输出布局应为 (1, 4+nc, N),实际通道数 " + std::to_string(c) + ",num_classes=" + std::to_string(nc));
      nc_ = nc; layout_ = Layout::CONCAT;
      flat_cls_ = flat_box_ = 0; cls_ch_off_ = 4; box_ch_off_ = 0;
    } else if (metas.size() == 2) {
      int bi = -1, ci = -1;
      for (int i = 0; i < 2; ++i) {
        if (metas[i].c == 4 && bi < 0) bi = i; else ci = i;
      }
      if (bi < 0 || ci < 0 || metas[ci].c == 4)
        return fail("双输出布局应为 box(1,4,N) + cls(1,nc,N),实际通道数 " + std::to_string(metas[0].c) + "," + std::to_string(metas[1].c));
      if (metas[0].w != metas[1].w) return fail("双输出的锚点数 N 不一致");
      int nc = cfg.num_classes > 0 ? cfg.num_classes : metas[ci].c;
      if (nc != metas[ci].c) return fail("num_classes 与 cls 输出通道数不一致");
      nc_ = nc; layout_ = Layout::SPLIT2;
      flat_cls_ = ci; flat_box_ = bi;
      cfg_.box_format = BoxFormat::XYXY;  // zoo truncated 导出:Mul_2 分支就是 x1y1x2y2
    } else if (metas.size() == 3) {
      // POSE3:box(4) + cls(nc) + kpt(3K),按通道数识别,与顺序无关
      int bi = -1;
      for (int i = 0; i < 3; ++i) if (metas[i].c == 4) { bi = i; break; }
      if (bi < 0) return fail("三输出布局缺少 4 通道的 box 输出(pose 需要 box + cls + kpt)");
      int o1 = -1, o2 = -1;
      for (int i = 0; i < 3; ++i) if (i != bi) (o1 < 0 ? o1 : o2) = i;
      int ci = metas[o1].c <= metas[o2].c ? o1 : o2, ki = (ci == o1) ? o2 : o1;
      if (metas[ki].c % 3 != 0 || metas[ki].c / 3 < 1 || metas[ki].c / 3 > kMaxKpts)
        return fail("kpt 输出通道数 " + std::to_string(metas[ki].c) + " 不是 3*K(K<=" + std::to_string(kMaxKpts) + ")");
      if (metas[0].w != metas[1].w || metas[1].w != metas[2].w) return fail("三个输出的锚点数 N 不一致");
      int nc = cfg.num_classes > 0 ? cfg.num_classes : metas[ci].c;
      if (nc != metas[ci].c) return fail("num_classes 与 cls 输出通道数不一致");
      nc_ = nc; nk_ = metas[ki].c / 3; layout_ = Layout::POSE3;
      flat_box_ = bi; flat_cls_ = ci; flat_kpt_ = ki;
      cfg_.box_format = BoxFormat::XYXY;
    } else {
      return fail("3 维输出的个数应为 1、2 或 3,实际 " + std::to_string(metas.size()));
    }
    if (cfg_.box_format == BoxFormat::LTRB || (layout_ == Layout::POSE3 && !cfg_.kpt_decoded)) {  // 需要锚点表:stride 8/16/32 依次排列
      const int n = metas[flat_box_].w;
      for (int s : {8, 16, 32}) {
        if (in_w % s || in_h % s) return fail("输入尺寸不是 32 的倍数,无法生成 LTRB 锚点");
        for (int y = 0; y < in_h / s; ++y)
          for (int x = 0; x < in_w / s; ++x) { ax_.push_back((int16_t)x); ay_.push_back((int16_t)y); ast_.push_back((uint8_t)s); }
      }
      if ((int)ax_.size() != n) return fail("LTRB 锚点数 " + std::to_string(ax_.size()) + " 与输出 N=" + std::to_string(n) + " 不符");
    }
    return true;
  }

  // ===================== 4 维输出:BRANCH =====================
  for (const auto& m : metas) if (m.dtype != DType::I8) return fail("BRANCH 布局只支持 INT8 输出");
  int nc = cfg.num_classes;
  if (nc <= 0) {
    for (const auto& m : metas) {
      if (m.c == 4 || m.c == 1) continue;
      if (nc <= 0) nc = m.c;
      else if (nc != m.c) return fail("无法推断类别数:出现多个不同的通道数");
    }
  }
  if (nc <= 0 || nc == 4 || nc == 1) return fail("无法确定类别数(或与 box/sum 通道数冲突),请用 --nc 指定");
  nc_ = nc;

  std::map<int, Branch> by_h;
  for (int i = 0; i < (int)metas.size(); ++i) {
    const TensorMeta& m = metas[i];
    auto it = by_h.find(m.h);
    if (it == by_h.end()) {
      Branch nb; nb.h = m.h; nb.w = m.w;
      it = by_h.emplace(m.h, nb).first;
    }
    Branch& b = it->second;
    if (b.w != m.w) return fail("同一尺度的输出宽度不一致");
    if (m.c == 4) { if (b.box >= 0) return fail("同一尺度出现多个 4 通道输出"); b.box = i; }
    else if (m.c == nc) { if (b.cls >= 0) return fail("同一尺度出现多个类别输出"); b.cls = i; }
    else if (m.c == 1) { b.sum = i; }
    else return fail("输出 " + std::to_string(i) + " 通道数 " + std::to_string(m.c) +
                     " 无法识别(期望 4 / " + std::to_string(nc) + " / 1)。请用 --info 查看实际输出");
  }
  for (auto& kv : by_h) {
    Branch b = kv.second;
    if (b.box < 0 || b.cls < 0) return fail("尺度 h=" + std::to_string(b.h) + " 缺少 box 或 cls 输出");
    if (in_h % b.h != 0 || in_w % b.w != 0 || in_h / b.h != in_w / b.w)
      return fail("输出网格与输入尺寸不成整数 stride 关系");
    b.stride = in_h / b.h;
    branches_.push_back(b);
  }
  std::sort(branches_.begin(), branches_.end(),
            [](const Branch& a, const Branch& b) { return a.stride < b.stride; });
  layout_ = Layout::BRANCH;
  return true;
}

std::string Yolo26Post::describe() const {
  char buf[200];
  std::string s;
  const char* bf = cfg_.box_format == BoxFormat::XYXY ? "xyxy" : cfg_.box_format == BoxFormat::XYWH ? "xywh" : "ltrb";
  switch (layout_) {
    case Layout::SPLIT2:
      std::snprintf(buf, sizeof buf, "  布局 SPLIT2(box=out%d [1,4,N], cls=out%d [1,%d,N]),框格式 xyxy,num_classes=%d\n",
                    flat_box_, flat_cls_, nc_, nc_);
      return buf;
    case Layout::CONCAT:
      std::snprintf(buf, sizeof buf, "  布局 CONCAT(out0 [1,4+%d,N]),框格式 %s,num_classes=%d\n", nc_, bf, nc_);
      return buf;
    case Layout::POSE3:
      std::snprintf(buf, sizeof buf, "  布局 POSE3(box=out%d [1,4,N], cls=out%d [1,%d,N], kpt=out%d [1,%d,N] = %d 个关键点,%s),num_classes=%d\n",
                    flat_box_, flat_cls_, nc_, flat_kpt_, nk_ * 3, nk_, cfg_.kpt_decoded ? "已解码 x,y,vis" : "原始 dx,dy,vis_logit", nc_);
      return buf;
    case Layout::BRANCH:
      std::snprintf(buf, sizeof buf, "  布局 BRANCH(%zu 个尺度),框为 ltrb,num_classes=%d\n", branches_.size(), nc_);
      s = buf;
      for (const auto& b : branches_) {
        std::string sm = b.sum >= 0 ? "out" + std::to_string(b.sum) : "none";
        std::snprintf(buf, sizeof buf, "    stride %-2d grid %dx%d  box=out%d cls=out%d sum=%s\n", b.stride, b.h, b.w,
                      b.box, b.cls, sm.c_str());
        s += buf;
      }
      return s;
    default: return "  (未配置)\n";
  }
}

// ------------------------------------------------------------------ BRANCH
void Yolo26Post::run_branch(const std::vector<QTensor>& outs, std::vector<Det>& cand) const {
  const int nc = nc_;
  for (const Branch& b : branches_) {
    const QTensor& bx = outs[b.box];
    const QTensor& cl = outs[b.cls];
    const int bws = bx.w_stride ? bx.w_stride : bx.w;
    const int cws = cl.w_stride ? cl.w_stride : cl.w;
    const int plane_b = bx.h * bws;
    const int plane_c = cl.h * cws;

    float thr_val = cfg_.cls_sigmoid ? std::log(cfg_.conf / (1.f - cfg_.conf)) : cfg_.conf;
    int thr_cls = quant_thr(thr_val, cl.scale, cl.zp);  // 阈值转到量化域,先比较 int8
    if (thr_cls > 127) continue;
    if (thr_cls < -128) thr_cls = -128;

    const int8_t* sum = nullptr;
    int sws = 0, thr_sum = -128;
    if (b.sum >= 0 && cfg_.use_score_sum && !cfg_.cls_sigmoid) {
      const QTensor& s = outs[b.sum];
      sum = s.data;
      sws = s.w_stride ? s.w_stride : s.w;
      thr_sum = quant_thr(cfg_.conf, s.scale, s.zp) - 1;  // -1:留一格量化误差余量
      if (thr_sum > 127) continue;
      if (thr_sum < -128) thr_sum = -128;
    }

    for (int h = 0; h < b.h; ++h) {
      for (int w = 0; w < b.w; ++w) {
        if (sum && (int)sum[h * sws + w] < thr_sum) continue;
        const int ic = h * cws + w;
        int best = -128, bc = 0;
        for (int c = 0; c < nc; ++c) {
          int v = cl.data[c * plane_c + ic];
          if (v > best) { best = v; bc = c; }
        }
        if (best < thr_cls) continue;
        float score = ((float)best - (float)cl.zp) * cl.scale;
        if (cfg_.cls_sigmoid) score = 1.f / (1.f + std::exp(-score));

        const int ib = h * bws + w;
        float l = deq(bx.data[0 * plane_b + ib], bx), t = deq(bx.data[1 * plane_b + ib], bx);
        float r = deq(bx.data[2 * plane_b + ib], bx), bt = deq(bx.data[3 * plane_b + ib], bx);
        const float cx = (float)w + 0.5f, cy = (float)h + 0.5f, st = (float)b.stride;
        Det d{(cx - l) * st, (cy - t) * st, (cx + r) * st, (cy + bt) * st, score, bc};
        cand.push_back(d);
      }
    }
  }
}

// ------------------------------------------------------------------ SPLIT2 / CONCAT / POSE3
void Yolo26Post::run_flat(const std::vector<QTensor>& outs, std::vector<Det>& cand) const {
  const QTensor& ct = outs[flat_cls_];
  const QTensor& bt = outs[flat_box_];
  const int n = bt.w;                                    // 锚点数
  const int cplane = ct.h * (ct.w_stride ? ct.w_stride : ct.w);
  const int bplane = bt.h * (bt.w_stride ? bt.w_stride : bt.w);
  const bool i8 = ct.dtype == DType::I8;

  const float thr_val = cfg_.cls_sigmoid ? std::log(cfg_.conf / (1.f - cfg_.conf)) : cfg_.conf;
  thread_local std::vector<int8_t> best8;
  thread_local std::vector<float> bestf;
  thread_local std::vector<uint8_t> bcls;
  bcls.assign((size_t)n, 0);
  int thr_cls = 0;

  if (i8) {
    // INT8:阈值转到量化域,类别通道连续 [c][N],外层按类别、内层按锚点扫描
    thr_cls = quant_thr(thr_val, ct.scale, ct.zp);
    if (thr_cls > 127) return;
    if (thr_cls < -128) thr_cls = -128;
    best8.assign((size_t)n, -128);
    for (int c = 0; c < nc_; ++c) {
      const int8_t* p = ct.data + (size_t)(cls_ch_off_ + c) * cplane;
      int a = 0;
#ifdef YOLO_HAVE_NEON
      // 一次 16 个锚点;严格大于 => 并列时保留较小的类别下标(与标量一致)
      const uint8x16_t cidx = vdupq_n_u8((uint8_t)c);
      for (; a + 16 <= n; a += 16) {
        const int8x16_t v = vld1q_s8(p + a);
        const int8x16_t b = vld1q_s8(best8.data() + a);
        const uint8x16_t gt = vcgtq_s8(v, b);
        vst1q_s8(best8.data() + a, vmaxq_s8(b, v));
        vst1q_u8(bcls.data() + a, vbslq_u8(gt, cidx, vld1q_u8(bcls.data() + a)));
      }
#endif
      for (; a < n; ++a)
        if (p[a] > best8[a]) { best8[a] = p[a]; bcls[a] = (uint8_t)c; }
    }
  } else {
    bestf.assign((size_t)n, -INFINITY);
    for (int c = 0; c < nc_; ++c) {
      const size_t base = (size_t)(cls_ch_off_ + c) * cplane;
      for (int a = 0; a < n; ++a) {
        const float v = rd(ct, base + (size_t)a);
        if (v > bestf[a]) { bestf[a] = v; bcls[a] = (uint8_t)c; }
      }
    }
  }

  for (int a = 0; a < n; ++a) {
    float score;
    if (i8) {
      if ((int)best8[a] < thr_cls) continue;
      score = deq(best8[a], ct);
    } else {
      if (!(bestf[a] > thr_val)) continue;    // 与参考实现 scores > conf 一致,同时过滤 NaN
      score = bestf[a];
    }
    if (cfg_.cls_sigmoid) score = 1.f / (1.f + std::exp(-score));

    const float v0 = rd(bt, (size_t)(box_ch_off_ + 0) * bplane + a), v1 = rd(bt, (size_t)(box_ch_off_ + 1) * bplane + a);
    const float v2 = rd(bt, (size_t)(box_ch_off_ + 2) * bplane + a), v3 = rd(bt, (size_t)(box_ch_off_ + 3) * bplane + a);
    Det d{0, 0, 0, 0, score, (int)bcls[a]};
    switch (cfg_.box_format) {
      case BoxFormat::XYXY: d.x1 = v0; d.y1 = v1; d.x2 = v2; d.y2 = v3; break;
      case BoxFormat::XYWH: d.x1 = v0 - v2 * 0.5f; d.y1 = v1 - v3 * 0.5f; d.x2 = v0 + v2 * 0.5f; d.y2 = v1 + v3 * 0.5f; break;
      case BoxFormat::LTRB: {
        const float cx = (float)ax_[a] + 0.5f, cy = (float)ay_[a] + 0.5f, st = (float)ast_[a];
        d.x1 = (cx - v0) * st; d.y1 = (cy - v1) * st; d.x2 = (cx + v2) * st; d.y2 = (cy + v3) * st;
        break;
      }
    }
    if (layout_ == Layout::POSE3) {
      const QTensor& kt = outs[flat_kpt_];
      const int kplane = kt.h * (kt.w_stride ? kt.w_stride : kt.w);
      d.nk = nk_;
      if (cfg_.kpt_decoded) {                 // Reshape_10:已解码,x/y 为输入坐标系像素,vis 已 sigmoid
        for (int k = 0; k < nk_; ++k) {
          d.kx[k] = rd(kt, (size_t)(3 * k + 0) * kplane + a);
          d.ky[k] = rd(kt, (size_t)(3 * k + 1) * kplane + a);
          d.kv[k] = rd(kt, (size_t)(3 * k + 2) * kplane + a);
        }
      } else {                                // Concat_2:原始输出,CPU 解码
        const float gx = (float)ax_[a] + 0.5f, gy = (float)ay_[a] + 0.5f, st = (float)ast_[a];
        for (int k = 0; k < nk_; ++k) {
          d.kx[k] = (rd(kt, (size_t)(3 * k + 0) * kplane + a) + gx) * st;
          d.ky[k] = (rd(kt, (size_t)(3 * k + 1) * kplane + a) + gy) * st;
          d.kv[k] = 1.f / (1.f + std::exp(-rd(kt, (size_t)(3 * k + 2) * kplane + a)));
        }
      }
    }
    cand.push_back(d);
  }
}

// ------------------------------------------------------------------ run
void Yolo26Post::run(const std::vector<QTensor>& outs, const Letterbox& lb, std::vector<Det>& dets) const {
  dets.clear();
  std::vector<Det> cand;
  cand.reserve(256);
  if (layout_ == Layout::BRANCH) run_branch(outs, cand);
  else if (layout_ == Layout::SPLIT2 || layout_ == Layout::CONCAT || layout_ == Layout::POSE3) run_flat(outs, cand);
  else return;

  // 与 ultralytics 的顺序一致:先按分数全量排序,再 NMS(模型坐标系),NMS 之后才按 max_det 截断,最后还原坐标
  std::sort(cand.begin(), cand.end(), [](const Det& a, const Det& b) { return a.score > b.score; });
  const size_t maxd = (size_t)std::max(1, cfg_.topk);
  std::vector<Det> sel;
  if (!cfg_.nms) {
    if (cand.size() > maxd) cand.resize(maxd);
    sel.swap(cand);
  } else {
    std::vector<char> removed(cand.size(), 0);
    for (size_t i = 0; i < cand.size() && sel.size() < maxd; ++i) {
      if (removed[i]) continue;
      sel.push_back(cand[i]);
      for (size_t j = i + 1; j < cand.size(); ++j)
        if (!removed[j] && cand[j].cls == cand[i].cls && iou(cand[i], cand[j]) > cfg_.nms_iou) removed[j] = 1;
    }
  }
  dets.reserve(sel.size());
  for (Det& d : sel) if (restore(d, lb)) dets.push_back(d);
}
