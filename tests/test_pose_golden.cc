// pose 后处理 golden 测试:用真实 yolo26n-pose.onnx 跑出的中间张量(见 tools/make_pose_golden.py),
// 经 Yolo26Post 解码后,必须和模型自带 end2end 输出(output0: box4+score+cls+17*(x,y,v))逐行吻合。
// 两组数据:int8_raw(INT8 + 原始关键点)与 fp16_decoded(FP16 + 已解码关键点,即混合量化的输出形式)。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "yolo26_post.h"

#ifndef GOLDEN_DIR
#define GOLDEN_DIR "tests/golden"
#endif
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "无法打开 %s\n", p.c_str()); std::exit(2); }
  std::vector<uint8_t> b((size_t)f.tellg()); f.seekg(0); f.read((char*)b.data(), (std::streamsize)b.size());
  return b;
}

struct Blob { std::string tag; int c = 0, n = 0; DType dt = DType::I8; float scale = 1; int zp = 0; std::vector<uint8_t> data; };

static void run_set(const std::string& dir, bool decoded, float tol_box, float tol_kpt, float tol_vis, float tol_score) {
  std::vector<Blob> blobs;
  std::ifstream meta(dir + "/meta.txt");
  std::string line;
  while (std::getline(meta, line)) {
    std::istringstream is(line); Blob b; std::string dt;
    is >> b.tag >> b.c >> b.n >> dt >> b.scale >> b.zp;
    b.dt = dt == "i8" ? DType::I8 : DType::F16;
    b.data = read_all(dir + "/" + b.tag + ".bin");
    blobs.push_back(std::move(b));
  }
  CHECK(blobs.size() == 3);
  std::swap(blobs[0], blobs[2]);          // 顺序打乱成 kpt, score, box,验证按通道数识别
  std::vector<TensorMeta> metas; std::vector<QTensor> outs;
  for (auto& b : blobs) {
    TensorMeta m; m.c = b.c; m.h = 1; m.w = b.n; m.dtype = b.dt; metas.push_back(m);
    QTensor q; q.data = (const int8_t*)b.data.data(); q.dtype = b.dt; q.c = b.c; q.h = 1; q.w = b.n; q.w_stride = b.n; q.zp = b.zp; q.scale = b.scale;
    outs.push_back(q);
  }
  PostConfig cfg; cfg.conf = 0.0f; cfg.topk = 300; cfg.nms = 0; cfg.kpt_decoded = decoded;
  Yolo26Post post; std::string err;
  CHECK(post.setup(metas, 640, 640, cfg, &err));
  CHECK(post.layout() == Yolo26Post::Layout::POSE3 && post.num_kpts() == 17 && post.num_classes() == 1);
  Letterbox lb; lb.src_w = lb.src_h = lb.dst_w = lb.dst_h = 640; lb.sx = lb.sy = 1.f;
  std::vector<Det> dets; post.run(outs, lb, dets);
  CHECK(dets.size() == 300);

  auto eb = read_all(dir + "/expected.f32");
  const int rows = (int)(eb.size() / (57 * 4));
  const float* ex = (const float*)eb.data();
  float mb = 0, mk = 0, mv = 0, ms = 0;
  const int check_n = 30;
  for (int i = 0; i < check_n; ++i) {
    const Det& d = dets[i];
    int best = -1; float bd = 1e30f;
    for (int r = 0; r < rows; ++r) {
      const float* e = ex + r * 57;
      float dist = std::fabs(std::min(std::max(e[0], 0.f), 640.f) - d.x1) + std::fabs(std::min(std::max(e[1], 0.f), 640.f) - d.y1) + std::fabs(std::min(std::max(e[2], 0.f), 640.f) - d.x2) + std::fabs(std::min(std::max(e[3], 0.f), 640.f) - d.y2);
      if (dist < bd) { bd = dist; best = r; }
    }
    const float* e = ex + best * 57;
    auto cl = [](float v) { return std::min(std::max(v, 0.f), 640.f); };   // 后处理会把坐标裁剪到图像范围
    float eb4 = std::max(std::max(std::fabs(cl(e[0]) - d.x1), std::fabs(cl(e[1]) - d.y1)), std::max(std::fabs(cl(e[2]) - d.x2), std::fabs(cl(e[3]) - d.y2)));
    float ek = 0, ev = 0;
    for (int k = 0; k < 17; ++k) {
      ek = std::max(ek, std::max(std::fabs(cl(e[6 + 3 * k]) - d.kx[k]), std::fabs(cl(e[7 + 3 * k]) - d.ky[k])));
      ev = std::max(ev, std::fabs(e[8 + 3 * k] - d.kv[k]));
    }
    mb = std::max(mb, eb4); mk = std::max(mk, ek); mv = std::max(mv, ev); ms = std::max(ms, std::fabs(e[4] - d.score));
  }
  std::fprintf(stderr, "[%s] top-%d 与 ONNX output0 的最大误差: box=%.3fpx kpt=%.3fpx vis=%.4f score=%.2e\n",
               dir.substr(dir.find_last_of('/') + 1).c_str(), check_n, mb, mk, mv, ms);
  CHECK(mb <= tol_box); CHECK(mk <= tol_kpt); CHECK(mv <= tol_vis); CHECK(ms <= tol_score);
}

// 与用户验证过的 Python 参考实现(infer_yolo26_pose_video.py 的 postprocess)对拍:
// 阈值 → NMS(0.7) → max_det(300) → 官方坐标还原(含 clip 到 [0,W]x[0,H])
static void run_ref(const std::string& dir, int W, int H, float conf, const char* tag) {
  std::vector<Blob> blobs;
  std::ifstream meta(dir + "/meta.txt"); std::string line;
  while (std::getline(meta, line)) {
    std::istringstream is(line); Blob b; std::string dt;
    is >> b.tag >> b.c >> b.n >> dt >> b.scale >> b.zp;
    b.dt = DType::F16; b.data = read_all(dir + "/" + b.tag + ".bin"); blobs.push_back(std::move(b));
  }
  std::vector<TensorMeta> metas; std::vector<QTensor> outs;
  for (auto& b : blobs) {
    TensorMeta m; m.c = b.c; m.h = 1; m.w = b.n; m.dtype = DType::F16; metas.push_back(m);
    QTensor q; q.data = (const int8_t*)b.data.data(); q.dtype = DType::F16; q.c = b.c; q.h = 1; q.w = b.n; q.w_stride = b.n; outs.push_back(q);
  }
  PostConfig cfg; cfg.conf = conf;                    // nms / iou / max_det 用 POSE3 的自动默认值(开 / 0.7 / 300)
  Yolo26Post post; std::string err;
  CHECK(post.setup(metas, 640, 640, cfg, &err));
  // 与 RGA letterbox 一致的几何:等比缩放到宽 640,上下各补 pad_y(这两个分辨率下与 ultralytics 的 pad 完全相同)
  Letterbox lb; lb.src_w = W; lb.src_h = H; lb.dst_w = lb.dst_h = 640;
  lb.sx = lb.sy = 640.f / (float)W; lb.pad_x = 0; lb.pad_y = (640 - (int)std::lround(H * 640.0 / W)) / 2;
  std::vector<Det> dets; post.run(outs, lb, dets);

  auto rb = read_all(dir + "/ref_" + std::to_string(W) + "x" + std::to_string(H) + "_" + tag + ".f32");
  const int rows = (int)(rb.size() / (56 * 4));
  const float* r = (const float*)rb.data();
  std::fprintf(stderr, "[ref %dx%d conf>%g] C++ %zu 个目标,Python 参考 %d 个", W, H, conf, dets.size(), rows);
  CHECK((int)dets.size() == rows);
  float mb = 0, mk = 0, mv = 0, ms = 0;
  for (size_t i = 0; i < dets.size(); ++i) {
    const Det& d = dets[i];
    int best = -1; float bd = 1e30f;
    for (int j = 0; j < rows; ++j) {
      const float* e = r + j * 56;
      float dist = std::fabs(e[0] - d.x1) + std::fabs(e[1] - d.y1) + std::fabs(e[2] - d.x2) + std::fabs(e[3] - d.y2);
      if (dist < bd) { bd = dist; best = j; }
    }
    const float* e = r + best * 56;
    mb = std::max(mb, std::max(std::max(std::fabs(e[0] - d.x1), std::fabs(e[1] - d.y1)), std::max(std::fabs(e[2] - d.x2), std::fabs(e[3] - d.y2))));
    ms = std::max(ms, std::fabs(e[4] - d.score));
    for (int k = 0; k < 17; ++k) {
      mk = std::max(mk, std::max(std::fabs(e[5 + 3 * k] - d.kx[k]), std::fabs(e[6 + 3 * k] - d.ky[k])));
      mv = std::max(mv, std::fabs(e[7 + 3 * k] - d.kv[k]));
    }
  }
  std::fprintf(stderr, ";最大误差 box=%.4fpx kpt=%.4fpx vis=%.5f score=%.1e\n", mb, mk, mv, ms);
  CHECK(mb <= 0.05f); CHECK(mk <= 0.05f); CHECK(mv <= 1e-4f); CHECK(ms <= 1e-6f);
}

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : GOLDEN_DIR;
  run_set(root + "/int8_raw", false, 0.02f, 0.02f, 1e-3f, 1e-5f);   // 期望值由相同的反量化张量算出,应几乎逐位一致
  run_set(root + "/fp16_decoded", true, 0.6f, 0.6f, 0.003f, 1e-4f);
  run_ref(root + "/fp16_decoded", 1920, 1080, 2e-5f, "a");   // 有 NMS 去重
  run_ref(root + "/fp16_decoded", 1280, 720, 2e-5f, "a");    // 另一个分辨率的坐标还原
  run_ref(root + "/fp16_decoded", 1920, 1080, 1e-7f, "b");   // 候选很多,触发 max_det=300 截断
  std::fprintf(stderr, "test_pose_golden: ALL PASSED\n");
  return 0;
}
