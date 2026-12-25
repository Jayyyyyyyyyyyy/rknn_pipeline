// 合成数据单测:验证 解码 / letterbox 还原 / 量化域阈值 / Top-K / 可选 NMS。x86 可直接编译运行。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "yolo26_post.h"

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)
static bool near_(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

struct T {
  std::vector<int8_t> d; int c, h, w; float scale; int zp;
  T(int c_, int h_, int w_, float s, int z, int fill) : d((size_t)c_ * h_ * w_, (int8_t)fill), c(c_), h(h_), w(w_), scale(s), zp(z) {}
  int8_t& at(int ch, int y, int x) { return d[((size_t)ch * h + y) * w + x]; }
  QTensor q() const { QTensor t; t.data = d.data(); t.c = c; t.h = h; t.w = w; t.w_stride = w; t.zp = zp; t.scale = scale; return t; }
};
static int8_t qv(float v, float s, int z) { return (int8_t)std::lround(v / s + z); }

int main() {
  const int nc = 15, S = 640;
  const float cs = 1.f / 255.f, ss = 0.06f, bs = 0.1f;
  std::vector<T> box, cls, sum;
  box.reserve(3); cls.reserve(3); sum.reserve(3);
  for (int st : {8, 16, 32}) {
    int g = S / st;
    box.emplace_back(4, g, g, bs, 0, 0);
    cls.emplace_back(nc, g, g, cs, -128, -128);
    sum.emplace_back(1, g, g, ss, -128, -128);
  }
  // 输出顺序故意打乱(box/cls/sum 交错 + 尺度乱序),验证按通道数自动识别
  std::vector<T*> order = {&sum[2], &box[2], &cls[2], &cls[0], &sum[0], &box[0], &box[1], &sum[1], &cls[1]};

  auto put = [&](int bi, int y, int x, int c, float score, float l, float t, float r, float b) {
    cls[bi].at(c, y, x) = qv(score, cs, -128);
    sum[bi].at(0, y, x) = qv(score, ss, -128);
    box[bi].at(0, y, x) = qv(l, bs, 0); box[bi].at(1, y, x) = qv(t, bs, 0);
    box[bi].at(2, y, x) = qv(r, bs, 0); box[bi].at(3, y, x) = qv(b, bs, 0);
  };
  put(2, 10, 12, 5, 0.90f, 2, 2, 3, 3);   // stride32, cls5
  put(2, 10, 13, 5, 0.80f, 2, 2, 3, 3);   // 相邻重复框(NMS 应去掉)
  put(0, 40, 40, 1, 0.30f, 1, 1, 1, 1);   // stride8, cls1, 低分
  put(1, 5, 5, 3, 0.10f, 1, 1, 1, 1);     // 低于阈值,必须被过滤

  Letterbox lb; lb.src_w = 1920; lb.src_h = 1080; lb.dst_w = lb.dst_h = S;
  lb.sx = lb.sy = 1.f / 3.f; lb.pad_x = 0; lb.pad_y = 140;

  std::vector<TensorMeta> metas; std::vector<QTensor> outs;
  for (T* t : order) { metas.push_back({t->c, t->h, t->w}); outs.push_back(t->q()); }

  PostConfig cfg; cfg.num_classes = nc; cfg.conf = 0.25f; cfg.topk = 100;
  Yolo26Post post; std::string err;
  CHECK(post.setup(metas, S, S, cfg, &err));
  std::fprintf(stderr, "%s", post.describe().c_str());

  std::vector<Det> dets;
  // 默认自动:检测布局 NMS 开启,相邻重复框被去掉 -> 2 个
  post.run(outs, lb, dets);
  CHECK(dets.size() == 2);
  CHECK(dets[0].cls == 5 && near_(dets[0].score, 0.90f, 0.01f));
  // stride32 (h=10,w=12): x1=(12.5-2)*32=336 -> 336*3=1008 ; y1=(10.5-2)*32=272 -> (272-140)*3=396
  CHECK(near_(dets[0].x1, 1008, 4)); CHECK(near_(dets[0].y1, 396, 4));
  CHECK(near_(dets[0].x2, 1488, 4)); CHECK(near_(dets[0].y2, 876, 4));
  CHECK(dets[1].cls == 1);

  cfg.nms = false; CHECK(post.setup(metas, S, S, cfg, &err));
  post.run(outs, lb, dets);
  CHECK(dets.size() == 3);  // 显式关闭才保留重复框

  cfg.nms = true; cfg.topk = 1; CHECK(post.setup(metas, S, S, cfg, &err));
  post.run(outs, lb, dets);
  CHECK(dets.size() == 1 && dets[0].cls == 5);

  // 缺 sum 分支(6 输出)也应工作
  cfg.topk = 100; std::vector<TensorMeta> m6; std::vector<QTensor> o6;
  for (size_t i = 0; i < metas.size(); ++i) if (metas[i].c != 1) { m6.push_back(metas[i]); o6.push_back(outs[i]); }
  CHECK(post.setup(m6, S, S, cfg, &err));
  post.run(o6, lb, dets);
  CHECK(dets.size() == 2);  // NMS 开启:重复框被合并

  // ---------------- SPLIT2 / CONCAT(输入 64x64,锚点数 8*8+4*4+2*2=84,letterbox 为恒等)----------------
  {
    const int S2 = 64, N = 84;
    Letterbox id; id.src_w = id.src_h = id.dst_w = id.dst_h = S2; id.sx = id.sy = 1.f;
    auto fillbox = [&](T& t, int off, int a, float x1, float y1, float x2, float y2, float sc) {
      t.at(off + 0, 0, a) = qv(x1, sc, 0); t.at(off + 1, 0, a) = qv(y1, sc, 0);
      t.at(off + 2, 0, a) = qv(x2, sc, 0); t.at(off + 3, 0, a) = qv(y2, sc, 0);
    };
    // SPLIT2:box 在前 cls 在后(顺序故意与 zoo 相反),num_classes 自动推断
    T sbox(4, 1, N, 0.5f, 0, 0), scls(15, 1, N, 1.f / 255.f, -128, -128);
    fillbox(sbox, 0, 26, 12, 16, 28, 40, 0.5f);
    scls.at(4, 0, 26) = qv(0.9f, 1.f / 255.f, -128);
    std::vector<TensorMeta> m2 = {{4, 1, N}, {15, 1, N}};
    std::vector<QTensor> o2 = {sbox.q(), scls.q()};
    PostConfig c2; c2.conf = 0.25f; c2.num_classes = 0;
    Yolo26Post p2;
    CHECK(p2.setup(m2, S2, S2, c2, &err));
    CHECK(p2.layout() == Yolo26Post::Layout::SPLIT2 && p2.num_classes() == 15);
    p2.run(o2, id, dets);
    CHECK(dets.size() == 1 && dets[0].cls == 4 && near_(dets[0].score, 0.9f, 0.01f));
    CHECK(near_(dets[0].x1, 12, 0.6f) && near_(dets[0].y1, 16, 0.6f) && near_(dets[0].x2, 28, 0.6f) && near_(dets[0].y2, 40, 0.6f));
    std::swap(m2[0], m2[1]); std::swap(o2[0], o2[1]);   // 反过来也应识别
    CHECK(p2.setup(m2, S2, S2, c2, &err));
    p2.run(o2, id, dets);
    CHECK(dets.size() == 1 && dets[0].cls == 4);

    // CONCAT:单输出 (1,19,N),三种框格式
    auto concat_case = [&](BoxFormat bf, int anchor, float a0, float a1, float a2, float a3,
                           float ex1, float ey1, float ex2, float ey2) {
      T t(19, 1, N, 0.5f, 0, 0);
      fillbox(t, 0, anchor, a0, a1, a2, a3, 0.5f);
      t.at(4 + 7, 0, anchor) = qv(1.0f, 0.5f, 0);  // cls 7,score 1.0
      std::vector<TensorMeta> m = {{19, 1, N}}; std::vector<QTensor> o = {t.q()};
      PostConfig c; c.conf = 0.25f; c.box_format = bf;
      Yolo26Post p; std::string e;
      CHECK(p.setup(m, S2, S2, c, &e));
      CHECK(p.layout() == Yolo26Post::Layout::CONCAT && p.num_classes() == 15);
      std::vector<Det> d; p.run(o, id, d);
      CHECK(d.size() == 1 && d[0].cls == 7);
      CHECK(near_(d[0].x1, ex1, 0.6f) && near_(d[0].y1, ey1, 0.6f) && near_(d[0].x2, ex2, 0.6f) && near_(d[0].y2, ey2, 0.6f));
    };
    concat_case(BoxFormat::XYXY, 26, 12, 16, 28, 40, 12, 16, 28, 40);
    concat_case(BoxFormat::XYWH, 26, 20, 28, 16, 24, 12, 16, 28, 40);
    // LTRB:stride16 网格 4x4,锚点偏移 64,cell(y=1,x=2)=70;l=t=r=b=1 -> (2.5-1)*16=24, (1.5-1)*16=8, 56, 40
    concat_case(BoxFormat::LTRB, 70, 1, 1, 1, 1, 24, 8, 56, 40);
    // 通道数不匹配时必须报错
    std::vector<TensorMeta> bad = {{19, 1, N}}; PostConfig cb; cb.num_classes = 10;
    CHECK(!p2.setup(bad, S2, S2, cb, &err));
  }

  std::fprintf(stderr, "test_post: ALL PASSED\n");
  return 0;
}
