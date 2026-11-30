// track 单测:守住 bytetrack.h 的数学修复与跟踪行为语义(2026-11-27 排查沉淀)。
// 每个用例对应一次真实踩坑:
//   lap_min 符号反转(a=-cost 把最小代价变最大代价) —— 直接喂代价矩阵断言最优指派
//   Kalman P 更新 (K·S)·(K·S)^T=K·S²·K^T 首帧负定 / Q 秩1 / 噪声面积量纲 ——
//     20 帧匀速框断言 P 恒正定、ratio 不漂、速度收敛
//   行为层: 静止 id 稳定 / 交叉不换 id / 短遮挡同 id 恢复 / 过期后 id 永不复用
#include <cmath>
#include <cstdio>
#include <vector>

#include "yolo26_post.h"
#include "track/bytetrack.h"

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static Det mk_box(float x1, float y1, float x2, float y2, float score, int cls) {
  Det d;
  d.x1 = x1; d.y1 = y1; d.x2 = x2; d.y2 = y2;
  d.score = score; d.cls = cls;
  return d;  // tid=-1, nk=0 默认
}

// 1) lap_min: 最优指派(贪心按行会选错,最大代价 bug 更会选错)
static void test_lap_min() {
  std::vector<std::vector<float>> cost = {{0.1f, 0.2f}, {0.05f, 0.9f}};
  auto m = track::lap_min(cost, 0.95f);
  // 最优总代价 0.25 = {r0->c1, r1->c0};符号 bug 版返回 {r0->c0, r1->c1}
  CHECK(m[0] == 1 && m[1] == 0);
}

// 2) Kalman: 20 帧匀速右移,P 恒正定有限,ratio 不漂,速度收敛 ~30px/帧
static void test_kalman() {
  track::KalmanF kf;
  float b[4] = {1334.f, 431.f, 1634.f, 682.f};
  float c[4];
  track::xyxy_to_cxa_r(b, c);
  kf.init(c[0], c[1], c[2], c[3]);
  const float r0 = kf.x[3];
  for (int i = 0; i < 20; ++i) {
    kf.predict(1.f);
    b[0] += 30.f; b[2] += 30.f;  // 匀速右移,尺寸不变
    track::xyxy_to_cxa_r(b, c);
    kf.update(c);
    for (int d = 0; d < 8; ++d) {
      CHECK(std::isfinite(kf.P[d][d]));
      CHECK(kf.P[d][d] > 0.f);  // K·S²·K^T bug 首帧即负定
    }
    CHECK(std::isfinite(kf.x[0]) && std::isfinite(kf.x[3]));
  }
  CHECK(std::fabs(kf.x[3] - r0) < 0.05f);   // Q 秩1 bug 会让 ratio 乱跳
  CHECK(kf.x[4] > 20.f && kf.x[4] < 40.f);  // 噪声量纲 bug 会让速度不收敛
}

// 3) 静止框: 30 帧 id 不变,不新建
static void test_static_id() {
  track::TrackConfig c;
  track::ByteTracker tr(c, "t-static");
  int first = -1;
  for (long f = 1; f <= 30; ++f) {
    std::vector<Det> dets = {mk_box(100, 100, 200, 200, 0.9f, 5)};
    tr.update(dets, f);
    CHECK(dets[0].tid >= 0);
    if (f == 1) first = dets[0].tid;
    else CHECK(dets[0].tid == first);
  }
  CHECK(tr.total_ids() == 1);
}

// 4) 两框相向交叉: 全程 id 不互换、不新增(3px/帧,匈牙利全局最优解交叉)
static void test_cross_no_swap() {
  track::TrackConfig c;
  track::ByteTracker tr(c, "t-cross");
  int idA = -1, idB = -1;
  for (long f = 1; f <= 60; ++f) {
    const float off = 3.f * (float)(f - 1);
    std::vector<Det> dets = {mk_box(100 + off, 100, 200 + off, 200, 0.9f, 6),
                             mk_box(400 - off, 100, 500 - off, 200, 0.85f, 6)};
    tr.update(dets, f);
    if (f == 1) {
      idA = dets[0].tid; idB = dets[1].tid;
      CHECK(idA >= 0 && idB >= 0 && idA != idB);
    } else {
      CHECK(dets[0].tid == idA);
      CHECK(dets[1].tid == idB);
    }
  }
  CHECK(tr.total_ids() == 2);
}

// 5) 短遮挡(20 帧 < max_lost_s=1s@30fps): 恢复后同一 id(REACT 语义)
static void test_occlusion_react() {
  track::TrackConfig c;
  track::ByteTracker tr(c, "t-occl");
  int id1 = -1;
  for (long f = 1; f <= 20; ++f) {
    std::vector<Det> dets = {mk_box(100, 100, 200, 200, 0.9f, 5)};
    tr.update(dets, f);
    if (f == 1) id1 = dets[0].tid;
    else CHECK(dets[0].tid == id1);
  }
  for (long f = 21; f <= 40; ++f) {  // 遮挡:空帧
    std::vector<Det> empty;
    tr.update(empty, f);
  }
  for (long f = 41; f <= 45; ++f) {  // 复现:必须接回原 id
    std::vector<Det> dets = {mk_box(104, 104, 204, 204, 0.88f, 5)};
    tr.update(dets, f);
    CHECK(dets[0].tid == id1);
  }
}

// 6) 长消失(60 帧 > lost 窗口 30 帧): 轨迹过期,id 永不复用 → 新 id
static void test_expired_new_id() {
  track::TrackConfig c;
  track::ByteTracker tr(c, "t-expire");
  int id1 = -1;
  for (long f = 1; f <= 10; ++f) {
    std::vector<Det> dets = {mk_box(100, 100, 200, 200, 0.9f, 5)};
    tr.update(dets, f);
    if (f == 1) id1 = dets[0].tid;
  }
  for (long f = 11; f <= 70; ++f) {  // 60 帧空窗,轨迹在 seq=41 过期
    std::vector<Det> empty;
    tr.update(empty, f);
  }
  for (long f = 71; f <= 73; ++f) {
    std::vector<Det> dets = {mk_box(100, 100, 200, 200, 0.9f, 5)};
    tr.update(dets, f);
    CHECK(dets[0].tid != id1);  // 新 id,绝不复用
  }
  CHECK(tr.total_ids() == 2);
}

int main() {
  test_lap_min();
  test_kalman();
  test_static_id();
  test_cross_no_swap();
  test_occlusion_react();
  test_expired_new_id();
  std::printf("test_track OK (6 cases)\n");
  return 0;
}
