// depth 聚合单测:框内最近深度面 + letterbox 映射 + 无效值处理。
// depth_agg.h 是纯头文件(只依赖 Det/Letterbox),不需要 RKNN/MPP 即可编译运行。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "depth_agg.h"

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static bool near(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) <= eps; }

static void fill_rect(std::vector<uint16_t>& buf, int w, int x1, int y1, int x2, int y2, uint16_t v) {
  for (int y = y1; y <= y2; ++y)
    for (int x = x1; x <= x2; ++x) buf[(size_t)y * w + x] = v;
}

static DepthView view(std::vector<uint16_t>& buf, int w, int h, float sx = 1.f, float sy = 1.f,
                      int px = 0, int py = 0) {
  DepthView dv;
  dv.data = buf.data();
  dv.w = w;
  dv.h = h;
  dv.lb.sx = sx;
  dv.lb.sy = sy;
  dv.lb.pad_x = px;
  dv.lb.pad_y = py;
  dv.lb.src_w = w;
  dv.lb.src_h = h;
  dv.lb.dst_w = w;
  dv.lb.dst_h = h;
  return dv;
}

// 1) 全框均匀深度:cm -> m
static void test_uniform() {
  std::vector<uint16_t> buf(64 * 64, 250);
  auto dv = view(buf, 64, 64);
  CHECK(near(box_depth_meters(dv, 0, 0, 63, 63), 2.5f));
  CHECK(near(box_depth_meters(dv, 10, 10, 30, 30), 2.5f));
}

// 2) letterbox 映射:原图框先 sx/sy/pad 映射进深度图,再采样
static void test_letterbox() {
  std::vector<uint16_t> buf(128 * 128, 999);  // 背景 9.99m
  // 原图 (40,40)-(80,80) -> 深度图 x=20..30,y=30..40
  fill_rect(buf, 128, 20, 30, 30, 40, 700);
  auto dv = view(buf, 128, 128, 0.25f, 0.25f, 10, 20);
  CHECK(near(box_depth_meters(dv, 40, 40, 80, 80), 7.0f));
  // 同一深度图,框移到背景区域 -> 9.99m(证明映射生效,不是全图均值)
  CHECK(near(box_depth_meters(dv, 0, 0, 20, 20), 9.99f));
}

// 3) 取"最近且占比足够"的深度面,而不是众数/均值:
//    近处障碍只占 20% 时仍报近处 —— 众数会返回 4m 的背景,漏掉 STOP
static void test_nearest_surface() {
  std::vector<uint16_t> buf(100 * 100, 400);  // 4m 背景占 80%
  fill_rect(buf, 100, 0, 80, 99, 99, 150);    // 1.5m 障碍占 20%
  auto dv = view(buf, 100, 100);
  CHECK(near(box_depth_meters(dv, 0, 0, 99, 99), 1.5f));

  // 零星近点(<8% 且 <8 个样本)不拉近:2% 的 0.5m + 98% 的 5m -> 5m
  std::vector<uint16_t> b2(100 * 100, 500);
  fill_rect(b2, 100, 0, 0, 13, 13, 50);
  auto dv2 = view(b2, 100, 100);
  CHECK(near(box_depth_meters(dv2, 0, 0, 99, 99), 5.0f));
}

// 4) 0 = 无效:全 0 / 有效像素太少都返回 -1
static void test_invalid() {
  std::vector<uint16_t> zero(100 * 100, 0);
  auto dv0 = view(zero, 100, 100);
  CHECK(box_depth_meters(dv0, 0, 0, 99, 99) < 0.f);

  std::vector<uint16_t> sparse(100 * 100, 0);
  sparse[(size_t)10 * 100 + 10] = 300;  // 框内只有 1 个有效像素
  auto dv1 = view(sparse, 100, 100);
  CHECK(box_depth_meters(dv1, 5, 5, 15, 15) < 0.f);

  std::vector<uint16_t> tiny(100 * 100, 300);
  auto dv2 = view(tiny, 100, 100);
  CHECK(box_depth_meters(dv2, 10, 10, 11, 11) < 0.f);  // 框太小(<2px)
}

// 5) 大框采样有上限:640x640 全图结果不受采样数影响
static void test_large_box() {
  std::vector<uint16_t> buf(640 * 640, 123);
  auto dv = view(buf, 640, 640);
  CHECK(near(box_depth_meters(dv, 0, 0, 639, 639), 1.23f));
}

// 6) 两个深度面各占一半:固定分桶下取近的那个面
static void test_continuous_buckets() {
  std::vector<uint16_t> buf(200 * 200, 0);
  fill_rect(buf, 200, 0, 0, 199, 99, 500);    // 5.00m
  fill_rect(buf, 200, 0, 100, 199, 199, 800); // 8.00m
  auto dv = view(buf, 200, 200);
  CHECK(near(box_depth_meters(dv, 0, 0, 199, 199), 5.0f));
}

static void test_pair_freshness() {
  const int64_t M = 700000000LL;
  CHECK(depth_pair_fresh(1000000000LL, 900000000LL, 1000000000LL, M));   // skew100, age100
  CHECK(depth_pair_fresh(1000000000LL, 300000000LL, 1000000000LL, M));   // 边界内
  CHECK(!depth_pair_fresh(1020000000LL, 300000000LL, 1020000000LL, M));  // skew720 超窗
  CHECK(!depth_pair_fresh(1000000000LL, 1000000000LL, 1800000000LL, M)); // age800 过期
  CHECK(!depth_pair_fresh(0, 1000000000LL, 1000000000LL, M));
  CHECK(!depth_pair_fresh(1000000000LL, 1000000000LL, 1000000000LL, 0));
}

int main() {
  test_pair_freshness();
  test_uniform();
  test_letterbox();
  test_nearest_surface();
  test_invalid();
  test_large_box();
  test_continuous_buckets();
  std::puts("test_depth OK");
  return 0;
}
