// argmax 内核测试:标量 / NEON(x86 上为模拟,板上为真实 NEON)/ AUTO 与独立参考实现逐位比较。
// 覆盖:INT8 / FP16 / FP32,多种类别数,行宽不是 16/8 的倍数(尾部处理),w_stride > w,大量并列值与极值。
// 重要:请在板上运行本测试 —— 那才是对真实 NEON 指令的验证。
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "half.h"
#include "seg_post.h"
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static uint32_t rng_state = 12345;
static uint32_t rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

int main() {
  std::fprintf(stderr, "NEON 编译进来了吗: %s(%s)\n", SegPost::neon_compiled() ? "是" : "否",
#if defined(__ARM_NEON)
               "真实 NEON"
#elif defined(SEG_NEON_EMU)
               "x86 模拟,仅验证算法逻辑"
#else
               "无"
#endif
  );
  const int ncs[] = {2, 5, 8, 17};
  const int hw[][2] = {{7, 19}, {4, 640}, {3, 16}, {5, 8}, {2, 1}, {6, 37}};
  const int pads[] = {0, 5};
  const float fvals[] = {-3.f, -2.f, -1.f, -0.5f, 0.5f, 1.f, 2.f, 3.f, 100.f, -100.f, 0.f};
  long cases = 0;
  for (DType dt : {DType::I8, DType::F16, DType::F32})
    for (int nc : ncs)
      for (auto& s : hw)
        for (int pad : pads) {
          const int h = s[0], w = s[1], ws = w + pad;
          const size_t plane = (size_t)h * ws, n = plane * nc;
          std::vector<uint8_t> buf(n * (dt == DType::I8 ? 1 : dt == DType::F16 ? 2 : 4));
          for (size_t i = 0; i < n; ++i) {
            const bool tie = (rnd() % 3) == 0;                       // 1/3 的位置用很小的取值集合,制造大量并列
            if (dt == DType::I8) ((int8_t*)buf.data())[i] = (int8_t)(tie ? (int)(rnd() % 3) - 1 : (int)(rnd() % 256) - 128);
            else {
              const float v = tie ? fvals[rnd() % 3 + 4] : fvals[rnd() % 11];
              if (dt == DType::F16) ((uint16_t*)buf.data())[i] = float_to_half(v);
              else ((float*)buf.data())[i] = v;
            }
          }
          QTensor t; t.data = (const int8_t*)buf.data(); t.dtype = dt; t.c = nc; t.h = h; t.w = w; t.w_stride = ws;
          // 独立参考:float 比较,严格大于(取最小下标)
          std::vector<uint8_t> ref((size_t)h * w), a((size_t)h * w), b((size_t)h * w), c((size_t)h * w);
          for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
              int bi = 0; float best = qtensor_read(t, (size_t)y * ws + x);
              for (int k = 1; k < nc; ++k) { const float v = qtensor_read(t, k * plane + (size_t)y * ws + x); if (v > best) { best = v; bi = k; } }
              ref[(size_t)y * w + x] = (uint8_t)bi;
            }
          argmax_channels(t, nc, h, w, a.data(), SegImpl::SCALAR);
          argmax_channels(t, nc, h, w, b.data(), SegImpl::NEON);    // 未编译 NEON 时自动退回标量
          argmax_channels(t, nc, h, w, c.data(), SegImpl::AUTO);
          CHECK(a == ref); CHECK(b == ref); CHECK(c == ref);
          ++cases;
        }
  // 采样 margin 网格:不改变 mask;margin = clamp((top1-top2)*scale*64, 0, 255)
  {
    const int c = 3, h = 5, w = 9, ws = 12;
    const size_t plane = (size_t)h * ws;
    std::vector<int8_t> buf(plane * c, 0);
    auto setv = [&](int ch, int y, int x, int8_t v) { buf[(size_t)ch * plane + (size_t)y * ws + x] = v; };
    setv(0, 0, 0, 30); setv(1, 0, 0, 10);   // diff=20 * 0.1 = 2.0 -> 128
    setv(1, 0, 8, 100);                      // diff=100 * 0.1 = 10 -> 饱和 255
    TensorMeta m; m.c = c; m.h = h; m.w = w;
    SegPost sp; std::string err;
    CHECK(sp.setup(m, w, h, &err));
    QTensor t; t.data = buf.data(); t.dtype = DType::I8; t.c = c; t.h = h; t.w = w;
    t.w_stride = ws; t.scale = 0.1f;
    const int st = SegPost::kMarginStride;
    const int gw = SegPost::margin_grid_dim(w, st), gh = SegPost::margin_grid_dim(h, st);
    CHECK(gw == 2 && gh == 1);
    std::vector<uint8_t> mask((size_t)h * w), mask2((size_t)h * w), marg((size_t)gw * gh, 0);
    sp.run(t, mask.data(), SegImpl::SCALAR);
    sp.run_with_margin(t, mask2.data(), marg.data(), st, SegImpl::SCALAR);
    CHECK(mask == mask2);
    CHECK(marg[0] == 128);
    CHECK(marg[1] == 255);
  }
  std::fprintf(stderr, "test_seg: ALL PASSED(%ld 组:3 种数据类型 × 4 种类别数 × 6 种尺寸 × 2 种 stride)\n", cases);
  return 0;
}
