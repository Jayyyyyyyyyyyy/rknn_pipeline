// 输出路径自检:合成一帧"带 stride 和垃圾填充"的 NV12(模拟 MPP 解码 buffer),
// 验证 pack_nv12 去 stride 正确、draw_dets 只改拷贝不改源 buffer、紧凑输出里没有 padding 垃圾。
// 运行后把紧凑 NV12 写到 /tmp/rk_m0_test_out.nv12,可用 tools/nv12_to_png.py 转成 PNG 肉眼检查颜色。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "output_utils.h"
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
  const int W = 1920, H = 1080, STRIDE = 2048, VSTRIDE = 1088;      // stride > W,模拟对齐;padding 填 0xEE
  std::vector<uint8_t> src((size_t)STRIDE * VSTRIDE * 3 / 2, 0xEE);
  // 测试图:横向 8 色条(上 2/3)+ 亮度渐变(下 1/3)
  const YUV bars[8] = {rgb_to_yuv(255,255,255), rgb_to_yuv(255,255,0), rgb_to_yuv(0,255,255), rgb_to_yuv(0,255,0),
                       rgb_to_yuv(255,0,255), rgb_to_yuv(255,0,0), rgb_to_yuv(0,0,255), rgb_to_yuv(0,0,0)};
  uint8_t* uv = src.data() + (size_t)STRIDE * VSTRIDE;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const bool bar = y < H * 2 / 3;
      const YUV c = bars[x * 8 / W];
      src[(size_t)y * STRIDE + x] = bar ? c.y : (uint8_t)(16 + 219 * x / W);
      if ((y & 1) == 0 && (x & 1) == 0) {
        uint8_t* p = uv + (size_t)(y / 2) * STRIDE + x;
        p[0] = bar ? c.u : 128; p[1] = bar ? c.v : 128;
      }
    }
  const std::vector<uint8_t> snapshot = src;

  Nv12View sv{src.data(), W, H, STRIDE, VSTRIDE};
  std::vector<uint8_t> packed;
  pack_nv12(sv, packed);
  CHECK(packed.size() == (size_t)W * H * 3 / 2);
  // 紧凑布局:逐行与源一致,且没有 padding 垃圾
  for (int y = 0; y < H; ++y) CHECK(std::memcmp(&packed[(size_t)y * W], &src[(size_t)y * STRIDE], (size_t)W) == 0);
  for (int y = 0; y < H / 2; ++y) CHECK(std::memcmp(&packed[(size_t)W * H + (size_t)y * W], uv + (size_t)y * STRIDE, (size_t)W) == 0);
  size_t garbage = 0; for (uint8_t v : packed) if (v == 0xEE) ++garbage;
  CHECK(garbage == 0);

  // 在拷贝上画 2 个 pose 目标
  std::vector<Det> dets(2);
  for (int i = 0; i < 2; ++i) {
    Det& d = dets[i]; d.cls = 0; d.nk = 17; d.score = 0.9f - 0.1f * i;
    d.x1 = 300.f + 700 * i; d.y1 = 150; d.x2 = 700.f + 700 * i; d.y2 = 950;
    const float cx = (d.x1 + d.x2) / 2;
    const float off[17][2] = {{0,-300},{-15,-320},{15,-320},{-35,-300},{35,-300},{-80,-200},{80,-200},{-110,-80},{110,-80},
                              {-120,40},{120,40},{-50,60},{50,60},{-55,230},{55,230},{-60,380},{60,380}};
    for (int k = 0; k < 17; ++k) { d.kx[k] = cx + off[k][0]; d.ky[k] = 500 + off[k][1]; d.kv[k] = (k == 9) ? 0.1f : 0.9f; }
  }
  Nv12View im{packed.data(), W, H, W, H};
  draw_dets(im, dets, 0.25f);

  CHECK(src == snapshot);                                   // 源 buffer(解码参考帧)一个字节都不能变
  size_t changed = 0; for (size_t i = 0; i < packed.size(); ++i) if (i < (size_t)W * H ? packed[i] != src[(i / W) * STRIDE + i % W] : false) ++changed;
  CHECK(changed > 5000);                                    // 画上了东西
  FILE* f = std::fopen("/tmp/rk_m0_test_out.nv12", "wb"); std::fwrite(packed.data(), 1, packed.size(), f); std::fclose(f);
  std::fprintf(stderr, "test_output: ALL PASSED(紧凑帧 %zu 字节,画框改动 Y 像素 %zu 个,源 buffer 未被修改)\n", packed.size(), changed);
  return 0;
}
