#pragma once
// 把分割类别图(模型 letterbox 坐标系,mw x mh)按最近邻映射到原图并半透明叠加到 NV12 上。
// 仅用于可视化(CPU 逐像素,1080p 约几毫秒,单独计时);正式部署建议改用 RGA 放大着色。
#include <cstdint>
#include <vector>
#include "nv12_draw.h"
#include "yolo26_post.h"

inline void draw_seg_overlay(const Nv12View& im, const uint8_t* mask, int mw, int mh, const Letterbox& lb,
                             int skip_cls, int alpha /*0..256*/) {
  static const int rgb[10][3] = {{255, 0, 0}, {0, 200, 0}, {0, 80, 255}, {255, 220, 0}, {255, 0, 200},
                                 {0, 220, 220}, {255, 128, 0}, {150, 60, 220}, {160, 160, 160}, {255, 255, 255}};
  YUV pal[256];
  for (int c = 0; c < 256; ++c) pal[c] = rgb_to_yuv(rgb[c % 10][0], rgb[c % 10][1], rgb[c % 10][2]);
  thread_local std::vector<int> xmap, ymap;
  xmap.resize((size_t)im.w); ymap.resize((size_t)im.h);
  for (int x = 0; x < im.w; ++x) { int u = (int)((x + 0.5f) * lb.sx + (float)lb.pad_x); xmap[x] = u < 0 ? 0 : (u >= mw ? mw - 1 : u); }
  for (int y = 0; y < im.h; ++y) { int v = (int)((y + 0.5f) * lb.sy + (float)lb.pad_y); ymap[y] = v < 0 ? 0 : (v >= mh ? mh - 1 : v); }
  const int ia = 256 - alpha;
  uint8_t* uvbase = im.data + (size_t)im.stride * im.vstride;
  for (int y = 0; y < im.h; ++y) {
    const uint8_t* mrow = mask + (size_t)ymap[y] * mw;
    uint8_t* yrow = im.data + (size_t)y * im.stride;
    for (int x = 0; x < im.w; ++x) {
      const int c = mrow[xmap[x]];
      if (c == skip_cls) continue;
      yrow[x] = (uint8_t)((yrow[x] * ia + pal[c].y * alpha) >> 8);
    }
    if ((y & 1) == 0) {
      uint8_t* uv = uvbase + (size_t)(y / 2) * im.stride;
      for (int x = 0; x + 1 < im.w; x += 2) {
        const int c = mrow[xmap[x]];
        if (c == skip_cls) continue;
        uv[x] = (uint8_t)((uv[x] * ia + pal[c].u * alpha) >> 8);
        uv[x + 1] = (uint8_t)((uv[x + 1] * ia + pal[c].v * alpha) >> 8);
      }
    }
  }
}
