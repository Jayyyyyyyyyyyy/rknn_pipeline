#pragma once
// 输出帧的打包与画框。
// 重要:画框只在"打包后的独立拷贝"上进行,绝不修改 MPP 解码输出 buffer——
// 解码 buffer 同时是解码器的参考帧,原地画框会被后续帧的帧间预测拷贝,累积成重复的残影和花色。
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "nv12_draw.h"
#include "yolo26_post.h"

// 去 stride 拷贝:src(stride/vstride 对齐的 NV12)-> out(紧凑 NV12,每行 w 字节,Y 平面后紧跟 UV 平面)
inline void pack_nv12(const Nv12View& im, std::vector<uint8_t>& out) {
  out.resize((size_t)im.w * im.h * 3 / 2);
  uint8_t* d = out.data();
  for (int y = 0; y < im.h; ++y) std::memcpy(d + (size_t)y * im.w, im.data + (size_t)y * im.stride, (size_t)im.w);
  const uint8_t* uv = im.data + (size_t)im.stride * im.vstride;
  uint8_t* du = d + (size_t)im.w * im.h;
  for (int y = 0; y < im.h / 2; ++y) std::memcpy(du + (size_t)y * im.w, uv + (size_t)y * im.stride, (size_t)im.w);
}

inline void draw_dets(const Nv12View& im, const std::vector<Det>& dets, float kpt_conf) {
  const YUV white{235, 128, 128};
  // 线宽 / 半径公式与 ultralytics Annotator 相同;nearbyint 取偶数舍入,与 Python round() 一致
  const int lw = std::max((int)std::nearbyint((im.h + im.w) / 2.0 * 0.003), 2);
  const int radius = std::max((int)std::nearbyint((im.h + im.w) / 2.0 * 0.008), lw + 1);
  const int limb_w = (lw + 1) / 2;   // ceil(lw/2)
  for (size_t i = 0; i < dets.size(); ++i) {
    const Det& d = dets[i];
    const bool pose = d.nk > 0;
    const YUV c = pose ? pose_color((int)i) : class_color(d.cls);   // pose:按实例序号取色(Results.plot 同款)
    nv12_rect(im, (int)d.x1, (int)d.y1, (int)d.x2, (int)d.y2, lw, c);
    char buf[32];
    if (pose) std::snprintf(buf, sizeof buf, "%.2f", d.score);
    else std::snprintf(buf, sizeof buf, "%d %d", d.cls, (int)(d.score * 100));
    int ty = (int)d.y1 - 14; if (ty < 0) ty = (int)d.y1 + 4;
    nv12_text(im, (int)d.x1 + 4, ty, buf, 2, white, c);
    if (d.nk == 17) {                               // COCO 骨架:两端关键点可见度都 >= 阈值才连线
      for (int j = 0; j < 19; ++j) {
        const int a = kCocoSkeleton[j][0], b = kCocoSkeleton[j][1];
        if (d.kv[a] < kpt_conf || d.kv[b] < kpt_conf) continue;
        const uint8_t* lc = kPosePalette[kLimbColorIdx[j]];
        nv12_line(im, (int)d.kx[a], (int)d.ky[a], (int)d.kx[b], (int)d.ky[b], limb_w, rgb_to_yuv(lc[0], lc[1], lc[2]));
      }
    }
    for (int k = 0; k < d.nk; ++k) {                 // 关键点:实心圆,可见度低于阈值不画
      if (d.kv[k] < kpt_conf) continue;
      const uint8_t* kc = kPosePalette[kKptColorIdx[k < 17 ? k : 0]];
      nv12_circle(im, (int)d.kx[k], (int)d.ky[k], radius, rgb_to_yuv(kc[0], kc[1], kc[2]));
    }
  }
}

