#pragma once
// Lucas-Kanade 金字塔光流(仅 Y 平面,纯头文件,x86 可单测)。
// 眼镜相机运动位移大:Y 先 1/scale 下采样,再建 levels 层金字塔,粗层起步;
// 网格角点逐层细化,最后取全局位移中位数 + 内点率 —— 用一致性过滤局部运动
// (行人/车辆)与跟踪失败点。输出为上一帧 -> 当前帧的内容位移(源帧像素)。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

struct FlowMotion {
  bool ok = false;
  float dx = 0.f, dy = 0.f;  // 内容位移(源帧像素,右/下正)
  float inlier = 0.f;        // 与中值一致的内点占比
  int points = 0;            // 成功跟踪的点数
};

struct FlowParams {
  int scale = 4;                // Y 下采样倍数(LK 输入尺寸 = 帧 / scale)
  int levels = 3;               // 金字塔层数
  int win = 5;                  // 细层 LK 窗口(像素,奇数;粗层自动减 2)
  int iters = 3;                // 每层迭代上限
  float grad_min = 8.f;         // 网格点入选的最小梯度(|gx|+|gy|,0~255 灰度)
  float inlier_min = 0.40f;     // 内点率下限
  float max_disp_norm = 0.25f;  // 单帧位移上限(帧宽/帧高比例),超限视为无效
  int grid_x = 6, grid_y = 4;   // 特征网格(ROI: x 5%~95%, y 25%~95%)
};

class LkFlow {
 public:
  void configure(const FlowParams& p) {
    p_ = p;
    reset();
  }
  void reset() {
    pyr_.clear();
    cur_.clear();
    prev_pts_.clear();
    next_pts_.clear();
    guess_dx_ = guess_dy_ = 0.f;
    gw_ = gh_ = 0;
  }

  // 每帧调用;首帧(或重建基准)返回 ok=false,只建立上一帧基准
  FlowMotion compute(const uint8_t* y, int w, int h, int stride) {
    FlowMotion m;
    if (!y || w <= 0 || h <= 0 || stride < w) return m;
    const int scale = std::max(1, p_.scale);
    const int gw = std::max(16, w / scale), gh = std::max(16, h / scale);
    build_pyramid(y, w, h, stride, gw, gh);
    if (cur_.size() < 2) {
      reset();
      return m;
    }
    // 基准帧(或画面尺寸变化):重建金字塔 + 特征,并重置位移初值
    if (pyr_.empty() || prev_pts_.empty() || gw != gw_ || gh != gh_ ||
        pyr_.size() != cur_.size()) {
      for (Level& l : cur_) gradients(l);
      pick_features(cur_[0], &prev_pts_);
      pyr_.swap(cur_);
      guess_dx_ = guess_dy_ = 0.f;
      gw_ = gw;
      gh_ = gh;
      return m;
    }

    const int L = (int)cur_.size();
    vx_.clear();
    vy_.clear();
    const float init_x = guess_dx_ / (float)(1 << (L - 1));
    const float init_y = guess_dy_ / (float)(1 << (L - 1));
    for (const auto& pt : prev_pts_) {
      float dx = init_x, dy = init_y;
      if (!track_point(pyr_, cur_, pt.first, pt.second, &dx, &dy)) continue;
      vx_.push_back(dx);
      vy_.push_back(dy);
    }
    // 当前帧特征供下一帧用(必须在 cur_ 与 pyr_ 交换之前)
    for (Level& l : cur_) gradients(l);
    pick_features(cur_[0], &next_pts_);
    pyr_.swap(cur_);
    prev_pts_.swap(next_pts_);
    gw_ = gw;
    gh_ = gh;
    guess_dx_ = guess_dy_ = 0.f;

    const int n = (int)vx_.size();
    m.points = n;
    if (n < 8) return m;
    std::sort(vx_.begin(), vx_.end());
    std::sort(vy_.begin(), vy_.end());
    const float mx = vx_[n / 2], my = vy_[n / 2];
    constexpr float kTol = 1.0f;  // 细层像素;源帧 = kTol*scale
    int inl = 0;
    for (int i = 0; i < n; ++i)
      if (std::fabs(vx_[i] - mx) <= kTol && std::fabs(vy_[i] - my) <= kTol) ++inl;
    m.inlier = (float)inl / (float)n;
    m.dx = mx * scale;
    m.dy = my * scale;
    m.ok = m.inlier >= p_.inlier_min && std::fabs(m.dx) <= p_.max_disp_norm * w &&
           std::fabs(m.dy) <= p_.max_disp_norm * h;
    if (m.ok) {
      guess_dx_ = mx;
      guess_dy_ = my;
    }
    return m;
  }

 private:
  struct Level {
    int w = 0, h = 0;
    std::vector<float> img, gx, gy;
  };

  // 直接写入成员 cur_(复用容量,避免每帧 1.5MB 堆分配/缺页)
  void build_pyramid(const uint8_t* y, int w, int h, int stride, int gw, int gh) {
    const int want = std::max(1, p_.levels);
    int n = 1, lw = gw, lh = gh;
    while (n < want && lw >= 16 && lh >= 16) {
      lw /= 2;
      lh /= 2;
      ++n;
    }
    cur_.resize(n);
    Level& l0 = cur_[0];
    l0.w = gw;
    l0.h = gh;
    l0.img.resize((size_t)gw * gh);
    const int scale = std::max(1, p_.scale);
    // MPP 解码帧映射可能是 uncached:逐字节跨步读极慢(1080p 实测 14ms)。
    // 用 8B 整字读取再取字节(只 memcpy 一个字节会被编译器收缩回逐字节读),
    // 每 16B 两条 LDR,1080p 建图 ~3-4ms。
    for (int gy = 0; gy < gh; ++gy) {
      const uint8_t* row = y + (size_t)std::min(gy * scale, h - 1) * stride;
      float* dst = l0.img.data() + (size_t)gy * gw;
      int gx = 0;
      while (gx < gw) {
        const int sx = gx * scale;
        if ((scale == 4 || scale == 2) && sx + 16 <= w && gw - gx >= 16 / scale &&
            (((uintptr_t)row + sx) & 15) == 0) {
          // uncached 映射下事务成本近似按次数线性(1080p:16B≈4ms,8B≈8ms),
          // 必须单条 16B 读;步进 16B 保证地址天然对齐,ARM 下用 NEON 强制不窄化。
#if defined(__aarch64__) || defined(__ARM_NEON)
          const uint8x16_t v = vld1q_u8(row + sx);
          if (scale == 4) {
            dst[gx + 0] = (float)vgetq_lane_u8(v, 0);
            dst[gx + 1] = (float)vgetq_lane_u8(v, 4);
            dst[gx + 2] = (float)vgetq_lane_u8(v, 8);
            dst[gx + 3] = (float)vgetq_lane_u8(v, 12);
          } else {  // scale == 2
            dst[gx + 0] = (float)vgetq_lane_u8(v, 0);
            dst[gx + 1] = (float)vgetq_lane_u8(v, 2);
            dst[gx + 2] = (float)vgetq_lane_u8(v, 4);
            dst[gx + 3] = (float)vgetq_lane_u8(v, 6);
            dst[gx + 4] = (float)vgetq_lane_u8(v, 8);
            dst[gx + 5] = (float)vgetq_lane_u8(v, 10);
            dst[gx + 6] = (float)vgetq_lane_u8(v, 12);
            dst[gx + 7] = (float)vgetq_lane_u8(v, 14);
          }
#else
          uint8_t b[16];
          std::memcpy(b, row + sx, 16);
          if (scale == 4) {
            dst[gx + 0] = (float)b[0];
            dst[gx + 1] = (float)b[4];
            dst[gx + 2] = (float)b[8];
            dst[gx + 3] = (float)b[12];
          } else {  // scale == 2
            dst[gx + 0] = (float)b[0];
            dst[gx + 1] = (float)b[2];
            dst[gx + 2] = (float)b[4];
            dst[gx + 3] = (float)b[6];
            dst[gx + 4] = (float)b[8];
            dst[gx + 5] = (float)b[10];
            dst[gx + 6] = (float)b[12];
            dst[gx + 7] = (float)b[14];
          }
#endif
          gx += 16 / scale;
        } else {
          dst[gx++] = (float)row[std::min(sx, w - 1)];
        }
      }
    }
    for (int l = 1; l < n; ++l) {
      const Level& s = cur_[l - 1];
      Level& d = cur_[l];
      d.w = s.w / 2;
      d.h = s.h / 2;
      d.img.resize((size_t)d.w * d.h);
      for (int y2 = 0; y2 < d.h; ++y2) {
        const int sy = y2 * 2, sy1 = std::min(sy + 1, s.h - 1);
        for (int x2 = 0; x2 < d.w; ++x2) {
          const int sx = x2 * 2, sx1 = std::min(sx + 1, s.w - 1);
          d.img[(size_t)y2 * d.w + x2] =
              0.25f * (s.img[(size_t)sy * s.w + sx] + s.img[(size_t)sy * s.w + sx1] +
                       s.img[(size_t)sy1 * s.w + sx] + s.img[(size_t)sy1 * s.w + sx1]);
        }
      }
    }
  }

  static void gradients(Level& l) {
    l.gx.resize(l.img.size());
    l.gy.resize(l.img.size());
    for (int y = 0; y < l.h; ++y) {
      const int ym = std::max(y - 1, 0), yp = std::min(y + 1, l.h - 1);
      for (int x = 0; x < l.w; ++x) {
        const int xm = std::max(x - 1, 0), xp = std::min(x + 1, l.w - 1);
        const size_t i = (size_t)y * l.w + x;
        l.gx[i] = 0.5f * (l.img[(size_t)y * l.w + xp] - l.img[(size_t)y * l.w + xm]);
        l.gy[i] = 0.5f * (l.img[(size_t)yp * l.w + x] - l.img[(size_t)ym * l.w + x]);
      }
    }
  }

  void pick_features(const Level& fine, std::vector<std::pair<float, float>>* out) const {
    out->clear();
    const int gxn = std::max(2, p_.grid_x), gyn = std::max(2, p_.grid_y);
    const float m = p_.win * 0.5f + 2.f;
    const float x0 = fine.w * 0.05f + m, x1 = fine.w * 0.95f - m;
    const float y0 = fine.h * 0.25f + m, y1 = fine.h * 0.95f - m;
    if (x1 <= x0 || y1 <= y0) return;
    for (int iy = 0; iy < gyn; ++iy) {
      for (int ix = 0; ix < gxn; ++ix) {
        const float x = x0 + (x1 - x0) * ((ix + 0.5f) / (float)gxn);
        const float y = y0 + (y1 - y0) * ((iy + 0.5f) / (float)gyn);
        const int xi = std::clamp((int)std::lround(x), 0, fine.w - 1);
        const int yi = std::clamp((int)std::lround(y), 0, fine.h - 1);
        const size_t idx = (size_t)yi * fine.w + xi;
        if (std::fabs(fine.gx[idx]) + std::fabs(fine.gy[idx]) >= p_.grad_min)
          out->emplace_back(x, y);
      }
    }
  }

  static float sample(const std::vector<float>& img, int w, int h, float x, float y) {
    x = std::clamp(x, 0.f, (float)w - 1.001f);
    y = std::clamp(y, 0.f, (float)h - 1.001f);
    const int x0 = (int)x, y0 = (int)y;
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const float fx = x - (float)x0, fy = y - (float)y0;
    const float a = img[(size_t)y0 * w + x0], b = img[(size_t)y0 * w + x1];
    const float c = img[(size_t)y1 * w + x0], d = img[(size_t)y1 * w + x1];
    return (a * (1.f - fx) + b * fx) * (1.f - fy) + (c * (1.f - fx) + d * fx) * fy;
  }

  // 同一坐标一次算权重,同时取 img/gx/gy(窗口主循环,省 3 次坐标归一化)
  static void sample3(const Level& l, float x, float y, float* o_img, float* o_gx,
                      float* o_gy) {
    x = std::clamp(x, 0.f, (float)l.w - 1.001f);
    y = std::clamp(y, 0.f, (float)l.h - 1.001f);
    const int x0 = (int)x, y0 = (int)y;
    const int x1 = std::min(x0 + 1, l.w - 1), y1 = std::min(y0 + 1, l.h - 1);
    const float fx = x - (float)x0, fy = y - (float)y0;
    const size_t i00 = (size_t)y0 * l.w + x0, i01 = (size_t)y0 * l.w + x1;
    const size_t i10 = (size_t)y1 * l.w + x0, i11 = (size_t)y1 * l.w + x1;
    const float w00 = (1.f - fx) * (1.f - fy), w01 = fx * (1.f - fy);
    const float w10 = (1.f - fx) * fy, w11 = fx * fy;
    *o_img = l.img[i00] * w00 + l.img[i01] * w01 + l.img[i10] * w10 + l.img[i11] * w11;
    *o_gx = l.gx[i00] * w00 + l.gx[i01] * w01 + l.gx[i10] * w10 + l.gx[i11] * w11;
    *o_gy = l.gy[i00] * w00 + l.gy[i01] * w01 + l.gy[i10] * w10 + l.gy[i11] * w11;
  }

  bool track_point(const std::vector<Level>& prev, const std::vector<Level>& cur, float fx,
                   float fy, float* out_dx, float* out_dy) const {
    const int L = (int)std::min(prev.size(), cur.size());
    float dx = *out_dx, dy = *out_dy;  // 当前(最粗)层坐标位移
    for (int l = L - 1; l >= 0; --l) {
      const Level& P = prev[l];
      const Level& C = cur[l];
      // 粗层位移在源帧尺度上已放大,窗口可以更小;细层留 5x5 做亚像素收敛
      const int w2 = std::max(1, (l == 0 ? p_.win : std::max(3, p_.win - 2)) / 2);
      const float px = fx / (float)(1 << l);
      const float py = fy / (float)(1 << l);
      if (l < L - 1) {
        dx *= 2.f;
        dy *= 2.f;
      }
      for (int it = 0; it < std::max(1, p_.iters); ++it) {
        double gxx = 0, gxy = 0, gyy = 0, gxt = 0, gyt = 0;
        for (int oy = -w2; oy <= w2; ++oy) {
          for (int ox = -w2; ox <= w2; ++ox) {
            float Ip = 0.f, Ix = 0.f, Iy = 0.f;
            sample3(P, px + ox, py + oy, &Ip, &Ix, &Iy);
            const float Ic = sample(C.img, C.w, C.h, px + ox + dx, py + oy + dy);
            const float It = Ic - Ip;
            gxx += Ix * Ix;
            gxy += Ix * Iy;
            gyy += Iy * Iy;
            gxt += Ix * It;
            gyt += Iy * It;
          }
        }
        const double det = gxx * gyy - gxy * gxy;
        if (det < 1e-3) return false;  // 纹理不足/跟踪发散
        double ux = (-(double)gyy * gxt + (double)gxy * gyt) / det;
        double uy = ((double)gxy * gxt - (double)gxx * gyt) / det;
        ux = std::clamp(ux, -2.0, 2.0);
        uy = std::clamp(uy, -2.0, 2.0);
        dx += (float)ux;
        dy += (float)uy;
        if (std::fabs(ux) + std::fabs(uy) < 0.02) break;
      }
      if (!std::isfinite(dx) || !std::isfinite(dy)) return false;
    }
    *out_dx = dx;
    *out_dy = dy;
    return true;
  }

  FlowParams p_;
  int gw_ = 0, gh_ = 0;
  std::vector<Level> pyr_, cur_;  // 上一帧 / 当前帧金字塔(容量跨帧复用)
  std::vector<std::pair<float, float>> prev_pts_, next_pts_;
  std::vector<float> vx_, vy_;
  float guess_dx_ = 0.f, guess_dy_ = 0.f;  // 上一帧位移(细层像素),作粗层初值
};
