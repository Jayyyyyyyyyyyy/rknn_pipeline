#pragma once
// FreeType 字形缓存 + 检测框标签绘制(类别名 + 置信度)。
// 设计:初始化打开字体,运行时只查缓存 + 小区域 alpha 混合;标签(半透明底色
// + 白字)直接画进整帧 BGRA overlay 层(ov_),随框线一起由 RGA 做一次
// SRC_OVER 混合——N 个检测框不新增任何 RGA 提交/缓冲/fence(方案 C,一次全贴)。
//
// 像素复合:底色 a_bg 先填,文字 coverage c 叠上:rgb = 255*c(白×coverage),
// a = a_bg + (255-a_bg)*c。c=1 → 不透明白字;c=0 → 等于底色;中间值即
// 白字在黑底上的抗锯齿边缘,经 RGA SRC_OVER 混到视频后边缘平滑。
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include <ft2build.h>
#include FT_FREETYPE_H

#include "rgba_draw.h"

// obstacle 检测 15 类(id 表由用户提供,顺序 = 模型输出通道顺序;
// 类别名用短名,避免长名标签在小框里触发降级)
inline const char* det_class_name(int cls) {
  static const char* kNames[15] = {
      "stop", "person", "bike", "bus", "truck",
      "car", "moto", "cone", "bin", "post",
      "ball", "pole", "dog", "trike", "hydrant"};
  return (cls >= 0 && cls < 15) ? kNames[cls] : "obj";
}
// 模型自带类别名表优先(空表/越界回退内置表)
inline const char* det_class_name(int cls, const std::vector<std::string>* classes) {
  if (classes && cls >= 0 && cls < (int)classes->size()) return (*classes)[cls].c_str();
  return det_class_name(cls);
}

class TextCache {
 public:
  ~TextCache() {
    if (face_) FT_Done_Face(face_);
    if (lib_) FT_Done_FreeType(lib_);
  }

  // size_banner > 0 时开第三档字号(slot 2)专用于导航横幅,否则同 slot 0
  bool init(const char* font_path, int size_big, int size_small, int size_banner = 0) {
    if (FT_Init_FreeType(&lib_) != 0) return false;
    if (FT_New_Face(lib_, font_path, 0, &face_) != 0) {
      FT_Done_FreeType(lib_);
      lib_ = nullptr;
      return false;
    }
    sizes_[0] = size_big > 0 ? size_big : 20;
    sizes_[1] = size_small > 0 ? size_small : 14;
    sizes_[2] = size_banner > 0 ? size_banner : sizes_[0];
    for (int s = 0; s < 3; ++s) {
      if (FT_Set_Pixel_Sizes(face_, 0, sizes_[s]) != 0) return false;
      cur_ = s;
      asc_[s] = (int)(face_->size->metrics.ascender >> 6);
      desc_[s] = -(int)(face_->size->metrics.descender >> 6);
      if (asc_[s] <= 0) asc_[s] = sizes_[s];
      if (desc_[s] < 0) desc_[s] = 0;
    }
    return true;
  }

  // 字库是否含该码点(用于决定横幅能否用中文;'直' U+76F4)
  bool has_cjk() const { return face_ && FT_Get_Char_Index(face_, 0x76F4) != 0; }

  void set_alpha_bg(int a) { a_bg_ = a < 0 ? 0 : (a > 255 ? 255 : a); }

  // 标签尺寸(含内边距),供"框里放不放得下"判定
  int label_w(const char* s, int slot) { return text_width(s, slot) + 2 * kPadX; }
  int label_h(int slot) const { return text_height(slot) + 2 * kPadY; }

  // 在 (x,y) 画标签:半透明底 + 文字(默认白;id 标签传黄色)。x/y 允许越界,内部逐像素 clamp。
  void draw_label(const RgbaView& im, int x, int y, const char* s, int slot,
                  const Bgra& text = Bgra{255, 255, 255, 255}) {
    set_slot(slot);
    const int lw = label_w(s, slot), lh = label_h(slot);
    rgba_fill(im, x, y, x + lw, y + lh, Bgra{0, 0, 0, (uint8_t)a_bg_});
    const int baseline = y + kPadY + asc_[slot];
    int pen = x + kPadX;
    for (const unsigned char* p = (const unsigned char*)s; *p;) {
      const Glyph& g = glyph(utf8_next(p), slot);
      blend_glyph(im, pen + g.bx, baseline - g.by, g, text);
      pen += g.adv;
    }
  }

 private:
  static constexpr int kPadX = 4, kPadY = 3;

  // 解码一个 UTF-8 码点并前移指针;非法序列返回 U+FFFD 并跳 1 字节
  static uint32_t utf8_next(const unsigned char*& p) {
    const unsigned char b0 = *p;
    if (b0 < 0x80) {
      ++p;
      return b0;
    }
    int n = 0;
    uint32_t cp = 0;
    if ((b0 & 0xE0) == 0xC0) {
      n = 2;
      cp = b0 & 0x1Fu;
    } else if ((b0 & 0xF0) == 0xE0) {
      n = 3;
      cp = b0 & 0x0Fu;
    } else if ((b0 & 0xF8) == 0xF0) {
      n = 4;
      cp = b0 & 0x07u;
    } else {
      ++p;
      return 0xFFFDu;
    }
    const unsigned char* q = p + 1;
    for (int i = 1; i < n; ++i, ++q) {
      if ((*q & 0xC0) != 0x80) {
        p = q;
        return 0xFFFDu;
      }
      cp = (cp << 6) | (*q & 0x3Fu);
    }
    p = q;
    return cp;
  }

  struct Glyph {
    int w = 0, h = 0, bx = 0, by = 0, adv = 0;
    std::vector<uint8_t> cov;  // w*h 灰度 coverage
  };

  int text_height(int slot) const { return asc_[slot] + desc_[slot]; }

  int text_width(const char* s, int slot) {
    set_slot(slot);
    int w = 0;
    for (const unsigned char* p = (const unsigned char*)s; *p;)
      w += glyph(utf8_next(p), slot).adv;
    return w;
  }

  void set_slot(int s) {
    if (cur_ != s) {
      FT_Set_Pixel_Sizes(face_, 0, sizes_[s]);
      cur_ = s;
    }
  }

  const Glyph& glyph(uint32_t cp, int slot) {
    const uint64_t key = ((uint64_t)slot << 32) | cp;
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
    Glyph g;
    if (FT_Load_Char(face_, cp, FT_LOAD_RENDER) == 0 && face_->glyph->bitmap.buffer) {
      const FT_Bitmap& bm = face_->glyph->bitmap;
      g.w = (int)bm.width;
      g.h = (int)bm.rows;
      g.bx = face_->glyph->bitmap_left;
      g.by = face_->glyph->bitmap_top;
      g.adv = (int)((face_->glyph->advance.x + 32) >> 6);
      if (g.w > 0 && g.h > 0) {
        g.cov.resize((size_t)g.w * g.h);
        const size_t pitch = bm.pitch >= 0 ? (size_t)bm.pitch : (size_t)(-bm.pitch);
        for (int r = 0; r < g.h; ++r)
          memcpy(g.cov.data() + (size_t)r * g.w, bm.buffer + (size_t)r * pitch, (size_t)g.w);
      }
    }
    return cache_.emplace(key, std::move(g)).first->second;
  }

  // 文字 coverage 混进 overlay:rgb = text*c(coverage 越满越接近文字色),
  // a = a_bg + (255-a_bg)*c(近似 >>8);c=0 时等于底色,边缘即文字色抗锯齿
  void blend_glyph(const RgbaView& im, int x0, int y0, const Glyph& g,
                   const Bgra& text) const {
    if (g.cov.empty()) return;
    if (im.dirty) {
      const int cx0 = std::max(0, x0), cy0 = std::max(0, y0);
      const int cx1 = std::min(im.w, x0 + g.w), cy1 = std::min(im.h, y0 + g.h);
      if (cx1 > cx0 && cy1 > cy0) im.dirty->push_back({cx0, cy0, cx1, cy1});
    }
    for (int r = 0; r < g.h; ++r) {
      const int py = y0 + r;
      if (py < 0 || py >= im.h) continue;
      Bgra* row = (Bgra*)(im.data + (size_t)py * im.stride * 4);
      const uint8_t* cov = g.cov.data() + (size_t)r * g.w;
      for (int cx = 0; cx < g.w; ++cx) {
        const int px = x0 + cx;
        if (px < 0 || px >= im.w) continue;
        const int c = cov[cx];
        if (!c) continue;
        Bgra& p = row[px];
        p.b = (uint8_t)((text.b * c) >> 8);
        p.g = (uint8_t)((text.g * c) >> 8);
        p.r = (uint8_t)((text.r * c) >> 8);
        p.a = (uint8_t)(a_bg_ + (((255 - a_bg_) * c) >> 8));
      }
    }
  }

  FT_Library lib_ = nullptr;
  FT_Face face_ = nullptr;
  int sizes_[3] = {20, 14, 20};
  int asc_[3] = {20, 14, 20}, desc_[3] = {0, 0, 0};
  int cur_ = -1;
  int a_bg_ = 180;
  std::unordered_map<uint64_t, Glyph> cache_;
};

// 检测框标签,两段式布局(id 拆到右下角独立块,不再和类别/置信度挤一行):
//   左上角  "car 92% 3.2m"  黑底白字 —— 类别 + 置信度 + 距离(有深度时才有,1 位小数)
//   右下角  "#12"           黑底黄字 —— track id(高亮色,一眼锁定跨帧一致性)
// 主标签大字号优先;id 标签只在"不与主标签重叠"时画,双行都放不下的小框只画主标签。
// 只处理纯检测框(pose 的 Det nk>0 跳过);框/标签坐标全部逐像素 clamp。
inline void rgba_draw_labels(const RgbaView& im, const std::vector<Det>& dets, TextCache& tc,
                             const std::vector<std::string>* classes = nullptr) {
  constexpr int kInset = 4;  // 标签与框线的内边距
  char main_label[48], id_label[12];
  for (const auto& d : dets) {
    if (d.nk > 0) continue;
    float sc = d.score < 0.f ? 0.f : (d.score > 1.f ? 1.f : d.score);
    if (d.dist >= 0.f)
      snprintf(main_label, sizeof main_label, "%s %.0f%% %.1fm",
               det_class_name(d.cls, classes), sc * 100.f, d.dist);
    else
      snprintf(main_label, sizeof main_label, "%s %.0f%%", det_class_name(d.cls, classes),
               sc * 100.f);
    const bool has_tid = d.tid >= 0;
    if (has_tid) snprintf(id_label, sizeof id_label, "#%d", d.tid);
    int x1 = (int)d.x1, y1 = (int)d.y1, x2 = (int)d.x2, y2 = (int)d.y2;
    if (x1 > x2) std::swap(x1, x2);
    if (y1 > y2) std::swap(y1, y2);
    for (int slot = 0; slot < 2; ++slot) {
      const int lw = tc.label_w(main_label, slot), lh = tc.label_h(slot);
      // 框太小放不下:试小字号;小字号也不行就只画框
      if (lw + 2 * kInset > x2 - x1 || lh + 2 * kInset > y2 - y1) continue;
      tc.draw_label(im, x1 + kInset, y1 + kInset, main_label, slot);
      if (has_tid) {
        const int iw = tc.label_w(id_label, slot), ih = tc.label_h(slot);
        const int ix = x2 - kInset - iw, iy = y2 - kInset - ih;
        // 右下角:整行在主标签下方,或与主标签同行但在其右侧,才不会叠字
        const bool below = iy >= y1 + kInset + lh;
        const bool right = ix >= x1 + kInset + lw;
        if (ix >= x1 + kInset && iy >= y1 + kInset && (below || right))
          tc.draw_label(im, ix, iy, id_label, slot, Bgra{0, 255, 255, 255});  // 黄字
      }
      break;
    }
  }
}
