#include "rknn_det.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include "../utils/common.h"

static std::string dims_str(const rknn_tensor_attr& a) {
  std::string s = "[";
  for (uint32_t i = 0; i < a.n_dims; ++i) s += (i ? "," : "") + std::to_string(a.dims[i]);
  return s + "]";
}

RknnDetector::~RknnDetector() {
  if (ctx_) {
    if (in_mem_) rknn_destroy_mem(ctx_, in_mem_);
    for (auto* m : out_mems_) if (m) rknn_destroy_mem(ctx_, m);
    rknn_destroy(ctx_);
  }
}

bool RknnDetector::init(const std::string& path, int core_mask, std::string* err) {
  auto fail = [&](const std::string& m) { if (err) *err = m; return false; };

  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return fail("无法打开模型文件: " + path);
  std::vector<char> model((size_t)f.tellg());
  f.seekg(0);
  f.read(model.data(), (std::streamsize)model.size());

  int ret = rknn_init(&ctx_, model.data(), (uint32_t)model.size(), 0, nullptr);
  if (ret < 0) { ctx_ = 0; return fail("rknn_init 失败 ret=" + std::to_string(ret)); }

  ret = rknn_set_core_mask(ctx_, (rknn_core_mask)core_mask);
  if (ret < 0) LOGI("[warn] rknn_set_core_mask(%d) 失败 ret=%d(非 RK3588 或驱动不支持?)\n", core_mask, ret);

  rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &ver_, sizeof(ver_));

  rknn_input_output_num io{};
  ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
  if (ret < 0) return fail("query IN_OUT_NUM 失败");
  if (io.n_input != 1) return fail("只支持单输入模型");

  // ---- 输入 ----
  std::memset(&in_attr_, 0, sizeof(in_attr_));
  in_attr_.index = 0;
  ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in_attr_, sizeof(in_attr_));
  if (ret < 0) return fail("query INPUT_ATTR 失败");
  if (in_attr_.n_dims != 4) return fail("输入不是 4 维");
  if (in_attr_.fmt == RKNN_TENSOR_NCHW) { in_c = in_attr_.dims[1]; in_h = in_attr_.dims[2]; in_w = in_attr_.dims[3]; }
  else                                  { in_h = in_attr_.dims[1]; in_w = in_attr_.dims[2]; in_c = in_attr_.dims[3]; }
  if (in_c != 3) return fail("输入通道数不是 3");
  // 零拷贝:uint8 + NHWC(归一化已在转换时融合进模型:mean=0,std=255)
  in_attr_.type = RKNN_TENSOR_UINT8;
  in_attr_.fmt = RKNN_TENSOR_NHWC;
  in_wstride = in_attr_.w_stride ? (int)in_attr_.w_stride : in_w;
  in_size = in_attr_.size_with_stride ? in_attr_.size_with_stride : (size_t)in_wstride * in_h * in_c;

  in_mem_ = rknn_create_mem2(ctx_, in_size, RKNN_FLAG_MEMORY_NON_CACHEABLE);
  if (!in_mem_) return fail("rknn_create_mem2(input) 失败");
  ret = rknn_set_io_mem(ctx_, in_mem_, &in_attr_);
  if (ret < 0) return fail("rknn_set_io_mem(input) 失败 ret=" + std::to_string(ret));
  in_fd = in_mem_->fd;
  in_virt = (uint8_t*)in_mem_->virt_addr;
  if (in_fd < 0) return fail("输入 buffer 没有 dma-buf fd,无法与 RGA 零拷贝");

  // ---- 输出 ----
  out_attrs_.assign(io.n_output, rknn_tensor_attr{});
  for (uint32_t i = 0; i < io.n_output; ++i) {
    std::memset(&out_attrs_[i], 0, sizeof(rknn_tensor_attr));
    out_attrs_[i].index = i;
    ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &out_attrs_[i], sizeof(rknn_tensor_attr));
    if (ret < 0) return fail("query OUTPUT_ATTR 失败");
    const auto& a = out_attrs_[i];
    TensorMeta m;
    if (a.n_dims == 4 && a.fmt == RKNN_TENSOR_NCHW) {          // 分支布局 (1,C,H,W)
      m.c = a.dims[1]; m.h = a.dims[2]; m.w = a.dims[3];
    } else if (a.n_dims == 3) {                                // truncated / 拼接布局 (1,C,N),fmt 可能是 UNDEFINED
      m.c = a.dims[1]; m.h = 1; m.w = a.dims[2];
    } else if (unsupported_.empty()) {
      unsupported_ = "输出 " + std::to_string(i) + " 布局暂不支持(n_dims=" + std::to_string(a.n_dims) +
                     ", fmt=" + get_format_string(a.fmt) + ", dims=" + dims_str(a) + ")";
    }
    DType dt = DType::I8;
    if (a.type == RKNN_TENSOR_FLOAT16) dt = DType::F16;
    else if (a.type == RKNN_TENSOR_FLOAT32) dt = DType::F32;
    m.dtype = dt;
    metas.push_back(m);

    size_t alloc = a.size_with_stride ? a.size_with_stride : a.n_elems;
    rknn_tensor_mem* mem = rknn_create_mem(ctx_, (uint32_t)alloc);
    if (!mem) return fail("rknn_create_mem(output) 失败");
    out_mems_.push_back(mem);
    ret = rknn_set_io_mem(ctx_, mem, &out_attrs_[i]);
    if (ret < 0) return fail("rknn_set_io_mem(output) 失败 ret=" + std::to_string(ret));

    QTensor q;
    q.data = (const int8_t*)mem->virt_addr;
    q.dtype = dt;
    q.c = m.c; q.h = m.h; q.w = m.w;
    q.w_stride = a.w_stride ? (int)a.w_stride : m.w;
    q.zp = a.zp; q.scale = a.scale;
    // 快照只需真实数据字节数:size_with_stride 含驱动对齐填充(seg 1.6x/depth 8x),
    // 按 c 个平面、h 行、行跨度 w_stride 算末尾有效元素,再以 a.size 封顶
    const size_t elem = dt == DType::F16 ? 2 : dt == DType::F32 ? 4 : 1;
    const size_t ws = (size_t)q.w_stride;
    const size_t need = (m.c > 0 && m.h > 0 && m.w > 0)
                            ? (((size_t)(m.c - 1) * (size_t)m.h + (size_t)(m.h - 1)) * ws + (size_t)m.w) * elem
                            : 0;
    size_t sz = need ? need : (a.size ? (size_t)a.size : alloc);
    if (sz > alloc) sz = alloc;
    q.nbytes = (int)sz;
    outs.push_back(q);
  }
  return true;
}

bool RknnDetector::check_outputs(std::string* err) const {
  auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
  if (!unsupported_.empty()) return fail(unsupported_);
  for (size_t i = 0; i < out_attrs_.size(); ++i) {
    const auto& a = out_attrs_[i];
    if (a.type == RKNN_TENSOR_FLOAT16 || a.type == RKNN_TENSOR_FLOAT32) continue;   // 混合量化浮点段的输出
    if (a.type != RKNN_TENSOR_INT8 || a.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
      return fail("输出 " + std::to_string(i) + " 类型 " + get_type_string(a.type) +
                  " 不支持(支持 INT8 非对称量化 / FLOAT16 / FLOAT32)");
  }
  return true;
}

void RknnDetector::fill_input(uint8_t v) { std::memset(in_virt, v, in_size); }

bool RknnDetector::run() {
  int ret = rknn_run(ctx_, nullptr);
  if (ret < 0) { LOGI("rknn_run 失败 ret=%d\n", ret); return false; }
  return sync_out();
}

bool RknnDetector::run_ctx(rknn_context ctx) {
  int ret = rknn_run(ctx, nullptr);
  if (ret < 0) { LOGI("rknn_run(dup) 失败 ret=%d\n", ret); return false; }
  return sync_out();
}

bool RknnDetector::sync_out() {
  for (auto* m : out_mems_) {  // 输出 buffer 是 cacheable 的,CPU 读之前要使 cache 失效
    int r = rknn_mem_sync(ctx_, m, RKNN_MEMORY_SYNC_FROM_DEVICE);
    if (r < 0 && !sync_warned_) { LOGI("[warn] rknn_mem_sync 失败 ret=%d\n", r); sync_warned_ = true; }
  }
  return true;
}

void RknnDetector::print_info() const {
  LOGI("RKNN api=%s drv=%s\n", ver_.api_version, ver_.drv_version);
  LOGI("input : %dx%dx%d  type=UINT8 fmt=NHWC  w_stride=%d  size=%zu  fd=%d\n", in_w, in_h, in_c, in_wstride, in_size, in_fd);
  for (size_t i = 0; i < out_attrs_.size(); ++i) {
    const auto& a = out_attrs_[i];
    LOGI("output%zu: dims=%s fmt=%s type=%s zp=%d scale=%.6f w_stride=%u size=%u size_with_stride=%u\n", i,
         dims_str(a).c_str(), get_format_string(a.fmt), get_type_string(a.type), a.zp, a.scale, a.w_stride, a.size,
         a.size_with_stride);
  }
}
