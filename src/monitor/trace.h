#pragma once
// TraceRecord:每个「帧 × 模型」一条,随 Task 在执行器之间流转。
// 只放时间戳和计数,不做堆分配。Monitor 排空后聚合。
// 预留字段留足扩展(小目标 tile、自适应控制器)。
#include <cstdint>

using ModelKindLite = uint8_t;

struct TraceRecord {
  uint32_t model_id = 0;
  ModelKindLite kind = 0;
  long frame_seq = -1;
  // 阶段时间戳(CLOCK_MONOTONIC, ns)
  int64_t t_capture = 0;
  int64_t t_dispatch = 0;
  int64_t t_pre_start = 0;
  int64_t t_pre_end = 0;
  int64_t t_infer_start = 0;
  int64_t t_infer_end = 0;
  int64_t t_post_start = 0;
  int64_t t_post_end = 0;
  int64_t t_result = 0;
  // 丢帧 / 超时
  uint16_t drop_reason = 0;   // 0=无 1=队列满 2=订阅跳帧 3=汇聚超时 4=错误
  uint16_t tile_idx = 0;      // 小目标切片预留
  uint16_t tile_n = 0;
  uint16_t flags = 0;
  int8_t npu_core = -1;
  int8_t pad[3] = {};
};
