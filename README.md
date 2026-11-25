# rknn_pipeline — RK3588 多模型并行视觉流水线

Orange Pi 5 Plus (RK3588) 上的多模型并行推理 demo:
MP4 → MPP 硬解(NV12 dma-buf)→ FrameDispatcher → RGA letterbox → NPU(3 worker)→ 后处理 → Result Aggregator → Sink。

## 目录

```
apps/run_pipeline.cc        主程序
configs/pipeline.yaml       det + pose + seg(hybrid) 配置
src/
  core/       types / queue / thread_pool / pipeline
  source/     Mp4MppDecoder(复用 M0)
  dispatcher/ 每模型订阅 + every_n / drop
  preprocess/ RgaLetterbox(复用 M0)
  infer/      RknnDetector 零拷贝 IO
  models/     ModelSession(run + 输出快照)
  scheduler/  RGA / NPU / Post 执行器
  postprocess/yolo26_post / seg_post(复用 M0,含 NEON argmax)
  aggregator/ LATEST / WINDOW
  sink/       NV12 画框 + 分割 overlay → ffmpeg
  monitor/    TraceRecord / SPSC ring / Monitor 线程
tools/build_board.sh        板上编译
tests/                      M0 单测(test_post / test_seg)
third_party/                rknn_api / librga 头
```

## 板上编译

```bash
bash tools/build_board.sh
# 产物 build-native/run_pipeline
```

## 运行

```bash
# yaml(det + pose + seg hybrid,seg 每 2 帧)
./build-native/run_pipeline --config configs/pipeline.yaml --out out/demo.mp4

# CLI
./build-native/run_pipeline \
  --video ~/Videos/short_glass_raw.mp4 \
  --model det=models/yolo26n_obstacle_detection_truncated_i8.rknn \
  --model pose=models/yolo26n-pose-truncated.rknn \
  --model seg=models/yolo26n-sem-640-5cls-truncated-hybrid.rknn \
  --every-n seg,2 --out out/demo.mp4 --monitor-jsonl logs/stats.jsonl
```

## 已知约束

- **同一 `rknn_context` 不能并发 `rknn_run`**;`rknn_dup_context` 后首次 `run` 在本板 SDK(2.5.0)上 SEGV。
  当前实现:共享 ctx + 每 session 一把锁,不同模型之间仍可并行。
- Monitor 的 NPU load 读取 `/sys/kernel/debug/rknpu/load` 需要 root,普通用户显示 `(-100%)`。
- 对外报数建议先锁 NPU/DMC/CPU governor 为 performance(需 sudo)。
- 画框 / 分割 overlay 在 CPU 打包后的拷贝上,不改 MPP 参考帧。
- Sink 是 latest 模式:结果更新才重画,分割 overlay 会覆盖全图(5 类全部着色,与 M0 `--seg-skip -1` 一致)。

## Monitor

每秒输出:温度 / NPU 频率 / DDR 频率 / 内存,以及每模型
`fps / pre_p95 / inf_p95 / post_p95 / inf_mean / e2e_p95 / e2e_max / dropQ / skip`。
JSONL 同步写 `logs/stats.jsonl`。
