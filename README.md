# rknn_pipeline — RK3588 多模型并行视觉流水线

Orange Pi 5 Plus (RK3588) 上的多模型并行推理 demo:
MP4 或 UVC 摄像头 → MPP 硬解(NV12 dma-buf)→ FrameDispatcher → RGA letterbox → NPU(3 worker)→ 后处理 → Result Aggregator → RGA Sink(MPP 硬编 → ffmpeg 封装)。

## 版本

- **v2.1.0** — 新增 UVC 摄像头源(MJPG 采集 + MPP MJPEG 硬解);CLI `--video`/`--out` 优先于 yaml。
- **v2.0.0** — RGA-only 零拷贝管线:MPP 硬编替代 x264(370ms/帧 → 4.7ms/帧);输入帧 dma-buf 零拷贝导入;seg 调色板小图 + RGA 放大(overlay 29ms → 1.4ms);修复 NV12 pad 行绿条;**删除 CPU sink 与 --rga-overlay 开关(BREAKING)**;修复 yaml max_frames 覆盖 CLI。
- **v1.0.0** — 多模型并行流水线首个可用版本(det/pose/seg,RCAN 兼容基线)。

## 目录

```
apps/run_pipeline.cc        主程序
configs/pipeline.yaml       det + pose + seg(hybrid) 配置
src/
  core/       types / queue / thread_pool / pipeline
  source/     Mp4MppDecoder / UvcMjpegDecoder(摄像头)
  dispatcher/ 每模型订阅 + every_n / drop
  preprocess/ RgaLetterbox(复用 M0)
  infer/      RknnDetector 零拷贝 IO
  models/     ModelSession(run + 输出快照)
  scheduler/  RGA / NPU / Post 执行器
  postprocess/yolo26_post / seg_post(复用 M0,含 NEON argmax)
  aggregator/ LATEST / WINDOW
  sink/       RGA 合成(小图 mask 放大 + blend) + MPP 硬编 → ffmpeg 封装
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

# UVC 摄像头(/dev/video0,MJPG 1920x1080@30fps;--video 以 /dev/video 开头自动切 UVC 源)
./build-native/run_pipeline --config configs/pipeline.yaml --video /dev/video0 --out out/uvc.mp4
# 摄像头参数
./build-native/run_pipeline --config configs/pipeline.yaml --video /dev/video0 \
  --cam-size 1920x1080 --cam-fps 30 --out out/uvc.mp4

# MP4 文件
./build-native/run_pipeline \
  --video ~/Videos/short_glass_raw.mp4 \
  --model det=models/yolo26n_obstacle_detection_truncated_i8.rknn \
  --model pose=models/yolo26n-pose-truncated.rknn \
  --model seg=models/yolo26n-sem-640-5cls-truncated-hybrid.rknn \
  --every-n seg,2 --out out/demo.mp4 --monitor-jsonl logs/stats.jsonl
```

# UVC 摄像头

`--video /dev/videoX` 走 `UvcMjpegDecoder`:V4L2 MJPG mmap 采集 → MPP MJPEG 硬解 → NV12 dma-buf,与 MP4 源同构(Frame 引用归零归还输出 buffer)。

旧版 MPP(< 1.7?)的 MJPEG 有两个坑(对齐 mpp issue #963 / gst-mpp mppjpegdec):
1. 输入任务池只有 1 个,且被 EOS 预留逻辑抽干,`decode_put_packet` 永久返回 `MPP_ERR_BUFFER_FULL(-1012)`;
2. 必须由调用方通过 `KEY_OUTPUT_FRAME` 提供输出帧。

所以走底层 task 接口:`poll(INPUT) → 挂 packet+frame → enqueue → poll(OUTPUT) → 取帧`。
输入/输出缓冲均为 DRM dma-buf(普通内存会被内核 mpp_service 拒绝)。

Ctrl-C 优雅停止:SIGINT → 500ms 内 poll 返回 false,正常收尾封装 mp4。

## RTSP 实时推流(MediaMTX)

进程内 ffmpeg muxer 把 MPP 硬编的 Annex-B H.264 推给独立 MediaMTX(板上单二进制),
推流 URL `rtsp://127.0.0.1:8554/live`,观看支持 RTSP / HLS / WebRTC 多客户端。

```bash
# 1. 板上启动 MediaMTX(下载一次)
#    https://github.com/bluenviron/mediamtx/releases → linux_arm64v8
./mediamtx tools/mediamtx.yml &

# 2. 管线推流(--rtsp;可与 --out mp4 同时开)
./build-native/run_pipeline --config configs/pipeline.yaml \
  --video /dev/video0 --rtsp rtsp://127.0.0.1:8554/live --out out/live.mp4

# 3. 观看
ffplay rtsp://192.168.0.9:8554/live
# 浏览器 HLS: http://192.168.0.9:8888/live
# 浏览器 WebRTC(更低延迟): http://192.168.0.9:8889/live
```

代码:`src/sink/rtsp_pusher.h`(C++ 封装,对齐 pusher 接口语义:
extradata 塞 SPS/PPS、Annex-B NAL 判 IDR 打 KEY 标志、TCP interleaved 不花屏、
写失败不阻塞主管线)。码流来自同一个 MppEncoder,推流不额外编码。

## 已知约束

- **同一 `rknn_context` 不能并发 `rknn_run`**;`rknn_dup_context` 后首次 `run` 在本板 SDK(2.5.0)上 SEGV。
  当前实现:共享 ctx + 每 session 一把锁,不同模型之间仍可并行。
- Monitor 的 NPU load 读取 `/sys/kernel/debug/rknpu/load` 需要 root,普通用户显示 `(-100%)`。
- 对外报数建议先锁 NPU/DMC/CPU governor 为 performance(需 sudo)。
- CLI `--video` / `--out` 优先于 yaml(带 `_from_cli` 标记);yaml 只有在 CLI 没传时才生效。
- overlay 全部走 RGA 硬件合成:det/pose 全分辨率细线,seg 调色板画 640x360 小图后 RGA 放大,两层 SRC_OVER 叠加。
- Sink 是 latest 模式:结果更新才重画;MPP 硬编 NV12 零拷贝(dma-buf 导入),ffmpeg 只做 mp4 封装(-c:v copy)。

## Monitor

每秒输出:温度 / NPU 频率 / DDR 频率 / 内存,以及每模型
`fps / pre_p95 / inf_p95 / post_p95 / inf_mean / e2e_p95 / e2e_max / dropQ / skip`。
JSONL 同步写 `logs/stats.jsonl`。
