# rknn_pipeline — RK3588 多模型并行视觉流水线

Orange Pi 5 Plus (RK3588) 上的多模型并行推理 demo:
MP4 或 UVC 摄像头 → MPP 硬解(NV12 dma-buf)→ FrameDispatcher → RGA letterbox → NPU(3 worker)→ 后处理 → Result Aggregator → RGA Sink(MPP 硬编 → ffmpeg 封装)。

## 版本

- **v2.7.4** — 导航提示音:nav 事件驱动 3.5mm 耳机口(ES8388)播报,`AlertPlayer`
  后台线程 fork/exec `aplay`,不阻塞管线;左/右偏移、走廊丢失、感知告警播中文女声
  (macOS `say` 音色美佳 Meijia,闭眼可辨方向),STOP 为定制紧急警示音(源文件 stop.mp3,ffmpeg 转 48kHz WAV)
  (优先,清空积压);直行不提示。音效由 `tools/gen_alert_tones.py` 生成
  48kHz WAV(`assets/alerts/`),文件缺失/aplay 失败只降级无声。
  配置 `audio: {enable, device, dir}`。
- **v2.7.3** — UVC 原视频同步录制(`--raw-out` / `raw_out` / field_watch 默认开):摄像头原始 MJPG 帧在采集层直存(零转码零损画质),停止时自动 `ffmpeg -c copy` 封装同名 .mp4;写盘失败只停录制不断管线;field_watch 旁存 `*_raw.mjpg` → `*_raw.mp4`(`RAW_REC=0` 关闭)。修复 by-id 摄像头入口(`/dev/v4l/by-id/...-video-index0` 符号链接)被误判为 MP4 文件导致 `无法打开视频`。
- **v2.7.2** — STOP 只判正前方:侧向障碍(即使 block_ratio 很高)改为偏移播报绕行,不再打断行走;障碍底边行的走廊区间以近端行走中心线为种子,路侧停车/另一片可行区不再误判挡路;`stop_block_ratio` 配置移除(block_ratio 仅保留日志)。
- **v2.7.1** — 走廊区间“脚下连通域”选区:行扫描自底行起逐行吸附可行类连通段(优先重叠、缝隙上限 8% 内容宽),障碍底边行同规则并以障碍中心为种子;绿化带对面的零散路面不再拉偏偏移/宽度/占道比;直行死区再放宽 1.5 倍(2%→3% 帧宽)。
- **v2.7.0** — 导航播报优化 + overlay 中文 + 底部方向指示器:直行死区放宽(0.8%→2% 帧宽),直行改为周期播报(`straight_repeat_ms` 默认 4s,首个有效直行帧立即播"保持直行"),道路偏移播报改为"向左前方偏移"/"向右前方偏移";FreeType 字形缓存加 UTF-8 解码 + CJK 字库自动探测(wqy-zenhei / Noto Sans CJK,`RKNN_FONT` 可覆盖),横幅随播报改中文并独立 36px 字号;无 CJK 字库时回退 ASCII 横幅;底部居中新增方向指示器(箭头按偏移倾斜 = 纠正方向,刻度绿带 = 直行死区,游标 = 当前 EMA 偏移,停止显示红色暂停图标)。
- **v2.6.0** — 盲道导航 M3:LK 金字塔光流稳像(Y 平面 1/4 下采样 + 3 层金字塔 + 网格角点,中值位移 + 内点率过滤),seg 更新间隙按帧间位移外推走廊偏移,新结果做单帧跳变抑制/连续跳变接受;`test_nav` 增加光流与稳定器用例。
- **v2.5.0** — 盲道导航 M2:空格子深度融合检测障碍(障碍底边行的走廊区间、侧向 ±8% 帧宽、占道比 block_ratio),近距(默认 ≤4m)正前方或横断走廊的障碍触发 STOP(CRITICAL),播报区分前/左/右;`test_nav` 增加障碍融合与 STOP 闭环用例。
- **v2.4.0** — 盲道导航 M1:seg 类别图走廊行扫描(k-of-n)+ 时间基滞回决策状态机(直行/转向/丢失/停止/感知告警),中文终端播报 + overlay 顶部 ASCII 横幅;新增 `test_nav` 单测;修复 `Frame` 拷贝赋值丢失 `t_capture_ns`(深度结果过期判定此前从未生效)。
- **v2.3.0** — 深度测距:新增 `kind: depth` 深度图模型(FP16 输出),聚合阶段给检测框填框内深度众数距离(米),标签显示 `类别 置信度% 距离m`;新增 `test_depth` 单测;sink 改为逐帧编码且封装时指定源帧率(修复输出视频时长与源不一致)。
- **v2.2.0** — ByteTrack 多目标跟踪(Post 后单写者 stage,检测框分配 track_id);双段式标签(左上 `类别 置信度%` 白字 + 右下 `#id` 黄字);匹配器/Kalman 三处数学修复(详见 commit)。
- **v2.1.1** — 检测框标签(类别名+置信度,FreeType 字形缓存画进 overlay 层)。
- **v2.0.0** — RGA-only 零拷贝管线:MPP 硬编替代 x264(370ms/帧 → 4.7ms/帧);输入帧 dma-buf 零拷贝导入;seg 调色板小图 + RGA 放大(overlay 29ms → 1.4ms);修复 NV12 pad 行绿条;**删除 CPU sink 与 --rga-overlay 开关(BREAKING)**;修复 yaml max_frames 覆盖 CLI。
- **v1.0.0** — 多模型并行流水线首个可用版本(det/pose/seg,RCAN 兼容基线)。

## 目录

```
apps/run_pipeline.cc        主程序
configs/pipeline.yaml       det + pose + seg(hybrid) + depth 配置
src/
  core/       types / queue / thread_pool / pipeline
  source/     Mp4MppDecoder / UvcMjpegDecoder(摄像头)
  dispatcher/ 每模型订阅 + every_n / drop
  preprocess/ RgaLetterbox(复用 M0)
  infer/      RknnDetector 零拷贝 IO
  models/     ModelSession(run + 输出快照)
  scheduler/  RGA / NPU / Post 执行器
  postprocess/yolo26_post / seg_post(复用 M0,含 NEON argmax)
  track/      ByteTrack 跟踪(每模型一个 tracker,单写者线程)
  nav/        盲道导航(走廊扫描 / 决策状态机 / 横幅与播报)
  aggregator/ LATEST / WINDOW
  sink/       RGA 合成(小图 mask 放大 + blend) + MPP 硬编 → ffmpeg 封装
  monitor/    TraceRecord / SPSC ring / Monitor 线程
tools/build_board.sh        板上编译
tools/field_watch.sh        户外插拔即录看守(插 UVC 开录,拔下收尾保存 mp4)
tests/                      M0 单测(test_post / test_seg / test_track / test_depth / test_nav)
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

# UVC 摄像头(/dev/video0 或 /dev/v4l/by-id/... 符号链接,MJPG 1920x1080@30fps;自动切 UVC 源)
./build-native/run_pipeline --config configs/pipeline.yaml --video /dev/video0 --out out/uvc.mp4
# 摄像头参数
./build-native/run_pipeline --config configs/pipeline.yaml --video /dev/video0 \
  --cam-size 1920x1080 --cam-fps 30 --out out/uvc.mp4

# 同时录制原视频(MJPG 直存,停止时自动封装 out/uvc_raw.mp4)
./build-native/run_pipeline --config configs/pipeline.yaml --video /dev/video0 \
  --out out/uvc.mp4 --raw-out out/uvc_raw.mjpg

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

**原视频同步录制**(`--raw-out out/raw.mjpg`,yaml 同名字段 `raw_out`):外部 ffmpeg 无法与管线
同时打开同一个 UVC 设备(V4L2 独占),所以在采集层把摄像头原始 MJPG 帧直接写盘 —— 零转码、
零画质损失,几乎不占 CPU。停止时自动执行
`ffmpeg -framerate <fps> -f mjpeg -i raw.mjpg -c:v copy raw.mp4`,不重新编码。
注意封装目标是"同基名 + .mp4",命名别和 `--out` 的成片重名(会覆盖);写盘失败(如磁盘满)只停录制、管线继续。

## 户外免键鼠自动录像

无人值守外拍:开机后 `tools/field_watch.sh` 常驻等待 UVC 摄像头,插上后约 2s 自动开录,
拔出后立即 SIGTERM 让管线优雅收尾(mp4 正常封装),然后等下一次插入。适合没有键盘/屏幕的场景。

```bash
# 一次性安装开机自启(@reboot crontab,无需 root;可重复执行覆盖)
tools/install_field_boot.sh install

# 手动起停(调试/临时)
nohup tools/field_watch.sh >> out/field/watch.log 2>&1 &
tools/field_stop.sh     # 让当前录像收尾后退出;勿用 pkill -f field_watch.sh(会误杀同名 ssh 命令)

# 卸载自启
tools/install_field_boot.sh uninstall
```

输出在 `out/field/`:`field_YYYYmmdd_HHMMSS.mp4`(成片,每插一次一段)、`last.mp4`(最新成片软链)、
`field_*_raw.mjpg` → `field_*_raw.mp4`(原视频,默认开;`last_raw.mp4` 软链;`RAW_REC=0` 关闭)、
`logs/field_*.log`(管线日志,尾部含 `[summary] frames=...`)、`watch.log`(看守日志)。
摄像头选择优先 `/dev/v4l/by-id/*-video-index0`,否则 `/dev/video0..9`;可用 `CAM_DEV` 指定。
分辨率/帧率/输出目录/可选推流用 `CAM_SIZE`(默认 1920x1080)、`CAM_FPS`(30)、`OUT_DIR`、
`RTSP_URL` 覆盖(加在 crontab 行首即可)。管线秒退会自动重试(连续 3 次退避 10s),
剩余空间 < 1GB 在看守日志告警。停止看守用 `tools/field_stop.sh`,不要 `pkill -f`。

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

## ByteTrack 多目标跟踪

Post 之后、Aggregator 之前的单写者 stage(`src/core/pipeline.cc` 的 `track_loop`):
每个模型独立一个 tracker,只跟踪纯检测框(pose 关键点框不进跟踪);pose/seg 帧直接透传聚合器。
迟到/乱序帧丢弃不回滚(重排缓冲已踩坑:every_n 模型的稀疏 seq 会把 exp+1 式缓存永久卡死)。

```yaml
track:
  enable: true
  high: 0.5        # 高分门槛(第一轮匹配)
  low: 0.1         # 低分门槛(低于丢弃,low~high 只用于恢复)
  new: 0.6         # 新建轨迹门槛
  confirm: 0.8     # 直通确认(量化分数 yo-yo 防闪断重建)
  match: 0.8       # 第一轮 IoU 距离阈值
  match2: 0.5      # 第二轮低分恢复阈值
  fps: 30          # 源帧率(lost 生命周期换算)
  max_lost_s: 1.0  # lost 保留秒数(超过删除,id 永不复用)
  min_area: 100    # 最小框面积
  class_gate: true # 类别门控(跨类绝不互配)
```

调试:`RKNN_TRACK_DEBUG=1` 输出 NEW(带 best_iou)/UNMATCH/REACT 事件行,`=2` 加每帧轨迹状态;
调试行含模型名(det/pose/seq 空间相互独立,勿混着分析)。

## 深度测距(depth 模型)

`kind: depth` 的模型只走前处理 + RKNN,不做后处理:输出 (1,1,H,W) FP16 深度(米),
Post 阶段转成 uint16 厘米图(0 = 无效)并带上该模型的 letterbox。每帧聚合后,
用**深度模型自己的 letterbox** 把检测框映射进深度图,框内采样(≤2048 点),
按 min~max 分 64 桶取众数桶均值(框内占主导的深度面,比均值抗背景/遮挡),
得到 `Det::dist`(米)。深度结果按采集时间戳判过期(>2s 不参与标注),
框标签显示为 `car 92% 3.2m`。

```yaml
  - name: depth
    path: models/yolo26n-depth-fp16.rknn
    kind: depth
    trigger: {every_n: 3}   # 深度推理慢,降帧率跑
    queue: {depth: 2, drop: oldest}
```

单测:`test_depth`(均匀深度 / letterbox 映射 / 众数 vs 均值 / 无效值 / 大框采样上限)。

## 盲道导航(M1/M2/M3)

`nav.enable: true` 时,decode_loop 在有结果更新的帧上内联跑决策层(纯 CPU,<0.2ms):
取 seg 模型类别图(只扫 letterbox 内容区,排除 padding),从画面中部到底部采 10 行,
按 `path_class` 找走廊中心线。每行只取“脚下连通域”那一段:自底行(种子取画面中心附近)
向远行逐行吸附,优先与下行区间重叠的连通段,否则只接受缝隙 ≤ 8% 内容宽的最近段——
绿化带对面、不连通的零散路面不会把区间拉宽/偏移带偏。最近 `rows` 个采样行至少
`min` 行命中才算走廊存在。
偏移量(帧宽归一化)过 EMA 后双阈值判直行/偏移;走廊丢失、近距阻挡、感知无效
都走时间基滞回(进入快/退出慢,与帧率无关)。事件(中文)打到 stdout:正常时按
`straight_repeat_ms` 周期播报"保持直行"(首个有效直行帧立即播),道路不居中播
"向左前方偏移"/"向右前方偏移"。overlay 顶部居中显示状态横幅(36px):字库含 CJK
(默认 wqy-zenhei / Noto Sans CJK)时显示
`保持直行` / `向左前方偏移` / `向右前方偏移` / `停止` / `无盲道`,否则回退 ASCII
(`GO STRAIGHT` / `KEEP LEFT` / `KEEP RIGHT` / `STOP` / `NO PATH`);可用 `RKNN_FONT`
指定字体文件。

M2 障碍融合(`obstacle_fuse.h`):各检测模型的框(pose 关键点跳过)按底边行映射进
走廊类别图,取该行走廊区间(连通段规则同上,种子=近端行走中心线;被障碍自身像素
遮挡时向上探 8 行),算侧向
(bbox 中心相对走廊中心,±`obstacle_side_thresh` 帧宽内算正前方)与占道比
(`block_ratio` = bbox 与走廊交叠宽 / 走廊宽,仅记录日志)。距离取 depth 模型的
`Det::dist`(米),按近→远保留最多 4 个。`dist ≤ stop_dist_m` 且正前方 → STOP;
侧向障碍只走偏移播报(绕行),不停止。

M3 光流稳像(`flow_lk.h` + `offset_stab.h`):decode 线程每帧对源帧 Y 平面
(1/`scale` 下采样)→ 3 层金字塔 → 网格角点 LK,取全局位移中值 + 内点率
(局部运动/跟踪失败点被一致性过滤)。seg 结果按 `every_n` 稀疏更新,间隙帧用该位移
外推走廊偏移(决策输入从阶梯变连续);新 seg 结果与预测偏差 ≤ `jump` 时按 `accept`
增益融合,单次大偏差只小步修正(掩码闪变),连续两次大偏差视为真实变化直接接受。
光流失效(内点率不足/位移超限)时自动退回原始偏移,不影响决策。

底部方向指示器(`src/sink/nav_indicator.h`,与横幅同帧画进 RGA overlay 层):
面板居中贴底,大头针箭头按 EMA 偏移倾斜(±32°)= "下一步往哪走";颜色分级
绿(直行)/ 琥珀(轻偏)/ 橙红(强偏,|offset|>strong)/ 红(停止,暂停图标)。
下缘刻度带:绿段 = 直行死区,白线 = 满量程 ±15% 帧宽,游标 = 当前偏移
(死区内贴中心)。跟随箭头方向微调即可回到走廊中心的安全路线。
画面上另标出近端参考点:该采样行的走廊区间线 + 区间中点靶标(原始值,未过
稳像/EMA),可一眼核对扫描取的是哪一行、点落在哪(最近行贴底时整体上移半个靶标以免裁切)。

```yaml
nav:
  enable: true
  model: seg              # 用哪个 seg 模型的类别图
  path_class: 0           # 盲道类别 id(可行道路)
  rows: {top: 0.50, bottom: 1.00}     # 采样行带(眼镜相机前视,近场从画面中部起)
  corridor_check: {rows: 3, min: 2}   # k-of-n 走廊存在判定
  offset: {deadband: 0.03, strong: 0.05, ema: 0.35}  # 直行死区 3% 帧宽(再放宽 1.5×),>5% 强偏
  hysteresis: {lost_enter_ms: 500, lost_exit_ms: 300, stop_enter_ms: 200, stop_exit_ms: 600}
  announce: {min_interval_ms: 1800, stop_repeat_ms: 3000, straight_repeat_ms: 4000, invalid_warn_ms: 2000}
  stop_dist_m: 4.0          # 正前方障碍 <= 此距离 -> STOP;侧向障碍只提示偏移
  obstacle_side_thresh: 0.08  # |障碍中心-走廊中心| <= 帧宽*此值 -> 正前方
  stab: {enable: true, scale: 4, levels: 3, inlier_min: 0.40, max_disp_norm: 0.25,
         jump: 0.06, accept: 0.6}   # M3 LK 光流稳像
```

绕行路线建议(避开挡路侧的方向指引)在后续里程碑。调试:`RKNN_FLOW_DEBUG=1`
每秒输出一行光流统计(dx/dy/inlier/pts/耗时)。

单测:`test_nav`(扫描中心/偏移、letterbox 映射、k-of-n、障碍融合侧向+占道比+STOP 闭环、
转向分级、丢失/停止滞回、感知告警、防抖、播报节流、光流平移恢复/无效判定、
偏移外推/跳变抑制/抖动收敛、指示器绘制与颜色分级)。

### 提示音(耳机口)

nav 事件同时驱动 3.5mm 耳机口播报(`audio.enable: true`,板载 ES8388 声卡,无喇叭时用耳机):

| 事件 | 播报 | 文件 |
| --- | --- | --- |
| STOP 停止 | 定制紧急警示音(0.65s,源自 `stop.mp3`),队列优先 | `stop.wav` |
| 向左前方偏移 | 女声"向左前方" | `veer_left.wav` |
| 向右前方偏移 | 女声"向右前方" | `veer_right.wav` |
| 无盲道(走廊丢失) | 女声"盲道丢失，请注意" | `lost.wav` |
| 感知告警 | 女声"感知异常，请小心" | `sensor_warn.wav` |

直行不发音(否则全程出声)。播放走后台线程 + `aplay -D <device> -q <wav>`,
不阻塞 decode;STOP 会清空积压立即播,其余最多积压 3 条丢旧。
重新生成音效:`python3 tools/gen_alert_tones.py`(macOS;语音用 `say` 音色美佳 Meijia,
`afconvert` 转 WAV 并 `ffmpeg` 去首尾静音,STOP 为程序合成;板上只播放现成文件)。
设备串默认按声卡名 `plughw:CARD=rockchipes8388,DEV=0`(`aplay -l` 可查);
文件缺失或 aplay 失败只在启动/首次失败时打日志,管线继续跑。

```yaml
audio:
  enable: true
  device: plughw:CARD=rockchipes8388,DEV=0
  dir: assets/alerts
```

## 已知约束

- **同一 `rknn_context` 不能并发 `rknn_run`**;`rknn_dup_context` 后首次 `run` 在本板 SDK(2.5.0)上 SEGV。
  当前实现:共享 ctx + 每 session 一把锁,不同模型之间仍可并行。
- Monitor 的 NPU load 读取 `/sys/kernel/debug/rknpu/load` 需要 root,普通用户显示 `(-100%)`。
- 对外报数建议先锁 NPU/DMC/CPU governor 为 performance(需 sudo)。
- CLI `--video` / `--out` 优先于 yaml(带 `_from_cli` 标记);yaml 只有在 CLI 没传时才生效。
- overlay 全部走 RGA 硬件合成:det/pose 全分辨率细线,seg 调色板画 640x360 小图后 RGA 放大,两层 SRC_OVER 叠加。
- Sink 每帧都编码(输出与源等长);latest 模式只在结果更新时重画 overlay,没更新沿用上一帧。MPP 硬编 NV12 零拷贝(dma-buf 导入),ffmpeg 只做 mp4 封装(`-c:v copy`,裸流按源帧率 `-framerate` 封装)。

## Monitor

每秒输出:温度 / NPU 频率 / DDR 频率 / 内存,以及每模型
`fps / pre_p95 / inf_p95 / post_p95 / inf_mean / e2e_p95 / e2e_max / dropQ / skip`。
JSONL 同步写 `logs/stats.jsonl`。
