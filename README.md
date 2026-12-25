# rknn_pipeline — RK3588 多模型并行视觉流水线

Orange Pi 5 Plus (RK3588) 上的多模型并行推理 demo:
MP4 或 UVC 摄像头 → MPP 硬解(NV12 dma-buf)→ FrameDispatcher → RGA letterbox → NPU(3 worker)→ 后处理 → Result Aggregator → RGA Sink(MPP 硬编 → ffmpeg 封装)。

## 版本

- **v2.10.0** — 统一时间尺度/鲁棒感知(Trust-Budget / Evidence,取代分散 ms 滞回):
  ① **观测一致性门控** — NavStage 对每个新 seg 观测(同采集帧 det 配对)做 2-of-3 中位数离群门控
  (目标横向跳变 `jump_max=0.08`、面积/宽度单帧骤降 `drop_ratio=0.5`、margin 相对中位数骤降);
  单帧离群/空白/低 margin 不再直接报警,而是进入**信任预算** `trust_hold_ms=200`(coasting),
  沿用上次接受态与目标 EMA,overlay 冻结上次接受的 seg 小画布;
  ② **连续证据确认故障/恢复** — 缺测/离群持续超过信任预算才确认故障
  (区域/几何 `CorridorLost`;低置信/离群/过期 `SensorWarn`,原因与 margin/cells/age 保留到
  info 条);故障后连续 `evidence_obs=2` 个好观测立即恢复,不再有 300ms 恢复惩罚;
  ③ **Decision 证据化** — 删除 `lost_enter/exit`、`invalid_warn_ms`、`recovery_exit_ms`、
  `veer_prompt_*_ms` 等状态计时;强制偏移按新观测序号计数(Blocked 2 观测 ≈132ms,
  Angle/Trunc/Shallow 3 观测 ≈200ms);障碍 STOP 保留独立危险旁路 `stop_enter/exit/hold_ms`,
  不被信任预算平滑;`quality_fail_confirm_ms` 等旧配置键删除,统一为 `nav.temporal` 配置块;
  ④ **近场浅区自适应** — `min_reach_y` 0.10→0.05(`far_y=0.944` 只有 5.6% 前视也能给近场目标),
  消除 546 小区域 Shallow Stop;真正无锚点区域/质量失败仍 fail-closed;
  ⑤ **显示同步** — 信息条显示真实故障原因与 `[容错:reason]` 标识;`CorridorLost` 隐藏分割叠色
  避免残留假绿色;`f=488`/`f=548`/`f=546~562` 单帧抖动/恢复滞后问题统一解决。
  新增 `test_trust` 单测与 `nav_event_stats.py` 短停留(<300ms)/ABA(<500ms)闪变统计。

- **v2.9.2** — 感知抖动容错与安全状态退出滞回(解决单帧模型不稳导致横幅闪变):
  ① **统一无效确认窗** — `quality_fail_confirm_ms: 150` 覆盖几何质量、margin 低置信、
  seg/det 新鲜度失败:失败期间沿用上次有效感知(不清空 `perc_`,不重置 EMA、不切横幅),
  持续失败才进 `CorridorLost`/`SensorWarn`;修复此前 hold 分支提前清 `perc_` 导致
  `f=818` 单帧闪“感知异常”的缺陷;
  ② **seg/det 同帧配对** — seg 新帧按 `t_capture_ns` 等同一采集帧 det(最多
  `det_pair_wait_ms: 80`,超时才退化用最近 det),擦框/障碍融合只取同帧 det,
  消除 det/seg 到达顺序造成的质量门翻面;
  ③ **安全状态退出确认** — 新增 `hysteresis.recovery_exit_ms: 300`:`SensorWarn`
  与浅区/截断方向不明触发的 `Stop` 回直行前要求连续正常感知 300ms,防止
  Stop→Straight 单帧闪回;真实障碍 STOP 仍走原 `stop_exit_ms` 滞回;
  ④ **提示原因细化** — `SensorWarn` 信息条区分 `seg过期 age` / `det结果过期` /
  `低置信 margin/cells`,不再统一误写 `seg>1000ms`。

- **v2.9.1** — 修复 cut3502 回放中 `无盲道，请停止` 高频误触发 + 左偏阈值:
  ① **几何只随新 seg 帧重算**——此前 det 结果(比 seg 早到)和 seg 结果各触发一次重算,
  同一 seg 帧可能先配旧/新 det 算一次、再算一次,质量门在两帧错配组合间来回翻导致
  `CorridorLost` 高频。现 `NavStage` 用 seg `frame_seq` 判重,同一 seg 帧的 det/depth 更新
  不再重算几何;
  ② **质量门阈值按 3502 帧回放重校准**——`min_anchor_width` 0.06→0.02(原阈值拒绝
  0.05~0.07 的正常窄人行道),`min_region_frac` 0.002→0.0005,`seg_min_margin` 150→120
  (窄区域采样少时正常 margin 可到 123~170);新增 `quality_fail_confirm_ms: 150`:
  质量门短暂失败先沿用上次有效几何、不重置 EMA,持续超时才 `CorridorLost`;
  ③ **STOP 进入必须当前帧仍有阻挡**——`stop_hold` 只用于已处于 STOP 的退出宽限,
  单帧未知距离/消失障碍不再被 hold 拖成新 STOP,消除大量「停止(深度宽限窗内)」;
  info 条/日志区分区域过浅/截断/深度宽限;
  ④ **左偏专用阈值**——新增 `offset.left_deadband: 0.08`(右偏仍 0.062),角度强制路径
  横向下限取 `max(angle_min_offset, deadband_for(off))`,左偏告警减少。

- **v2.9.0** — 沿可行道路安全行走加固(V1~V4;范围仅直行安全,不含过马路/拐弯/地图):
  ① **决策/几何 fail-closed**——感知无效/几何质量失败不沿用旧目标(EMA 重置),截断/过浅等方向不可靠时绝不退回直行,几何质量失败绕过 `lost_enter` 直接 `CorridorLost`,安全态绕过节流必播事件,低置信感知按 `invalid_warn_ms` 报 `SensorWarn` 并重置强制偏移计时;
  ② **分割质量门**——SegPost 在 argmax 同趟采样 top1−top2 margin(8px 步长 80×80 网格,通道主序+NEON 查表,post_p95 基本不变);NavStage 只统计锁定区域内采样点 margin 均值,低于 `seg_min_margin`(150,正常回放 p01≈185)判感知无效;另检查锚点宽度/交叠/区域面积质量门;
  ③ **障碍/测距可靠性**——det 类别内 NMS 默认开启(YAML `nms/iou/topk` 可配);depth−det 按采集时间戳双向配对,窗口 `depth_sync_max_ms`(700ms,覆盖 depth p95≈508ms),过期或错配即清空旧距离标未知(每帧检查,不残留);未知距离仅当占道比 ≥ `stop_block` 时 fail-closed 停止,正前方未知距离仍由廊道截断强制偏移兜底;障碍融合槽位按危险度优先保留;
  ④ **并发/收尾**——每 worker 独立 SPSC TraceRing 修复多生产者竞争;NPU 输出改任务独占快照池(`shared_ptr` 移交 Post)消除共享缓冲覆盖;det 新鲜度门 `det_max_age_ms`(500ms,过期判感知无效);`stop()`/SIGTERM 先唤醒队列再 join,SIGTERM 收尾能正常封装 mp4;ffmpeg 封装改 `fork/execvp`(无 shell)+ `mkstemp` 临时裸流 + 临时 mp4 原子 rename,输出帧计数原子化。
  新增固定基准 `tools/bench_nav.cc`(NavStage CPU 微基准)与 `tools/bench_replay.sh`(固定视频回放耗时/事件统计);V0→V4 回放输出 450 帧、drop_q=0、timeout=0,det/seg/depth e2e_p95 保持 ~32/64/508ms 无回归。

- **v2.8.1** — off 分布标定:安装偏置扣除 + 数据推导阈值。正常行走 found 帧 off
  实测(cut3502 两次回放合并 n=4016):中位数 **+0.091**(两次极差 0.0001,右镜腿
  安装/佩戴的系统性偏置),σ_robust(MAD)=0.0277,**非正态**(skew −2.6 / kurt +12.5,
  KS 拒绝)→ 阈值改用稳健统计推导。标定采用**锚点右移**:`nav.line.anchor_cx`
  0.5→**0.591**(+median 0.091),off/EMA 角度/区域锁定/连线校验/绘制共用同一
  中心(单参数,最简);安全性:近端走廊宽实测 ~0.31~0.35 >> 右移量,半圆(半径
  0.025)仍稳落可行区,偏置随目标深度分桶验证(y≈0.9:+0.06 / y≈0.7~0.8:+0.10 /
  y≈0.5:+0.035,安装朝向+走位混合,常量右移对主导行走段成立);
  deadband 0.10→**0.062**(=2σ_robust,σ 按锚点标定后分布重标:n=2832,0.0309)、
  strong 0.14→**0.124**(=4σ)、施密特退出系数从硬编码 0.6 改为可配
  `offset.exit_ratio: 0.5`(退出阈值≈1σ,避开噪声带),`angle_min_offset` 跟随
  db。此前 deadband 恰好压在行走带中位数上沿 → 正常行走频繁 veer_right
  (2 分钟 10~13 次)且 veer_left 几乎为零;标定后 off 中位数 +0.010(≈0.3σ,
  不追,避免过拟合单段视频)、正负帧 1836/991 恢复对称。**额外收益**:锚点半圆
  落到脚下真实路面位置后,区域锁定率提升 ~40%(found 帧 2023→2832),原先
  跟丢的困难帧被纳入跟踪,corridor_lost 事件 8→5。
  新增 `tools/nav_off_stats.py`([nvd]/[nvl] 配对解析 → 稳健统计 + KS 正态性 +
  建议参数,多日志跨录像对比)。单测新增锚点右移标定与 exit_ratio 可配用例。
  注:field_20261217 录像无盲道场景(区域锁定 2/352 帧),跨场次偏置复核待新素材。
- **v2.8.0** — nav 收敛重构 + 头动误报修复(不留新旧开关,旧路径直接删除):
  ① **平滑收敛单点**——删掉三层叠加的目标点 EMA(原仅显示用)/OffsetStab 光流外推/
  decision 标量 EMA,改为目标点向量 EMA 统一派生判定量(`target_ema.h`:角度/偏移/
  强制偏移原因;丢失期保持不重置),决策与 overlay 画的是同一条线;
  ② **头动误报修复**——旧角度判定用逐帧原始值 atan2(dx·W,dy·H),最浅前视
  (reach=10% 画高)时 |off|>5.6% 幅宽即超 45° 并绕过 10% 死区强制播偏移
  (转头/歪头误报的几何根源);现角度由 EMA 目标计算,并加横向下限
  `angle_min_offset`(=0.10,与死区同量级:低于死区的"角度证据"不信任);
  ③ **强制偏移双档计时**——`prompt_reason`(Angle/Truncated/Blocked/Shallow)取代
  布尔 offset_prompt:Blocked(撞 det 障碍)快档 `veer_prompt_blocked_ms: 300`,
  其余慢档 `veer_prompt_angle_ms: 600`(旧键 veer_prompt_enter_ms 删除);退出即时;
  ④ **大幅删减**——`line.enable` 退化模式、`offset_stab.h`、`nav.stab` 配置段、
  nav↔光流决策耦合(FlowMotion 参数/latest_flow)全部删除;光流降级为纯诊断线程
  (RKNN_FLOW_DEBUG 开启,逐帧 `[flw] seq/dx/dy/inlier/pts` 日志按 seq 与 [nvs]
  离线对齐做头动归因;调参期结束后整体删除);
  ⑤ **日志/测试**——[nvl] 增 seg_age/raw_ang/ema_ang/prompt_ms/reason,[nvs] 增
  reason;test_nav 删稳像与旧语义用例,新增浅目标角度放大复现/EMA 尖峰吸收/
  双档计时/原因分级等用例,全绿。
- **v2.7.9** — 截断判定容忍小占比失败行:连线连通判定由"每个采样行都必须落在锁定区域内"
  改为失败行占比容忍 `nav.line.fail_tol`(默认 0.15,`LineCfg::fail_tol` →
  `NavLineParams::fail_ratio_tol`):校验点中失败行 ≤15%(掩码边缘毛刺/1~2 行小缺口等
  噪声)不算截断、不再触发强制偏移提示;真挡路或大段出域(>15%)照常判截断。`fail_tol: 0`
  = 旧行为(每行必检),yaml 可调;障碍(det 框)相交检查不受影响。test_nav 新增小缺口忽略
  /零容忍必断/大缺口仍截断三组断言。
- **v2.7.8** — overlay 重排:移除底部方向指示器的长方形面板(箭头/刻度/游标),保留画面
  几何元素(锚点半圆/目标连线/近端参考点);左上角新增**信息条**(20px 黑底白字,逐帧
  重画,不走 redraw 脏矩形):第一行 = 当前状态的**触发条件 + 触发数值** —— 直行
  `|off|<db`、偏移 `off>=db` 或强制路径(截断/撞障碍/角度超限,附 ang)、STOP 附主要
  障碍 `dist/blk/cx/cls`(判据与 decision.h is_blocking 一致)、丢失/感知异常附原因;
  第二行 = 源帧号 `f=<seq>`(与 [nav] 事件/调试日志的 frame_seq 对齐)。新增
  `RgaSink::set_nav_info()`,`SinkJob` 增 `nav_info` 字段;test_nav 指示器用例同步重写
  (面板区域透明断言 + 参考点四色分级)。
- **v2.7.7** — 直行优先 + 摇晃抑制(头戴相机):① 强制偏移(廊道截断/角度超限)加持续时间
  滞回 `veer_prompt_enter_ms`(默认 0=旧行为;yaml 设 300ms)——offset_prompt 此前是逐帧
  瞬时判定且绕过死区,走路摇晃/seg 掩码闪变的单帧截断直接播偏移,是"摇晃一下就报"的
  主要来源;② 直行死区 `deadband` 0.03→0.05 帧宽(1080p 下 58→96px),`strong` 0.05→0.08;
  ③ 三处平滑放慢:目标点 EMA 0.5→0.25、决策 offset EMA 0.35→0.25、稳像融合增益
  `accept` 0.6→0.45。实测(raw1618):旧参数对 offset 3~4.4% 的贴死区小偏移即报,
  新参数滤除/延后;真实偏移(>5%)照常播报,STOP 路径不受影响。全部参数 yaml 可调。
- **v2.7.6** — 标注实时性修复:depth 单次推理 ~1s,`every_n: 7`(4.3Hz)折合 ~4.3
  worker·秒/s,超过 NPU 3 worker 总容量 → det/seg 结果排队,e2e_p95 ~900ms,
  overlay 分割/检测框相对画面滞后 ~0.9s(约 13 个输出帧),被感知为"标注慢一拍"。
  改 depth `every_n: 7→10`(3Hz)+ NPU 队列 16→8(排队上限小,结果更新鲜):
  det/seg e2e_p95 894/874ms → **63/64ms**,dropQ 6-9/s → 0,NPU load 100%→66%,
  depth 单次 inf 534→268ms(不再抢核);标注滞后降到 ~1 个输出帧。副作用:
  STOP 判距更新率 4.3→3Hz(stop_hold_ms 400ms 宽限内不受影响)。
- **v2.7.5** — 输出隔帧:新增 `out_every_n`(yaml 顶层,默认 1 = 旧行为),每 N 帧才向
  sink 投 1 帧,输出 mp4 / RTSP 推流 fps = 源 fps/N(N>1 时编码器码控、gop 与封装
  帧率同步改,输出时长与源一致);nav 决策/跟踪/光流仍逐帧跑不受影响。pipeline.yaml
  设 `out_every_n: 2` 对齐 seg 的 every_n(输出 30→15fps,只编码分割帧),det
  every_n 同步 1→2(与 seg 同帧跑,输出帧始终有检测框)。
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
按 25cm 固定分桶(0.3m~20m 共 79 桶,主桶需 ≥8 点且占比 ≥8%)取主桶均值
(框内占主导的深度面,比均值抗背景/遮挡),得到 `Det::dist`(米)。
深度与检测按**采集时间戳双向配对**:两者差与深度年龄均 ≤ `nav.depth_sync_max_ms`
(默认 700ms,覆盖 depth p95≈508ms),每帧检查,过期/错配即清空旧距离标未知,
不残留旧读数;框标签显示为 `car 92% 3.2m`。

```yaml
  - name: depth
    path: models/yolo26n-depth-fp16.rknn
    kind: depth
    trigger: {every_n: 3}   # 深度推理慢,降帧率跑
    queue: {depth: 2, drop: oldest}
```

单测:`test_depth`(均匀深度 / letterbox 映射 / 众数 vs 均值 / 无效值 / 大框采样上限)。

## 盲道导航(M1/M2/M3)

`nav.enable: true` 时,decode_loop 每帧内联跑决策层(纯 CPU;离线微基准
A55≈0.64ms/帧、A76≈0.20ms/帧,无新模型结果帧走缓存路径 <1µs)。
核心是**固定锚点 + 区域锁定**:取 seg 模型类别图(只扫 letterbox 内容区,排除 padding),
锚点是画面底部中心一个**固定小半圆**(圆心 `anchor_cx`、半径 `anchor_radius` 都是常量,
逐帧不动),与它有交集的可行走连通域(4 邻域,`path_class`)即"当前可行区域";
交集最大的那块被锁定(其余连通域一律不用)。锁定区域内按 `rows` 采 10 行取各行区间中点
(逐行吸附,优先重叠段,缝隙 ≤ 8% 内容宽;最近 `corridor_check.rows` 行至少 `min` 行命中
才算区域存在),目标点 T = **锁定区域最深采样行的中线点**(随分割逐帧变化,永远落在可行区内,
不外推、不依赖固定目标行)。**质量门**:锚点走廊宽度 ≥ `min_anchor_width`(0.02)、半圆交叠 ≥ `min_overlap_frac`(0.04)、
锁定区域面积 ≥ `min_region_frac`(0.0005),且锁定区域内分割采样 top1−top2 margin 均值
≥ `seg_min_margin`(默认 120;0=关闭)。**统一信任预算**:每个新 seg 观测做 2-of-3 中位数离群门控,
单帧空白/低 margin/目标跳变不更新接受态、不报警,200ms 信任预算内沿用上次接受态(coasting);
持续失败才确认 `CorridorLost`/`SensorWarn`,故障后连续 2 个好观测立即恢复;同一 seg 帧的
det/depth 后到不重算几何(避免跨帧组合翻转),同采集帧 det 配对等待 `det_pair_wait_ms=80`。廊道校验:锚点→T 的**连线中心**逐行落在锁定区域内(半圆内的行
不要求;失败行占比 ≤ `fail_tol`(默认 5%)且连续失败采样行 ≤ `max_fail_run`(默认 1,
只容忍孤立单点噪声)才当掩码边缘噪声忽略、不算截断,超过才算)且不与
任何 det 框相交(校验用擦除 det 框后的类别图——seg 会把车辆大侧面误判为可行类);窄行
放不下带宽不算截断,band_half 只用于目标行处画带。廊道在域内且 |EMA 方向角| ≤ `max_angle_deg` →
**保持执行**(按偏移双阈值正常判直行/偏移);角度超限(还须 |offset| ≥
`angle_min_offset` 横向下限——16:9 下最浅前视时 45° 仅需 5.6% 幅宽,低于死区的
"角度证据"是头动误报主源)或廊道被截断 → **提示偏移**
(决策层绕过死区强制播报偏移,方向取目标所在侧;Blocked 撞障碍需连续 2 个新观测
`prompt_blocked_obs=2`,角度/截断/过浅需 3 个 `prompt_slow_obs=3`,退出即时;
截断/过浅等方向不可判定时 fail-closed 进 STOP,不退回 Straight);`min_reach_y=0.05`
允许近场目标,小区域不再直接 Shallow Stop。
目标固定为区域最深点、不做可达退化:
截断的廊道照实画出来,**提示判定的廊道和画面画的是同一条**。目标点过
`ema_alpha` EMA(**全链路唯一平滑源**:角度/偏移/提示/显示都由它派生;有效帧更新,
几何质量失败/无有效目标时重置,禁止旧目标跨失效区间带回),画面上半透明灰线标出 A→T 连线 + ±band_half 廊道边线,底部中心画出
锚点半圆。偏移量(帧宽归一化)= EMA 目标 x − 锚点 x,直接双阈值判直行/偏移
(决策无二次 EMA);走廊丢失/感知无效由 NavStage 连续证据确认后直接进入
`CorridorLost`/`SensorWarn`,连续 2 个好观测立即恢复;近距障碍 STOP 保留独立危险旁路
`stop_enter/stop_exit/stop_hold_ms`;安全态(CorridorLost/SensorWarn)绕过播报节流。事件(中文)打到 stdout:正常时按
`straight_repeat_ms` 周期播报
"保持直行"(首个有效直行帧立即播),道路不居中播"向左前方偏移"/"向右前方偏移"。
overlay 顶部居中显示状态横幅(36px):字库含 CJK(默认 wqy-zenhei / Noto Sans CJK)时
显示 `保持直行` / `向左前方偏移` / `向右前方偏移` / `停止` / `无盲道`,否则回退 ASCII
(`GO STRAIGHT` / `KEEP LEFT` / `KEEP RIGHT` / `STOP` / `NO PATH`);可用 `RKNN_FONT`
指定字体文件。

M2 障碍融合(`obstacle.h`,用未擦除的原始类别图——障碍占住的地面要算进走廊宽):
各检测模型的框(pose 关键点跳过)按底边行映射进走廊类别图,取该行走廊区间
(连通段规则同上,种子=锚点行中心;被障碍自身像素遮挡时向上探 8 行),算侧向
(bbox 中心相对走廊中心,±`obstacle_side_thresh` 帧宽内算正前方)与占道比
(`block_ratio` = bbox 与走廊交叠宽 / 走廊宽)。距离取 depth 模型的 `Det::dist`(米),
按危险度优先(挡路 > 未知距离 > 距离近)保留最多 4 个。`dist ≤ stop_dist_m` 且
(正前方 **或** 占道比 ≥ `stop_block`)→ STOP——窄人行道上偏向一侧的车辆/行人实占
走廊大半,只按中心线判会漏 STOP;距离未知时仅当占道比 ≥ `stop_block` 才 fail-closed
判挡路(中心线未知障碍交廊道截断/强制偏移兜底);其余侧向障碍只走偏移播报(绕行),
不停止。深度模型 ~3Hz,`stop_hold_ms` 宽限窗内短暂的远读不清零 STOP 进入计时、
不启动退出计时,避免 3m 级障碍因读数抖动漏报;`depth_sync_max_ms` 超窗则清空距离
标未知。检测类别内 NMS 默认开启(YAML `nms: 1`,`iou: 0.45`,`topk` 可配)。

光流诊断(`flow_lk.h`,v2.8.0 起不参与决策):flow 线程每帧对源帧 Y 平面
(1/4 下采样)→ 3 层金字塔 → 网格角点 LK,取全局位移中值 + 内点率
(局部运动/跟踪失败点被一致性过滤)。`RKNN_FLOW_DEBUG=1` 时逐帧打
`[flw] seq/dx/dy/inlier/pts/ok`,离线按 seq 与 `[nvs]`/`[nvl]` 对齐做头动误报
归因;每秒另有 `[flow]` 耗时统计。调参期结束后连同线程/队列整体删除(已列待办)。

导航几何元素(`src/sink/nav_indicator.h`,与横幅同帧画进 RGA overlay 层;
旧"底部方向指示器"面板已于 v2.7.8 移除,v2.8.0 起退化模式绘制一并删除):
A→T 连线 + ±band_half 廊道边线(半透明灰)、目标行带宽区间 + 中点靶标
(颜色分级 绿=直行 / 琥珀=轻偏 / 橙红=强偏(|offset|>strong)/ 红=停止)、
底部中心锚点半圆。状态/触发条件/触发数值见画面左上角信息条
(`RgaSink::set_nav_info`:强制偏移附原因(截断/撞障碍/区域过浅/超角)与
ang/off 数值,第二行源帧号,与 [nvs] 日志对齐)。

```yaml
nav:
  enable: true
  model: seg              # 用哪个 seg 模型的类别图
  path_class: 0           # 盲道类别 id(可行道路)
  rows: {top: 0.50, bottom: 1.00}     # 采样行带(眼镜相机前视,近场从画面中部起)
  corridor_check: {rows: 3, min: 2}   # k-of-n 走廊存在判定
  line:                   # 固定锚点+区域锁定:锚点=底部中心固定小半圆,锁定与它相交的可行连通域
    anchor_cx: 0.591      # 锚点半圆圆心 x(右移 0.091 = 安装偏置标定;0.5=不标定)
    anchor_radius: 0.025  # 锚点半圆半径(帧宽归一化,固定不动)
    max_angle_deg: 45     # EMA 目标方向角上限,超过提示偏移
    band_half: 0.015      # 带状单侧半宽(帧宽归一化;窄行收敛为段宽 30%)
    stride_rows: 2        # 连线校验的 mask 行采样步长
    min_reach_y: 0.05     # 近场自适应:允许仅底部 ~5% 前视的近场目标
    ema_alpha: 0.25       # 目标点 EMA = 全链路唯一平滑源(角度/偏移/提示都由它派生)
    fail_tol: 0.05        # 连通失败行占比容忍(<= 此值且连续失败<=max_fail_run 忽略)
    max_fail_run: 1       # 连续失败采样行上限(1=只容忍孤立单点,连续2点即截断)
    min_anchor_width: 0.02 # 锚点走廊最小宽度(帧宽归一化;仅挡极小碎片)
    min_overlap_frac: 0.04 # 锚点半圆最小交叠比例
    min_region_frac: 0.0005 # 锁定连通域最小面积占 mask 比例(约 205px@640)
    angle_min_offset: 0.062 # 角度路径横向下限(低于死区的"角度证据"不信任)
  offset: {deadband: 0.062, left_deadband: 0.08, strong: 0.124, exit_ratio: 0.5}  # 直行死区/强偏(帧宽归一化,
                     # 决策无二次 EMA);退出阈值=exit_ratio×deadband(施密特防边界摆动)
  temporal:            # 统一时间尺度:观测一致性 + 信任预算 + 连续证据
    evidence_obs: 2    # 连续坏观测确认故障 / 连续好观测确认恢复
    median_window: 3   # 2-of-3 中位数离群门控
    trust_hold_ms: 200 # 单帧缺测/离群时沿用上次接受态的最长时间(coasting)
    jump_max: 0.08     # 目标点单帧跳变离群门限(归一化)
    drop_ratio: 0.5    # 面积/宽度单帧骤降比例门限(相对中位数)
    prompt_blocked_obs: 2  # Blocked 强制偏移连续新观测数
    prompt_slow_obs: 3     # Angle/Trunc/Shallow 强制偏移连续新观测数
  hysteresis: {stop_enter_ms: 200, stop_exit_ms: 600, stop_hold_ms: 400}
                     # 仅障碍 STOP 危险旁路保留毫秒滞回
  announce: {min_interval_ms: 1800, stop_repeat_ms: 3000, straight_repeat_ms: 4000}
  stop_dist_m: 4.0          # 近距障碍(<= 此距离)才参与 STOP 判定
  stop_block: 0.5           # 占道比 >= 此值的宽障碍也算挡路
  obstacle_side_thresh: 0.08  # |障碍中心-走廊中心| <= 帧宽*此值 -> 正前方
  max_result_age_ms: 1000   # seg 结果超过此时长未更新 -> 感知无效
  depth_sync_max_ms: 700    # depth-det 采集时间戳差/深度年龄上限,超窗清空距离
  det_max_age_ms: 500       # det 结果最大年龄,过期判感知无效 fail-closed
  det_pair_wait_ms: 80      # seg 新帧等待同采集帧 det 的最长时间(ms)
  seg_min_margin: 120       # 锁定区域采样 top1-top2 margin 均值下限(0=关闭)
```

绕行路线建议(避开挡路侧的方向指引)在后续里程碑。调试:`RKNN_NAV_DEBUG=1`
逐帧输出 `[nvd]`(接受观测/区域/年龄)/`[nvh]`(coast/recover/reject 证据状态)/
`[nvl]`(连线:raw_ang/ema_ang/off/reason/prompt_obs)/`[nvo]`(障碍)/`[nvs]`(播报事件+reason);`RKNN_FLOW_DEBUG=1`
开启光流诊断线程(逐帧 `[flw]` + 每秒 `[flow]` 耗时统计)。

阈值标定流程(换佩戴方式/安装位后需重标):`RKNN_NAV_DEBUG=1` 回放一段日常行走
录像收 stderr → `tools/nav_off_stats.py 日志... --merged` → 输出 median/σ_robust/
KS 正态性与建议值(anchor_cx += median;db = 2σ;strong = 4σ;exit_ratio 0.5)→
回填 yaml。多份日志对比可检查偏置跨场次稳定性。

单测:`test_nav`(走廊扫描中心/letterbox/k-of-n/连通域吸附/中线点列、det 框擦除、锚点区域锁定与质量门、
连线校验与区域最深点引导(角度/截断几何量)、连续失败行截断、分割 margin 质量门、障碍融合侧向+占道比+危险度槽位+未知距离、
转向分级、fail-closed 方向不可判 STOP、几何失败直进 CorridorLost、丢失/停止滞回、stop_block 占道比 STOP、
stop_hold 深度抖动、感知告警、防抖/节流、强制偏移双档计时(blocked 快/angle 慢)、
浅目标角度放大与横向下限、目标点 EMA 尖峰吸收、光流平移恢复/无效判定、指示器绘制与颜色分级);
`test_seg` 含 margin 采样与 mask 不变断言;`test_post` 含 NMS 默认开/显式关;`test_depth` 含深度配对新鲜度;`test_trust` 覆盖单帧坏帧/低 margin coasting、信任预算耗尽故障、连续 2 观测恢复。

固定基准:`tools/bench_nav.cc`(NavStage/Decision CPU 微基准,可 `taskset` 绑核)与
`tools/bench_replay.sh <label> [max_frames]`(固定视频回放输出墙钟/帧数/模型耗时 p95/丢帧/
nav 事件计数)。`tools/nav_event_stats.py log...` 进一步按状态统计事件频率、「保持直行」间隔
与序列,并对比多个版本日志的事件数差。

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
