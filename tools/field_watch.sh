#!/usr/bin/env bash
# 户外免键鼠自动录像看守:插上 UVC 摄像头 -> 自动开跑;拔出 -> 优雅收尾保存 mp4。
# 开机自启:tools/install_field_boot.sh install(@reboot crontab)
# 手动调试:nohup tools/field_watch.sh >> out/field/watch.log 2>&1 &
# 停止看守:tools/field_stop.sh(先让当前录像收尾;勿用 pkill -f,会误杀同名 ssh 命令)
# 环境变量:
#   CAM_DEV   指定摄像头节点(默认自动:by-id *-video-index0 -> /dev/video0)
#   CAM_SIZE  采集分辨率(默认 1920x1080)   CAM_FPS 采集帧率(默认 30)
#   OUT_DIR   输出目录(默认 out/field)     RTSP_URL 可选推流地址
#   RAW_REC   原视频录制(默认 1,旁存 *_raw.mjpg 并收尾自动封装 *_raw.mp4)
#   RUN_BIN   管线可执行文件(默认 build-native/run_pipeline;单测/调试可覆盖)
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd) || exit 1
cd "$ROOT" || exit 1
OUT_DIR=${OUT_DIR:-$ROOT/out/field}
LOG_DIR=$OUT_DIR/logs
mkdir -p "$OUT_DIR" "$LOG_DIR"
exec 9>"$OUT_DIR/.field_watch.lock"
if ! flock -n 9; then echo "[watch] 已有实例在运行,本实例退出"; exit 1; fi
echo $$ > "$OUT_DIR/field_watch.pid"
cleanup() { rm -f "$OUT_DIR/field_watch.pid"; }
trap cleanup EXIT

CAM_SIZE=${CAM_SIZE:-1920x1080}
CAM_FPS=${CAM_FPS:-30}
RAW_REC=${RAW_REC:-1}
RTSP_URL=${RTSP_URL:-}
RUN_BIN=${RUN_BIN:-$ROOT/build-native/run_pipeline}

log() { printf '%s [watch] %s\n' "$(date '+%F %T')" "$*"; }

pick_cam() {
  if [ -n "${CAM_DEV:-}" ]; then [ -e "$CAM_DEV" ] && echo "$CAM_DEV"; return; fi
  local p
  for p in /dev/v4l/by-id/*-video-index0; do [ -e "$p" ] && { echo "$p"; return; }; done
  for p in /dev/video[0-9]*; do [ -e "$p" ] && { echo "$p"; return; }; done
}

child=0
# 后台任务会继承"忽略 SIGINT"(非交互 shell 语义),所以 TERM 优先;
# run_pipeline 对 SIGINT/SIGTERM 都会优雅退出(mp4 正常封装)。
stop_child() {
  [ "$child" -gt 0 ] || return 0
  if kill -0 "$child" 2>/dev/null; then
    log "停止录像进程 pid=$child(SIGTERM,等 mp4/原视频封装收尾)"
    kill -TERM "$child" 2>/dev/null
    local i
    # 等 20s:原视频(MJPG→mp4,-c copy)封装按文件大小可能要十几秒
    for i in $(seq 1 200); do kill -0 "$child" 2>/dev/null || break; sleep 0.1; done
    if kill -0 "$child" 2>/dev/null; then
      log "SIGTERM 超时,改发 SIGINT"
      kill -INT "$child" 2>/dev/null
      sleep 1
    fi
    if kill -0 "$child" 2>/dev/null; then
      log "仍未退出,SIGKILL(本次 mp4 可能未封装)"
      kill -KILL "$child" 2>/dev/null
    fi
  fi
  wait "$child" 2>/dev/null
  child=0
}

stopping=0
trap 'log "看守收到停止信号"; stopping=1' INT TERM

log "看守启动:CAM_DEV=${CAM_DEV:-auto} ${CAM_SIZE}@${CAM_FPS}fps -> $OUT_DIR"
fast_fails=0
while :; do
  [ "$stopping" = 1 ] && { log "看守退出"; exit 0; }
  dev=$(pick_cam)
  if [ -z "$dev" ]; then sleep 1; continue; fi
  sleep 2  # 给 UVC 枚举/固件初始化留时间
  if [ ! -e "$dev" ]; then log "摄像头 $dev 初始化窗口内消失,继续等待"; continue; fi

  ts=$(date +%Y%m%d_%H%M%S)
  mp4=$OUT_DIR/field_$ts.mp4
  rawjpg=$OUT_DIR/field_${ts}_raw.mjpg  # 原视频,MJPG 直存;收尾自动封装 field_${ts}_raw.mp4
  slog=$LOG_DIR/field_$ts.log
  args=(--config configs/pipeline.yaml --video "$dev" --cam-size "$CAM_SIZE" --cam-fps "$CAM_FPS" --out "$mp4")
  [ "$RAW_REC" = 1 ] && args+=(--raw-out "$rawjpg")
  [ -n "$RTSP_URL" ] && args+=(--rtsp "$RTSP_URL")
  log "摄像头 $dev 就绪,开始录像 -> $(basename "$mp4")$( [ "$RAW_REC" = 1 ] && echo " + 原视频 $(basename "$rawjpg")" )"
  t_start=$(date +%s)
  "$RUN_BIN" "${args[@]}" >"$slog" 2>&1 &
  child=$!

  while kill -0 "$child" 2>/dev/null; do
    if [ "$stopping" = 1 ]; then
      log "看守停止:结束当前录像"
      stop_child
      break
    fi
    if [ ! -e "$dev" ]; then
      log "摄像头已拔出,结束录像"
      stop_child
      break
    fi
    sleep 0.5
  done
  wait "$child" 2>/dev/null
  child=0

  dur=$(( $(date +%s) - t_start ))
  summary=$(grep -h '\[summary\]' "$slog" 2>/dev/null | tail -1)
  if [ -s "$mp4" ]; then
    ln -sfn "$(basename "$mp4")" "$OUT_DIR/last.mp4"
    rawmp4=${rawjpg%.mjpg}.mp4
    if [ "$RAW_REC" = 1 ] && [ -s "$rawmp4" ]; then
      ln -sfn "$(basename "$rawmp4")" "$OUT_DIR/last_raw.mp4"
      log "原视频已保存 $(basename "$rawmp4") ($(du -h "$rawmp4" | cut -f1))"
    fi
    log "已保存 $(basename "$mp4") ($(du -h "$mp4" | cut -f1), ${dur}s)${summary:+ | $summary}"
    fast_fails=0
  else
    log "本次未生成 mp4(${dur}s),详见 $slog"
    if [ "$dur" -lt 3 ]; then
      fast_fails=$((fast_fails + 1))
      if [ "$fast_fails" -ge 3 ]; then
        log "连续 $fast_fails 次秒退,等 10s 再试"; sleep 10; fast_fails=0
      else
        sleep 3
      fi
    fi
  fi
  avail=$(df -Pm "$OUT_DIR" 2>/dev/null | awk 'NR==2{print $4}')
  if [ -n "${avail:-}" ] && [ "$avail" -lt 1024 ]; then
    log "警告:输出盘剩余空间仅 ${avail}MB"
  fi
  [ "$stopping" = 1 ] && { log "看守退出"; exit 0; }
  sleep 1
done
