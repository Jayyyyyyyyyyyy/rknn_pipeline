#!/usr/bin/env bash
# 停止 field_watch.sh 看守:通知它结束当前录像(等 mp4 收尾)后退出。
# 不要用 pkill -f field_watch.sh —— 会连包含同名文字的 ssh/终端命令一起杀掉。
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd) || exit 1
OUT_DIR=${OUT_DIR:-$ROOT/out/field}
PIDFILE=$OUT_DIR/field_watch.pid
if [ ! -f "$PIDFILE" ]; then
  echo "没有 pidfile:$PIDFILE(看守未运行?)"
  exit 1
fi
pid=$(cat "$PIDFILE")
if ! kill -0 "$pid" 2>/dev/null; then
  echo "看守进程 $pid 不存在,清理陈旧 pidfile"
  rm -f "$PIDFILE"
  exit 0
fi
kill -TERM "$pid" 2>/dev/null
echo "已通知看守 $pid 停止,等待当前录像收尾..."
for _ in $(seq 1 100); do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PIDFILE"
    echo "看守已退出,录像已保存到 $OUT_DIR/"
    exit 0
  fi
  sleep 0.1
done
echo "看守仍在运行(可能卡在收尾),请查看 $ROOT/out/field/watch.log"
exit 1
