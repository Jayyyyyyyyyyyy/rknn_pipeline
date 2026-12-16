#!/usr/bin/env bash
# 安装/卸载"开机等待摄像头"自启(@reboot crontab,无需 root)。
#   tools/install_field_boot.sh install     装上/更新自启条目
#   tools/install_field_boot.sh uninstall   移除自启条目
# 自启后:每次开机 field_watch.sh 常驻等摄像头,插上即录、拔下即存。
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd) || exit 1
chmod +x "$ROOT/tools/field_watch.sh" "$ROOT/tools/field_stop.sh" 2>/dev/null
mkdir -p "$ROOT/out/field"
LINE="@reboot mkdir -p $ROOT/out/field && $ROOT/tools/field_watch.sh >> $ROOT/out/field/watch.log 2>&1"
cur=$(crontab -l 2>/dev/null || true)

case "${1:-install}" in
  install)
    printf '%s\n' "$cur" | grep -vF "$ROOT/tools/field_watch.sh" | { cat; printf '%s\n' "$LINE"; } | crontab -
    echo "已安装 @reboot 自启:"
    echo "  $LINE"
    ;;
  uninstall)
    printf '%s\n' "$cur" | grep -vF "$ROOT/tools/field_watch.sh" | crontab -
    echo "已移除 @reboot 自启(正在运行的看守不受影响,可用 pkill -f field_watch.sh 停止)"
    ;;
  *)
    echo "用法: $0 [install|uninstall]"
    exit 1
    ;;
esac
