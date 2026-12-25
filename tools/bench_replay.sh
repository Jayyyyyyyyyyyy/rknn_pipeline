#!/usr/bin/env bash
# 固定视频回放基准:墙钟、输出帧数、模型耗时 p95、丢帧/超时与 nav 事件计数。
# 用法: tools/bench_replay.sh <label> [max_frames]
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="${1:-run}"
MAXF="${2:-900}"
BIN="${BIN:-$PROJ/build-native/run_pipeline}"
CFG="${CFG:-$PROJ/configs/pipeline.yaml}"
VIDEO="${VIDEO:-$PROJ/out/field/field_20261209_152948_h264.mp4}"
OUT="/tmp/rknn_bench_${LABEL}.mp4"
JSONL="/tmp/rknn_bench_${LABEL}.jsonl"
LOG="/tmp/rknn_bench_${LABEL}.log"

rm -f "$OUT" "$JSONL" "$LOG"
T0=$(date +%s%N)
"$BIN" --config "$CFG" --video "$VIDEO" --max-frames "$MAXF" --pace \
       --out "$OUT" --monitor-jsonl "$JSONL" --no-monitor >"$LOG" 2>&1
T1=$(date +%s%N)
WALL_MS=$(( (T1 - T0) / 1000000 ))
FRAMES=$(grep -c '\[nav\]' "$LOG" || true)
STOP=$(grep -c 'state=stop' "$LOG" || true)
LOST=$(grep -c 'state=corridor_lost' "$LOG" || true)
WARN=$(grep -c 'state=sensor_warn' "$LOG" || true)
VEER=$(grep -c 'state=veer_' "$LOG" || true)
STRAIGHT=$(grep -c 'state=straight' "$LOG" || true)
OUT_EXISTS=0
[ -s "$OUT" ] && OUT_EXISTS=1
OUT_MB=$(du -m "$OUT" 2>/dev/null | awk '{print $1}')
OUT_MB=${OUT_MB:-0}

python3 - "$LABEL" "$WALL_MS" "$FRAMES" "$OUT_EXISTS" "$OUT_MB" "$JSONL" "$STOP" "$LOST" "$WARN" "$VEER" "$STRAIGHT" <<'PY'
import json, sys
label, wall, frames, out_exists, out_mb, jsonl, stop, lost, warn, veer, straight = sys.argv[1:12]
line = ""
try:
    with open(jsonl, "r", errors="replace") as f:
        for l in f:
            if l.strip().startswith("{"):
                line = l
except FileNotFoundError:
    pass
rec = json.loads(line) if line else {}
models = {m.get("name"): m for m in rec.get("models", [])}
print(f"=== bench_replay {label} ===")
print(f"wall_ms={wall} out_exists={out_exists} out_MB={out_mb} nav_log_lines={frames}")
print(f"nav_events stop={stop} lost={lost} warn={warn} veer={veer} straight={straight}")
for name in ("det", "seg", "depth"):
    m = models.get(name)
    if not m:
        print(f"{name}: missing")
        continue
    print(f"{name}: n={m.get('n')} fps={m.get('fps')} pre_p95={m.get('pre_p95')} "
          f"inf_mean={m.get('inf_mean')} inf_p95={m.get('inf_p95')} "
          f"post_p95={m.get('post_p95')} e2e_p95={m.get('e2e_p95')} "
          f"drop_q={m.get('drop_q')} drop_skip={m.get('drop_skip')} timeout={m.get('timeout')}")
if rec.get("temp") is not None:
    print(f"sys: temp={rec.get('temp')} npu_mhz={rec.get('npu_mhz')} ddr_mhz={rec.get('ddr_mhz')} npu_est={rec.get('npu_est')}")
PY
