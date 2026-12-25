#!/usr/bin/env python3
"""统计固定回放日志中的 [nav] 事件：各状态计数/频率、「保持直行」出现间隔与事件序列。
用法: tools/nav_event_stats.py [--fps 30] [--frames 900] [--quiet] log1 [log2 ...]
"""
import argparse
import re
import statistics
import sys

STATES = ["straight", "veer_left", "veer_right", "stop", "corridor_lost", "sensor_warn"]
EVENT_RE = re.compile(r"^\[nav\] .*?\(state=(\w+).*?\bframe=(-?\d+)\)")


def parse(path):
    events = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = EVENT_RE.search(line)
            if m:
                events.append((m.group(1), int(m.group(2)), line.strip()))
    return events


def summarize(path, fps, frames):
    events = parse(path)
    counts = {s: 0 for s in STATES}
    for st, _, _ in events:
        counts[st] = counts.get(st, 0) + 1
    duration_s = frames / fps if fps > 0 and frames > 0 else 0.0
    straight_frames = [f for st, f, _ in events if st == "straight"]
    intervals = [
        (straight_frames[i] - straight_frames[i - 1]) / fps
        for i in range(1, len(straight_frames))
    ]
    # 状态切换序列(忽略同状态周期重播):统计短停留(<300ms)与 A->B->A(<500ms)闪变
    trans = []
    for st, f, _ in events:
        if not trans or trans[-1][0] != st:
            trans.append((st, f))
    short_dwell = 0
    for i in range(len(trans) - 1):
        if (trans[i + 1][1] - trans[i][1]) / fps < 0.3:
            short_dwell += 1
    aba = 0
    for i in range(len(trans) - 2):
        if trans[i][0] == trans[i + 2][0] and (trans[i + 2][1] - trans[i][1]) / fps < 0.5:
            aba += 1
    return {
        "path": path,
        "events": events,
        "counts": counts,
        "total": len(events),
        "duration_s": duration_s,
        "straight_frames": straight_frames,
        "straight_intervals": intervals,
        "transitions": len(trans),
        "short_dwell": short_dwell,
        "aba": aba,
    }


def fmt_num(x):
    return f"{x:.2f}".rstrip("0").rstrip(".") if x else "0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--fps", type=float, default=30.0, help="源视频帧率（换算事件间隔/分钟频率）")
    ap.add_argument("--frames", type=int, default=900, help="回放源帧数（0=不换算每分钟频率）")
    ap.add_argument("--quiet", action="store_true", help="只打印汇总表")
    args = ap.parse_args()

    rows = [summarize(p, args.fps, args.frames) for p in args.logs]

    def label(path):
        name = path.rsplit("/", 1)[-1]
        for suf in (".log",):
            if name.endswith(suf):
                name = name[: -len(suf)]
        for pre in ("rknn_bench_",):
            if name.startswith(pre):
                name = name[len(pre):]
        return name

    hdr = (f"{'run':<10} {'total':>5} {'straight':>8} {'veerL':>5} {'veerR':>5} "
           f"{'stop':>4} {'lost':>4} {'warn':>4} {'ev/min':>7} {'min/直行':>8} "
           f"{'短停留':>5} {'ABA闪变':>6} {'直行间隔(s)':>12}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        c = r["counts"]
        per_min = r["total"] / r["duration_s"] * 60.0 if r["duration_s"] > 0 else 0.0
        rate_s = r["duration_s"] / c["straight"] if c["straight"] else 0.0
        iv = r["straight_intervals"]
        iv_txt = ",".join(fmt_num(x) for x in iv) if iv else "-"
        print(f"{label(r['path']):<10} {r['total']:>5} {c['straight']:>8} {c['veer_left']:>5} "
              f"{c['veer_right']:>5} {c['stop']:>4} {c['corridor_lost']:>4} {c['sensor_warn']:>4} "
              f"{per_min:>7.2f} {rate_s:>8.2f} {r['short_dwell']:>5} {r['aba']:>6} {iv_txt:>12}")

    if not args.quiet:
        print()
        for r in rows:
            c = r["counts"]
            seq = " > ".join(st for st, _, _ in r["events"])
            iv = r["straight_intervals"]
            med = statistics.median(iv) if iv else 0.0
            print(f"== {label(r['path'])}: straight_frames={r['straight_frames']} "
                  f"interval_median={fmt_num(med)}s")
            print(f"   {seq}")
        if len(rows) >= 2:
            base = rows[0]
            print("\n== 相对首个 run 的计数差 (事件数):")
            for r in rows[1:]:
                diffs = []
                for s in STATES:
                    d = r["counts"][s] - base["counts"][s]
                    if d:
                        diffs.append(f"{s}{d:+d}")
                dt = r["total"] - base["total"]
                diffs.append(f"total{dt:+d}")
                print(f"   {label(r['path']):<10} " + " ".join(diffs))


if __name__ == "__main__":
    sys.exit(main())
