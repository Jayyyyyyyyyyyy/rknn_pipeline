#!/usr/bin/env python3
"""nav off 分布统计与阈值标定工具。

解析 RKNN_NAV_DEBUG=1 的 stderr 日志([nvd] found 标志与 [nvl] off 逐帧配对),
对"走廊 found 帧"的 off(帧宽归一化,右正)做稳健统计,并给出建议参数:
  anchor_cx     = 当前 anchor_cx + median  (安装/佩戴系统偏置:锚点右移标定,
                测量/区域锁定/连线/绘制共用同一中心)
  deadband      = k·σ_robust(MAD)      (默认 k=2)
  strong        = 2·deadband
  exit_ratio    = 0.5                  (退出阈值 ≈ 1σ_robust,避开噪声带)

用法:
  tools/nav_off_stats.py logs/nv_new.log [logs/nv_new2.log ...]
      [--anchor-cx 0.5] [--k 2.0] [--merged]

多份日志各自输出一份统计;--merged 额外输出合并统计(跨录像偏置稳定性检查:
各日志 median 差 ≤ 2σ 时偏置可视为安装主导,取合并值标定)。
"""
import argparse
import collections
import math
import re
import statistics as st
import sys

NVD = re.compile(r"\[nvd\].*found=(\d)")
NVL = re.compile(r"\[nvl\].*off=([+-]?[\d.]+)")


def load(path):
    """返回 (found 帧 off 列表, 全部帧 off 列表)。[nvd] 与 [nvl] 逐帧顺序配对。"""
    offs_found, offs_all = [], []
    pending = None
    with open(path, errors="ignore") as f:
        for line in f:
            if "[nvd]" in line:
                m = NVD.search(line)
                pending = bool(m) and m.group(1) == "1"
            elif "[nvl]" in line:
                m = NVL.search(line)
                if not m:
                    continue
                v = float(m.group(1))
                offs_all.append(v)
                if pending:
                    offs_found.append(v)
    return offs_found, offs_all


def robust_stats(xs):
    med = st.median(xs)
    mad = st.median([abs(x - med) for x in xs])
    sd = 1.4826 * mad  # MAD -> 正态等效 σ
    mu = st.mean(xs)
    psd = st.pstdev(xs)
    skew = sum((x - mu) ** 3 for x in xs) / len(xs) / psd**3 if psd > 0 else 0.0
    kurt = sum((x - mu) ** 4 for x in xs) / len(xs) / psd**4 - 3 if psd > 0 else 0.0
    qs = st.quantiles(xs, n=100)
    # KS vs 正态(median, σ_robust)
    ys = sorted(xs)
    n = len(ys)
    ks = 0.0
    for i, y in enumerate(ys):
        F = 0.5 * (1 + math.erf((y - med) / (sd * math.sqrt(2)))) if sd > 0 else 0.0
        ks = max(ks, abs((i + 1) / n - F), abs(i / n - F))
    return dict(n=n, median=med, sigma=sd, skew=skew, kurt=kurt,
                p5=qs[4], p25=qs[24], p75=qs[74], p95=qs[94], p99=qs[98],
                ks=ks, ks_crit=1.36 / math.sqrt(n),
                pos=sum(1 for x in xs if x > 0), neg=sum(1 for x in xs if x < 0))


def report(name, s, anchor_cx, k):
    db = k * s["sigma"]
    print(f"== {name}")
    print(f"   found 帧 n={s['n']}  (右偏 {s['pos']} / 左偏 {s['neg']})")
    print(f"   median={s['median']:+.4f}  σ_robust(MAD)={s['sigma']:.4f}  "
          f"skew={s['skew']:+.2f}  kurt={s['kurt']:+.2f}")
    print(f"   P5={s['p5']:+.3f} P25={s['p25']:+.3f} P75={s['p75']:+.3f} "
          f"P95={s['p95']:+.3f} P99={s['p99']:+.3f}")
    verdict = "偏离正态(用稳健统计)" if s["ks"] > s["ks_crit"] else "接近正态"
    print(f"   KS={s['ks']:.3f} vs 5%临界 {s['ks_crit']:.3f} → {verdict}")
    print(f"   建议: anchor_cx={anchor_cx + s['median']:.3f}(右移 {s['median']:+.3f})  "
          f"deadband={db:.3f}({k:g}σ)  strong={2 * db:.3f}  exit_ratio=0.5")
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--anchor-cx", type=float, default=0.5)
    ap.add_argument("--k", type=float, default=2.0, help="deadband = k·σ_robust")
    ap.add_argument("--merged", action="store_true", help="额外输出多日志合并统计")
    a = ap.parse_args()

    all_found = []
    meds = []
    for path in a.logs:
        found, _ = load(path)
        if len(found) < 30:
            print(f"== {path}: found 帧不足({len(found)}),跳过", file=sys.stderr)
            continue
        s = robust_stats(found)
        report(path, s, a.anchor_cx, a.k)
        all_found.extend(found)
        meds.append(s["median"])

    if len(meds) > 1:
        spread = max(meds) - min(meds)
        print(f"-- 跨日志 median 极差 {spread:.4f}"
              f"({'稳定(≤2σ,安装主导)' if spread <= 4 * 0.028 else '差异大:行走习惯成分明显,建议专用标定'})")
    if a.merged and len(all_found) >= 30:
        s = robust_stats(all_found)
        report("MERGED", s, a.anchor_cx, a.k)


if __name__ == "__main__":
    main()
