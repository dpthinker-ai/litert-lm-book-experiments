# -*- coding: utf-8 -*-
"""Fig 11-4: GPU frequency and decode throughput over six requests on one engine (SM8750, Gemma 4 E2B, GPU).

Data: the sustained group of android_ch7_gpufreq.py (2026-09-29/android-e2b-ch7-gpufreq-v0.17.0), round 1 (the
first measured round): context 8192, width 32000, six requests. The frequency line is the step function of the
ftrace power/gpu_frequency events in the run's perfetto trace (pftrace_min.py); the shaded windows are the prefill
and decode of each request, from the log times, the TTFT and the decode time.
Rewrites chapters/ch11-heterogeneous/figs/fig-11-4.svg.
Run from anywhere: python3 experiments/derive/fig_11_4.py
"""
import json
import sys

import sources

sys.path.insert(0, str(sources.REPO / "experiments"))
import android_ch7_gpufreq as g  # noqa: E402
import pftrace_min  # noqa: E402

OUT = sources.REPO / "chapters/ch11-heterogeneous/figs/fig-11-4.svg"
FID = "svg-fig-11-4"
DIR = sources.DATA.parent / "2026-09-29/android-e2b-ch7-gpufreq-v0.17.0"
NAME = "r1-sustained-gpu-w32000-p8192-i6"
X0, X1 = 76, 712


def main():
    run = next(r for r in json.loads((DIR / "manifest.json").read_text())["runs"] if r["name"] == NAME)
    log = (DIR / "raw" / f"{NAME}.log").read_text()
    trace = pftrace_min.read(DIR / "raw" / f"{NAME}.pftrace")
    wins = g.windows(log, run["iterations"])
    t0 = wins[0]["prefill"][0]
    end = wins[-1]["decode"][1]
    steps = [(pftrace_min.to_wall(trace, t) - t0, khz / 1000) for t, khz in trace["gpu_freq"]]
    before = [f for t, f in steps if t <= 0]
    level = before[-1] if before else steps[0][1]
    X = lambda t: X0 + t / (end - t0) * (X1 - X0)
    Y = lambda f: 248 - (f - 500) / 700 * 176
    p = []
    for f in (600, 800, 1000, 1200):
        p.append(f'  <path class="grid" d="M{X0},{Y(f):.0f} H{X1}"/>')
        p.append(f'  <text class="td" x="{X0 - 8}" y="{Y(f) + 4:.0f}" text-anchor="end">{f}</text>')
    for i, w in enumerate(wins):
        a, b = w["prefill"][0] - t0, w["prefill"][1] - t0
        c, d = w["decode"][0] - t0, w["decode"][1] - t0
        p.append(f'  <rect class="pre" x="{X(a):.1f}" y="70" width="{X(b) - X(a):.1f}" height="178"/>')
        p.append(f'  <rect class="dec" x="{X(c):.1f}" y="70" width="{max(X(d) - X(c), 1):.1f}" height="178"/>')
        tps = run["iterations"][i]["decode_tps"]
        p.append(f'  <text class="tv" x="{(X(c) + X(d)) / 2:.1f}" y="63" text-anchor="middle">{tps:.1f}</text>')
    cur_x = f"{X(0):.1f}"
    cur_y = f"{Y(level):.1f}"
    path = [f"M{cur_x},{cur_y}"]
    for t, f in steps:
        if 0 < t < end - t0:
            nx, ny = f"{X(t):.1f}", f"{Y(f):.1f}"
            if ny == cur_y:
                continue
            if nx != cur_x:
                path.append(f"H{nx}")
                cur_x = nx
            if path[-1].startswith("V"):
                path[-1] = f"V{ny}"
            else:
                path.append(f"V{ny}")
            cur_y = ny
            level = f
    end_x = f"{X(end - t0):.1f}"
    if end_x != cur_x:
        path.append(f"H{end_x}")
    p.append(f'  <path class="freq" d="{" ".join(path)}"/>')
    last = level
    hi = max(f for _, f in steps) if steps else level
    p.append(f'  <text class="tf" x="{X(1):.1f}" y="{Y(hi) - 6:.1f}">{hi:.0f} MHz</text>')
    p.append(f'  <text class="tf" x="{X(end - t0) - 4:.1f}" y="{Y(last) - 6:.1f}" text-anchor="end">{last:.0f} MHz</text>')
    p.append(f'  <path class="ax" d="M{X0},248 H{X1}"/>')
    for s in range(0, int(end - t0) + 1, 10):
        p.append(f'  <text class="td" x="{X(s):.1f}" y="264" text-anchor="middle">{s}</text>')
    p.append(f'  <text class="ts" x="{(X0 + X1) // 2}" y="282" text-anchor="middle">第一次请求开始后的时间（s）</text>')
    p.append(f'  <text class="ts" x="{X0}" y="47">GPU 频率（MHz）</text>')
    p.append(f'  <text class="ts" x="{X1}" y="47" text-anchor="end">柱顶：decode 吞吐（tokens/s）</text>')
    p.append(f'  <rect class="pre-sw" x="{X0}" y="294" width="14" height="10" rx="2"/><text class="ts" x="{X0 + 20}" y="303">prefill 8192 token</text>')
    p.append(f'  <rect class="dec-sw" x="{X0 + 140}" y="294" width="14" height="10" rx="2"/><text class="ts" x="{X0 + 160}" y="303">decode 128 token</text>')
    p.append(f'  <line class="freq" x1="{X0 + 280}" y1="299" x2="{X0 + 298}" y2="299"/><text class="ts" x="{X0 + 304}" y="303">GPU 频率</text>')
    p.append(f'  <text class="td" x="{X1}" y="303" text-anchor="end">第 1 次请求含首次采样准备开销</text>')
    height = 318
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="同一引擎上连续六次请求：GPU 连续运行几十秒后频率从 1100 MHz 降到 734 MHz，此后的 decode 吞吐随之降低">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14.5px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tv{{fill:var(--fig-accent-2, #6639ba);font-size:11px;font-weight:700}}
    #{FID} .tf{{fill:var(--fig-accent, #0b57d0);font-size:11px;font-weight:700}}
    #{FID} .ax{{stroke:var(--fig-text, #1f2328);stroke-width:1.5;fill:none}}
    #{FID} .grid{{stroke:var(--fig-border, #d0d7de);stroke-width:1;fill:none;stroke-dasharray:3 4}}
    #{FID} .freq{{stroke:var(--fig-accent, #0b57d0);stroke-width:2.2;fill:none}}
    #{FID} .pre{{fill:var(--fig-surface-2, #eef1f5)}}
    #{FID} .dec{{fill:var(--fig-border, #d0d7de)}}
    #{FID} .pre-sw{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-border, #d0d7de);stroke-width:0.9}}
    #{FID} .dec-sw{{fill:var(--fig-border, #d0d7de);stroke:var(--fig-text-dim, #8b949e);stroke-width:0.7}}
  </style>
  </defs>
  <text class="t" x="380" y="25" text-anchor="middle">同一引擎上连续 6 次请求的 GPU 频率（SM8750 手机，Gemma 4 E2B）</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 11-4 written from {NAME}: span {end - t0:.1f} s, path={' '.join(path)}")


if __name__ == "__main__":
    main()
