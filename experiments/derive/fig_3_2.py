# -*- coding: utf-8 -*-
"""Fig 3-2: three ways to time the first text, from the strict-gate GPU rerun (Gemma 4 E2B).

Reads experiments/data/2026-09-28/android-e2b-ch3-gpu-first-v0.17.0/requests.csv (written by
experiments/android_ch3_probe_summarize.py) and rewrites chapters/ch03-measurement/figs/fig-3-2.svg.
Run from anywhere: python3 experiments/derive/fig_3_2.py
"""
import csv
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "experiments/data/2026-09-28/android-e2b-ch3-gpu-first-v0.17.0/requests.csv"
OUT = REPO / "chapters/ch03-measurement/figs/fig-3-2.svg"
rows = [r for r in csv.DictReader(DATA.open())
        if r["condition"] == "gpu-gpusampler-new" and r["warmup"] == "False" and r["gate_met"] == "True"]
later = [r for r in rows if r["request"] != "0"]
first = [r for r in rows if r["request"] == "0"]
med = lambda rs, k: statistics.median(float(r[k]) for r in rs)
gap = med(later, "median_text_gap_ms")
step1 = statistics.median(float(r["decode_to_first_text_ms"]) - float(r["median_text_gap_ms"]) for r in later)
seg = [  # later requests, medians, ms
    ("准备输入", med(later, "input_preparation_ms") + med(later, "session_setup_ms")),
    ("prefill", med(later, "prefill_api_ms")),
    ("decode 第 1 步", step1),
    ("第 2 步", gap),
]
later_total = med(later, "first_text_ms")
first_total = med(first, "first_text_ms")
formula = med(later, "formula_ttft_ms")
prefill_turn = med(later, "prefill_turn_ms")
avg_step = formula - prefill_turn
load_s = med(first, "load_ms") / 1000
with_load_s = med(first, "process_to_first_text_ms") / 1000

fid = "svg-fig-3-2"
X_LOAD0, X_LOAD1 = 45, 171          # engine creation, not to scale
X_REQ = 195                          # request start
PX_PER_MS = 480 / later_total
Y_BAR, H_BAR = 92, 30
x = X_REQ
parts, labels = [], []
classes = ("s0", "s2", "s3", "s4")
for i, (name, ms) in enumerate(seg):
    w = ms * PX_PER_MS
    parts.append(f'  <rect class="seg {classes[i]}" x="{x:.1f}" y="{Y_BAR}" width="{w:.1f}" height="{H_BAR}"/>')
    labels.append((x, x + w / 2, name, ms))
    x += w
X_FIRST = x
for j, (x0, cx, name, ms) in enumerate(labels):
    y = Y_BAR - 22 if j % 2 == 0 else Y_BAR - 8
    anchor, lx = ("start", x0) if j == 0 else ("middle", cx)
    parts.append(f'  <text class="td" x="{lx:.1f}" y="{y}" text-anchor="{anchor}">{name} {ms:.0f} ms</text>')
svg_body = "\n".join(parts)


def bracket(x0, x1, y, text):
    return (f'  <path class="br" d="M{x0:.1f},{y - 6} V{y} H{x1:.1f} V{y - 6}"/>\n'
            f'  <text class="tl" x="{x0:.1f}" y="{y + 18}">{text}</text>')


prefill_x0 = X_REQ + seg[0][1] * PX_PER_MS
prefill_x1 = prefill_x0 + prefill_turn * PX_PER_MS
step_x1 = prefill_x1 + avg_step * PX_PER_MS
b1 = (f'  <rect class="avg" x="{prefill_x1:.1f}" y="{Y_BAR + H_BAR + 8}" width="{avg_step * PX_PER_MS:.1f}" height="9" rx="2"/>\n'
      f'  <text class="td" x="{(prefill_x1 + step_x1) / 2:.1f}" y="{Y_BAR + H_BAR + 27}" text-anchor="middle">平均单步 {avg_step:.0f} ms</text>\n'
      + bracket(prefill_x0, step_x1, Y_BAR + H_BAR + 44,
                f"① benchmark 的 TTFT：prefill 一轮 {prefill_turn:.0f} ms + decode 平均单步 {avg_step:.0f} ms ≈ {formula:.0f} ms"))
b2 = bracket(X_REQ, X_FIRST, Y_BAR + H_BAR + 92,
             f"② 客户端计时（从请求开始）：后续请求 {later_total:.0f} ms，创建 Engine 后第一次请求 {first_total:.0f} ms")
b3 = bracket(X_LOAD0, X_FIRST, Y_BAR + H_BAR + 140,
             f"③ 从程序内起点计时，含创建 Engine：{with_load_s:.2f} s")

svg = f'''<svg id="{fid}" viewBox="0 0 760 318" width="760" height="318" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="第一个输出的三种计时口径：benchmark 的 TTFT、从请求开始的客户端计时、从程序内起点（main）开始的计时">
  <defs>
  <style>
    #{fid} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{fid} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{fid} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11.5px}}
    #{fid} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{fid} .tl{{fill:var(--fig-text, #1f2328);font-size:11.5px}}
    #{fid} .load{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-border, #d0d7de);stroke-width:1}}
    #{fid} .seg{{stroke:var(--fig-bg, #ffffff);stroke-width:1}}
    #{fid} .s0{{fill:var(--fig-text-dim, #8b949e)}}
    #{fid} .s2{{fill:var(--fig-accent, #0b57d0)}}
    #{fid} .s3{{fill:var(--fig-accent-2, #6639ba)}}
    #{fid} .s4{{fill:var(--fig-accent-2, #6639ba);fill-opacity:0.6}}
    #{fid} .avg{{fill:var(--fig-green, #1a7f37)}}
    #{fid} .br{{fill:none;stroke:var(--fig-text, #1f2328);stroke-width:1.2}}
    #{fid} .tick{{fill:none;stroke:var(--fig-text, #1f2328);stroke-width:1.2}}
    #{fid} .dash{{fill:none;stroke:var(--fig-text-dim, #8b949e);stroke-width:1.2;stroke-dasharray:4 4}}
  </style>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">第一个输出的三种计时口径（SM8750 手机，GPU，Gemma 4 E2B）</text>
  <rect class="load" x="{X_LOAD0}" y="{Y_BAR}" width="{X_LOAD1 - X_LOAD0}" height="{H_BAR}" rx="4"/>
  <path class="dash" d="M{X_LOAD1},{Y_BAR + H_BAR / 2:.1f} H{X_REQ}"/>
  <text class="tl" x="{(X_LOAD0 + X_LOAD1) / 2:.1f}" y="{Y_BAR + 13}" text-anchor="middle">创建 Engine {load_s:.2f} s</text>
  <text class="td" x="{(X_LOAD0 + X_LOAD1) / 2:.1f}" y="{Y_BAR + 25}" text-anchor="middle">（未按比例）</text>
{svg_body}
  <path class="dash" d="M{X_FIRST:.1f},{Y_BAR + H_BAR / 2:.1f} H{X_FIRST + 40:.1f}"/>
  <path class="tick" d="M{X_LOAD0},{Y_BAR - 4} V{Y_BAR + H_BAR + 4} M{X_REQ},{Y_BAR - 4} V{Y_BAR + H_BAR + 4} M{X_FIRST:.1f},{Y_BAR - 4} V{Y_BAR + H_BAR + 4}"/>
  <text class="td" x="{X_LOAD0}" y="{Y_BAR + H_BAR + 16}" text-anchor="start">程序内起点（main）</text>
  <text class="td" x="{X_REQ}" y="{Y_BAR + H_BAR + 16}" text-anchor="middle">请求开始</text>
  <text class="td" x="{X_FIRST:.1f}" y="{Y_BAR + H_BAR + 16}" text-anchor="middle">第一段文字回调</text>
{b1}
{b2}
{b3}
  <text class="td" x="380" y="306" text-anchor="middle">请求内各段按耗时比例绘制（同一 Engine 后续请求中位数）；绿色段为 decode 平均单步耗时</text>
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print("fig 3-2 written", round(PX_PER_MS, 3), [(n, round(v, 1)) for n, v in seg], round(later_total, 1),
      round(first_total, 1), round(formula, 1), round(load_s, 2), round(with_load_s, 2))
