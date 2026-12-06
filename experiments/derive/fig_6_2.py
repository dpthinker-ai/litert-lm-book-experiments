# -*- coding: utf-8 -*-
"""Fig 6-2: the token after "手机上运行的语言模型" under six sampler settings (Gemma 4 E2B, Mac CPU).

Each bar is 200 fresh sessions with seeds 1 to 200 (ch6_sampling.py, part distribution); the greedy
row is a single run with the default sampler. Rewrites chapters/ch06-decode/figs/fig-6-2.svg.
Run from anywhere: python3 experiments/derive/fig_6_2.py
"""
import json

import sources

OUT = sources.REPO / "chapters/ch06-decode/figs/fig-6-2.svg"
FID = "svg-fig-6-2"
S = json.loads((sources.DATA / "mac-e2b-sampling-v0.17.0/sampling.json").read_text())["distribution"]
TOKENS = ["需要的", "需要", "（", "，"]
CLASSES = ["s0", "s1", "s2", "s3", "s4"]
ROWS = [("greedy", "贪心（默认配置）"), ("T0.5", "温度 0.5"), ("T1.0", "温度 1.0"), ("T2.0", "温度 2.0"),
        ("k2", "top-k 2"), ("p0.9", "top-p 0.9")]
X0, W = 148.0, 520.0
Y0, STEP, H = 82, 40, 24

p = []
legend = [("“需要的”", "s0"), ("“需要”", "s1"), ("“（”", "s2"), ("“，”", "s3"), ("其他", "s4")]
item_widths = [22 + 11 * len(label) for label, _ in legend]
total_leg = sum(item_widths) + 28 * (len(legend) - 1)
lx = round(380 - total_leg / 2)
for (label, cls), iw in zip(legend, item_widths):
    p.append(f'  <rect class="{cls}" x="{lx}" y="42" width="16" height="12" rx="2"/>')
    p.append(f'  <text class="ts" x="{lx + 22}" y="52">{label}</text>')
    lx += iw + 28
for i, (key, label) in enumerate(ROWS):
    d = S[key]
    counts = dict(d["counts"])
    n = d["samples"]
    shares = [counts.get(t, 0) / n for t in TOKENS]
    shares.append(1 - sum(shares))
    y = Y0 + i * STEP
    p.append(f'  <text class="tl" x="{X0 - 12:.0f}" y="{y + 16}" text-anchor="end">{label}</text>')
    x = X0
    for share, cls in zip(shares, CLASSES):
        if share <= 0:
            continue
        w = W * share
        p.append(f'  <rect class="{cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="{H}"/>')
        if w >= 34:
            tcls = "tin" if cls in ("s0", "s1", "s2") else "tin2"
            p.append(f'  <text class="{tcls}" x="{x + w / 2:.1f}" y="{y + 16}" text-anchor="middle">{share:.1%}</text>')
        x += w
    kinds = len(d["counts"])
    p.append(f'  <text class="ts" x="{X0 + W + 10:.0f}" y="{y + 16}">{kinds} 种</text>')
p.append(f'  <text class="td" x="{X0 + W + 10:.0f}" y="{Y0 - 8}">结果种数</text>')
yb = Y0 + len(ROWS) * STEP
p.append(f'  <text class="td" x="380" y="{yb + 12}" text-anchor="middle">Gemma 4 E2B（Mac CPU）：未标出项取温度 1.0、top-k 1000、top-p 1.0，种子 1–200 各生 1 个 token（贪心运行 1 次）</text>')
height = yb + 26

svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="“手机上运行的语言模型”之后的下一个 token 在六种采样设置下的比例：温度越低越集中，top-k 与 top-p 截去其余结果">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:12px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tin{{fill:var(--fig-bg, #ffffff);font-size:10.5px;font-weight:700}}
    #{FID} .tin2{{fill:var(--fig-text, #1f2328);font-size:10.5px;font-weight:700}}
    #{FID} .s0{{fill:var(--fig-accent, #0b57d0)}}
    #{FID} .s1{{fill:var(--fig-accent-2, #6639ba)}}
    #{FID} .s2{{fill:var(--fig-green, #1a7f37)}}
    #{FID} .s3{{fill:var(--fig-text-dim, #8b949e)}}
    #{FID} .s4{{fill:url(#fig-6-2-hatch);stroke:var(--fig-text-dim, #8b949e);stroke-width:.8}}
    #{FID} .hatch-bg{{fill:var(--fig-bg, #ffffff)}}
    #{FID} .hatch-line{{fill:none;stroke:var(--fig-text-dim, #8b949e);stroke-width:1.2}}
  </style>
    <pattern id="fig-6-2-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect class="hatch-bg" width="6" height="6"/><path class="hatch-line" d="M0,0 V6"/></pattern>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">“手机上运行的语言模型”之后的下一个 token</text>
{chr(10).join(p)}
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print("fig 6-2 written, height", height)
