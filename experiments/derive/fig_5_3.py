# -*- coding: utf-8 -*-
"""Fig 5-3: one request of 1300 tokens on the SM8750 phone GPU (Gemma 4 E2B, width 4096).

Per-call times come from the measured throughput: prefill_1024 from the prefill 1024 run, prefill_128
from the prefill 256 run (two calls), one decode step from the decode throughput of the 1024 run.
Phone numbers are the second request on one engine (D11); pass --earlier to draw the earlier
one-request batch. Rewrites chapters/ch05-prefill/figs/fig-5-3.svg.
Run from anywhere: python3 experiments/derive/fig_5_3.py
"""
import sys

import sources

OUT = sources.REPO / "chapters/ch05-prefill/figs/fig-5-3.svg"
ph = sources.phone_single() if "--earlier" in sys.argv else sources.phone_steady()
p1024 = 1024 / ph[("gpu", 1024)]["prefill_tps"]
p128 = 256 / ph[("gpu", 256)]["prefill_tps"] / 2
dstep = 1 / ph[("gpu", 1024)]["decode_tps"]
X0, S = 36.0, 960.0                         # px at t = 0, px per second
x = lambda t: X0 + S * t
w1, w128, wd = S * p1024, S * p128, S * dstep
b2, b3, b4 = x(p1024), x(p1024 + p128), x(p1024 + 2 * p128)
end_prefill = x(p1024 + 3 * p128)
end = x(p1024 + 3 * p128 + dstep)
real4 = round(w128, 1) * 20 / 128           # 20 real tokens in the last 128-position block
total = p1024 + 3 * p128 + dstep

blocks = [f'''  <rect class="real" x="{X0:.1f}" y="112" width="{w1:.1f}" height="40"/>
  <rect class="blk" x="{X0:.1f}" y="112" width="{w1:.1f}" height="40"/>
  <text class="ts" x="{X0 + w1 / 2:.1f}" y="129" text-anchor="middle">prefill_1024</text>
  <text class="tx" x="{X0 + w1 / 2:.1f}" y="145" text-anchor="middle">{p1024:.3f} s</text>''']
for bx in (b2, b3):
    blocks.append(f'''  <rect class="real" x="{bx:.1f}" y="112" width="{w128:.1f}" height="40"/>
  <rect class="blk" x="{bx:.1f}" y="112" width="{w128:.1f}" height="40"/>
  <text class="tx" x="{bx + w128 / 2:.1f}" y="129" text-anchor="middle">prefill_128</text>
  <text class="tx" x="{bx + w128 / 2:.1f}" y="145" text-anchor="middle">{p128:.3f} s</text>''')
blocks.append(f'''  <rect class="real" x="{b4:.1f}" y="112" width="{real4:.1f}" height="40"/>
  <rect class="pad" x="{b4 + real4:.1f}" y="112" width="{round(w128, 1) - round(real4, 1):.1f}" height="40"/>
  <rect class="lbl-bg" x="{b4 + w128 / 2 - 31.5:.1f}" y="117" width="63.0" height="31" rx="3"/>
  <rect class="blk" x="{b4:.1f}" y="112" width="{w128:.1f}" height="40"/>
  <text class="tx" x="{b4 + w128 / 2:.1f}" y="129" text-anchor="middle">prefill_128</text>
  <text class="tx" x="{b4 + w128 / 2:.1f}" y="145" text-anchor="middle">{p128:.3f} s</text>''')
ticks = []
for i in range(7):
    tx = int(X0 + (S / 10) * i)
    label = f"{i / 10:g}" + (" s" if i == 6 else "")
    ticks.append(f'''  <path class="ax" d="M{tx},190 V195"/>
  <text class="td" x="{tx}" y="210" text-anchor="middle">{label}</text>''')

svg = f'''<svg id="svg-fig-5-3" viewBox="0 0 760 250" width="760" height="250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="1300 个 token 在 SM8750 GPU 上的一次请求：四次 prefill 调用加一步 decode">
  <defs>
  <style>
    #svg-fig-5-3 text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #svg-fig-5-3 .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #svg-fig-5-3 .tw{{fill:var(--fig-accent-2, #6639ba);font-size:12px;font-weight:700}}
    #svg-fig-5-3 .ts{{fill:var(--fig-text-soft, #57606a);font-size:11.5px}}
    #svg-fig-5-3 .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #svg-fig-5-3 .tx{{fill:var(--fig-text, #1f2328);font-size:10.5px}}
    #svg-fig-5-3 .real{{fill:var(--fig-accent, #0b57d0);fill-opacity:.16}}
    #svg-fig-5-3 .pad{{fill:url(#fig-5-3-hatch);stroke:none}}
    #svg-fig-5-3 .hatch-bg{{fill:var(--fig-bg, #ffffff)}}
    #svg-fig-5-3 .hatch-line{{fill:none;stroke:var(--fig-border, #d0d7de);stroke-width:1.2;stroke-opacity:.55}}
    #svg-fig-5-3 .lbl-bg{{fill:var(--fig-bg, #ffffff);fill-opacity:.84}}
    #svg-fig-5-3 .blk{{fill:none;stroke:var(--fig-accent, #0b57d0);stroke-width:1.5}}
    #svg-fig-5-3 .dec{{fill:var(--fig-green, #1a7f37);fill-opacity:.22;stroke:var(--fig-green, #1a7f37);stroke-width:1.5}}
    #svg-fig-5-3 .brace{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.2}}
    #svg-fig-5-3 .ttft{{fill:none;stroke:var(--fig-accent-2, #6639ba);stroke-width:1.4;stroke-dasharray:5 4}}
    #svg-fig-5-3 .ax{{fill:none;stroke:var(--fig-text, #1f2328);stroke-width:1.2}}
    #svg-fig-5-3 .sw-real{{fill:var(--fig-accent, #0b57d0);fill-opacity:.16;stroke:var(--fig-accent, #0b57d0);stroke-width:1.4}}
    #svg-fig-5-3 .sw-pad{{fill:url(#fig-5-3-hatch);stroke:var(--fig-accent, #0b57d0);stroke-width:1.4}}
  </style>
    <pattern id="fig-5-3-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect class="hatch-bg" width="6" height="6"/><path class="hatch-line" d="M0,0 V6"/></pattern>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">一次请求的时间线：1300 个 token，SM8750 GPU，Gemma 4 E2B</text>
  <rect class="sw-real" x="36" y="40" width="20" height="12" rx="2"/>
  <text class="ts" x="62" y="50">有效 token</text>
  <rect class="sw-pad" x="142" y="40" width="20" height="12" rx="2"/>
  <text class="ts" x="168" y="50">填充</text>
  <rect class="dec" x="216" y="40" width="20" height="12" rx="2"/>
  <text class="ts" x="242" y="50">单步 decode</text>
  <text class="td" x="334" y="50">块的宽度与耗时成正比</text>
  <path class="brace" d="M{X0:.1f},100 V94 H{end_prefill:.1f} V100"/>
  <text class="ts" x="{(X0 + end_prefill) / 2:.1f}" y="88" text-anchor="middle">prefill：4 次调用，处理前 1299 个 token</text>
{chr(10).join(blocks)}
  <rect class="dec" x="{end_prefill:.1f}" y="112" width="{wd:.1f}" height="40"/>
  <path class="ttft" d="M{end:.1f},62 V162"/>
  <text class="tw" x="{end + 6.8:.1f}" y="70">约 {total:.2f} s</text>
  <text class="ts" x="{end + 6.8:.1f}" y="86">第一个输出 token</text>
  <text class="ts" x="{end + 6.8:.1f}" y="128">第一步 decode（{dstep:.3f} s）</text>
  <text class="td" x="{end + 6.8:.1f}" y="144">处理第 1300 个 token</text>
  <path class="brace" d="M{b4:.1f},156 V160 H{end_prefill:.1f} V156"/>
  <text class="td" x="{end_prefill:.1f}" y="176" text-anchor="end">最后一块：20 个有效 token，108 个填充</text>
  <path class="ax" d="M36,190 H630"/>
{chr(10).join(ticks)}
  <text class="td" x="380" y="238" text-anchor="middle">最大上下文 4096；每次调用耗时由同批 256 与 1024 个 token 两组实测折算</text>
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print(f"fig 5-3 written: prefill_1024 {p1024:.3f} s, prefill_128 {p128:.3f} s, decode step {dstep:.3f} s, total {total:.3f} s")
