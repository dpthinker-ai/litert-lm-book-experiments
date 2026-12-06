# -*- coding: utf-8 -*-
"""Fig 8-1: one weight row of Gemma 4 E2B quantized to INT4 with one scale for the whole row.

Data: the example row of ch8_group_error.py (2026-09-29/ch8-group-error.json), the row whose ratio of the
largest absolute value to the root mean square is the median of the reference rows. Values are shown in
units of the INT4 step (the largest absolute value divided by 7). Rewrites chapters/ch08-quantization/figs/fig-8-1.svg.
Run from anywhere: python3 experiments/derive/fig_8_1.py
"""
import json

import sources

OUT = sources.REPO / "chapters/ch08-quantization/figs/fig-8-1.svg"
FID = "svg-fig-8-1"
BIN = 0.25


def main():
    ex = json.loads((sources.DATA.parent / "2026-09-29/ch8-group-error.json").read_text())["example_row"]
    vals = ex["values_in_steps"]
    n = len(vals)
    bins = {}
    for v in vals:
        k = int((v + 8) // BIN)
        bins[k] = bins.get(k, 0) + 1
    peak = max(bins.values())
    X = lambda v: 380 + v * 40            # value in steps -> x (symmetric around cx = 380)
    Y0, H = 250, 170
    Y = lambda c: Y0 - c / peak * H
    zero = sum(1 for v in vals if abs(v) < 0.5) / n
    within2 = sum(1 for v in vals if abs(v) < 2.5) / n
    p = []
    p.append(f'  <rect class="zero" x="{X(-0.5):.1f}" y="{Y0 - H - 8}" width="{X(0.5) - X(-0.5):.1f}" height="{H + 8}"/>')
    for level in range(-7, 8):
        y_top = Y0 - H + 10 if level == -7 else Y0 - H - 8
        p.append(f'  <path class="lvl" d="M{X(level):.1f},{y_top} V{Y0}"/>')
    for k, c in sorted(bins.items()):
        x0 = X(k * BIN - 8)
        p.append(f'  <rect class="bar" x="{x0:.1f}" y="{Y(c):.1f}" width="{BIN * 40 - 1:.1f}" height="{Y0 - Y(c):.1f}"/>')
    p.append(f'  <path class="ax" d="M{X(-7.8):.1f},{Y0} H{X(7.8):.1f}"/>')
    for level in range(-7, 8):
        lbl = f"−{-level}" if level < 0 else f"{level}"
        p.append(f'  <text class="td" x="{X(level):.1f}" y="{Y0 + 16}" text-anchor="middle">{lbl}</text>')
    p.append(f'  <text class="ts" x="380" y="{Y0 + 36}" text-anchor="middle">权重值 ÷ 步长（竖线为 INT4 整数等级，浅灰区 [−0.5, +0.5] 舍入为 0）</text>')
    p.append(f'  <text class="tw" x="{X(0):.1f}" y="{Y0 - H - 14}" text-anchor="middle">舍入为 0：{zero:.0%}</text>')
    p.append(f'  <text class="tw" x="{X(-7):.1f}" y="{Y0 - H - 14}" text-anchor="middle">最大绝对值</text>')
    p.append(f'  <text class="ts" x="{X(-7):.1f}" y="{Y0 - H + 3}" text-anchor="middle">= 7 个步长</text>')
    p.append(f'  <rect class="lbl-bg" x="532" y="{Y0 - H + 6}" width="176" height="42" rx="6"/>')
    p.append(f'  <text class="ts" x="620" y="{Y0 - H + 23}" text-anchor="middle">落在 −2 到 2 这 5 档：{within2:.0%}</text>')
    p.append(f'  <text class="ts" x="620" y="{Y0 - H + 40}" text-anchor="middle">最大绝对值为均方根的 {ex["max_over_rms"]:.1f} 倍</text>')
    p.append(f'  <text class="td" x="380" y="{Y0 + 56}" text-anchor="middle">Gemma 4 E2B 一行 {n} 个 INT8 权重，反量化为实数后按每行一个 scale 重新量化为 INT4。柱宽 {BIN} 个步长</text>')
    height = Y0 + 68
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="一行 {n} 个权重按每行一个 scale 量化为 INT4：步长由最大绝对值决定，约 {zero:.0%} 的权重舍入为 0，{within2:.0%} 落在中间 5 档">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tw{{fill:var(--fig-accent, #0b57d0);font-size:12px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .ax{{stroke:var(--fig-text, #1f2328);stroke-width:1.5;fill:none}}
    #{FID} .lvl{{stroke:var(--fig-border, #d0d7de);stroke-width:1;fill:none;stroke-dasharray:3 3}}
    #{FID} .bar{{fill:var(--fig-accent-2, #6639ba)}}
    #{FID} .zero{{fill:var(--fig-surface-2, #eef1f5)}}
    #{FID} .lbl-bg{{fill:var(--fig-surface, #f6f8fa);stroke:var(--fig-border, #d0d7de);stroke-width:1.1}}
  </style>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">一行权重共用一个 scale：最大绝对值定下步长</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 8-1 written: {n} values, zero share {zero:.3f}, within 2 steps {within2:.3f}, max/rms {ex['max_over_rms']:.2f}")


if __name__ == "__main__":
    main()
