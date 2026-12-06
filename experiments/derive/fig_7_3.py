# -*- coding: utf-8 -*-
"""Fig 7-3: process memory while two conversations share, then separate, their KV cache (Mac CPU).

Data: mac-e2b-kv-memory-v0.17.0/memory.json, part clone (ch7_kv_memory.py), widths 4096 and 8192.
Each point is the footprint after a step, minus the footprint after A's first answer. The dashed
lines mark one and two full KV caches at each width (9216 B per position, from e2b-anatomy.json).
Rewrites chapters/ch07-kv-cache/figs/fig-7-3.svg.
Run from anywhere: python3 experiments/derive/fig_7_3.py
"""
import json

import sources

OUT = sources.REPO / "chapters/ch07-kv-cache/figs/fig-7-3.svg"
FID = "svg-fig-7-3"
MIB = 1024 ** 2
MEM = json.loads((sources.DATA / "mac-e2b-kv-memory-v0.17.0/memory.json").read_text())
LABELS = ["A 回答问题", "克隆出 B", "B 从末尾续写", "A 改写历史", "切到 B", "切到 A", "切到 B"]
PER_POS = 9216


def series(width):
    c = next(x for x in MEM["clone"] if x["width"] == width)
    steps = c["steps"][1:]                                  # drop "engine"
    base = steps[0]["total"]
    return [(s["total"] - base) / MIB for s in steps]


def main():
    X0, X1, Y0, Y1 = 68.0, 666.0, 252.0, 64.0          # plot box balanced around cx = 380
    top = 160.0
    y = lambda v: Y0 - (Y0 - Y1) * v / top
    xs = [X0 + (X1 - X0) * i / (len(LABELS) - 1) for i in range(len(LABELS))]
    p = [f'  <path class="ax" d="M{X0},{Y1} V{Y0} H{X1 + 8}"/>']
    for v in range(0, int(top) + 1, 40):
        p.append(f'  <path class="grid" d="M{X0},{y(v):.1f} H{X1 + 8}"/>')
        p.append(f'  <text class="td" x="{X0 - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    p.append(f'  <text class="ts" x="{X0 - 8}" y="{Y1 - 12}" text-anchor="end">MiB</text>')
    for x, label in zip(xs, LABELS):
        p.append(f'  <text class="tl" x="{x:.1f}" y="{Y0 + 20}" text-anchor="middle">{label}</text>')
    colors = {4096: "s1", 8192: "s2"}
    refs = sorted({PER_POS * w * k / MIB for w in colors for k in (1, 2) if PER_POS * w * k / MIB <= top})
    for v in refs:
        p.append(f'  <path class="ref" d="M{X0},{y(v):.1f} H{X1 + 8}"/>')
        p.append(f'  <text class="td" x="{X1 + 12}" y="{y(v) + 4:.1f}">{v:g} MiB</text>')
    for width, cls in colors.items():
        vals = series(width)
        pts = [(x, y(max(v, 0))) for x, v in zip(xs, vals)]
        d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}" + "".join(f" H{x:.1f} V{yy:.1f}" for x, yy in pts[1:])
        p.append(f'  <path class="line {cls}" d="{d}"/>')
        for x, yy in pts:
            p.append(f'  <circle class="dot {cls}f" cx="{x:.1f}" cy="{yy:.1f}" r="3.5"/>')
        p.append(f'  <text class="tv {cls}t" x="{xs[3] + 8:.1f}" y="{y(vals[3]) - 8:.1f}">+{vals[3] - vals[2]:.0f}</text>')
        p.append(f'  <text class="tv {cls}t" x="{xs[4] + 8:.1f}" y="{y(vals[4]) - 8:.1f}">+{vals[4] - vals[3]:.0f}</text>')
    p.append('  <rect class="sw s1f" x="262" y="39" width="16" height="4" rx="1"/>')
    p.append('  <text class="ts" x="284" y="45">最大上下文 4096</text>')
    p.append('  <rect class="sw s2f" x="398" y="39" width="16" height="4" rx="1"/>')
    p.append('  <text class="ts" x="420" y="45">最大上下文 8192</text>')
    p.append(f'  <text class="td" x="380" y="{Y0 + 46:.0f}" text-anchor="middle">纵轴为进程内存减去 A 首次回答后的值（macOS footprint）。虚线为新增 1 份或 2 份 KV（4096 每份 36 MiB，8192 每份 72 MiB）</text>')
    height = int(Y0 + 60)
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="克隆与从末尾续写不增加内存；较短的分支改写历史时增加约一整份 KV；第一次切换再增加约一份，之后不再增加">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:11.5px}}
    #{FID} .tv{{font-size:11.5px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .ax{{fill:none;stroke:var(--fig-text, #1f2328);stroke-width:1.2}}
    #{FID} .grid{{fill:none;stroke:var(--fig-border-2, #e6eaef);stroke-width:1}}
    #{FID} .ref{{fill:none;stroke:var(--fig-text-dim, #8b949e);stroke-width:1;stroke-dasharray:4 3}}
    #{FID} .line{{fill:none;stroke-width:2}}
    #{FID} .s1{{stroke:var(--fig-accent, #0b57d0)}}
    #{FID} .s2{{stroke:var(--fig-accent-2, #6639ba)}}
    #{FID} .s1f{{fill:var(--fig-accent, #0b57d0)}}
    #{FID} .s2f{{fill:var(--fig-accent-2, #6639ba)}}
    #{FID} .s1t{{fill:var(--fig-accent, #0b57d0)}}
    #{FID} .s2t{{fill:var(--fig-accent-2, #6639ba)}}
    #{FID} .dot{{stroke:none}}
    #{FID} .sw{{stroke:none}}
  </style>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">两个会话从共享 KV 到分开：进程内存的变化</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 7-3 written:", {w: [round(v) for v in series(w)] for w in colors})


if __name__ == "__main__":
    main()
