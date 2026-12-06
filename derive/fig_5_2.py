# -*- coding: utf-8 -*-
"""Fig 5-2: prefill time against padded positions on the Mac CPU (Gemma 4 E2B, 8 threads, width 4096).

Data: the prefill_sweep group of mac-e2b-steady-v0.17.0 (mac_e2b_steady.py, AC power): the second
request on one engine, medians of 3 processes. Padded positions follow greedy chunking with
prefill_128 and prefill_1024. The line is the least-squares fit through the origin.
Rewrites chapters/ch05-prefill/figs/fig-5-2.svg.
Run from anywhere: python3 experiments/derive/fig_5_2.py
"""
import sources

OUT = sources.REPO / "chapters/ch05-prefill/figs/fig-5-2.svg"
FID = "svg-fig-5-2"
PADDED = {100: 128, 250: 256, 500: 512, 1000: 1024, 2000: 2048, 3000: 3072, 3900: 3968}


def main():
    mac = sources.mac_steady()
    pts = [(n, m, n / mac[("prefill_sweep", "cpu", n, 4096)]["prefill_tps"]) for n, m in PADDED.items()]
    k = sum(t * m for _, m, t in pts) / sum(m * m for _, m, _ in pts)
    dev = max(abs(t / (k * m) - 1) for _, m, t in pts)
    X0, X1 = 84, 694
    X = lambda m: X0 + m / 4096 * 567.9
    Y = lambda t: 262 - t * 44
    p = []
    for t in range(1, 5):
        p.append(f'  <path class="grid" d="M{X0},{Y(t):.0f} H{X1}"/>')
    p.append(f'  <path class="ax" d="M{X0},262 H{X1}"/>')
    p.append(f'  <path class="ax" d="M{X0},262 V40"/>')
    for m in (0, 1024, 2048, 3072, 4096):
        p.append(f'  <path class="ax" d="M{X(m):.1f},262 V267"/>')
        p.append(f'  <text class="td" x="{X(m):.1f}" y="281" text-anchor="middle">{m}</text>')
    for t in range(0, 6):
        p.append(f'  <text class="td" x="{X0 - 8}" y="{Y(t) + 4:.0f}" text-anchor="end">{t}</text>')
    p.append(f'  <path class="fit" d="M{X(0):.1f},{Y(0):.1f} L{X(4200):.1f},{Y(k * 4200):.1f}"/>')
    for n, m, t in pts:
        cls, r = ("pt", 4) if n <= 1000 else ("pto", 4.5)
        p.append(f'  <circle class="{cls}" cx="{X(m):.1f}" cy="{Y(t):.1f}" r="{r}"/>')
    p.append(f'  <text class="tw" x="{X0 + 22}" y="66">拟合直线：耗时 ≈ {k * 1000:.2f} ms × 位置数</text>')
    p.append(f'  <text class="ts" x="{X0 + 22}" y="84">直线过原点：看不出与长度无关的固定开销</text>')
    p.append(f'  <circle class="pt" cx="{X0 + 26}" cy="118" r="4"/>')
    p.append(f'  <text class="ts" x="{X0 + 36}" y="122">只用 prefill_128（提示词 100–1000 个 token）</text>')
    p.append(f'  <circle class="pto" cx="{X0 + 26}" cy="136" r="4.5"/>')
    p.append(f'  <text class="ts" x="{X0 + 36}" y="140">另含 prefill_1024（提示词 2000–3900 个 token）</text>')
    p.append(f'  <text class="ts" x="{(X0 + X1) // 2}" y="300" text-anchor="middle">补齐后的位置数</text>')
    p.append(f'  <text class="td" x="380" y="320" text-anchor="middle">每点为同一 Engine 第二次请求、3 进程中位数；各点与拟合线偏差均在 {dev * 100:.1f}% 以内</text>')
    svg = f'''<svg id="{FID}" viewBox="0 0 760 330" width="760" height="330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Mac CPU 上 Gemma 4 E2B 的 prefill 耗时随补齐后位置数变化的实测点与过原点的拟合直线">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tw{{fill:var(--fig-accent, #0b57d0);font-size:12px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11.5px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .ax{{stroke:var(--fig-text, #1f2328);stroke-width:1.5;fill:none}}
    #{FID} .grid{{stroke:var(--fig-border, #d0d7de);stroke-width:1;fill:none;stroke-dasharray:3 4}}
    #{FID} .fit{{stroke:var(--fig-accent, #0b57d0);stroke-width:2.2;fill:none}}
    #{FID} .pt{{fill:var(--fig-accent-2, #6639ba)}}
    #{FID} .pto{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-accent-2, #6639ba);stroke-width:1.8}}
  </style>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">Mac CPU 上的 prefill 耗时（Gemma 4 E2B，8 线程，最大上下文 4096）</text>
  <text class="ts" x="{X0 + 6}" y="44">耗时（s）</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 5-2 written: k = {k * 1000:.4f} ms per position, max deviation {dev:.1%}")


if __name__ == "__main__":
    main()
