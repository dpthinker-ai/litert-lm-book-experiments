# -*- coding: utf-8 -*-
"""Fig 11-1: the three kinds of processors of the SM8750 share one DRAM; measured throughput under each.

Data: table 5-1 (sources.phone_steady(): Gemma 4 E2B, prefill 1024, decode 128, width 4096, second request,
medians of 3). The core counts come from the phone's cpufreq policies (6 + 2 cores). Rewrites
chapters/ch11-heterogeneous/figs/fig-11-1.svg.
Run from anywhere: python3 experiments/derive/fig_11_1.py
"""
import sources

OUT = sources.REPO / "chapters/ch11-heterogeneous/figs/fig-11-1.svg"
FID = "svg-fig-11-1"


def main():
    ph = sources.phone_steady()
    units = [
        ("CPU", "8 核（6 + 2）· 算子覆盖最全", "cpu"),
        ("GPU", "大规模并行 · 默认 FP16 计算", "gpu"),
        ("NPU", "张量阵列 · 按 SoC 预编译", "npu"),
    ]
    p = []
    for i, (name, spec, key) in enumerate(units):
        x = 40 + 240 * i
        cx = x + 100
        v = ph[(key, 1024)]
        p.append(f'  <rect class="unit" x="{x}" y="52" width="200" height="120" rx="8"/>')
        p.append(f'  <text class="h" x="{cx}" y="76" text-anchor="middle">{name}</text>')
        p.append(f'  <text class="ts" x="{cx}" y="97" text-anchor="middle">{spec}</text>')
        p.append(f'  <line class="div" x1="{x + 20}" y1="112" x2="{x + 180}" y2="112"/>')
        p.append(f'  <text class="tw" x="{cx}" y="134" text-anchor="middle">prefill {v["prefill_tps"]:.0f} tokens/s</text>')
        p.append(f'  <text class="tw2" x="{cx}" y="155" text-anchor="middle">decode {v["decode_tps"]:.1f} tokens/s</text>')
        p.append(f'  <path class="edge" marker-start="url(#a111)" marker-end="url(#a111)" d="M{cx},174.5 V211.4"/>')
    p.append('  <rect class="dram" x="40" y="214" width="680" height="52" rx="8"/>')
    p.append('  <text class="h" x="380" y="236" text-anchor="middle">同一组 DRAM</text>')
    p.append('  <text class="ts" x="380" y="255" text-anchor="middle">存放权重、KV cache 与中间激活</text>')
    svg = f'''<svg id="{FID}" viewBox="0 0 760 310" width="760" height="310" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="SM8750 上 CPU、GPU、NPU 三类处理器共用同一组 DRAM；prefill 吞吐相差很大，decode 吞吐处于同一量级；GPU 与 NPU 使用不同导出产物，折算等效读取速率不同">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14.5px;font-weight:700}}
    #{FID} .h{{fill:var(--fig-text, #1f2328);font-size:13px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tw{{fill:var(--fig-accent, #0b57d0);font-size:11.5px;font-weight:700}}
    #{FID} .tw2{{fill:var(--fig-accent-2, #6639ba);font-size:11.5px;font-weight:700}}
    #{FID} .unit{{fill:var(--fig-surface, #f6f8fa);stroke:var(--fig-border, #d0d7de);stroke-width:1.4}}
    #{FID} .div{{stroke:var(--fig-border, #d0d7de);stroke-width:1}}
    #{FID} .dram{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-accent, #0b57d0);stroke-width:1.6}}
    #{FID} .edge{{stroke:var(--fig-text-soft, #57606a);stroke-width:1.4;fill:none}}
  </style>
  <marker id="a111" viewBox="0 0 9 8" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="8" refX="7.2" refY="4" orient="auto-start-reverse"><path d="M0,0 L9,4 L0,8 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="28" text-anchor="middle">SM8750 上的三类处理器共用一组 DRAM</text>
{chr(10).join(p)}
  <text class="td" x="380" y="292" text-anchor="middle">Gemma 4 E2B 实测（表 5-1，CPU 4 线程，prefill 1024 / decode 128，预留 4096）；GPU 通用包与 NPU 专用包</text>
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 11-1 written:", {k: (round(ph[(k, 1024)]["prefill_tps"]), round(ph[(k, 1024)]["decode_tps"], 2)) for k in ("cpu", "gpu", "npu")})


if __name__ == "__main__":
    main()
