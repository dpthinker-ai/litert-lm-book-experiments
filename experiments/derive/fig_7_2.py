# -*- coding: utf-8 -*-
"""Fig 7-2: which part of a KV cache buffer one decode step uses, on the CPU and on the GPU.

A principle figure. Facts behind it: the CPU runs the decomposition of odml.runtime_bmm recorded in
e2b-anatomy.json (local layers slice the last 512 positions, global layers take the whole cache); XNNPACK
rewrites the graph's dequantize-to-FP32 before BATCH_MATMUL into a byte copy of the INT8 slice in per-channel
form, and the matmul reads INT8 (XNNPACK 8388bd7, src/subgraph.c:4248-4358); the GPU runs the composite op,
which stops at the written end passed in param_tensor (chapter 2, section 2.5). The window size is read
from the anatomy file. Rewrites chapters/ch07-kv-cache/figs/fig-7-2.svg.
Run from anywhere: python3 experiments/derive/fig_7_2.py
"""
import sources

OUT = sources.REPO / "chapters/ch07-kv-cache/figs/fig-7-2.svg"
FID = "svg-fig-7-2"


def main():
    rows = [r for r in sources.anatomy()["attention"]["decode"] if r["cache"].startswith("kv_cache_k_")]
    win = next(r["sliced"][-1][2] for r in rows if r["sliced"])
    BX, BW = 176.0, 296.0            # KV buffer bar: x=176..472
    CX, CW = 516, 220                # right card: x=516..736 (outer margins 24..736, symmetric around 380)
    n_x = BX + BW * 0.42             # written end n
    bars = [
        ("CPU，局部层", f"切出最近 {win} 个位置", (n_x - 26, n_x), "转按通道 INT8 → 矩阵乘", f"每步固定 {win} 个位置"),
        ("CPU，全局层", "读取整条缓冲区（含未写入区）", (BX, BX + BW), "转按通道 INT8 → 矩阵乘", "每步随最大上下文 W 增长"),
        ("GPU，各层", "复合算子仅算至已写入末尾", (BX, n_x), "复合算子矩阵乘", "每步随已写入数 n 增长"),
        ("两种后端，注意力分数", "每层 8 × W 个 FP32（非 KV）", (BX, BX + BW), "掩码与 softmax", "每步随最大上下文 W 增长"),
    ]
    p = []
    for i, (label, how, (u0, u1), step, grows) in enumerate(bars):
        y = 72 + 72 * i
        p.append(f'  <text class="tl" x="24" y="{y + 16}">{label}</text>')
        p.append(f'  <rect class="written" x="{BX}" y="{y}" width="{n_x - BX:.1f}" height="24"/>')
        p.append(f'  <rect class="used" x="{u0:.1f}" y="{y}" width="{u1 - u0:.1f}" height="24"/>')
        p.append(f'  <rect class="buf" x="{BX}" y="{y}" width="{BW}" height="24"/>')
        p.append(f'  <path class="nline" d="M{n_x:.1f},{y - 6} V{y + 30}"/>')
        p.append(f'  <text class="ts" x="{BX}" y="{y + 43}">{how}</text>')
        p.append(f'  <rect class="box" x="{CX}" y="{y - 10}" width="{CW}" height="44" rx="6"/>')
        p.append(f'  <text class="tb" x="{CX + CW // 2}" y="{y + 8}" text-anchor="middle">{step}</text>')
        p.append(f'  <text class="tg" x="{CX + CW // 2}" y="{y + 25}" text-anchor="middle">{grows}</text>')
        p.append(f'  <path class="edge" marker-end="url(#fig-7-2-arrow)" d="M{BX + BW:.1f},{y + 12} H{CX - 1.9:.1f}"/>')
    p.append(f'  <text class="td" x="{n_x:.1f}" y="54" text-anchor="middle">已写入末尾 n</text>')
    p.append(f'  <text class="td" x="{BX + BW:.1f}" y="54" text-anchor="end">最大上下文 W</text>')
    p.append(f'  <text class="td" x="{BX:.1f}" y="54">位置 0</text>')
    ly = 72 + 72 * len(bars) - 6
    p.append(f'  <rect class="written-sw" x="190" y="{ly}" width="16" height="11" rx="2"/>')
    p.append(f'  <text class="ts" x="212" y="{ly + 10}">已写入上下文范围（0..n）</text>')
    p.append(f'  <rect class="used" x="392" y="{ly}" width="16" height="11" rx="2"/>')
    p.append(f'  <text class="ts" x="414" y="{ly + 10}">本步读取并参与计算的位置</text>')
    p.append(f'  <text class="td" x="380" y="{ly + 32}" text-anchor="middle">前三行为 INT8 KV 缓冲区，第四行为注意力分数。Gemma 4 E2B 含 28 个局部层、7 个全局层（共用 12 + 3 组缓存）</text>')
    height = ly + 44
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="一步 decode 用到的 KV：CPU 局部层取最近 {win} 个位置，CPU 全局层取整个最大上下文长度，转为按通道 INT8（字节复制）再矩阵乘，GPU 只算到已写入的末尾；注意力分数的掩码与 softmax 在两种后端上都覆盖整个最大上下文长度">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:12px;font-weight:700}}
    #{FID} .tb{{fill:var(--fig-text, #1f2328);font-size:11.5px;font-weight:700}}
    #{FID} .tg{{fill:var(--fig-accent-2, #6639ba);font-size:10.5px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .buf{{fill:none;stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .written{{fill:var(--fig-surface-2, #eef1f5)}}
    #{FID} .written-sw{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-border, #d0d7de);stroke-width:.8}}
    #{FID} .used{{fill:var(--fig-accent, #0b57d0);fill-opacity:.55}}
    #{FID} .nline{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.2;stroke-dasharray:3 3}}
    #{FID} .box{{fill:var(--fig-surface, #f6f8fa);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .edge{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.5}}
  </style>
    <marker id="fig-7-2-arrow" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">一步 decode 处理宽度为 W 的缓冲区中的哪一段</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 7-2 written, window", win, "height", height)


if __name__ == "__main__":
    main()
