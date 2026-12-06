# -*- coding: utf-8 -*-
"""Fig 8-2: four-layer structural mapping from low-bit file representation to backend kernel execution (Gemma 4 E2B).

Facts derived from:
- experiments/data/2026-09-29/e2b-quant.json: 277 decode FullyConnected matrices (776.6 MB weights,
  1,212,416 per-channel FP32 scales = 4.85 MB, zero point 0), L0-L14 FFN INT4 width 6144 (45 matrices,
  212.3 MB), L15-L34 FFN INT2 width 12288 (60 matrices, 283.1 MB), Q/K/V/O INT4 (100 matrices, 139.2 MB),
  per-layer projections INT8 (71 matrices, 41.3 MB), output projection INT2 (1 matrix, 100.7 MB);
  276 of 277 decode FCs take static INT8 quantized activations.
- experiments/data/2026-09-28/android-e2b-ch3-v0.17.0/manifest.json: XNNPACK persistent weight cache (~788 MB).
Rewrites chapters/ch08-quantization/figs/fig-8-2.svg.
Run from anywhere: python3 experiments/derive/fig_8_2.py
"""
import json
import re

import sources

OUT = sources.REPO / "chapters/ch08-quantization/figs/fig-8-2.svg"
FID = "svg-fig-8-2"


def main():
    q = json.loads((sources.DATA.parent / "2026-09-29/e2b-quant.json").read_text())
    fcs = q["decode_fully_connected"]
    total_fc = len(fcs)
    int8_inputs = sum(1 for f in fcs if f["activation"]["type"] == "INT8")
    total_rows = sum(f["weight"]["shape"][0] for f in fcs)
    scale_mb = total_rows * 4 / 1e6
    weight_mb = sum(f["weight"]["bytes"] for f in fcs) / 1e6

    ffn_roles = {"gate", "up", "down"}
    l0_14_ffn = [f for f in fcs if f["layer"] is not None and f["layer"] <= 14 and f["role"] in ffn_roles]
    l15_34_ffn = [f for f in fcs if f["layer"] is not None and f["layer"] >= 15 and f["role"] in ffn_roles]
    l0_14_mb = sum(f["weight"]["bytes"] for f in l0_14_ffn) / 1e6
    l15_34_mb = sum(f["weight"]["bytes"] for f in l15_34_ffn) / 1e6

    w0_14 = max(f["weight"]["shape"] for f in l0_14_ffn if f["role"] == "gate")[0]
    w15_34 = max(f["weight"]["shape"] for f in l15_34_ffn if f["role"] == "gate")[0]
    assert (total_fc, int8_inputs, w0_14, w15_34) == (277, 276, 6144, 12288)

    man = json.loads((sources.DATA / "android-e2b-ch3-v0.17.0/manifest.json").read_text())
    listing = next(
        r["cache_listing"]
        for r in man["runs"]
        if r.get("backend") == "cpu" and r.get("state") == "P" and r.get("cache_listing")
    )
    cache_mb = int(re.search(r"\s(\d+) \S+ \S+ \S+ \S+\.xnnpack_cache", listing).group(1)) / 1e6

    svg = f'''<svg id="{FID}" viewBox="0 0 760 416" width="760" height="416" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="低比特权重从文件表示、模型图算子、编译缓存到后端 kernel 执行的四层结构映射（Gemma 4 E2B）">
  <defs>
    <style>
      #{FID} text {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }}
      #{FID} .t {{ fill: var(--fig-text, #1f2328); font-size: 14px; font-weight: 700; }}
      #{FID} .h {{ fill: var(--fig-accent, #0b57d0); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tl {{ fill: var(--fig-text, #1f2328); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tb {{ fill: var(--fig-accent, #0b57d0); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tp {{ fill: var(--fig-accent-2, #6639ba); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tg {{ fill: var(--fig-green, #1a7f37); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tw {{ fill: var(--fig-warn, #9a6700); font-size: 10.5px; font-weight: 700; }}
      #{FID} .twb {{ fill: var(--fig-warn, #9a6700); font-size: 11.5px; font-weight: 700; }}
      #{FID} .ts {{ fill: var(--fig-text-soft, #57606a); font-size: 10.5px; }}
      #{FID} .band {{ fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-border, #d0d7de); stroke-width: 1.3; }}
      #{FID} .c-int4 {{ fill: var(--fig-accent-soft, #e8f0fe); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.3; }}
      #{FID} .c-int2 {{ fill: var(--fig-accent-2-soft, #f2ecff); stroke: var(--fig-accent-2, #6639ba); stroke-width: 1.3; }}
      #{FID} .c-rest {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-green, #1a7f37); stroke-width: 1.3; }}
      #{FID} .c-warn {{ fill: var(--fig-warn-soft, #fff4ce); stroke: var(--fig-warn, #9a6700); stroke-width: 1.3; }}
      #{FID} .c-white {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-border, #d0d7de); stroke-width: 1.3; }}
      #{FID} .c-cpu {{ fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-green, #1a7f37); stroke-width: 1.4; }}
      #{FID} .c-gpu {{ fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.4; }}
      #{FID} .c-cpu-k {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-green, #1a7f37); stroke-width: 1.6; }}
      #{FID} .c-gpu-k {{ fill: var(--fig-accent-soft, #e8f0fe); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.6; }}
      #{FID} .edge {{ fill: none; stroke: var(--fig-accent, #0b57d0); stroke-width: 1.6; }}
      #{FID} .edge-g {{ fill: none; stroke: var(--fig-green, #1a7f37); stroke-width: 1.6; }}
      #{FID} .edge-s {{ fill: none; stroke: var(--fig-text-soft, #57606a); stroke-width: 1.5; }}
      #{FID} .junc {{ fill: var(--fig-accent, #0b57d0); }}
    </style>
    <marker id="f82-arr" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-accent, #0b57d0)"/></marker>
    <marker id="f82-arr-g" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-green, #1a7f37)"/></marker>
    <marker id="f82-arr-s" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">从低比特文件到后端 kernel 的四层结构映射（Gemma 4 E2B）</text>
  <rect class="band" x="30" y="38" width="700" height="86" rx="8"/>
  <text class="h" x="44" y="57">① 文件权重（{total_fc} 个按通道量化矩阵，{weight_mb:.1f} MB + {scale_mb:.2f} MB scale）</text>
  <rect class="c-int4" x="44" y="66" width="212" height="46" rx="6"/>
  <text class="tb" x="150" y="85" text-anchor="middle">L0–L14 FFN</text>
  <text class="ts" x="150" y="103" text-anchor="middle">INT4 · 宽 {w0_14} · {l0_14_mb:.0f} MB</text>
  <rect class="c-int2" x="274" y="66" width="212" height="46" rx="6"/>
  <text class="tp" x="380" y="85" text-anchor="middle">L15–L34 FFN</text>
  <text class="ts" x="380" y="103" text-anchor="middle">INT2 · 宽 {w15_34} · {l15_34_mb:.0f} MB</text>
  <rect class="c-rest" x="504" y="66" width="212" height="46" rx="6"/>
  <text class="tg" x="610" y="85" text-anchor="middle">注意力与投影</text>
  <text class="ts" x="610" y="103" text-anchor="middle">QKV/O INT4 · 逐层 INT8</text>
  <path class="edge" d="M380,124 V142.1" marker-end="url(#f82-arr)"/>
  <rect class="band" x="30" y="144" width="700" height="104" rx="8"/>
  <text class="h" x="44" y="163">② 图内算子（prefill / decode signature 静态量化算子链）</text>
  <rect class="c-white" x="54" y="172" width="142" height="44" rx="6"/>
  <text class="tl" x="125" y="190" text-anchor="middle">FP32 激活</text>
  <text class="ts" x="125" y="207" text-anchor="middle">浮点输入张量</text>
  <path class="edge-s" d="M196,194 H222.1" marker-end="url(#f82-arr-s)"/>
  <rect class="c-warn" x="224" y="172" width="142" height="44" rx="6"/>
  <text class="twb" x="295" y="190" text-anchor="middle">Quantize (INT8)</text>
  <text class="ts" x="295" y="207" text-anchor="middle">固化静态 scale</text>
  <path class="edge-s" d="M366,194 H392.1" marker-end="url(#f82-arr-s)"/>
  <rect class="c-int4" x="394" y="172" width="142" height="44" rx="6"/>
  <text class="tb" x="465" y="190" text-anchor="middle">FullyConnected</text>
  <text class="ts" x="465" y="207" text-anchor="middle">INT8 × 低比特权重</text>
  <path class="edge-s" d="M536,194 H562.1" marker-end="url(#f82-arr-s)"/>
  <rect class="c-white" x="564" y="172" width="142" height="44" rx="6"/>
  <text class="tl" x="635" y="190" text-anchor="middle">Dequantize</text>
  <text class="ts" x="635" y="207" text-anchor="middle">还原浮点输出</text>
  <text class="tw" x="380" y="236" text-anchor="middle">{int8_inputs}/{total_fc} 层固化静态量化节点（仅输出投影直收 FP32）</text>
  <path class="edge" d="M380,248 V264"/>
  <path class="edge" d="M380,264 H199 V280.1" marker-end="url(#f82-arr)"/>
  <path class="edge" d="M380,264 H561 V280.1" marker-end="url(#f82-arr)"/>
  <circle class="junc" cx="380" cy="264" r="2.8"/>
  <rect class="c-cpu" x="30" y="282" width="338" height="50" rx="6"/>
  <text class="tg" x="199" y="302" text-anchor="middle">③ CPU 编译缓存（XNNPACK）</text>
  <text class="ts" x="199" y="320" text-anchor="middle">重排权重落盘 · 约 {cache_mb:.0f} MB</text>
  <rect class="c-gpu" x="392" y="282" width="338" height="50" rx="6"/>
  <text class="tb" x="561" y="302" text-anchor="middle">③ GPU 编译缓存（ML Drift）</text>
  <text class="ts" x="561" y="320" text-anchor="middle">默认 FP16 · 开启量化全连接</text>
  <path class="edge-g" d="M199,332 V352.1" marker-end="url(#f82-arr-g)"/>
  <path class="edge" d="M561,332 V352.1" marker-end="url(#f82-arr)"/>
  <rect class="c-cpu-k" x="30" y="354" width="338" height="50" rx="6"/>
  <text class="tg" x="199" y="374" text-anchor="middle">④ qcint* 整数乘加 kernel</text>
  <text class="ts" x="199" y="392" text-anchor="middle">INT8 × 权重 → 乘 FP32 scale</text>
  <rect class="c-gpu-k" x="392" y="354" width="338" height="50" rx="6"/>
  <text class="tb" x="561" y="374" text-anchor="middle">④ 量化输入或在线反量化 kernel</text>
  <text class="ts" x="561" y="392" text-anchor="middle">按设备支持选择执行分支</text>
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 8-2 written: {int8_inputs}/{total_fc} INT8-input FC, {total_rows} rows, weight cache {cache_mb:.1f} MB")


if __name__ == "__main__":
    main()
