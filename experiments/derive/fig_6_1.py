# -*- coding: utf-8 -*-
"""Fig 6-1: one decode step on the SM8750 NPU (Gemma 4 E2B), stage by stage.

Per-token stage times come from the NPU executor's own statistics (e2b-npu-stages-iter-summary.json,
condition p1024-request2: second request on one engine, prefill 1024, decode 128, medians of 3
processes). The NPU logits size comes from the QNN context summary. Rewrites
chapters/ch06-decode/figs/fig-6-1.svg.
Run from anywhere: python3 experiments/derive/fig_6_1.py
"""
import json

import sources

OUT = sources.REPO / "chapters/ch06-decode/figs/fig-6-1.svg"
FID = "svg-fig-6-1"
S = json.loads((sources.DATA / "e2b-npu-stages-iter-summary.json").read_text())["conditions"]["p1024-request2"]
ms = lambda k: S[f"decode_ms_per_token {k}"]
total, main = ms("total"), ms("llm inference")
others = sum(v for k, v in S.items() if k.startswith("decode_ms_per_token ")
             and k not in ("decode_ms_per_token total", "decode_ms_per_token llm inference"))
rest = total - main - others

# Unified outer margins x = 24..736 (width 712, centered on cx = 380).
BX, BW = 24.0, 712.0
w_main = BW * main / total
w_oth = max(BW * others / total, 3.8)
w_rest = BW - w_main - w_oth

W_BOX, GAP = 128, 18
boxes = [
    ("上一个 token", "token id", "box"),
    ("查两类 embedding", f"CPU · {ms('embedder inference'):.3f}+{ms('embedder per layer inference'):.3f} ms", "box"),
    ("位置编码与掩码", f"CPU · {ms('rope inference'):.3f}+{ms('mask inference'):.3f} ms", "box"),
    ("主模型", f"NPU · {main:.2f} ms", "main"),
    ("采样：取最大值", f"CPU · {ms('sampling'):.3f} ms", "box"),
]
p = []
xs = [int(BX) + i * (W_BOX + GAP) for i in range(len(boxes))]
for x, (l1, l2, cls) in zip(xs, boxes):
    tcls = "tm" if cls == "main" else "tl"
    p.append(f'  <rect class="{cls}" x="{x}" y="56" width="{W_BOX}" height="48" rx="6"/>')
    p.append(f'  <text class="{tcls}" x="{x + W_BOX / 2:.0f}" y="76" text-anchor="middle">{l1}</text>')
    p.append(f'  <text class="ts" x="{x + W_BOX / 2:.0f}" y="94" text-anchor="middle">{l2}</text>')
for x0, x1 in zip(xs, xs[1:]):
    p.append(f'  <path class="edge" marker-end="url(#fig-6-1-arrow)" d="M{x0 + W_BOX},80 H{x1 - 1.9:.1f}"/>')
p.append('  <text class="td" x="594.5" y="45" text-anchor="middle">logits · 256 KiB</text>')
p.append('  <path class="lead" d="M594.5,49 V80"/>')
# KV cache write aligned directly below the main model card.
kv_x = xs[3]
kv_cx = kv_x + W_BOX // 2
p.append(f'  <rect class="box" x="{kv_x}" y="128" width="{W_BOX}" height="46" rx="6"/>')
p.append(f'  <text class="tl" x="{kv_cx}" y="147" text-anchor="middle">写入 KV cache</text>')
p.append(f'  <text class="ts" x="{kv_cx}" y="164" text-anchor="middle">CPU · {ms("cache update inference"):.3f} ms</text>')
p.append(f'  <path class="edge" marker-end="url(#fig-6-1-arrow)" d="M{kv_cx},104 V126.1"/>')
# Symmetric loop back from Box 5 bottom center (672, 104) to Box 1 bottom center (88, 104).
c0, c4 = xs[0] + W_BOX // 2, xs[4] + W_BOX // 2
p.append(f'  <path class="loop" marker-end="url(#fig-6-1-loop)" d="M{c4},104 V202 H{c0} V105.9"/>')
p.append('  <text class="tw" x="380" y="193" text-anchor="middle">选出的 token 作为下一步输入，并送交停止判断与反分词器（执行器计时外）</text>')
# Proportional time bar (x = 24..736).
p.append(f'  <text class="tl" x="{BX:.0f}" y="230">按耗时比例（整步 {total:.2f} ms）</text>')
p.append(f'  <rect class="bmain" x="{BX:.1f}" y="238" width="{w_main:.1f}" height="18"/>')
p.append(f'  <rect class="both" x="{BX + w_main:.1f}" y="238" width="{w_oth:.1f}" height="18"/>')
p.append(f'  <rect class="brest" x="{BX + w_main + w_oth:.1f}" y="238" width="{max(w_rest, 1.8):.1f}" height="18"/>')
p.append(f'  <text class="tbar" x="{BX + w_main / 2:.1f}" y="251" text-anchor="middle">主模型 {main:.2f} ms（{main / total:.1%}）</text>')
p.append(f'  <text class="ts" x="{BX + BW:.0f}" y="272" text-anchor="end">其余环节合计 {others:.2f} ms，未归入任何环节 {rest:.2f} ms</text>')
p.append('  <text class="td" x="380" y="296" text-anchor="middle">Gemma 4 E2B（SM8750 专用包）：同一 Engine 第二次请求，输入 1024 个 token，decode 128 个；3 个进程中位数</text>')

svg = f'''<svg id="{FID}" viewBox="0 0 760 308" width="760" height="308" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="SM8750 手机 NPU 上的单步 decode：约 {total:.2f} ms，主模型占 {main / total:.1%}，CPU 负责查表、位置掩码、KV 写回与采样等其余环节合计约 {others:.2f} ms">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:11.5px;font-weight:700}}
    #{FID} .tm{{fill:var(--fig-accent, #0b57d0);font-size:11.5px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:10.5px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tw{{fill:var(--fig-accent-2, #6639ba);font-size:11px}}
    #{FID} .tbar{{fill:var(--fig-bg, #ffffff);font-size:11px;font-weight:700}}
    #{FID} .box{{fill:var(--fig-surface, #f6f8fa);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .main{{fill:var(--fig-accent-soft, #e8f0fe);stroke:var(--fig-accent, #0b57d0);stroke-width:1.6}}
    #{FID} .edge{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.5}}
    #{FID} .lead{{fill:none;stroke:var(--fig-border, #d0d7de);stroke-width:1.1}}
    #{FID} .loop{{fill:none;stroke:var(--fig-accent-2, #6639ba);stroke-width:1.5;stroke-dasharray:5 4}}
    #{FID} .bmain{{fill:var(--fig-accent, #0b57d0)}}
    #{FID} .both{{fill:var(--fig-green, #1a7f37)}}
    #{FID} .brest{{fill:var(--fig-text-dim, #8b949e)}}
  </style>
    <marker id="fig-6-1-arrow" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
    <marker id="fig-6-1-loop" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-accent-2, #6639ba)"/></marker>
  </defs>
  <text class="t" x="380" y="28" text-anchor="middle">SM8750 手机 NPU 上的单步 decode</text>
{chr(10).join(p)}
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print(f"fig 6-1 written: step {total:.2f} ms, main {main:.2f} ms, others {others:.3f} ms, rest {rest:.3f} ms; "
      f"bar widths {w_main:.1f}/{w_oth:.1f}/{w_rest:.1f}")
