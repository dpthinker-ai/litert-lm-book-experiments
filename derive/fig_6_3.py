# -*- coding: utf-8 -*-
"""Fig 6-3: one step of constrained decoding, at '"rain":' in the Hangzhou answer (Gemma 4 E2B, Mac CPU).

The unconstrained answer and the constrained one come from ch6_sampling.py (part constrained); the
first-token counts at this position and the vocabulary entries come from ch6_constrained_extra.py
(parts position and pieces). Rewrites chapters/ch06-decode/figs/fig-6-3.svg.
Run from anywhere: python3 experiments/derive/fig_6_3.py
"""
import html
import json

import sources

OUT = sources.REPO / "chapters/ch06-decode/figs/fig-6-3.svg"
FID = "svg-fig-6-3"
S = json.loads((sources.DATA / "mac-e2b-sampling-v0.17.0/sampling.json").read_text())
X = json.loads((sources.DATA / "mac-e2b-sampling-v0.17.0/constrained-extra.json").read_text())
pos = X["position"]
counts = dict(pos["counts"])
entries = {t["text"]: t["entries"][0] for t in X["pieces"]["texts"]}
row = next(r for r in S["constrained"] if r["sentence"].startswith("杭州"))
assert '"rain":\ntrue' in row["on"]["text"], "the constrained run no longer writes a newline and true here"
n = pos["samples"]

esc = html.escape
lines = pos["prefix"].split("\n")[-5:]
p = ['  <rect class="panel" x="20" y="48" width="222" height="136" rx="8"/>']
for i, line in enumerate(lines):
    p.append(f'  <text class="mono" x="32" y="{76 + 22 * i}" xml:space="preserve">{esc(line)}</text>')
cursor_x = 32 + 6.62 * len(lines[-1]) + 3
p.append(f'  <rect class="cursor" x="{cursor_x:.1f}" y="153" width="2" height="14"/>')
p.append('  <text class="ts" x="131" y="204" text-anchor="middle">回答生成到 &quot;rain&quot;: 时</text>')
p.append('  <text class="tw" x="131" y="222" text-anchor="middle">文法状态：下一个值必须是布尔值</text>')

cands = [
    (' "', ' "', False, "屏蔽：会开始一个字符串"),
    (" true", " true", False, "屏蔽：空格转义符 ▁ 未还原"),
    ("true", "true", True, "允许"),
    ("false", "false", True, "允许"),
    ("换行", "\n", True, "允许"),
]
TX, EX, CX, KX = 260, 344, 414, 556
p.append(f'  <text class="th" x="{TX}" y="62">候选 token</text>')
p.append(f'  <text class="th" x="{EX}" y="62">词表条目</text>')
p.append(f'  <text class="th" x="{CX}" y="62">不加约束时（{n} 次）</text>')
p.append(f'  <text class="th" x="{KX}" y="62">启用约束时</text>')
p.append('  <path class="rule" d="M260,70 H740"/>')
for i, (shown, key, allowed, reason) in enumerate(cands):
    y = 92 + 26 * i
    entry = entries[key].replace("\n", "\\n")
    shown_text = f"<tspan class=\"monot\">{esc(shown)}</tspan>" if shown != "换行" else "换行"
    p.append(f'  <text class="tc" x="{TX}" y="{y}" xml:space="preserve">{shown_text}</text>')
    p.append(f'  <text class="monot" x="{EX}" y="{y}">{esc(entry)}</text>')
    c = counts.get(shown if shown != "换行" else "\n", 0)
    if c:
        w = 70 * c / n
        p.append(f'  <rect class="bar" x="{CX}" y="{y - 11}" width="{w:.1f}" height="14"/>')
        p.append(f'  <text class="tc" x="{CX + w + 6:.1f}" y="{y}">{c} 次</text>')
    else:
        p.append(f'  <text class="td" x="{CX}" y="{y}">0 次</text>')
    p.append(f'  <text class="{"ok" if allowed else "no"}" x="{KX}" y="{y}">{"✓" if allowed else "✗"} {reason}</text>')

# Three strictly equal-width cards (3 * 144 + 2 * 24 = 480, spanning x = 260..740).
W_CARD, GAP_CARD = 144, 24
cards = [
    ("位图：262144 位", "即 32 KiB"),
    ("屏蔽的 logit", "设为负无穷"),
    ("合法候选采样", "仅保留允许的 token"),
]
cxs = [260 + i * (W_CARD + GAP_CARD) for i in range(len(cards))]
for x, (l1, l2) in zip(cxs, cards):
    p.append(f'  <rect class="box" x="{x}" y="212" width="{W_CARD}" height="42" rx="6"/>')
    p.append(f'  <text class="tl" x="{x + W_CARD // 2}" y="230" text-anchor="middle">{l1}</text>')
    p.append(f'  <text class="ts" x="{x + W_CARD // 2}" y="246" text-anchor="middle">{l2}</text>')
for x0, x1 in zip(cxs, cxs[1:]):
    p.append(f'  <path class="edge" marker-end="url(#fig-6-3-arrow)" d="M{x0 + W_CARD},233 H{x1 - 1.9:.1f}"/>')
p.append('  <text class="tk" x="380" y="276" text-anchor="middle">不加约束时的两个候选均被屏蔽；启用约束后先输出换行，再输出 true</text>')
p.append(f'  <text class="td" x="380" y="295" text-anchor="middle">Gemma 4 E2B（Mac CPU）：温度 1.0、top-k 1000、top-p 1.0，种子 1–{n}；llguidance 按 JSON schema 生成约束</text>')

svg = f'''<svg id="{FID}" viewBox="0 0 760 306" width="760" height="306" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="约束解码的一步：输出写到 rain 的冒号时，文法只允许布尔值；不加约束时的两个候选都被屏蔽，采样只能在 true、false、换行等 token 中进行">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .th{{fill:var(--fig-text, #1f2328);font-size:11.5px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:11.5px;font-weight:700}}
    #{FID} .tc{{fill:var(--fig-text, #1f2328);font-size:11.5px}}
    #{FID} .tk{{fill:var(--fig-text, #1f2328);font-size:11.5px}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:10.5px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tw{{fill:var(--fig-accent-2, #6639ba);font-size:11.5px;font-weight:700}}
    #{FID} .ok{{fill:var(--fig-green, #1a7f37);font-size:11.5px;font-weight:700}}
    #{FID} .no{{fill:var(--fig-accent-2, #6639ba);font-size:11.5px;font-weight:700}}
    #{FID} .mono{{fill:var(--fig-text, #1f2328);font-size:11px;font-family:Menlo, Consolas, "PingFang SC", monospace}}
    #{FID} .monot{{fill:var(--fig-text, #1f2328);font-size:11.5px;font-family:Menlo, Consolas, "PingFang SC", monospace}}
    #{FID} .panel{{fill:var(--fig-surface, #f6f8fa);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .box{{fill:var(--fig-surface, #f6f8fa);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .cursor{{fill:var(--fig-accent, #0b57d0)}}
    #{FID} .bar{{fill:var(--fig-accent, #0b57d0);fill-opacity:.75}}
    #{FID} .rule{{fill:none;stroke:var(--fig-border, #d0d7de);stroke-width:1}}
    #{FID} .edge{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.5}}
  </style>
    <marker id="fig-6-3-arrow" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="28" text-anchor="middle">约束解码的一步：杭州一句写到 "rain": 时</text>
{chr(10).join(p)}
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print("fig 6-3 written; counts", pos["counts"], "entries", entries)
