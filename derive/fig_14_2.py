# -*- coding: utf-8 -*-
"""Write chapters/ch14-decisions/figs/fig-14-2.svg (reliability diagram) from the recorded Laya data.

Mac CPU, window 256, first repeat, `zh` variant (105 questions); ten equal-width bins of the top probability, at
temperature 1 and with the shipped calibration. Run from anywhere: python3 experiments/derive/fig_14_2.py
"""
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
import laya_common as lc  # noqa: E402

D = REPO / "experiments/data/2026-09-29/mac-laya-ml-v0.17.0"
idx = {x["qid"]: x for x in json.loads((D / "index-s256.json").read_text())}
evs = {e["qid"]: e for e in (json.loads(l) for l in (D / "cpu-s256-t4-r0.jsonl").read_text().splitlines())
       if e.get("event") == "question"}
cal = lc.load_calibration()


def rows(shipped):
    out = []
    for qid, x in idx.items():
        if x.get("variant") != "zh":
            continue
        e = evs[qid]
        qtype = lc.SCHEMAS["zh"][x["kind"]]["type"]
        t = lc.temperature(cal, qtype, len(e["raw"]))[0] if shipped else 1.0
        p = lc.softmax([v / t for v in e["raw"]])
        got = lc.label_of(x["kind"], "zh", {"p": p})
        out.append((max(p), got == x["label"]))
    return out


def bins(rs):
    res, ece = [], 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        sel = [r for r in rs if lo <= r[0] < hi or (b == 9 and r[0] >= 1.0)]
        if sel:
            conf = sum(r[0] for r in sel) / len(sel)
            acc = sum(r[1] for r in sel) / len(sel)
            ece += len(sel) / len(rs) * abs(acc - conf)
            res.append((conf, acc, len(sel)))
    return res, ece


# True 1:1 300x300 calibration square (X0=104..404, Y1=52..352) + right legend card (x=432..676)
# Symmetric outer margins on 720px canvas: left rotated title at x=50 (~42px), right card edge at 676 (44px)
X0, X1, Y0, Y1 = 104, 404, 352, 52
X = lambda c: X0 + c * (X1 - X0)
Y = lambda a: Y0 - a * (Y0 - Y1)
R = lambda n: 2 + 1.2 * math.sqrt(n)
b1, e1 = bins(rows(False))
b2, e2 = bins(rows(True))
out = []
w = out.append
w('<svg id="svg-fig-14-2" viewBox="0 0 720 400" width="720" height="400" xmlns="http://www.w3.org/2000/svg" role="img" '
  'aria-label="中文标签问法下 Laya 的可靠性图：温度为 1 时高概率的答案正确率偏低，随包温度使各区间更靠近对角线">')
w('  <defs>\n    <style>')
w('      #svg-fig-14-2 text { font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }')
w('      #svg-fig-14-2 .t { fill: var(--fig-text, #1f2328); }')
w('      #svg-fig-14-2 .ts { fill: var(--fig-text-soft, #57606a); }')
w('      #svg-fig-14-2 .axis { stroke: var(--fig-text-soft, #57606a); stroke-width: 1.3; fill: none; }')
w('      #svg-fig-14-2 .grid { stroke: var(--fig-border-2, #e6eaef); stroke-width: 1; fill: none; }')
w('      #svg-fig-14-2 .diag { stroke: var(--fig-text-dim, #8b949e); stroke-width: 1.3; stroke-dasharray: 5 4; fill: none; }')
w('      #svg-fig-14-2 .p1 { fill: var(--fig-accent, #0b57d0); fill-opacity: 0.18; stroke: var(--fig-accent, #0b57d0); stroke-width: 1.5; }')
w('      #svg-fig-14-2 .p2 { fill: var(--fig-accent-2, #6639ba); fill-opacity: 0.18; stroke: var(--fig-accent-2, #6639ba); stroke-width: 1.5; }')
w('      #svg-fig-14-2 .lead { stroke: var(--fig-accent, #0b57d0); stroke-width: 1.2; fill: none; }')
w('      #svg-fig-14-2 .lbl-bg { fill: var(--fig-bg, #ffffff); fill-opacity: 0.95; stroke: var(--fig-border, #d0d7de); stroke-width: 1; }')
w('      #svg-fig-14-2 .card { fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-border, #d0d7de); stroke-width: 1.3; }')
w('      #svg-fig-14-2 .sep { stroke: var(--fig-border, #d0d7de); stroke-width: 1; }')
w('    </style>\n  </defs>')
w('  <text class="t" x="360" y="25" text-anchor="middle" style="font-size:15px;font-weight:700">中文标签问法的可靠性图（105 道题）</text>')
for i in range(6):
    v = i / 5
    w(f'  <path class="grid" d="M{X0},{Y(v):.1f} H{X1}"/>')
    w(f'  <path class="grid" d="M{X(v):.1f},{Y1} V{Y0}"/>')
    w(f'  <text class="ts" x="{X0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" style="font-size:10.5px">{v:.1f}</text>')
    w(f'  <text class="ts" x="{X(v):.1f}" y="{Y0 + 18}" text-anchor="middle" style="font-size:10.5px">{v:.1f}</text>')
w(f'  <path class="axis" d="M{X0},{Y1} V{Y0} H{X1}"/>')
w(f'  <path class="diag" d="M{X0},{Y0} L{X1},{Y1}"/>')
w(f'  <text class="ts" x="{(X0 + X1) / 2:.0f}" y="{Y0 + 38}" text-anchor="middle" style="font-size:11px">首选答案的平均概率（每 0.1 一个区间）</text>')
w(f'  <text class="ts" x="50" y="{(Y0 + Y1) / 2:.0f}" text-anchor="middle" transform="rotate(-90 50 {(Y0 + Y1) / 2:.0f})" style="font-size:11px">区间内的实际正确率</text>')
for c, a, n in b1:
    w(f'  <circle class="p1" cx="{X(c):.1f}" cy="{Y(a):.1f}" r="{R(n):.1f}"/>')
for c, a, n in b2:
    r = R(n)
    w(f'  <rect class="p2" x="{X(c) - r:.1f}" y="{Y(a) - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}"/>')
big = max(b1, key=lambda z: z[2])
bx, by, br = X(big[0]), Y(big[1]), R(big[2])
w(f'  <path class="lead" d="M{bx:.1f},{by + br:.1f} V322 H386"/>')
w('  <rect class="lbl-bg" x="262" y="304" width="124" height="36" rx="6"/>')
w(f'  <text class="t" x="324" y="319" text-anchor="middle" style="font-size:10.5px;font-weight:700">{big[2]} 题 · 平均概率 {big[0]:.2f}</text>')
w(f'  <text class="ts" x="324" y="334" text-anchor="middle" style="font-size:10px">实际正确率仅 {big[1] * 100:.0f}%</text>')
w('  <rect class="card" x="432" y="64" width="244" height="178" rx="6"/>')
LX = 448
w(f'  <circle class="p1" cx="{LX + 8}" cy="90" r="6.5"/>')
w(f'  <text class="t" x="{LX + 24}" y="94" style="font-size:11.5px;font-weight:700">温度为 1：ECE {e1:.3f}</text>')
w(f'  <rect class="p2" x="{LX + 1.5}" y="113" width="13" height="13"/>')
w(f'  <text class="t" x="{LX + 24}" y="124" style="font-size:11.5px;font-weight:700">随包温度：ECE {e2:.3f}</text>')
w(f'  <text class="ts" x="{LX + 24}" y="141" style="font-size:10px">单选 1.36 · 打分 3.68 · 是非 3.63</text>')
w(f'  <path class="diag" d="M{LX},164 H{LX + 16}"/>')
w(f'  <text class="t" x="{LX + 24}" y="168" style="font-size:11px">对角线：概率 = 正确率</text>')
w('  <line class="sep" x1="448" y1="184" x2="660" y2="184"/>')
w(f'  <text class="ts" x="{LX}" y="204" style="font-size:10.5px">图形面积与区间题数成正比</text>')
w(f'  <text class="ts" x="{LX}" y="223" style="font-size:10.5px">Mac CPU · 窗口 256 · 35 通知 × 3 题</text>')
w('</svg>')
(REPO / "chapters/ch14-decisions/figs/fig-14-2.svg").write_text("\n".join(out) + "\n", encoding="utf-8")
print("ece", round(e1, 3), round(e2, 3))
