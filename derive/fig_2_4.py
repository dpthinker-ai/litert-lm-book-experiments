# -*- coding: utf-8 -*-
"""Fig 2-4: Roofline reference lines derived from measured throughput, phone panel and Mac panel (Gemma 4 E2B).

For each device and backend, bandwidth line = decode throughput x bytes per decode step and compute line =
prefill throughput x FLOP per position, the same rows as table 2-4. The generic package reads 778 MB per
decode step; the SM8750 NPU package reads its own constant sizes (decode and prefill_128 graphs). The open
point is the phone GPU prefill 256 run (two prefill_128 calls), the only point not used to draw a line.
Phone and Mac numbers are the second request on one engine (D11).
Rewrites chapters/ch02-forward-pass/figs/fig-2-4.svg.
Run from anywhere: python3 experiments/derive/fig_2_4.py
"""
import json
import math

import sources

FIGS = sources.REPO / "chapters/ch02-forward-pass/figs"
fid = "svg-fig-2-4"
a = sources.anatomy()
dec, pre = a["signatures"]["decode"], a["signatures"]["prefill_1024"]
F_DEC, F_POS = 2 * dec["fc_elements"] / 1e9, 2 * pre["fc_elements"] / 1e9    # GFLOP per decode step, per prefill position
D_W = dec["constant_bytes"]
I_DEC = 2 * dec["fc_elements"] / D_W
I_128, I_1024 = 128 * F_POS * 1e9 / pre["constant_bytes"], 1024 * F_POS * 1e9 / pre["constant_bytes"]
ctx = json.loads((sources.DATA / "e2b-npu-context-summary.json").read_text())["graphs"]
NPU_DEC_B = next(g for g in ctx.values() if g["signature"] == "decode")["constants_read_per_call"]
NPU_PRE_B = next(g for g in ctx.values() if g["signature"] == "prefill_128")["constants_read_per_call"]
I_NPU_DEC, I_NPU_128 = F_DEC * 1e9 / NPU_DEC_B, 128 * F_POS * 1e9 / NPU_PRE_B

ph, mac = sources.phone_steady(), sources.mac_steady()
def line(name, d_tps, p_tps, bytes_dec, i_dec, i_pre):
    bw, pk = d_tps * bytes_dec / 1e9, p_tps * F_POS
    return dict(name=name, bw=bw, pk=pk, ridge=pk / bw, i_dec=i_dec, i_pre=i_pre)
phone = [line("CPU", ph[("cpu", 1024)]["decode_tps"], ph[("cpu", 1024)]["prefill_tps"], D_W, I_DEC, I_1024),
         line("GPU", ph[("gpu", 1024)]["decode_tps"], ph[("gpu", 1024)]["prefill_tps"], D_W, I_DEC, I_1024),
         line("NPU", ph[("npu", 1024)]["decode_tps"], ph[("npu", 1024)]["prefill_tps"], NPU_DEC_B, I_NPU_DEC, I_NPU_128)]
macl = [line("CPU", float(mac[("baseline", "cpu", 1024, 4096)]["decode_tps"]), float(mac[("baseline", "cpu", 1024, 4096)]["prefill_tps"]), D_W, I_DEC, I_1024),
        line("GPU", float(mac[("baseline", "gpu", 1024, 4096)]["decode_tps"]), float(mac[("baseline", "gpu", 1024, 4096)]["prefill_tps"]), D_W, I_DEC, I_1024)]
P_GPU_128 = ph[("gpu", 256)]["prefill_tps"] * F_POS
GAP_128 = 1 - ph[("gpu", 256)]["prefill_tps"] / ph[("gpu", 1024)]["prefill_tps"]

XA, XS, YS = 110, 150, 48           # x: 1..10^4 over 600 px; y: 10..10^5 GFLOP/s, 48 px per decade
CLS = {"CPU": "c", "GPU": "g", "NPU": "n"}
X = lambda i: XA + XS * math.log10(i)

def panel(y0, title, lines, extra, legend_pos="bottom-right"):
    yb = y0 + 28 + 4 * YS              # bottom of plot (10 GFLOP/s); top is 10^5
    Yp = lambda p: yb - YS * (math.log10(p) - 1)
    o = [f'  <text class="h" x="{XA}" y="{y0 + 14}">{title}</text>']
    for d in (1, 10, 100, 1000, 10000):
        o.append(f'  <path class="gd" d="M{X(d):.1f},{Yp(10):.1f} V{Yp(1e5):.1f}"/>')
        o.append(f'  <text class="td" x="{X(d):.1f}" y="{yb + 16:.1f}" text-anchor="middle">{d}</text>')
    for p in (10, 100, 1000, 10000, 100000):
        o.append(f'  <path class="gd" d="M{X(1):.1f},{Yp(p):.1f} H{X(10000):.1f}"/>')
        o.append(f'  <text class="td" x="{XA - 8}" y="{Yp(p) + 4:.1f}" text-anchor="end">{p}</text>')
    o.append(f'  <path class="ax" d="M{X(1):.1f},{Yp(10):.1f} H{X(10000):.1f} M{X(1):.1f},{Yp(10):.1f} V{Yp(1e5):.1f}"/>')
    for L in lines:
        c = CLS[L["name"]]
        o.append(f'  <path class="l{c}" d="M{X(1):.1f},{Yp(L["bw"]):.1f} L{X(L["ridge"]):.1f},{Yp(L["pk"]):.1f} H{X(10000):.1f}"/>')
        for i in (L["i_dec"], L["i_pre"]):
            p = min(L["bw"] * i, L["pk"])
            o.append(f'  <circle class="d{c}" cx="{X(i):.1f}" cy="{Yp(p):.1f}" r="4.5"/>')
    for k, L in enumerate(sorted(lines, key=lambda L: -L["pk"])):
        c = CLS[L["name"]]
        txt = f'{L["name"]}：等效读取 {L["bw"]:.1f} GB/s，等效算力 {L["pk"] / 1000:.2f} TFLOP/s，参考拐点 {L["ridge"]:.0f} FLOP/byte'
        if legend_pos == "top-left":
            o.append(f'  <text class="t{c}" x="{X(1) + 8:.1f}" y="{Yp(1e5) + 13 + 14.5 * k:.1f}">{txt}</text>')
        else:
            o.append(f'  <text class="t{c}" x="{X(10000) - 8:.1f}" y="{Yp(10) - 8 - 14.5 * (len(lines) - 1 - k):.1f}" text-anchor="end">{txt}</text>')
    ym = (Yp(10) + Yp(1e5)) / 2
    o.append(f'  <text class="ts" x="{(X(1) + X(10000)) / 2:.1f}" y="{yb + 34:.1f}" text-anchor="middle">算术强度（FLOP/byte，对数刻度）</text>')
    o.append(f'  <text class="ts" x="34" y="{ym:.1f}" text-anchor="middle" transform="rotate(-90 34 {ym:.1f})">每秒运算次数（GFLOP/s，对数刻度）</text>')
    o += extra(Yp)
    return o, yb + 20

def phone_extra(Yp):
    n = phone[2]
    return [f'  <circle class="op" cx="{X(I_128):.1f}" cy="{Yp(P_GPU_128):.1f}" r="5"/>',
            f'  <text class="ts" x="{X(I_128):.1f}" y="{Yp(P_GPU_128) + 17:.1f}" text-anchor="middle">GPU prefill_128（算术强度 {I_128:.0f}，低于参考线 {GAP_128 * 100:.0f}%）</text>',
            f'  <text class="tn2" x="{X(n["i_pre"]) + 9:.1f}" y="{Yp(n["pk"]) - 8:.1f}">NPU prefill_128（算术强度 {n["i_pre"]:.0f}）</text>',
            f'  <text class="tn2" x="116.0" y="180.0">NPU decode（算术强度 {n["i_dec"]:.1f}）</text>']

def common_extra(Yp):
    return [f'  <text class="ts" x="{X(I_DEC) + 8:.1f}" y="{Yp(phone[0]["bw"] * I_DEC) + 12.3:.1f}">CPU/GPU decode（算术强度 {I_DEC:.1f}）</text>',
            f'  <text class="ts" x="{X(I_1024) - 8:.1f}" y="{Yp(phone[0]["pk"]) - 10:.1f}" text-anchor="end">CPU/GPU prefill_1024（算术强度 {I_1024:.0f}）</text>']

def mac_extra(Yp):
    return [f'  <text class="ts" x="{X(I_DEC) + 8:.1f}" y="{Yp(macl[0]["bw"] * I_DEC) + 16:.1f}">decode（算术强度 {I_DEC:.1f}）</text>',
            f'  <text class="ts" x="{X(I_1024) - 8:.1f}" y="{Yp(macl[0]["pk"]) - 10:.1f}" text-anchor="end">prefill_1024（算术强度 {I_1024:.0f}）</text>']

p1, yb1 = panel(44, "SM8750 手机：CPU 4 线程、GPU、NPU", phone, lambda Yp: phone_extra(Yp) + common_extra(Yp), legend_pos="top-left")
y2 = yb1 + 36
p2, yb2 = panel(y2, "Mac：CPU 8 线程、GPU", macl, mac_extra, legend_pos="bottom-right")
H = int(yb2 + 54)
ymid = lambda a, b: (a + b) / 2
svg = f'''<svg id="{fid}" viewBox="0 0 760 {H}" width="760" height="{H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="根据实测构造的 Roofline 参考图，上为 SM8750 手机的 CPU、GPU、NPU，下为 Mac 的 CPU、GPU；各后端的 decode 都在参考拐点左侧，prefill 都在右侧">
  <defs>
  <style>
    #{fid} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{fid} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{fid} .h{{fill:var(--fig-text, #1f2328);font-size:12.5px;font-weight:700}}
    #{fid} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{fid} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{fid} .gd{{fill:none;stroke:var(--fig-border-2, #e6eaef);stroke-width:1}}
    #{fid} .ax{{fill:none;stroke:var(--fig-text, #1f2328);stroke-width:1.2}}
    #{fid} .lc{{fill:none;stroke:var(--fig-green, #1a7f37);stroke-width:2}}
    #{fid} .lg{{fill:none;stroke:var(--fig-accent, #0b57d0);stroke-width:2}}
    #{fid} .ln{{fill:none;stroke:var(--fig-accent-2, #6639ba);stroke-width:2}}
    #{fid} .dc{{fill:var(--fig-green, #1a7f37)}}
    #{fid} .dg{{fill:var(--fig-accent, #0b57d0)}}
    #{fid} .dn{{fill:var(--fig-accent-2, #6639ba)}}
    #{fid} .op{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-accent, #0b57d0);stroke-width:2}}
    #{fid} .tc{{fill:var(--fig-green, #1a7f37);font-size:10.5px;font-weight:700}}
    #{fid} .tg{{fill:var(--fig-accent, #0b57d0);font-size:10.5px;font-weight:700}}
    #{fid} .tn{{fill:var(--fig-accent-2, #6639ba);font-size:10.5px;font-weight:700}}
    #{fid} .tn2{{fill:var(--fig-accent-2, #6639ba);font-size:10.5px}}
  </style>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">根据实测构造的 Roofline 参考图（Gemma 4 E2B）</text>
{chr(10).join(p1)}
{chr(10).join(p2)}
  <text class="td" x="380" y="{yb2 + 42:.1f}" text-anchor="middle">实心点为用于作线的实测读数；斜线斜率为等效读取速率，水平线为等效算力</text>
</svg>
'''
(FIGS / "fig-2-4.svg").write_text(svg, encoding="utf-8")
print("fig 2-4 written; phone", [(L["name"], round(L["bw"], 1), round(L["pk"]), round(L["ridge"])) for L in phone],
      "mac", [(L["name"], round(L["bw"], 1), round(L["pk"]), round(L["ridge"])) for L in macl],
      "npu I", round(I_NPU_DEC, 1), round(I_NPU_128), "gpu128 gap", round(GAP_128, 3))
