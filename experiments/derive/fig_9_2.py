# -*- coding: utf-8 -*-
"""Fig 9-2: speedup of MTP against the drafter's aggregate success rate, with the measured points.

Data: the Mac and phone MTP batches of chapter 9 (second request on one engine, medians of 3; for the code prompt on
the phone GPU the first request without the GPU sampler creation, see points()). For every device
and backend the line is speedup = (1 + G r) / q with q the median of the values inferred from its workloads
(the same formula solved for q); the points are the measured workloads. G = 3.
Rewrites chapters/ch09-speculative/figs/fig-9-2.svg.
Run from anywhere: python3 experiments/derive/fig_9_2.py
"""
import json
import statistics

import sources

OUT = sources.REPO / "chapters/ch09-speculative/figs/fig-9-2.svg"
FID = "svg-fig-9-2"
D29 = sources.DATA.parent / "2026-09-29"
G = 3
SERIES = [  # (label, summary path, decode key, backend, css class, dashed)
    ("Mac CPU", "mac-e2b-ch9-mtp-v0.17.0", "r2_last_decode_tokens_per_second_median", "cpu", "c1", False),
    ("Mac GPU", "mac-e2b-ch9-mtp-v0.17.0", "r2_last_decode_tokens_per_second_median", "gpu", "c2", False),
    ("手机 CPU", "android-e2b-ch9-mtp-v0.17.0", "it2_decode_tps_median", "cpu", "c1", True),
    ("手机 GPU", "android-e2b-ch9-mtp-v0.17.0", "it2_decode_tps_median", "gpu", "c2", True),
]
NAMES = {"bench": "合成", "story": "故事", "code": "代码"}


def sampler_creation_s():
    steps = json.loads((sources.DATA / "android-e2b-ch3-steps-v0.17.0/summary.json").read_text())["gpu-gpusampler-max1"]
    return (steps["first_request_decode_call_ms"] - steps["later_requests_decode_call_ms"]) / 1000


def points(path, key, backend):
    f = D29 / path / "summary.json"
    if not f.exists():
        return []
    rows = json.loads(f.read_text())
    out = []
    for prompt in ("bench", "story", "code"):
        pick = lambda mtp: next((r for r in rows if r["backend"] == backend and bool(r["mtp"]) == mtp
                                 and (r.get("prompt") or "bench") == prompt and r["valid_runs"]), None)
        off, on = pick(False), pick(True)
        if off and on:
            rate = on["mtp_success_rate_median"] or 0.0
            if path.startswith("android") and backend == "gpu" and prompt == "code":
                fix = lambda r: r["it1_decode_count_median"] / (r["it1_decode_count_median"] / r["it1_decode_tps_median"]
                                                                - sampler_creation_s())
                speed = fix(on) / fix(off)
            else:
                speed = on[key] / off[key]
            out.append((prompt, rate, speed, (1 + G * rate) / speed))
    return out


def main():
    X0, X1 = 98, 678  # visual span ~72..688, symmetric around cx = 380
    X = lambda r: X0 + r * (X1 - X0)
    Y = lambda s: 300 - s * 98
    p = []
    for s in (0.5, 1.0, 1.5, 2.0, 2.5):
        p.append(f'  <path class="grid" d="M{X0},{Y(s):.0f} H{X1}"/>')
        p.append(f'  <text class="td" x="{X0 - 8}" y="{Y(s) + 4:.0f}" text-anchor="end">{s:g}</text>')
    for r in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        p.append(f'  <text class="td" x="{X(r):.0f}" y="{Y(0) + 18:.0f}" text-anchor="middle">{r:g}</text>')
    p.append(f'  <path class="ax" d="M{X0},{Y(0)} H{X1}"/>')
    p.append(f'  <path class="ax" d="M{X0},{Y(0)} V{Y(2.65):.0f}"/>')
    p.append(f'  <path class="even" d="M{X0},{Y(1):.0f} H{X1}"/>')
    p.append(f'  <text class="ts" x="{X1 - 4}" y="{Y(1) - 6:.0f}" text-anchor="end">加速比 = 1</text>')
    legend_y = 62
    summary = []
    for label, path, key, backend, cls, dashed in SERIES:
        pts = points(path, key, backend)
        if not pts:
            continue
        q = statistics.median(p_[3] for p_ in pts)
        summary.append((label, q, pts))
        x1 = min(1.0, (2.65 * q - 1) / G)
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        p.append(f'  <path class="{cls}"{dash} d="M{X(0):.1f},{Y(1 / q):.1f} L{X(x1):.1f},{Y((1 + G * x1) / q):.1f}"/>')
        for prompt, rate, speed, _ in pts:
            p.append(f'  <circle class="{cls}f" cx="{X(rate):.1f}" cy="{Y(speed):.1f}" r="4"/>')
        p.append(f'  <path class="{cls}"{dash} d="M{X0 + 18},{legend_y} H{X0 + 44}"/>')
        p.append(f'  <text class="ts" x="{X0 + 52}" y="{legend_y + 4}">{label}：q ≈ {q:.2f}，盈亏平衡点 r ≈ {(q - 1) / G:.2f}</text>')
        legend_y += 18
    p.append(f'  <text class="ts" x="{(X0 + X1) // 2}" y="{Y(0) + 38:.0f}" text-anchor="middle">草稿接受比例 r（日志中的 Success rate）</text>')
    p.append(f'  <text class="td" x="380" y="{Y(0) + 56:.0f}" text-anchor="middle">直线为 (1 + 3r) / q（q 取各负载反推值中位数）；圆点为合成、故事、代码三种负载实测</text>')
    height = Y(0) + 68
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height:.0f}" width="760" height="{height:.0f}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MTP 的加速比随草稿接受比例上升，斜率与起点由每轮成本 q 决定；CPU 的 q 高于 GPU，同样的接受比例在 CPU 上得到的加速比更低">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .ax{{stroke:var(--fig-text, #1f2328);stroke-width:1.5;fill:none}}
    #{FID} .grid{{stroke:var(--fig-border, #d0d7de);stroke-width:1;fill:none;stroke-dasharray:3 4}}
    #{FID} .even{{stroke:var(--fig-text-dim, #8b949e);stroke-width:1.2;fill:none}}
    #{FID} .c1{{stroke:var(--fig-accent-2, #6639ba);stroke-width:2;fill:none}}
    #{FID} .c2{{stroke:var(--fig-accent, #0b57d0);stroke-width:2;fill:none}}
    #{FID} .c1f{{fill:var(--fig-accent-2, #6639ba)}}
    #{FID} .c2f{{fill:var(--fig-accent, #0b57d0)}}
  </style>
  </defs>
  <text class="t" x="380" y="24" text-anchor="middle">加速比 ≈ (1 + G·r) / q，G = 3（Gemma 4 E2B）</text>
  <text class="ts" x="{X0 - 8}" y="34" text-anchor="end">加速比</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    for label, q, pts in summary:
        print(f"{label}: q median {q:.2f}; points {[(n, round(r, 3), round(s, 2), round(qq, 2)) for n, r, s, qq in pts]}")


if __name__ == "__main__":
    main()
