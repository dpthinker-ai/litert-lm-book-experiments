# -*- coding: utf-8 -*-
"""Fig 12-2: which pages each process counter includes, Mac CPU and GPU after one request.

Data: 2026-09-29/mac-e2b-ch12-memory-v0.17.0 (ch12_mac_memory.py), medians of 3 processes after decode. Page groups:
dirty memory (footprint minus the graphics line), GPU allocations (the footprint graphics line), clean file pages
resident in the process (vmmap "mapped file" of the model and cache files), and, on the GPU, the ML Drift weight-cache
pages that leave the machine-wide file-backed pages while the engine runs (vm_stat, median decrease). Brackets show
what footprint and RSS cover. Rewrites chapters/ch12-model-files/figs/fig-12-2.svg.
Run from anywhere: python3 experiments/derive/fig_12_2.py
"""
import json
import statistics

import sources

OUT = sources.REPO / "chapters/ch12-model-files/figs/fig-12-2.svg"
FID = "svg-fig-12-2"
D29 = sources.DATA.parent / "2026-09-29"
MIB = 2 ** 20
X0, SCALE = 112, 0.22                    # px per MiB, centered across 760px canvas


def bracket(x0, x1, y, up, label, cls):
    tick = 6 if up else -6
    ty = y - 6 if up else y + 14
    return [f'  <path class="{cls}" d="M{x0:.1f},{y + tick} V{y} H{x1:.1f} V{y + tick}"/>',
            f'  <text class="{"tw" if cls == "bf" else "tr"}" x="{(x0 + x1) / 2:.1f}" y="{ty}" text-anchor="middle">{label}</text>']


def main():
    m = json.loads((D29 / "mac-e2b-ch12-memory-v0.17.0/manifest.json").read_text())
    cpu, gpu = m["summary_median"]["cpu"]["after_decode"], m["summary_median"]["gpu"]["after_decode"]
    gpu_runs = [r for r in m["runs"] if r["backend"] == "gpu"]
    drops = [r["stages"]["start"]["system_file_backed"] - r["stages"]["after_decode"]["system_file_backed"] for r in gpu_runs]
    wired = statistics.median(drops)
    rows = [
        ("Mac CPU", [("dirty", cpu["footprint"] - cpu["footprint_graphics"], "匿名等脏页约"),
                     ("file", cpu["mapped_file_resident"], "驻留文件页")], cpu),
        ("Mac GPU", [("gpu", gpu["footprint_graphics"], "GPU 分配"),
                     ("dirty", gpu["footprint"] - gpu["footprint_graphics"], "其余脏页约"),
                     ("file", gpu["mapped_file_resident"], ""),
                     ("wired", wired, "权重页约")], gpu),
    ]
    p = []
    y = 74
    for name, parts, stat in rows:
        p.append(f'  <text class="ts" x="{X0 - 10}" y="{y + 20}" text-anchor="end">{name}</text>')
        x = X0
        span = {}
        for key, mib_bytes, label in parts:
            w = mib_bytes / MIB * SCALE
            span[key] = (x, x + w)
            p.append(f'  <rect class="{key}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="30"/>')
            val = f"{mib_bytes / MIB:.0f}"
            if key == "wired":
                text = f"{label} {val}（推断）"
            elif label:
                text = f"{label} {val}"
            else:
                text = val
            cls = "tin" if key in ("dirty", "gpu") else "tin2"
            p.append(f'  <text class="{cls}" x="{x + w / 2:.1f}" y="{y + 19}" text-anchor="middle">{text}</text>')
            x += w
        fp_keys = [k for k in ("gpu", "dirty") if k in span]
        p += bracket(span[fp_keys[0]][0], span[fp_keys[-1]][1], y - 10, True, f"footprint {stat['footprint'] / MIB:.0f} MiB", "bf")
        p += bracket(span["dirty"][0], span["file"][1], y + 40, False, f"RSS {stat['rss'] / MIB:.0f} MiB", "br")
        if "wired" in span:
            x0, x1 = span["wired"]
            p.append(f'  <text class="td" x="{(x0 + x1) / 2:.1f}" y="{y - 12}" text-anchor="middle">两个读数均不计入</text>')
        if name == "Mac CPU":
            note = (f'驻留文件页含 weight cache {cpu["mapped_by_file"]["xnnpack_cache"]["resident"] / MIB:.0f}'
                    f' + 模型映射 {cpu["mapped_by_file"]["model"]["resident"] / MIB:.0f}')
        else:
            note = f'文件页 {gpu["mapped_file_resident"] / MIB:.0f} 属模型映射；约 {wired / MIB:.0f} 权重页由整机文件页减少量推断'
        p.append(f'  <text class="td" x="{X0}" y="{y + 72}">{note}</text>')
        y += 120
    p.append('  <text class="td" x="380" y="294" text-anchor="middle">单位 MiB · Apple M5 Pro · Gemma 4 E2B 通用包（预留 4096，prefill 1024 / decode 128，3 进程中位数）</text>')
    height = 310
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="同一进程的页：footprint 计入匿名等脏页与 GPU 分配，RSS 计入脏页与驻留的文件页；Mac GPU 使用的约 {wired / MIB:.0f} MiB 权重页两个读数都不计入（由驱动固定是据整机文件页与 wired 内存变化所作的推断）">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14.5px;font-weight:700}}
    #{FID} .tw{{fill:var(--fig-accent, #0b57d0);font-size:11.5px;font-weight:700}}
    #{FID} .tr{{fill:var(--fig-accent-2, #6639ba);font-size:11.5px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:12px;font-weight:700}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tin{{fill:var(--fig-bg, #ffffff);font-size:10.5px;font-weight:700}}
    #{FID} .tin2{{fill:var(--fig-text, #1f2328);font-size:10.5px}}
    #{FID} .dirty{{fill:var(--fig-accent-2, #6639ba);stroke:var(--fig-bg, #ffffff);stroke-width:1}}
    #{FID} .gpu{{fill:var(--fig-accent, #0b57d0);stroke:var(--fig-bg, #ffffff);stroke-width:1}}
    #{FID} .file{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-border, #d0d7de);stroke-width:1}}
    #{FID} .wired{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-text-dim, #8b949e);stroke-width:1;stroke-dasharray:4 3}}
    #{FID} .bf{{stroke:var(--fig-accent, #0b57d0);stroke-width:1.5;fill:none}}
    #{FID} .br{{stroke:var(--fig-accent-2, #6639ba);stroke-width:1.5;fill:none}}
  </style>
  </defs>
  <text class="t" x="380" y="25" text-anchor="middle">同一进程的页，两个读数各计入哪些</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 12-2 written: wired weight pages {wired / MIB:.0f} MiB")


if __name__ == "__main__":
    main()
