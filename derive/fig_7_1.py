# -*- coding: utf-8 -*-
"""Fig 7-1: KV cache bytes per position for Gemma 4 E2B, one reduction at a time.

Every quantity comes from the static parse of the generic package (e2b-anatomy.json, attention of the
decode signature): 35 layers, 8 query heads, 1 KV head, head width 256 for local and 512 for global
layers, a 512-position window on local layers, INT8 caches, 15 cache groups. The first row is the
hypothetical baseline in which every layer keeps its own cache with as many KV heads as query heads,
stored in FP16. Rewrites chapters/ch07-kv-cache/figs/fig-7-1.svg.
Run from anywhere: python3 experiments/derive/fig_7_1.py
"""
import sources

OUT = sources.REPO / "chapters/ch07-kv-cache/figs/fig-7-1.svg"
FID = "svg-fig-7-1"
KIB, MIB = 1024, 1024 ** 2
W = 4096


def model():
    rows = [r for r in sources.anatomy()["attention"]["decode"] if r["cache"].startswith("kv_cache_k_")]
    layers = {r["layer"]: r for r in rows}
    q_heads = rows[0]["query"][2]
    kv_heads = rows[0]["cache_shape"][1]
    width = {l: r["cache_shape"][3] for l, r in layers.items()}
    window = {l: (r["sliced"][-1][2] if r["sliced"] else None) for l, r in layers.items()}
    groups = {r["cache"]: r["cache_shape"][3] for r in rows}
    return layers, q_heads, kv_heads, width, window, groups


def main():
    layers, q_heads, kv_heads, width, window, groups = model()
    per_layer = sum(width.values())                  # sum of head widths over the 35 layers
    per_group = sum(groups.values())                 # sum over the 15 cache groups
    steps = [
        ("35 层各存一组，8 个 KV 头，FP16", 2 * q_heads * per_layer * 2),
        ("MQA：KV 头减为 1 个，8 个查询头共用", 2 * kv_heads * per_layer * 2),
        ("KV 量化：K、V 改以 INT8 存储", 2 * kv_heads * per_layer * 1),
        ("跨层共享：后 20 层复用第 13、14 层的 K/V", 2 * kv_heads * per_group * 1),
    ]
    local_groups = [c for c, w in groups.items() if w == 256]
    global_groups = [c for c, w in groups.items() if w == 512]
    win = next(v for v in window.values() if v)
    windowed = 2 * kv_heads * (sum(groups[c] for c in local_groups) * win + sum(groups[c] for c in global_groups) * W)
    X0, BW = 300.0, 330.0
    top = steps[0][1]
    p = []
    for i, (label, b) in enumerate(steps):
        y = 64 + 44 * i
        w = BW * b / top
        cls = "bar2" if i == len(steps) - 1 else "bar"
        p.append(f'  <text class="tl" x="{X0 - 12}" y="{y + 15}" text-anchor="end">{label}</text>')
        p.append(f'  <rect class="{cls}" x="{X0}" y="{y}" width="{max(w, 2):.1f}" height="22"/>')
        p.append(f'  <text class="tv" x="{X0 + max(w, 2) + 8:.1f}" y="{y + 15}">{b / KIB:g} KiB</text>')
        p.append(f'  <text class="ts" x="744" y="{y + 15}" text-anchor="end">{b * W / MIB:g} MiB</text>')
    y = 64 + 44 * len(steps)
    p.append(f'  <text class="td" x="{X0 - 12}" y="{y + 15}" text-anchor="end">局部层只存最近 {win} 个位置（未采用）</text>')
    avg = windowed / W
    p.append(f'  <rect class="bar3" x="{X0}" y="{y}" width="{max(BW * avg / top, 2):.1f}" height="22"/>')
    p.append(f'  <text class="td" x="{X0 + max(BW * avg / top, 2) + 8:.1f}" y="{y + 15}">按 {W} 折合 {avg / KIB:g} KiB</text>')
    p.append(f'  <text class="td" x="744" y="{y + 15}" text-anchor="end">{windowed / MIB:g} MiB</text>')
    p.append(f'  <text class="th" x="744" y="50" text-anchor="end">预留 {W} 个位置</text>')
    p.append(f'  <text class="th" x="{X0}" y="50">每个位置的 K 与 V</text>')
    p.append(f'  <path class="sep" d="M16,{y - 10} H744"/>')
    height = y + 58
    p.append(f'  <text class="td" x="380" y="{height - 12}" text-anchor="middle">Gemma 4 E2B 通用包：35 层，其中 7 层为全局注意力（每头 512 维），其余为局部注意力（每头 256 维，窗口 {win}）；第一行为假设的基线</text>')
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="E2B 每个位置的 KV cache 从假设基线的 {steps[0][1] // KIB} KiB 逐项减到 {steps[-1][1] // KIB} KiB">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .th{{fill:var(--fig-text-soft, #57606a);font-size:11px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:12px}}
    #{FID} .tv{{fill:var(--fig-text, #1f2328);font-size:12px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11.5px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:11px}}
    #{FID} .bar{{fill:var(--fig-accent, #0b57d0);fill-opacity:.35}}
    #{FID} .bar2{{fill:var(--fig-accent, #0b57d0)}}
    #{FID} .bar3{{fill:none;stroke:var(--fig-text-dim, #8b949e);stroke-width:1.2;stroke-dasharray:4 3}}
    #{FID} .sep{{fill:none;stroke:var(--fig-border-2, #e6eaef);stroke-width:1.2}}
  </style>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">E2B 每个位置的 KV cache：逐项缩减</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 7-1 written:", [(label, b) for label, b in steps], "windowed at", W, windowed, "per-layer counts",
          sum(1 for w in width.values() if w == 512), "global of", len(width))


if __name__ == "__main__":
    main()
