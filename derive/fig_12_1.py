# -*- coding: utf-8 -*-
"""Fig 12-1: the sections of the Gemma 4 E2B generic package to scale, what a text request maps, and what is resident.

Data: the section directory (2026-09-29/e2b-sections.json, e2b_sections.py) and the Mac CPU memory counters after one
request (2026-09-29/mac-e2b-ch12-memory-v0.17.0, ch12_mac_memory.py, first process; the three are identical): the
resident size of each model-file region, matched to the section of the same size, and of the XNNPACK weight cache
after prefill and after decode. Rewrites chapters/ch12-model-files/figs/fig-12-1.svg.
Run from anywhere: python3 experiments/derive/fig_12_1.py
"""
import json

import sources

OUT = sources.REPO / "chapters/ch12-model-files/figs/fig-12-1.svg"
FID = "svg-fig-12-1"
D29 = sources.DATA.parent / "2026-09-29"
MB, MIB = 1e6, 2 ** 20
X0, X1 = 40, 720


def main():
    pkg = json.loads((D29 / "e2b-sections.json").read_text())["packages"][0]
    runs = json.loads((D29 / "mac-e2b-ch12-memory-v0.17.0/manifest.json").read_text())["runs"]
    cpu = next(r for r in runs if r["backend"] == "cpu")["stages"]
    total = pkg["bytes"]
    sx = (X1 - X0) / total
    groups = []                                # (label, bytes, used by a text request, key)
    for row in pkg["sections"]:
        mt = row["items"].get("model_type", "")
        if row["type"] in ("LlmMetadataProto", "SP_Tokenizer"):
            key, label, used = "tok", "tokenizer 与元数据", True
        elif mt == "tf_lite_embedder":
            key, label, used = "emb", "token embedding", True
        elif mt == "tf_lite_per_layer_embedder":
            key, label, used = "ple", "逐层 embedding", True
        elif mt == "tf_lite_prefill_decode":
            key, label, used = "main", "主干", True
        elif mt == "tf_lite_mtp_drafter":
            key, label, used = "mtp", "MTP", False
        elif "audio" in mt:
            key, label, used = "audio", "音频", False
        else:
            key, label, used = "vision", "视觉", False
        if groups and groups[-1][3] == key:
            groups[-1] = (label, groups[-1][1] + row["bytes"], used, key)
        else:
            groups.append((label, row["bytes"], used, key))
    size_of = {g[3]: g[1] for g in groups}
    resident = {}
    for region in cpu["after_decode"]["mapped_regions"]:
        if region["kind"] != "model" or region["virtual"] < MIB:
            continue
        key = min(("tok", "emb", "ple", "main"), key=lambda k: abs(size_of[k] - region["virtual"]))
        resident[key] = region["resident"]
    cache = {stage: next(r for r in cpu[stage]["mapped_regions"] if r["kind"] == "xnnpack_cache")
             for stage in ("engine", "after_prefill", "after_decode")}
    p = []
    y = 56
    p.append(f'  <text class="ts" x="{X0}" y="{y - 8}">① 模型文件各段（{total / MB:.0f} MB，深蓝为文本请求映射段）</text>')
    x = X0
    spans = {}
    for label, size, used, key in groups:
        w = size * sx
        spans[key] = (x, w)
        p.append(f'  <rect class="{"used" if used else "unused"}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="32"/>')
        x += w
    p.append(f'  <rect class="frame" x="{X0}" y="{y}" width="{X1 - X0}" height="32"/>')
    for key, text in (("ple", f"逐层 embedding {size_of['ple'] / MB:.1f}"), ("main", f"主干 {size_of['main'] / MB:.1f}"),
                      ("vision", f"视觉 {size_of['vision'] / MB:.0f}")):
        cx = spans[key][0] + spans[key][1] / 2
        p.append(f'  <text class="{"tin" if key != "vision" else "tin2"}" x="{cx:.1f}" y="{y + 21}" text-anchor="middle">{text}</text>')
    emb_cx = spans["emb"][0] + spans["emb"][1] / 2
    aud_cx = spans["audio"][0] + spans["audio"][1] / 2
    mtp_cx = spans["mtp"][0] + spans["mtp"][1] / 2
    for cx in (emb_cx, aud_cx, mtp_cx):
        p.append(f'  <path class="tick" d="M{cx:.1f},{y + 32} V{y + 38}"/>')
    below = y + 50
    p.append(f'  <text class="td" x="{X0}" y="{below}">token embedding {size_of["emb"] / MB:.1f}</text>')
    p.append(f'  <text class="td" x="{aud_cx:.1f}" y="{below}" text-anchor="middle">音频 {size_of["audio"] / MB:.1f}</text>')
    p.append(f'  <text class="td" x="{X1}" y="{below}" text-anchor="end">MTP {size_of["mtp"] / MB:.1f}</text>')
    # row 2: resident after one text request on the Mac CPU
    tot_res = sum(resident.values())
    y2 = 138
    p.append(f'  <text class="ts" x="{X0}" y="{y2 - 8}">② Mac CPU 请求结束时模型映射驻留（合计 {tot_res / MIB:.0f} MiB，浅底为未驻留页）</text>')
    for key in ("tok", "emb", "ple", "main"):
        x0, w = spans[key]
        p.append(f'  <rect class="mapped" x="{x0:.1f}" y="{y2}" width="{w:.1f}" height="22"/>')
        rw = max(resident.get(key, 0) * sx, 0.8)
        p.append(f'  <rect class="res" x="{x0:.1f}" y="{y2}" width="{rw:.1f}" height="22"/>')
    ple_x = spans["ple"][0] + resident["ple"] * sx
    p.append(f'  <text class="tw" x="{ple_x + 8:.1f}" y="{y2 + 15}">驻留 {resident["ple"] / MIB:.0f} MiB（多为 scale 与零点）</text>')
    main_x = spans["main"][0] + resident["main"] * sx
    p.append(f'  <text class="tw" x="{main_x + 8:.1f}" y="{y2 + 15}">驻留 {resident["main"] / MIB:.0f} MiB</text>')
    # row 3: the XNNPACK weight cache, a separate file, same scale
    y3 = 196
    csize = cache["after_decode"]["virtual"]
    cw = csize * sx
    p.append(f'  <text class="ts" x="{X0}" y="{y3 - 8}">③ XNNPACK weight cache（独立文件 {csize / MB:.0f} MB / {csize / MIB:.0f} MiB，同比例；创建 Engine 后驻留 {cache["engine"]["resident"] / MB:.0f}）</text>')
    stage_specs = (
        ("after_prefill", "prefill 后", "仅经前 15 层"),
        ("after_decode", "decode 后", "走满 35 层"),
    )
    for i, (stage, label, detail) in enumerate(stage_specs):
        yy = y3 + i * 28
        p.append(f'  <rect class="mapped" x="{X0}" y="{yy}" width="{cw:.1f}" height="20"/>')
        rw = cache[stage]["resident"] * sx
        p.append(f'  <rect class="res" x="{X0}" y="{yy}" width="{rw:.1f}" height="20"/>')
        p.append(f'  <text class="ts" x="{X0 + cw + 12:.1f}" y="{yy + 14}">{label}：驻留 {cache[stage]["resident"] / MIB:.0f} MiB（{detail}）</text>')
    height = 262
    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="E2B 通用包 {total / MB:.0f} MB 的各段；一次文本请求在 Mac CPU 上只驻留模型文件中的 {tot_res / MIB:.0f} MiB，权重从 {csize / MB:.0f} MB（{csize / MIB:.0f} MiB）的 weight cache 读取并按访问逐步驻留">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14.5px;font-weight:700}}
    #{FID} .tw{{fill:var(--fig-accent, #0b57d0);font-size:11px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11.5px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .tin{{fill:var(--fig-bg, #ffffff);font-size:11.5px;font-weight:700}}
    #{FID} .tin2{{fill:var(--fig-text-soft, #57606a);font-size:10.5px}}
    #{FID} .used{{fill:var(--fig-accent, #0b57d0);stroke:var(--fig-bg, #ffffff);stroke-width:1}}
    #{FID} .unused{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-bg, #ffffff);stroke-width:1}}
    #{FID} .frame{{fill:none;stroke:var(--fig-border, #d0d7de);stroke-width:1}}
    #{FID} .tick{{fill:none;stroke:var(--fig-text-dim, #8b949e);stroke-width:1}}
    #{FID} .mapped{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-border, #d0d7de);stroke-width:0.8}}
    #{FID} .res{{fill:var(--fig-accent-2, #6639ba)}}
  </style>
  </defs>
  <text class="t" x="380" y="25" text-anchor="middle">文件大小、映射与驻留</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 12-1 written: resident {({k: round(v / MIB, 1) for k, v in resident.items()})} MiB, "
          f"cache {[round(cache[s]['resident'] / MB) for s in cache]} MB")


if __name__ == "__main__":
    main()
