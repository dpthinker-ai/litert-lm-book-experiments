# -*- coding: utf-8 -*-
"""Fig 9-1: one MTP round of Gemma 4 E2B in LiteRT-LM v0.17.0: draft G tokens, verify G+1 positions, accept.

Facts from the model anatomy (e2b-anatomy.json): G is the length of the verify signature's input_pos minus 1; the
verify and decode signatures read the same constants; the drafter section size. Rewrites
chapters/ch09-speculative/figs/fig-9-1.svg.
Run from anywhere: python3 experiments/derive/fig_9_1.py
"""
import sources

OUT = sources.REPO / "chapters/ch09-speculative/figs/fig-9-1.svg"
FID = "svg-fig-9-1"


def main():
    a = sources.anatomy()
    g = next(x[1][0] for x in a["signatures"]["verify"]["io"]["inputs"] if x[0] == "input_pos") - 1
    weights_mb = a["signatures"]["verify"]["constant_bytes"] / 1e6
    drafter_mb = next(s for s in a["sections"] if s["signatures"] == ["mtp_drafter"])["bytes"] / 1e6
    w_d, gap_d = 108, 28
    span_d = g * w_d + (g - 1) * gap_d
    x0_d = 380 - span_d // 2
    step_d = w_d + gap_d
    drafts = "\n".join(
        f'  <rect class="draft" x="{x0_d + step_d * i}" y="68" width="{w_d}" height="36" rx="6"/>\n'
        f'  <text class="tl" x="{x0_d + w_d // 2 + step_d * i}" y="91" text-anchor="middle">草稿 d{"₁₂₃₄₅"[i]}</text>'
        for i in range(g)
    )
    arrows = "\n".join(
        f'  <path class="edge" marker-end="url(#a91)" d="M{x0_d + w_d + step_d * i},86 H{x0_d + step_d * (i + 1) - 1.9:.1f}"/>'
        for i in range(g - 1)
    )
    svg = f'''<svg id="{FID}" viewBox="0 0 760 356" width="760" height="356" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="一轮 MTP：drafter 串行生成 {g} 个草稿 token，基础模型一次前向验证 {g + 1} 个位置，接受最长匹配前缀并追加 1 个 bonus token">
  <defs>
    <style>
      #{FID} text {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }}
      #{FID} .title {{ fill: var(--fig-text, #1f2328); font-size: 14px; font-weight: 700; }}
      #{FID} .h1 {{ fill: var(--fig-accent, #0b57d0); font-size: 11.5px; font-weight: 700; }}
      #{FID} .h3 {{ fill: var(--fig-accent-2, #6639ba); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tl {{ fill: var(--fig-text, #1f2328); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tb {{ fill: var(--fig-accent, #0b57d0); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tg {{ fill: var(--fig-green, #1a7f37); font-size: 11.5px; font-weight: 700; }}
      #{FID} .tp {{ fill: var(--fig-accent-2, #6639ba); font-size: 11.5px; font-weight: 700; }}
      #{FID} .ts {{ fill: var(--fig-text-soft, #57606a); font-size: 10.5px; }}
      #{FID} .td {{ fill: var(--fig-text-dim, #8b949e); font-size: 10.5px; }}
      #{FID} .panel {{ fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-border, #d0d7de); stroke-width: 1.3; }}
      #{FID} .draft {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-border, #d0d7de); stroke-width: 1.3; }}
      #{FID} .base {{ fill: var(--fig-accent-soft, #e8f0fe); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.6; }}
      #{FID} .ok {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-green, #1a7f37); stroke-width: 1.5; }}
      #{FID} .bonus {{ fill: var(--fig-accent-2-soft, #f2ecff); stroke: var(--fig-accent-2, #6639ba); stroke-width: 1.5; }}
      #{FID} .opt {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-text-dim, #8b949e); stroke-width: 1.2; stroke-dasharray: 4 3; }}
      #{FID} .edge {{ stroke: var(--fig-text-soft, #57606a); stroke-width: 1.5; fill: none; }}
      #{FID} .flow {{ stroke: var(--fig-accent, #0b57d0); stroke-width: 1.6; fill: none; }}
    </style>
    <marker id="a91" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
    <marker id="a91b" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-accent, #0b57d0)"/></marker>
  </defs>
  <text class="title" x="380" y="25" text-anchor="middle">一轮 MTP：生成 {g} 个草稿 token，基础模型验证一次</text>
  <rect class="panel" x="50" y="38" width="660" height="78" rx="8"/>
  <text class="h1" x="66" y="57">① drafter 串行生成 G = {g} 个草稿 token（drafter 段 {drafter_mb:.1f} MB）</text>
{drafts}
{arrows}
  <path class="flow" marker-end="url(#a91b)" d="M380,116 V134.1"/>
  <rect class="panel" x="50" y="136" width="660" height="78" rx="8"/>
  <text class="h1" x="66" y="155">② 基础模型一次前向，并排验证 {g + 1} 个位置（上轮确认 token + d₁, d₂, d₃）</text>
  <rect class="base" x="140" y="166" width="480" height="36" rx="6"/>
  <text class="tb" x="380" y="189" text-anchor="middle">verify signature：读一遍 {weights_mb:.0f} MB 权重（与 decode 相同）</text>
  <path class="flow" marker-end="url(#a91b)" d="M380,214 V232.1"/>
  <rect class="panel" x="50" y="234" width="660" height="88" rx="8"/>
  <text class="h3" x="66" y="253">③ 接受连续匹配前缀，首个不匹配处改取基础模型纠正 token</text>
  <rect class="ok" x="72" y="264" width="142" height="46" rx="6"/>
  <text class="tg" x="143" y="283" text-anchor="middle">✓ 接受 d₁</text>
  <text class="ts" x="143" y="300" text-anchor="middle">第 1 位匹配</text>
  <rect class="ok" x="230" y="264" width="142" height="46" rx="6"/>
  <text class="tg" x="301" y="283" text-anchor="middle">✓ 接受 d₂</text>
  <text class="ts" x="301" y="300" text-anchor="middle">第 2 位匹配</text>
  <rect class="bonus" x="388" y="264" width="142" height="46" rx="6"/>
  <text class="tp" x="459" y="283" text-anchor="middle">✗ 替换 d₃</text>
  <text class="ts" x="459" y="300" text-anchor="middle">改用基础模型 token</text>
  <rect class="opt" x="546" y="264" width="142" height="46" rx="6"/>
  <text class="tl" x="617" y="283" text-anchor="middle">第 4 位 bonus</text>
  <text class="td" x="617" y="300" text-anchor="middle">全匹配时追加</text>
  <text class="td" x="380" y="344" text-anchor="middle">每轮返回“接受数 + 1”个 token（接受数 0 至 {g}）。净加速取决于单轮耗时比 q</text>
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 9-1 written: G {g}, verify weights {weights_mb:.0f} MB, drafter {drafter_mb:.1f} MB")


if __name__ == "__main__":
    main()
