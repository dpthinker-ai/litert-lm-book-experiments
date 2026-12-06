# -*- coding: utf-8 -*-
"""Fig 4-2: the second turn of the chapter 4 example reuses the first turn's KV cache (Gemma 4 E2B).

Counts come from experiments/data/2026-09-28/mac-e2b-tokens-v0.17.0/tokens.json ('turns'): the
first turn's rendered text, the conversation's token count after it, and the second turn's rendered
text. Rewrites chapters/ch04-text-to-vectors/figs/fig-4-2.svg.
Run from anywhere: python3 experiments/derive/fig_4_2.py
"""
import json
from xml.sax.saxutils import escape

import sources

OUT = sources.REPO / "chapters/ch04-text-to-vectors/figs/fig-4-2.svg"
R = json.loads((sources.DATA / "mac-e2b-tokens-v0.17.0/tokens.json").read_text())
T1, T2 = R["turns"]
FID = "svg-fig-4-2"


def main():
    prompt1, context1, new2 = T1["rendered_tokens"], T1["conversation_token_count"], T2["rendered_tokens"]
    reply1 = context1 - 1 - prompt1          # generated tokens of the first turn, stop token included
    vis_reply1 = reply1 - 1                  # visible reply tokens written into KV cache; stop token is pending
    written1 = context1 - 1                  # 84 positions written into KV cache after turn 1
    assert (prompt1, context1, new2, reply1) == (30, 85, 16, 54)
    X0, U = 56, 5.0                           # px per position
    xb, xp, xr, xpend, xe = X0, X0 + U, X0 + U * (1 + prompt1), X0 + U * written1, X0 + U * context1
    xn = xe + U * new2
    yA, yB, yC = 58, 134, 252
    p = []
    # A: KV cache after the first turn
    p.append(f'  <text class="tl" x="{X0}" y="{yA - 8}">第一轮结束：上下文共 {context1} 个位置</text>')
    p.append(f'  <rect class="seg bos" x="{xb}" y="{yA}" width="{U:.1f}" height="26"/>')
    p.append(f'  <rect class="seg pr" x="{xp:.1f}" y="{yA}" width="{U * prompt1:.1f}" height="26"/>')
    p.append(f'  <text class="tc" x="{(xp + xr) / 2:.1f}" y="{yA + 17}" text-anchor="middle">提示词 {prompt1}</text>')
    p.append(f'  <rect class="seg re" x="{xr:.1f}" y="{yA}" width="{U * vis_reply1:.1f}" height="26"/>')
    p.append(f'  <text class="tc" x="{(xr + xpend) / 2:.1f}" y="{yA + 17}" text-anchor="middle">可见回答 {vis_reply1}（已写入 KV）</text>')
    p.append(f'  <rect class="seg pend" x="{xpend:.1f}" y="{yA}" width="{U:.1f}" height="26"/>')
    p.append(f'  <text class="td" x="{xb + U / 2:.1f}" y="{yA + 40}" text-anchor="middle">BOS</text>')
    p.append(f'  <text class="td" x="{xpend:.1f}" y="{yA + 40}">第 {context1} 位：pending token（&lt;turn|&gt;，未写入 KV）</text>')
    # B: the two renderings
    p.append(f'  <text class="tl" x="{X0}" y="{yB - 8}">第二轮：Conversation 渲染两次，校验前缀</text>')
    p.append(f'  <text class="ts" x="{X0}" y="{yB + 17}">旧串</text>')
    p.append(f'  <rect class="str" x="{X0 + 36}" y="{yB}" width="{xe - X0 - 36:.1f}" height="26" rx="6"/>')
    p.append(f'  <text class="tc" x="{(X0 + 36 + xe) / 2:.1f}" y="{yB + 17}" text-anchor="middle">历史：第一轮消息与回答（不加生成提示）</text>')
    p.append(f'  <text class="ts" x="{X0}" y="{yB + 53}">新串</text>')
    p.append(f'  <rect class="str same" x="{X0 + 36}" y="{yB + 36}" width="{xe - X0 - 36:.1f}" height="26" rx="6"/>')
    p.append(f'  <text class="tc" x="{(X0 + 36 + xe) / 2:.1f}" y="{yB + 53}" text-anchor="middle">与旧串逐字节相同</text>')
    xa = (xe + xn) / 2
    suf_x = xe + 4
    suf_w = 2 * (xa - suf_x)
    p.append(f'  <rect class="str suf" x="{suf_x:.1f}" y="{yB + 36}" width="{suf_w:.1f}" height="26" rx="6"/>')
    p.append(f'  <text class="tp" x="{xa:.1f}" y="{yB + 53}" text-anchor="middle">本轮后缀</text>')
    suffix = T2["rendered"].replace("\n", "↵")
    p.append(f'  <text class="td" x="{X0 + 36}" y="{yB + 80}">后缀 = {escape(suffix)}</text>')
    # arrow from exact bottom center of suffix box to exact top center of new positions
    p.append(f'  <path class="edge" marker-end="url(#fig-4-2-arrow)" d="M{xa:.1f},{yB + 62} V{yC - 2.5}"/>')
    p.append(f'  <text class="ts" x="{xa + 10:.1f}" y="{yB + 96}">tokenizer：{new2} 个 token</text>')
    # C: KV cache after the second prefill
    p.append(f'  <text class="tl" x="{X0}" y="{yC - 8}">第二轮：沿用前 {written1} 位 K/V，新算 {1 + new2} 个位置（prefill {new2}，末位留给 decode）</text>')
    p.append(f'  <rect class="seg old" x="{xb}" y="{yC}" width="{xpend - xb:.1f}" height="26"/>')
    p.append(f'  <text class="tc" x="{(xb + xpend) / 2:.1f}" y="{yC + 17}" text-anchor="middle">前 {written1} 个位置：直接沿用 K/V</text>')
    p.append(f'  <rect class="seg pend" x="{xpend:.1f}" y="{yC}" width="{U:.1f}" height="26"/>')
    p.append(f'  <rect class="seg nw" x="{xe:.1f}" y="{yC}" width="{U * new2:.1f}" height="26"/>')
    p.append(f'  <text class="tc" x="{xa:.1f}" y="{yC + 17}" text-anchor="middle">新增 {new2}</text>')
    p.append(f'  <text class="td" x="{xn + 8:.1f}" y="{yC + 17}">pending 1 + 新增 {new2}</text>')
    total = context1 + new2
    p.append(f'  <rect class="full" x="{xb}" y="{yC + 36}" width="{U * total:.1f}" height="14"/>')
    p.append(f'  <text class="td" x="{xb + U * total + 8:.1f}" y="{yC + 47}">从头计算：{total} 个位置</text>')
    height = yC + 78
    p.append(f'  <text class="td" x="380" y="{height - 10}" text-anchor="middle">色条宽度与位置数成正比（Gemma 4 E2B 通用包，Mac CPU）</text>')

    svg = f'''<svg id="{FID}" viewBox="0 0 760 {height}" width="760" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="第二轮对话沿用第一轮已写入 KV cache 的 K/V，只送入新增的 16 个 token">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:12px;font-weight:700}}
    #{FID} .tc{{fill:var(--fig-text, #1f2328);font-size:11px}}
    #{FID} .tp{{fill:var(--fig-accent-2, #6639ba);font-size:11px;font-weight:700}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .seg{{stroke:var(--fig-bg, #ffffff);stroke-width:1}}
    #{FID} .bos{{fill:var(--fig-text-dim, #8b949e)}}
    #{FID} .pr{{fill:var(--fig-accent, #0b57d0);fill-opacity:.22}}
    #{FID} .re{{fill:var(--fig-green, #1a7f37);fill-opacity:.22}}
    #{FID} .pend{{fill:var(--fig-warn-soft, #fff4ce);stroke:var(--fig-warn, #9a6700);stroke-width:1.1}}
    #{FID} .old{{fill:var(--fig-surface-2, #eef1f5)}}
    #{FID} .nw{{fill:var(--fig-accent-2, #6639ba);fill-opacity:.3}}
    #{FID} .str{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .same{{fill:var(--fig-surface, #f6f8fa)}}
    #{FID} .suf{{fill:var(--fig-accent-2, #6639ba);fill-opacity:.12;stroke:var(--fig-accent-2, #6639ba)}}
    #{FID} .full{{fill:none;stroke:var(--fig-text-dim, #8b949e);stroke-width:1.2;stroke-dasharray:4 3}}
    #{FID} .edge{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.5}}
  </style>
    <marker id="fig-4-2-arrow" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">多轮对话的前缀复用：第二轮只补算新增的一段</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 4-2 written", height, round(xe, 1), round(xn, 1))


if __name__ == "__main__":
    main()
