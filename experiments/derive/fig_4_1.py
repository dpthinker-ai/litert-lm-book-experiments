# -*- coding: utf-8 -*-
"""Fig 4-1: the chapter 4 example from a message to the model's inputs (Gemma 4 E2B).

Reads the running example from experiments/data/2026-09-28/mac-e2b-tokens-v0.17.0/tokens.json:
the question, the text the chat template renders for the first turn, and the pieces the engine's
tokenizer cuts it into. The session adds one BOS in front on the first turn. Rewrites
chapters/ch04-text-to-vectors/figs/fig-4-1.svg. Run from anywhere: python3 experiments/derive/fig_4_1.py
"""
import json
from xml.sax.saxutils import escape
import unicodedata

import sources

OUT = sources.REPO / "chapters/ch04-text-to-vectors/figs/fig-4-1.svg"
R = json.loads((sources.DATA / "mac-e2b-tokens-v0.17.0/tokens.json").read_text())
EX = R["example"]
FID = "svg-fig-4-1"


def width(s, size):
    w = 0.0
    for ch in s:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            w += size
        elif ch in "<>|":
            w += 0.42 * size
        else:
            w += 0.56 * size
    return w


def show(piece):
    return "↵" if piece == "\n" else piece


def main():
    message, rendered = EX["message"], EX["rendered"]
    assert message["tokens"] == 22 and rendered["tokens"] == 30
    # the pieces of the message itself are the 22 between "<|turn>user\n" and "<turn|>"
    kinds = ["tpl"] * 3 + ["txt"] * message["tokens"] + ["tpl"] * 5
    chips = [("<bos>", "bos")] + [(show(p), k) for p, k in zip(rendered["pieces"], kinds)]
    assert len(chips) == 31

    W, FS, PAD, GAP, H = 760, 10.5, 8, 4, 22
    rows, row, x = [], [], 0.0
    for text, kind in chips:
        w = width(text, FS) + PAD
        if row and x + w > 680:
            rows.append(row)
            row, x = [], 0.0
        row.append((text, kind, w))
        x += w + GAP
    rows.append(row)

    y1, y2, y3 = 44, 122, 192
    parts = []
    # row 1: the message (width 700, x=30..730, centered at 380)
    punct = len(message["text"]) - message["han_chars"]
    parts.append(f'  <rect class="box" x="30" y="{y1}" width="700" height="42" rx="6"/>')
    parts.append(f'  <text class="tl" x="46" y="{y1 + 17}">用户消息（{message["han_chars"]} 个汉字与 {punct} 个标点）</text>')
    parts.append(f'  <text class="tm" x="46" y="{y1 + 34}">{escape(message["text"])}</text>')
    # arrow 1: exact border y1+42 to y2
    parts.append(f'  <path class="edge" marker-end="url(#fig-4-1-arrow)" d="M380,{y1 + 42} V{y2 - 2.5}"/>')
    parts.append(f'  <text class="ts" x="392" y="{y1 + 62}">聊天模板：包裹角色标记与换行（切分后占 8 个 token）</text>')
    # row 2: rendered text with template parts in purple (width 700, x=30..730)
    spans = []
    for piece, kind in zip(rendered["pieces"], kinds):
        cls = "tp" if kind == "tpl" else "tm"
        spans.append(f'<tspan class="{cls}">{escape(show(piece))}</tspan>')
    parts.append(f'  <rect class="box" x="30" y="{y2}" width="700" height="32" rx="6"/>')
    parts.append(f'  <text x="380" y="{y2 + 20}" text-anchor="middle">{"".join(spans)}</text>')
    # arrow 2: exact border y2+32 to y3
    parts.append(f'  <path class="edge" marker-end="url(#fig-4-1-arrow)" d="M380,{y2 + 32} V{y3 - 2.5}"/>')
    parts.append(f'  <text class="ts" x="392" y="{y2 + 52}">tokenizer 切分；会话第一轮在开头加 BOS</text>')
    # row 3: token chips + legend inside an outer panel (width 700, x=30..730, rx=8)
    h3 = 10 + len(rows) * (H + 6) + 22
    parts.append(f'  <rect class="box outer" x="30" y="{y3}" width="700" height="{h3}" rx="8"/>')
    y = y3 + 10
    for r in rows:
        total = sum(w for _, _, w in r) + GAP * (len(r) - 1)
        x = (W - total) / 2
        for text, kind, w in r:
            parts.append(f'  <rect class="chip {kind}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="{H}" rx="4"/>')
            parts.append(f'  <text class="tc" x="{x + w / 2:.1f}" y="{y + 15}" text-anchor="middle">{escape(text)}</text>')
            x += w + GAP
        y += H + 6
    legend_y = y + 12
    legend_items = [
        ("txt", f"正文 {message['tokens']} 个", 223),
        ("tpl", "模板标记 8 个", 337),
        ("bos", "BOS 1 个", 467),
    ]
    for kind, label, lx in legend_items:
        parts.append(f'  <rect class="chip {kind}" x="{lx}" y="{legend_y - 10}" width="14" height="12" rx="2"/>')
        parts.append(f'  <text class="ts" x="{lx + 20}" y="{legend_y}">{label}</text>')
    y3_end = y3 + h3
    y4 = y3_end + 36
    # arrow 3: exact border y3_end to y4
    parts.append(f'  <path class="edge" marker-end="url(#fig-4-1-arrow)" d="M380,{y3_end} V{y4 - 2.5}"/>')
    parts.append(f'  <text class="ts" x="392" y="{y3_end + 22}">embedding 查表：每个 token 读 4864 B</text>')
    # row 4: model inputs, one outer panel (width 700, x=30..730, rx=8) holding two equal cards (rx=6)
    parts.append(f'  <rect class="box outer" x="30" y="{y4}" width="700" height="86" rx="8"/>')
    parts.append(f'  <text class="tl" x="380" y="{y4 + 20}" text-anchor="middle">主干模型的输入：31 个位置</text>')
    parts.append(f'  <rect class="box in" x="50" y="{y4 + 30}" width="320" height="44" rx="6"/>')
    parts.append(f'  <text class="tl" x="210" y="{y4 + 48}" text-anchor="middle">embeddings</text>')
    parts.append(f'  <text class="ts" x="210" y="{y4 + 65}" text-anchor="middle">每个位置 1536 个数</text>')
    parts.append(f'  <rect class="box in" x="390" y="{y4 + 30}" width="320" height="44" rx="6"/>')
    parts.append(f'  <text class="tl" x="550" y="{y4 + 48}" text-anchor="middle">per_layer_embeddings</text>')
    parts.append(f'  <text class="ts" x="550" y="{y4 + 65}" text-anchor="middle">每个位置 35 × 256 个数，每层一组</text>')
    height = y4 + 86 + 28
    parts.append(f'  <text class="td" x="380" y="{height - 10}" text-anchor="middle">↵ 为换行符；Gemma 4 E2B 通用包的 tokenizer 与聊天模板</text>')

    svg = f'''<svg id="{FID}" viewBox="0 0 {W} {height}" width="{W}" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="一条中文消息经聊天模板、tokenizer 与 embedding 查表变成主干模型的输入">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:12px;font-weight:700}}
    #{FID} .tm{{fill:var(--fig-text, #1f2328);font-size:12px}}
    #{FID} .tp{{fill:var(--fig-accent-2, #6639ba);font-size:12px;font-weight:700}}
    #{FID} .tc{{fill:var(--fig-text, #1f2328);font-size:{FS}px}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .box{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .outer{{fill:var(--fig-surface, #f6f8fa)}}
    #{FID} .in{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-accent, #0b57d0)}}
    #{FID} .chip{{stroke-width:1}}
    #{FID} .txt{{fill:var(--fig-accent, #0b57d0);fill-opacity:.12;stroke:var(--fig-accent, #0b57d0)}}
    #{FID} .tpl{{fill:var(--fig-accent-2, #6639ba);fill-opacity:.14;stroke:var(--fig-accent-2, #6639ba)}}
    #{FID} .bos{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-text-dim, #8b949e)}}
    #{FID} .edge{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.5}}
  </style>
    <marker id="fig-4-1-arrow" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">本章的例子：一条消息从文本到模型输入（Gemma 4 E2B）</text>
{chr(10).join(parts)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 4-1 written", height, [len(r) for r in rows])


if __name__ == "__main__":
    main()
