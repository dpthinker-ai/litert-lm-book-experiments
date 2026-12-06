# -*- coding: utf-8 -*-
"""Fig 4-3: the two sides of the Gemma 4 E2B vocabulary, from the model file anatomy.

Input side: one row of the token embedding table and one row of each per-layer embedding table per
token. Output side: the whole output projection per decode step, producing one logit per entry.
Sizes come from experiments/data/2026-09-28/e2b-anatomy.json. Rewrites
chapters/ch04-text-to-vectors/figs/fig-4-3.svg. Run from anywhere: python3 experiments/derive/fig_4_3.py
"""
import sources

OUT = sources.REPO / "chapters/ch04-text-to-vectors/figs/fig-4-3.svg"
A = sources.anatomy()
FID = "svg-fig-4-3"
BITS = {"INT2": 2, "INT4": 4, "INT8": 8}


def main():
    emb = A["embedding_tables"]["embedder"][0]
    ple = A["embedding_tables"]["per_layer_embedder"]
    dec = A["signatures"]["decode"]
    proj = next(w for w in dec["weights"] if w["layer"] is None and w["role"] == "logits")
    vocab, dim = emb["shape"]
    ple_dim = ple[0]["shape"][1]
    row_emb = dim * BITS[emb["type"]] // 8
    row_ple = len(ple) * ple_dim * BITS[ple[0]["type"]] // 8
    share = proj["bytes"] / dec["constant_bytes"]
    assert (vocab, dim, len(ple), ple_dim, row_emb + row_ple) == (262144, 1536, 35, 256, 4864)
    mb = lambda b: f"{b / 1e6:.1f}"
    p = []
    # input side (x=56..360, width=304, cx=208; left bus at x=36)
    p.append('  <text class="h" x="56" y="58">输入侧：每个 token 查表</text>')
    p.append('  <rect class="chip" x="56" y="72" width="304" height="26" rx="6"/>')
    p.append('  <text class="tc" x="208" y="89" text-anchor="middle">token id 38157（“为什么”）</text>')
    p.append('  <path class="edge" marker-end="url(#fig-4-3-arrow)" d="M208,98 V117.5"/>')
    p.append('  <path class="edge" marker-end="url(#fig-4-3-arrow)" d="M56,85 H36 V247 H53.5"/>')
    p.append('  <rect class="tbl" x="56" y="120" width="304" height="70" rx="6"/>')
    p.append('  <text class="tl" x="68" y="140">token embedding 表</text>')
    p.append(f'  <text class="ts" x="68" y="157">{vocab} 行 × {dim}，{emb["type"]}，{mb(emb["bytes"])} MB</text>')
    p.append('  <rect class="row" x="68" y="164" width="104" height="20" rx="4"/>')
    p.append(f'  <text class="tr" x="120" y="178" text-anchor="middle">读 1 行：{row_emb} B</text>')
    p.append('  <rect class="tbl" x="56" y="212" width="304" height="70" rx="6"/>')
    p.append(f'  <text class="tl" x="68" y="232">逐层 embedding 表，{len(ple)} 张</text>')
    p.append(f'  <text class="ts" x="68" y="249">每张 {vocab} 行 × {ple_dim}，{ple[0]["type"]}，合计 {sum(t["bytes"] for t in ple) / 1e6:.0f} MB</text>')
    p.append('  <rect class="row" x="68" y="256" width="172" height="20" rx="4"/>')
    p.append(f'  <text class="tr" x="154" y="270" text-anchor="middle">{len(ple)} 张各读 1 行：共 {row_ple} B</text>')
    p.append(f'  <text class="tk" x="56" y="306">每个 token 共读 {row_emb + row_ple} B，与表的大小无关</text>')
    # output side (x=400..704, width=304, cx=552)
    p.append('  <text class="h" x="400" y="58">输出侧：每步 decode</text>')
    p.append('  <rect class="chip" x="400" y="72" width="304" height="26" rx="6"/>')
    p.append(f'  <text class="tc" x="552" y="89" text-anchor="middle">最后一层的输出：{dim} 个数</text>')
    p.append('  <path class="edge" marker-end="url(#fig-4-3-arrow)" d="M552,98 V117.5"/>')
    p.append('  <rect class="tbl out" x="400" y="120" width="304" height="70" rx="6"/>')
    p.append('  <text class="tl" x="412" y="140">输出投影：与 token embedding 表相同的权重</text>')
    p.append(f'  <text class="ts" x="412" y="157">{vocab} × {dim}，{proj["type"]}，{proj["elements"] / 1e8:.2f} 亿个权重，{mb(proj["bytes"])} MB</text>')
    p.append(f'  <text class="to" x="412" y="178">每步全部读一遍，占每步读取字节的 {share * 100:.0f}%</text>')
    p.append('  <path class="edge" marker-end="url(#fig-4-3-arrow)" d="M552,190 V209.5"/>')
    p.append('  <rect class="tbl" x="400" y="212" width="304" height="70" rx="6"/>')
    p.append(f'  <text class="tl" x="412" y="241">logits：{vocab} 个分数，FP32，1 MiB</text>')
    p.append('  <text class="ts" x="412" y="261">采样选出下一个 token id（第 6 章）</text>')
    p.append(f'  <text class="tk" x="400" y="306">词表每多一个条目，每步多读 {dim} 个权重</text>')
    p.append('  <path class="sep" d="M380,48 V312"/>')
    p.append('  <text class="td" x="380" y="336" text-anchor="middle">Gemma 4 E2B 通用包静态解析；每步读取字节按 decode 一步读的全部常量计</text>')
    svg = f'''<svg id="{FID}" viewBox="0 0 760 348" width="760" height="348" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="词表的两侧：输入侧每个 token 查两类表共读 4864 字节；输出侧每步 decode 读整张输出投影，得到 262144 个 logits">
  <defs>
  <style>
    #{FID} text{{font-family:-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif}}
    #{FID} .t{{fill:var(--fig-text, #1f2328);font-size:14px;font-weight:700}}
    #{FID} .h{{fill:var(--fig-text, #1f2328);font-size:12.5px;font-weight:700}}
    #{FID} .tl{{fill:var(--fig-text, #1f2328);font-size:11.5px;font-weight:700}}
    #{FID} .tc{{fill:var(--fig-text, #1f2328);font-size:11px}}
    #{FID} .ts{{fill:var(--fig-text-soft, #57606a);font-size:11px}}
    #{FID} .tr{{fill:var(--fig-accent, #0b57d0);font-size:10.5px;font-weight:700}}
    #{FID} .to{{fill:var(--fig-accent-2, #6639ba);font-size:11px;font-weight:700}}
    #{FID} .tk{{fill:var(--fig-text, #1f2328);font-size:11.5px}}
    #{FID} .td{{fill:var(--fig-text-dim, #8b949e);font-size:10.5px}}
    #{FID} .chip{{fill:var(--fig-surface-2, #eef1f5);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .tbl{{fill:var(--fig-bg, #ffffff);stroke:var(--fig-border, #d0d7de);stroke-width:1.2}}
    #{FID} .out{{stroke:var(--fig-accent-2, #6639ba);stroke-width:1.6}}
    #{FID} .row{{fill:var(--fig-accent, #0b57d0);fill-opacity:.12;stroke:var(--fig-accent, #0b57d0);stroke-width:1}}
    #{FID} .edge{{fill:none;stroke:var(--fig-text-soft, #57606a);stroke-width:1.5}}
    #{FID} .sep{{fill:none;stroke:var(--fig-border-2, #e6eaef);stroke-width:1.2}}
  </style>
    <marker id="fig-4-3-arrow" viewBox="0 0 9.5 8.5" markerUnits="userSpaceOnUse" markerWidth="9.5" markerHeight="8.5" refX="7.6" refY="4.25" orient="auto-start-reverse"><path d="M0,0 L9.5,4.25 L0,8.5 z" fill="var(--fig-text-soft, #57606a)"/></marker>
  </defs>
  <text class="t" x="380" y="26" text-anchor="middle">词表的两侧（Gemma 4 E2B，{vocab} 个条目）</text>
{chr(10).join(p)}
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print("fig 4-3 written; output projection share", round(share, 4), "row bytes", row_emb, row_ple)


if __name__ == "__main__":
    main()
