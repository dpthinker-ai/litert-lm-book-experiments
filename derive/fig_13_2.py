# -*- coding: utf-8 -*-
"""Fig 13-2: Symmetric two-column geometric mapping of image grid pooling and audio fixed-window cropping.

Data:
- Mac multimodal manifest (2026-09-29/mac-e2b-ch13-multimodal-v0.17.0/manifest.json): 640x480 resize under budget 70
  (-> 432x336, 567 patches -> 63 valid visual positions + 7 padding rows).
- Package signatures (2026-09-27/e2b-packages.json): generic vision_70/140/280 and audio serving_default [1,1,816,128]
  -> [1,204,1536] + audio_adapter [1,204,1536].
- Speech fixture (experiments/fixtures/ch13/fixture.json & speech.wav): 5.109 s, 16 kHz, 81,742 samples -> semicausal
  510 frames in an 816-frame window -> 128 valid audio positions + 76 masked-out padding rows.

Rewrites chapters/ch13-multimodal/figs/fig-13-2.svg.
Run from anywhere: python3 experiments/derive/fig_13_2.py
"""
import json
import math
import wave

import sources

OUT = sources.REPO / "chapters/ch13-multimodal/figs/fig-13-2.svg"
FID = "svg-fig-13-2"
D29 = sources.DATA.parent / "2026-09-29"
K, PATCH = 3, 16


def main():
    m = json.loads((D29 / "mac-e2b-ch13-multimodal-v0.17.0/manifest.json").read_text())
    r70 = next(r["resize"][0] for r in m["runs"] if r["case"] == "image70" and r["resize"])
    w0, h0, w1, h1, patches, _limit = r70
    side = K * PATCH
    gx, gy = w1 // side, h1 // side
    px, py = w1 // PATCH, h1 // PATCH
    vis_valid = patches // (K * K)
    vis_cap = 70
    vis_pad = vis_cap - vis_valid

    pkgs = json.loads((sources.DATA.parent / "2026-09-27/e2b-packages.json").read_text())["packages"]
    gen_sigs = {
        sig["key"]: sig
        for sec in pkgs["generic"]["sections"]
        for sig in sec["signatures"]
    }
    d_model = gen_sigs["vision_adapter_70"]["outputs"][0]["shape"][-1]
    aud_in = gen_sigs["serving_default"]["inputs"][1]["shape"]  # [1, 1, 816, 128]
    win_frames, _mel_bins = aud_in[2], aud_in[3]
    aud_rows = gen_sigs["serving_default"]["outputs"][0]["shape"][1]  # 204
    shrink = win_frames // aud_rows  # 4

    fx = json.loads((sources.REPO / "experiments/fixtures/ch13/fixture.json").read_text())
    with wave.open(str(sources.REPO / "experiments/fixtures/ch13" / fx["file"]), "rb") as wf:
        n_samples = wf.getnframes()
    dur = fx["duration_s"]
    frames = 1 + (n_samples + 160 - 320) // 160  # 510
    pad_frames = win_frames - frames  # 306
    aud_valid = math.ceil(frames / shrink)  # 128
    aud_pad = aud_rows - aud_valid  # 76

    # Proportional bar widths (inner grid width = 284 px: left x=54..338, right x=422..706, 3px gap)
    gap = 3.0
    avail_w = 284.0 - gap
    vis_valid_w = avail_w * vis_valid / vis_cap
    vis_pad_w = avail_w - vis_valid_w
    vis_pad_x = 54.0 + vis_valid_w + gap

    win_valid_w = avail_w * frames / win_frames
    win_pad_w = avail_w - win_valid_w
    win_pad_x = 422.0 + win_valid_w + gap

    aud_valid_w = avail_w * aud_valid / aud_rows
    aud_pad_w = avail_w - aud_valid_w
    aud_pad_x = 422.0 + aud_valid_w + gap

    # Scaled 9x7 grid ticks inside 45x32 thumbnail (x=155, y=98, w=45, h=32)
    grid_lines = []
    tx0, ty0, tw, th = 155, 98, 45, 32
    for c in range(1, gx):
        xx = tx0 + tw * c / gx
        grid_lines.append(f'  <line class="gline" x1="{xx:.1f}" y1="{ty0}" x2="{xx:.1f}" y2="{ty0 + th}"/>')
    for r in range(1, gy):
        yy = ty0 + th * r / gy
        grid_lines.append(f'  <line class="gline" x1="{tx0}" y1="{yy:.1f}" x2="{tx0 + tw}" y2="{yy:.1f}"/>')

    # 3x3 patch mini-grid on Left Stage 2 (x=76, y=180, cell=12 -> 36x36)
    cells = []
    cx0, cy0, cs = 76, 180, 12
    for r in range(3):
        for c in range(3):
            cells.append(f'  <rect class="pcell" x="{cx0 + c * cs}" y="{cy0 + r * cs}" width="{cs}" height="{cs}"/>')
    cells.append(f'  <rect class="pframe" x="{cx0}" y="{cy0}" width="{3 * cs}" height="{3 * cs}" rx="2"/>')

    # Mini waveform bars inside Right Stage 1 waveform box (x=449, y=98, w=54, h=32, cy=114)
    wave_bars = []
    heights = [7, 14, 22, 11, 24, 16, 9, 18, 8]
    for i, wh in enumerate(heights):
        wx = 456 + i * 5
        wy1 = 114 - wh / 2
        wy2 = 114 + wh / 2
        wave_bars.append(f'  <line class="wbar" x1="{wx}" y1="{wy1:.1f}" x2="{wx}" y2="{wy2:.1f}"/>')

    # Mini mel-spectrogram lines inside Right Stage 1 spectrogram box (x=527, y=98, w=50, h=32)
    mel_lines = []
    for my in (106, 114, 122):
        mel_lines.append(f'  <line class="mline" x1="527" y1="{my}" x2="577" y2="{my}"/>')
    for mx in (539.5, 552.0, 564.5):
        mel_lines.append(f'  <line class="mline" x1="{mx:.1f}" y1="98" x2="{mx:.1f}" y2="130"/>')

    svg = f'''<svg id="{FID}" viewBox="0 0 760 416" width="760" height="416" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="多模态几何映射对照：左栏为图像保比例缩放与 3×3 网格池化后匹配 vision_70 容量（63 个有效位置加 7 行填充）；右栏为 5.11 秒语音填入 816 帧固定窗口并经 4 倍下采样输出 204 行（128 个有效音频位置加 76 行填充）">
  <defs>
    <style>
      #{FID} text {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }}
      #{FID} .title {{ fill: var(--fig-text, #1f2328); font-size: 15px; font-weight: 700; }}
      #{FID} .colh {{ fill: var(--fig-accent, #0b57d0); font-size: 12.5px; font-weight: 700; }}
      #{FID} .colhp {{ fill: var(--fig-accent-2, #6639ba); font-size: 12.5px; font-weight: 700; }}
      #{FID} .h {{ fill: var(--fig-text, #1f2328); font-size: 11px; font-weight: 700; }}
      #{FID} .hb {{ fill: var(--fig-accent, #0b57d0); font-size: 10.5px; font-weight: 700; }}
      #{FID} .hp {{ fill: var(--fig-accent-2, #6639ba); font-size: 10.5px; font-weight: 700; }}
      #{FID} .ts {{ fill: var(--fig-text-soft, #57606a); font-size: 10.5px; }}
      #{FID} .td {{ fill: var(--fig-text-dim, #8b949e); font-size: 10px; }}
      #{FID} .tin {{ fill: var(--fig-bg, #ffffff); font-size: 10.5px; font-weight: 700; }}
      #{FID} .col {{ fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-border, #d0d7de); stroke-width: 1.4; }}
      #{FID} .card {{ fill: var(--fig-bg, #ffffff); stroke: var(--fig-border, #d0d7de); stroke-width: 1.3; }}
      #{FID} .orig {{ fill: var(--fig-surface-2, #eef1f5); stroke: var(--fig-text-soft, #57606a); stroke-width: 1.2; }}
      #{FID} .scaled {{ fill: var(--fig-accent-soft, #e8f0fe); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.4; }}
      #{FID} .gline {{ stroke: var(--fig-accent, #0b57d0); stroke-width: 0.55; stroke-opacity: 0.45; }}
      #{FID} .wbar {{ stroke: var(--fig-text-soft, #57606a); stroke-width: 1.8; stroke-linecap: round; }}
      #{FID} .mline {{ stroke: var(--fig-accent-2, #6639ba); stroke-width: 0.6; stroke-opacity: 0.4; }}
      #{FID} .pcell {{ fill: var(--fig-accent-soft, #e8f0fe); stroke: var(--fig-accent, #0b57d0); stroke-width: 0.9; }}
      #{FID} .pframe {{ fill: none; stroke: var(--fig-accent, #0b57d0); stroke-width: 1.5; }}
      #{FID} .ptok {{ fill: var(--fig-accent, #0b57d0); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.2; }}
      #{FID} .tier-on {{ fill: var(--fig-accent-soft, #e8f0fe); stroke: var(--fig-accent, #0b57d0); stroke-width: 1.6; }}
      #{FID} .tier-off {{ fill: var(--fig-surface, #f6f8fa); stroke: var(--fig-border, #d0d7de); stroke-width: 1.2; }}
      #{FID} .aud-box {{ fill: var(--fig-accent-2-soft, #f2ecff); stroke: var(--fig-accent-2, #6639ba); stroke-width: 1.5; }}
      #{FID} .valid-b {{ fill: var(--fig-accent, #0b57d0); }}
      #{FID} .valid-p {{ fill: var(--fig-accent-2, #6639ba); }}
      #{FID} .pad {{ fill: var(--fig-surface-2, #eef1f5); stroke: var(--fig-text-dim, #8b949e); stroke-width: 1.1; stroke-dasharray: 4 3; }}
      #{FID} .edge {{ stroke: var(--fig-text-soft, #57606a); stroke-width: 1.4; fill: none; }}
      #{FID} .edge-b {{ stroke: var(--fig-accent, #0b57d0); stroke-width: 1.4; fill: none; }}
      #{FID} .edge-p {{ stroke: var(--fig-accent-2, #6639ba); stroke-width: 1.4; fill: none; }}
    </style>
    <marker id="f132-a" viewBox="0 0 9 8" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="8" refX="7" refY="4" orient="auto-start-reverse"><path d="M0,0 L9,4 L0,8 z" fill="var(--fig-text-soft, #57606a)"/></marker>
    <marker id="f132-ab" viewBox="0 0 9 8" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="8" refX="7" refY="4" orient="auto-start-reverse"><path d="M0,0 L9,4 L0,8 z" fill="var(--fig-accent, #0b57d0)"/></marker>
    <marker id="f132-ap" viewBox="0 0 9 8" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="8" refX="7" refY="4" orient="auto-start-reverse"><path d="M0,0 L9,4 L0,8 z" fill="var(--fig-accent-2, #6639ba)"/></marker>
  </defs>
  <text class="title" x="380" y="25" text-anchor="middle">多模态几何映射：图像网格池化选档与音频固定窗口裁剪</text>
  <rect class="col" x="26" y="40" width="340" height="362" rx="8"/>
  <text class="colh" x="196" y="61" text-anchor="middle">图像网格池化（预算 {vis_cap}）</text>
  <rect class="card" x="40" y="72" width="312" height="68" rx="6"/>
  <text class="h" x="196" y="89" text-anchor="middle">① 保比例缩放与划分图块</text>
  <rect class="orig" x="69" y="98" width="62" height="32" rx="3"/>
  <text class="ts" x="100" y="118" text-anchor="middle">{w0}×{h0}</text>
  <path class="edge-b" d="M131,114 H152.3" marker-end="url(#f132-ab)"/>
  <rect class="scaled" x="{tx0}" y="{ty0}" width="{tw}" height="{th}" rx="3"/>
{chr(10).join(grid_lines)}
  <text class="hb" x="211" y="111">{w1}×{h1}</text>
  <text class="ts" x="211" y="127">{px}×{py} = {patches} 个图块</text>
  <path class="edge" d="M196,140 V152.3" marker-end="url(#f132-a)"/>
  <rect class="card" x="40" y="155" width="312" height="68" rx="6"/>
  <text class="h" x="196" y="172" text-anchor="middle">② {K} × {K} 邻域图块池化</text>
{chr(10).join(cells)}
  <path class="edge-b" d="M112,198 H133.3" marker-end="url(#f132-ab)"/>
  <rect class="ptok" x="136" y="186" width="24" height="24" rx="4"/>
  <text class="tin" x="148" y="202" text-anchor="middle">1</text>
  <text class="ts" x="172" y="194">{K}×{K} 图块 → 1 个视觉位置</text>
  <text class="hb" x="172" y="211">{patches} ÷ {K * K} = {vis_valid} 行</text>
  <path class="edge" d="M196,223 V235.3" marker-end="url(#f132-a)"/>
  <rect class="card" x="40" y="238" width="312" height="68" rx="6"/>
  <text class="h" x="196" y="255" text-anchor="middle">③ 选最短静态 signature（通用包）</text>
  <rect class="tier-on" x="54" y="264" width="88" height="32" rx="6"/>
  <text class="hb" x="98" y="284" text-anchor="middle">vision_70 ✓</text>
  <rect class="tier-off" x="152" y="264" width="88" height="32" rx="6"/>
  <text class="td" x="196" y="284" text-anchor="middle">vision_140</text>
  <rect class="tier-off" x="250" y="264" width="88" height="32" rx="6"/>
  <text class="td" x="294" y="284" text-anchor="middle">vision_280</text>
  <path class="edge" d="M196,306 V318.3" marker-end="url(#f132-a)"/>
  <rect class="card" x="40" y="321" width="312" height="68" rx="6"/>
  <text class="h" x="196" y="338" text-anchor="middle">④ 输出 [1, {vis_cap}, {d_model}] 与 mask 截除</text>
  <rect class="valid-b" x="54" y="349" width="{vis_valid_w:.1f}" height="28" rx="4"/>
  <rect class="pad" x="{vis_pad_x:.1f}" y="349" width="{vis_pad_w:.1f}" height="28" rx="4"/>
  <text class="tin" x="{54 + vis_valid_w / 2:.1f}" y="367" text-anchor="middle">{vis_valid} 有效位置（填入 -1）</text>
  <text class="td" x="{vis_pad_x + vis_pad_w / 2:.1f}" y="367" text-anchor="middle">+{vis_pad}</text>
  <rect class="col" x="394" y="40" width="340" height="362" rx="8"/>
  <text class="colhp" x="564" y="61" text-anchor="middle">音频固定窗口（{dur:.2f} s 语音）</text>
  <rect class="card" x="408" y="72" width="312" height="68" rx="6"/>
  <text class="h" x="564" y="89" text-anchor="middle">① 半因果分帧与频谱提取</text>
  <rect class="orig" x="449" y="98" width="54" height="32" rx="3"/>
{chr(10).join(wave_bars)}
  <path class="edge-p" d="M503,114 H524.3" marker-end="url(#f132-ap)"/>
  <rect class="aud-box" x="527" y="98" width="50" height="32" rx="3"/>
{chr(10).join(mel_lines)}
  <text class="ts" x="589" y="111">{dur:.2f} s 波形</text>
  <text class="hp" x="589" y="127">{frames} 帧 log-mel</text>
  <path class="edge" d="M564,140 V152.3" marker-end="url(#f132-a)"/>
  <rect class="card" x="408" y="155" width="312" height="68" rx="6"/>
  <text class="h" x="564" y="172" text-anchor="middle">② 填入 {win_frames} 帧固定窗口</text>
  <rect class="valid-p" x="422" y="182" width="{win_valid_w:.1f}" height="28" rx="4"/>
  <rect class="pad" x="{win_pad_x:.1f}" y="182" width="{win_pad_w:.1f}" height="28" rx="4"/>
  <text class="tin" x="{422 + win_valid_w / 2:.1f}" y="200" text-anchor="middle">{frames} 有效帧</text>
  <text class="td" x="{win_pad_x + win_pad_w / 2:.1f}" y="200" text-anchor="middle">{pad_frames} 填充帧</text>
  <path class="edge" d="M564,223 V235.3" marker-end="url(#f132-a)"/>
  <rect class="card" x="408" y="238" width="312" height="68" rx="6"/>
  <text class="h" x="564" y="255" text-anchor="middle">③ 时间维下采样与适配器投影</text>
  <rect class="aud-box" x="422" y="264" width="128" height="32" rx="6"/>
  <text class="hp" x="486" y="284" text-anchor="middle">编码器 ÷{shrink} → {aud_rows} 行</text>
  <path class="edge-p" d="M550,280 H575.3" marker-end="url(#f132-ap)"/>
  <rect class="aud-box" x="578" y="264" width="128" height="32" rx="6"/>
  <text class="hp" x="642" y="284" text-anchor="middle">适配器 → {d_model} 维</text>
  <path class="edge" d="M564,306 V318.3" marker-end="url(#f132-a)"/>
  <rect class="card" x="408" y="321" width="312" height="68" rx="6"/>
  <text class="h" x="564" y="338" text-anchor="middle">④ 输出 [1, {aud_rows}, {d_model}] 与 mask 截除</text>
  <rect class="valid-p" x="422" y="349" width="{aud_valid_w:.1f}" height="28" rx="4"/>
  <rect class="pad" x="{aud_pad_x:.1f}" y="349" width="{aud_pad_w:.1f}" height="28" rx="4"/>
  <text class="tin" x="{422 + aud_valid_w / 2:.1f}" y="367" text-anchor="middle">{aud_valid} 有效位置（填入 -2）</text>
  <text class="td" x="{aud_pad_x + aud_pad_w / 2:.1f}" y="367" text-anchor="middle">+{aud_pad} 填充</text>
</svg>
'''
    OUT.write_text(svg, encoding="utf-8")
    print(f"fig 13-2 written: image {w0}x{h0}->{w1}x{h1} ({patches} patches -> {vis_valid}/{vis_cap}); "
          f"audio {dur}s ({frames}/{win_frames} frames -> {aud_valid}/{aud_rows} positions)")


if __name__ == "__main__":
    main()
