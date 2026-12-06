# -*- coding: utf-8 -*-
"""Print every number chapter 13 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch13_numbers.py
Sources: the Mac batch (2026-09-29/mac-e2b-ch13-multimodal-v0.17.0, ch13_mac_multimodal.py, second request of each
engine, medians of 3 processes); the phone batch (2026-09-29/android-e2b-ch13-multimodal-v0.17.0,
android_ch13_multimodal.py) when recorded; the NPU batch (2026-09-30/android-e2b-ch13-npu-v0.17.0,
android_ch13_npu.py: SM8750 package on the NPU, its vision encoder on the GPU, the audio encoder on the CPU); the
signature shapes of the two packages (2026-09-27/e2b-packages.json); the speech fixture
(experiments/fixtures/ch13/fixture.json).
"""
import json
import math
import statistics
import wave

import sources

D29 = sources.DATA.parent / "2026-09-29"
K, PATCH = 3, 16                      # pooling kernel and patch side of the Gemma 4 image preprocessing
NON_VISUAL = 37                       # BOS, 4 + 31 text tokens around the image marker, image end (chapter 13 text)

print("== 13.2 budgets, patch limits and resize (Mac batch, preprocessing log)")
M = json.loads((D29 / "mac-e2b-ch13-multimodal-v0.17.0/manifest.json").read_text())
resize = {}
for run in M["runs"]:
    if run["resize"]:
        resize[run["case"]] = run["resize"][0]
for case, budget in (("image70", 70), ("image140", 140), ("image280", 280)):
    w0, h0, w, h, patches, limit = resize[case]
    side = K * PATCH
    print(f"  budget {budget}: limit {K * K} x {budget} = {K * K * budget} (log {limit}); {w0}x{h0} -> {w}x{h} "
          f"({w // side} x {h // side} cells of {side} px; {w // PATCH} x {h // PATCH} = {patches} patches); "
          f"visual positions {patches // (K * K)}; area x{w * h / (w0 * h0):.2f}")
P = json.loads((sources.DATA.parent / "2026-09-27/e2b-packages.json").read_text())
for name, pkg in P["packages"].items():
    for section in pkg["sections"]:
        for sig in section["signatures"]:
            if sig["key"].startswith(("vision_", "serving_default", "audio_adapter")):
                print(f"  {name} {sig['key']}: {[(i['name'], i['shape']) for i in sig['inputs']]} -> "
                      f"{[(o['name'], o['shape']) for o in sig['outputs']]}")

print("== 13.3 Mac: second request, medians of 3 (GPU main and vision, CPU audio)")
S = M["summary"]
for case in ("text", "image70", "image140", "image280", "audio"):
    s = S[case]
    decode_s = s["decode_tokens_median"] / s["decode_tps_median"]
    step_s = 1 / s["decode_tps_median"]                 # one average decode step, included in the benchmark TTFT
    prefill_s = s["ttft_s_median"] - step_s
    other = s["wall_s_median"] - prefill_s - decode_s   # table 13-1 last column: request - prefill - decode
    visual = s["prefill_tokens_median"] - NON_VISUAL if case.startswith("image") else None
    print(f"  {case:8s} prefill {s['prefill_tokens_median']} tokens (visual {visual}); TTFT {s['ttft_s_median'] * 1000:.0f} ms; "
          f"decode {s['decode_tokens_median']} tokens at {s['decode_tps_median']:.1f} tokens/s ({decode_s * 1000:.0f} ms); "
          f"request {s['wall_s_median'] * 1000:.0f} ms (first request {s['first_wall_s_median'] * 1000:.0f} ms); "
          f"prefill {prefill_s * 1000:.1f} ms (TTFT - one step {step_s * 1000:.1f} ms); "
          f"rest (request - prefill - decode) {other * 1000:.0f} ms; answer {s['texts']}")
fx = json.loads((sources.REPO / "experiments/fixtures/ch13/fixture.json").read_text())
seconds = fx.get("speech", fx).get("seconds") if isinstance(fx.get("speech", fx), dict) else None
print(f"  audio fixture: {json.dumps(fx, ensure_ascii=False)[:300]}")
with wave.open(str(sources.REPO / "experiments/fixtures/ch13" / fx["file"]), "rb") as wf:
    n_samples, sr = wf.getnframes(), wf.getframerate()
dur = fx["duration_s"]
# Gemma 4 audio config enables semicausal_padding=true (prepends 160 zero samples before 320-sample / 160-hop framing)
frames = 1 + (n_samples + 160 - 320) // 160
win_frames, shrink = 816, 4
out_rows = win_frames // shrink
audio_pos = math.ceil(frames / shrink)
excluded_rows = out_rows - audio_pos
non_audio_pos = 16  # 1 BOS + 13 text tokens + 1 <|audio> + 1 eoa (-4)
print(f"  audio {dur} s ({n_samples} samples at {sr} Hz): semicausal framing (320-sample / 20 ms window, "
      f"160-sample / 10 ms hop, 160 leading zeros, 512-point FFT) -> {frames} valid frames in an {win_frames}-frame window; "
      f"/{shrink} -> {audio_pos} valid audio positions + {excluded_rows} masked-out padding rows (of {out_rows}); "
      f"prefill 144 - {non_audio_pos} non-audio (BOS + 13 text + <|audio> + eoa) = {144 - non_audio_pos}")

print("== 13.3 phone")
PH = D29 / "android-e2b-ch13-multimodal-v0.17.0/summary.json"
if PH.exists():
    for row in json.loads(PH.read_text()):
        print(f"  {row['name']:8s} valid {row['valid_runs']}: it2 prefill {row['it2_prefill_count_median']} tokens, TTFT "
              f"{row['it2_ttft_s_median']} s, prefill {row['it2_prefill_tps_median']} tokens/s, decode "
              f"{row['it2_decode_tps_median']} tokens/s ({row['it2_decode_count_median']}); it1 TTFT {row['it1_ttft_s_median']} s; "
              f"texts {row['texts']}")
    import re
    runs = [r for r in json.loads((PH.parent / "manifest.json").read_text())["runs"] if not r["warmup"] and not r["errors"]]
    for case in ("text", "image70", "image140", "image280", "audio"):
        marks = {}
        for r in (r for r in runs if r["name"].endswith("-" + case)):
            blocks = (PH.parent / "raw" / f"{r['name']}.stderr.txt").read_text().split("BenchmarkInfo:")[1:]
            for name, ms in re.findall(r"- (\w+_executor): ([0-9.]+)ms", blocks[1] if len(blocks) > 1 else ""):
                marks.setdefault(name, []).append(float(ms))
        pre_ms = [r["iterations"][1]["prefill_count"] / r["iterations"][1]["prefill_tps"] * 1000
                  for r in runs if r["name"].endswith("-" + case)]
        print(f"  {case:8s} prefill ms (count / tps), second request: median {statistics.median(pre_ms):.1f} "
              f"{sorted(round(x, 1) for x in pre_ms)}")
        print(f"  {case:8s} encoder marks, second request: " +
              ", ".join(f"{k} median {statistics.median(v):.1f} ms {sorted(round(x) for x in v)}" for k, v in marks.items()))
else:
    print("  (phone batch not yet recorded)")

print("== 13.3 phone, main model on the NPU (SM8750 package; second request, medians of rounds 1-3)")
NP = sources.DATA.parent / "2026-09-30/android-e2b-ch13-npu-v0.17.0"
if (NP / "manifest.json").exists():
    import re
    runs = [r for r in json.loads((NP / "manifest.json").read_text())["runs"] if not r["warmup"] and not r["errors"]]

    def marks_ms(name):
        """Executor marks of the second BenchmarkInfo block; the log prints seconds above 1 s."""
        blocks = (NP / "raw" / f"{name}.stderr.txt").read_text().split("BenchmarkInfo:")[1:]
        out = {}
        for key, value, unit in re.findall(r"- (\w+_executor): ([0-9.]+)(ms|s)", blocks[1] if len(blocks) > 1 else ""):
            out[key] = float(value) * (1 if unit == "ms" else 1000)
        return out

    for case in ("text", "image70", "image140", "image280", "audio"):
        rs = [r for r in runs if r["name"].endswith("-" + case)]
        if not rs:
            continue
        it2 = [r["iterations"][1] for r in rs]
        pre_ms = [v["prefill_count"] / v["prefill_tps"] * 1000 for v in it2]
        marks = {}
        for r in rs:
            for k, v in marks_ms(r["name"]).items():
                marks.setdefault(k, []).append(v)
        print(f"  {case:8s} valid {len(rs)}: prefill {statistics.median(v['prefill_count'] for v in it2)} positions, "
              f"{statistics.median(pre_ms):.1f} ms {sorted(round(x, 1) for x in pre_ms)}; TTFT "
              f"{statistics.median(v['ttft_s'] for v in it2)} s; decode {statistics.median(v['decode_tps'] for v in it2):.2f} "
              f"tokens/s; encoders " + ", ".join(f"{k} {statistics.median(v):.0f} ms {sorted(round(x) for x in v)}"
                                                 for k, v in marks.items()))
        print(f"           texts: {sorted({r['text'][:90] for r in rs})}")
else:
    print("  (NPU batch not yet recorded)")
