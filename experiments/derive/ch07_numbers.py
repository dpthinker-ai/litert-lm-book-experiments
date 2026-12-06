# -*- coding: utf-8 -*-
"""Print every number chapter 7 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch07_numbers.py
Sources: the model anatomy (e2b-anatomy.json: KV shapes, heads, windows, per-step weight bytes); the attention
operators of one local and one global layer (e2b-attention-ops.json, e2b_attention_ops.py); the Mac memory batch
(mac-e2b-kv-memory-v0.17.0/memory.json, ch7_kv_memory.py); the phone width and context batch
(android-e2b-ch7-width-v0.17.0/summary.json, android_ch7_width.py) and the aborted first attempt
(android-e2b-ch7-width-aborted-v0.17.0/manifest.json); for comparison, the Mac width sweep (mac-e2b-steady-v0.17.0),
the phone context sweep of chapter 2 and the GPU sampler creation time of chapter 6 (android-e2b-ch3-steps-v0.17.0).
"""
import json

import sources

D = sources.DATA
A = sources.anatomy()
KIB, MIB = 1024, 1024 ** 2
MEM = json.loads((D / "mac-e2b-kv-memory-v0.17.0/memory.json").read_text())
PHONE = D / "android-e2b-ch7-width-v0.17.0/summary.json"
ABORTED = json.loads((D / "android-e2b-ch7-width-aborted-v0.17.0/manifest.json").read_text())

rows = [r for r in A["attention"]["decode"] if r["cache"].startswith("kv_cache_k_")]
layers = {r["layer"]: r for r in rows}
q_heads, kv_heads = rows[0]["query"][2], rows[0]["cache_shape"][1]
width = {l: r["cache_shape"][3] for l, r in layers.items()}
groups = {r["cache"]: r["cache_shape"][3] for r in rows}
glob = [l for l, w in width.items() if w == 512]
local = [l for l, w in width.items() if w == 256]
win = next(r["sliced"][-1][2] for r in rows if r["sliced"])
weights = A["signatures"]["decode"]["constant_bytes"]

print("== 7.1 sizes")
print(f"  {len(layers)} layers ({len(glob)} global {sorted(glob)}, {len(local)} local, window {win}); {q_heads} query heads, "
      f"{kv_heads} KV head; {len(groups)} cache groups")
per_pos = 2 * kv_heads * sum(groups.values())
for label, b in (("35 layers, 8 KV heads, FP16", 2 * q_heads * sum(width.values()) * 2),
                 ("35 layers, 1 KV head, FP16", 2 * kv_heads * sum(width.values()) * 2),
                 ("35 layers, 1 KV head, INT8", 2 * kv_heads * sum(width.values())),
                 ("15 groups (E2B)", per_pos)):
    print(f"  {label}: {b} B = {b / KIB:g} KiB per position; x4096 = {b * 4096 / MIB:g} MiB; x32000 = {b * 32000 / MIB:g} MiB")
lg = [c for c, w in groups.items() if w == 256]
gg = [c for c, w in groups.items() if w == 512]
for W in (4096, 32000):
    windowed = 2 * kv_heads * (sum(groups[c] for c in lg) * win + sum(groups[c] for c in gg) * W)
    print(f"  local groups keep {win} positions: W={W}: {windowed / MIB:g} MiB instead of {per_pos * W / MIB:g} MiB")

print("== 7.2 KV bytes read per decode step (INT8 caches only)")
cpu_fixed = len(local) * win * 2 * 256          # local layers read a 512-position window of K and V
cpu_per_w = len(glob) * 2 * 512                 # global layers read the whole width
gpu_lo, gpu_hi = per_pos, 2 * sum(width.values())
print(f"  weights per step {weights / 1e6:.0f} MB")
for x in (4096, 32000):
    c = cpu_fixed + cpu_per_w * x
    print(f"  CPU at width {x}: {cpu_fixed / MIB:g} MiB + {cpu_per_w * x / MIB:g} MiB = {c / MIB:.2f} MiB ({c / weights:.1%} of weights)")
    print(f"  GPU at {x} written positions: {gpu_lo * x / MIB:g} to {gpu_hi * x / MIB:g} MiB "
          f"({gpu_lo * x / weights:.1%} to {gpu_hi * x / weights:.1%})")
deq = len(glob) * 2 * 512 * (1 + 4 + 4)          # INT8 read, FP32 write, FP32 read per position
print(f"  CPU dequantisation traffic per reserved position, global layers: {deq / KIB:g} KiB "
      f"(INT8 alone {cpu_per_w / KIB:g} KiB)")

print("== 7.3 Mac memory (footprint), one process per width")
for w in MEM["width"]:
    f = {k: w[k]["total"] / MIB for k in ("engine", "after_prefill", "after_decode")}
    g = w["after_decode"]["dirty_by_category"].get("Owned physical footprint (unmapped) (graphics)", 0) / MIB
    print(f"  {w['backend']} W={w['width']:5d}: engine {f['engine']:.0f}, after prefill {f['after_prefill']:.0f}, "
          f"after decode {f['after_decode']:.0f} MiB; KV {per_pos * w['width'] / MIB:g} MiB; graphics {g:.0f} MiB")
for a in MEM["alloc"]:
    big = [(s, c) for s, c in a["convert_allocations"] if s > 3 * MIB]
    print(f"  W={a['width']}: XNNPACK convert allocations over 3 MiB: {[(round(s / MIB, 2), c) for s, c in big]}; "
          f"4*W^2 = {4 * a['width'] ** 2 / MIB:.2f} MiB")
gw = {w["width"]: w["after_prefill"]["dirty_by_category"].get("Owned physical footprint (unmapped) (graphics)", 0)
      for w in MEM["width"] if w["backend"] == "gpu"}
print(f"  GPU graphics memory after prefill per position, 1024 -> 16384: {(gw[16384] - gw[1024]) / (16384 - 1024) / KIB:.1f} KiB; "
      f"8192 -> 32000: {(gw[32000] - gw[8192]) / (32000 - 8192) / KIB:.1f} KiB")
gd = {w["width"]: w["after_decode"]["total"] for w in MEM["width"] if w["backend"] == "gpu"}
cd = {w["width"]: w["after_decode"]["total"] for w in MEM["width"] if w["backend"] == "cpu"}
avg = (gd[32000] - gd[1024]) / (32000 - 1024)
print(f"  after decode, 1024 -> 32000: GPU {gd[1024] / 2**30:.2f} -> {gd[32000] / 2**30:.2f} GiB, {avg / KIB:.1f} KiB per position "
      f"= {avg / per_pos:.1f} x KV; CPU {cd[1024] / 2**30:.2f} -> {cd[32000] / 2**30:.1f} GiB; "
      f"GPU decode minus prefill at 32000: {(gd[32000] - [w for w in MEM['width'] if w['backend'] == 'gpu' and w['width'] == 32000][0]['after_prefill']['total']) / 2**30:.2f} GiB")

print("== 7.5 clone on the Mac CPU")
for c in MEM["clone"]:
    prev = None
    for s in c["steps"]:
        v = s["total"] / MIB
        print(f"  W={c['width']} {s['step']:52s} {v:7.0f} MiB {'' if prev is None else f'{v - prev:+.0f}'}")
        prev = v
    print(f"  one KV at W={c['width']}: {per_pos * c['width'] / MIB:g} MiB")

print("== phone: aborted first attempt (warmup round only)")
for r in ABORTED["runs"]:
    its = r["iterations"]
    print(f"  {r['name']}: " + (f"it2 decode {its[1]['decode_tps']} prefill {its[1]['prefill_tps']}, " if len(its) == 2 else "")
          + f"peak {r['peak_footprint_mib']} errors {r['errors']} wall {r['wall_s']} s")


OPS = json.loads((D / "e2b-attention-ops.json").read_text())
ITEM = {"FLOAT32": 4, "INT32": 4, "INT8": 1, "BOOL": 1}
PLACEHOLDER = 32003


def w_bytes(ops):
    """Bytes per reserved position that a list of operators moves, reading each input and writing each output once.
    Only tensors whose shape contains the placeholder width count; a SLICE reads just the part it cuts out."""
    total = 0
    for o in ops:
        if o["op"] == "SLICE":
            continue
        for t in o["inputs"] + o["outputs"]:
            if PLACEHOLDER in t["shape"]:
                n = 1
                for d in t["shape"]:
                    n *= d
                total += n // PLACEHOLDER * ITEM[t["type"]]
    return total


print("== 7.3 bytes per reserved position per step, from e2b-attention-ops.json")
dec = OPS["signatures"]["decode"]
parts = {}
for kind, layer in (("local", "0"), ("global", "4")):
    e = dec[layer]
    parts[kind] = {"composites": w_bytes(e["qk"]["decomposition"]) + w_bytes(e["sv"]["decomposition"]),
                   "between": w_bytes(e["between"])}
    print(f"  {kind} layer {layer}: CPU decomposition of both composites {parts[kind]['composites']} B; "
          f"mask and softmax {parts[kind]['between']} B ({[o['op'] for o in e['between']]})")
cpu_deq = len(glob) * parts["global"]["composites"]
cpu_fill = len(local) * parts["local"]["composites"]
mask = len(local) * parts["local"]["between"] + len(glob) * parts["global"]["between"]
cpu_w = cpu_deq + cpu_fill + mask
print(f"  CPU: global dequantisation and matmul {cpu_deq / KIB:.1f} KiB + local fill {cpu_fill / KIB:.2f} KiB "
      f"+ mask and softmax in 35 layers {mask / KIB:.2f} KiB = {cpu_w / KIB:.1f} KiB per position")
print(f"  GPU (composites stop at the written end): mask and softmax {mask / KIB:.2f} KiB per position")
# XNNPACK (8388bd7, the version the v0.17.0 build uses) rewrites dequantize(qint8)->batch_matmul into a
# qint8->qcint8 convert (a byte copy, src/operators/unary-elementwise-nc.c:933-941) feeding the matmul, which then
# reads INT8 (src/subgraph.c:4248-4358, called unconditionally at 4693). Per reserved position and global layer:
# K and V are read as INT8, copied once (INT8 write), and read again by the matmul.
cpu_conv = len(glob) * 2 * 512 * (1 + 1 + 1)
cpu_x = cpu_conv + cpu_fill + mask
print(f"  CPU as XNNPACK runs it: global convert and matmul {cpu_conv / KIB:.1f} KiB + local fill {cpu_fill / KIB:.2f} KiB "
      f"+ mask and softmax {mask / KIB:.2f} KiB = {cpu_x / KIB:.1f} KiB per position (graph decomposition: {cpu_w / KIB:.1f} KiB)")
pre = OPS["signatures"]["prefill_128"]
pre_layers = len({r["layer"] for r in A["attention"]["prefill_128"]})
pre_mask = w_bytes(pre["0"]["between"])
print(f"  prefill_128: {pre_layers} attention layers; mask and softmax of layer 0 {pre_mask} B per position "
      f"({[o['outputs'][0]['shape'] for o in pre['0']['between'] if o['op'] == 'SOFTMAX']})")


def fit(xs, ys):
    """Least-squares line y = a + b x."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def slope_report(label, widths, ms, predicted):
    """Fit ms per step against the width; convert the slope to bytes at the weight read rate of the narrowest width."""
    a, b = fit(widths, ms)
    rate = weights / (ms[0] / 1000)
    worst = max(abs(a + b * w - m) / m for w, m in zip(widths, ms))
    print(f"  {label}: step {' '.join(f'{m:.1f}' for m in ms)} ms at {widths}; fit {a:.2f} ms + {b * 1000:.3f} ms "
          f"per 1000 positions (max residual {worst:.1%}); weight read rate at {widths[0]}: {rate / 1e9:.1f} GB/s; "
          f"slope equals {b / 1000 * rate / KIB:.1f} KiB per position; predicted {predicted / KIB:.1f} KiB "
          f"-> {predicted * 1000 / rate * 1000:.2f} ms per 1000; INT8 KV alone {cpu_per_w / KIB:g} KiB "
          f"-> {cpu_per_w * 1000 / rate * 1000:.2f} ms per 1000")
    return b


if PHONE.exists():
    print("== phone width and context batch (second request, medians of 3)")
    rows = json.loads(PHONE.read_text())
    man = json.loads((PHONE.parent / "manifest.json").read_text())
    for r in rows:
        print(f"  {r['group']:7s} {r['backend']} W={r['capacity']:5d} p={r['prefill']:5d} valid {r['valid_runs']} "
              f"decode {r['it2_decode_tps_median']} prefill {r['it2_prefill_tps_median']} peak {r['peak_footprint_mib_median']} MiB "
              f"| decode runs {r.get('it2_decode_tps_runs')}")
    get = lambda be, w: next((r for r in rows if r["group"] == "width" and r["backend"] == be and r["capacity"] == w), None)
    print("  table 7-2 | W | KV | CPU decode | CPU ms | CPU prefill | CPU peak GiB | GPU decode | GPU prefill |")
    for w in sorted({r["capacity"] for r in rows if r["group"] == "width"}):
        c, g = get("cpu", w), get("gpu", w)
        cell = lambda r, k, f="{:.2f}": "—" if r is None or r[k] is None else f.format(r[k])
        cms = "—" if c is None else f"{1000 / c['it2_decode_tps_median']:.1f}"
        peak = "—" if c is None else f"{c['peak_footprint_mib_median'] / 1024:.2f}"
        print(f"   | {w} | {per_pos * w / MIB:g} MiB | {cell(c, 'it2_decode_tps_median')} | {cms} | "
              f"{cell(c, 'it2_prefill_tps_median')} | {peak} | {cell(g, 'it2_decode_tps_median')} | {cell(g, 'it2_prefill_tps_median')} |")
    for be in ("cpu", "gpu"):
        ws = sorted(r["capacity"] for r in rows if r["group"] == "width" and r["backend"] == be)
        lo, hi = get(be, ws[0]), get(be, ws[-1])
        print(f"  {be} {ws[0]} -> {ws[-1]}: decode {lo['it2_decode_tps_median']} -> {hi['it2_decode_tps_median']} "
              f"({hi['it2_decode_tps_median'] / lo['it2_decode_tps_median'] - 1:+.1%}); prefill {lo['it2_prefill_tps_median']} -> "
              f"{hi['it2_prefill_tps_median']} ({hi['it2_prefill_tps_median'] / lo['it2_prefill_tps_median'] - 1:+.1%})")
    cpu = sorted((r["capacity"], 1000 / r["it2_decode_tps_median"]) for r in rows
                 if r["group"] == "width" and r["backend"] == "cpu")
    slope_report("phone CPU decode", [w for w, _ in cpu], [m for _, m in cpu], cpu_w)
    slope_report("phone CPU decode (XNNPACK path)", [w for w, _ in cpu], [m for _, m in cpu], cpu_x)
    gpu = sorted((r["capacity"], 1000 / r["it2_decode_tps_median"]) for r in rows
                 if r["group"] == "width" and r["backend"] == "gpu")
    slope_report("phone GPU decode", [w for w, _ in gpu], [m for _, m in gpu], mask)
    peaks = sorted((r["capacity"], r["peak_footprint_mib_median"]) for r in rows
                   if r["group"] == "width" and r["backend"] == "cpu")
    w0, p0 = peaks[0]
    for w, pk in peaks[1:]:
        sq = 36 * (w * w - w0 * w0) / MIB
        kv = per_pos * (w - w0) / MIB
        print(f"  phone CPU peak {w0}->{w}: +{pk - p0:.0f} MiB ({(pk - p0) / 1024:.2f} GiB); 36*(W^2 - W0^2) = {sq:.0f} MiB; "
              f"KV difference {kv:g} MiB; sum {sq + kv:.0f} MiB; ratio {(pk - p0) / (sq + kv):.3f}")

    print("  GPU long context (width 32000):")
    ph = sources.phone_steady()
    r1, r2 = ph[("gpu", 256)]["decode_tps"], ph[("gpu", 3072)]["decode_tps"]
    k = (1000 / r2 - 1000 / r1) / (3072 - 256)                 # ms per written position, chapter 2
    eq = weights * (r1 / r2 - 1) / (3072 - 256)                 # the same slope as bytes at the chapter 2 rate
    upper = 2 * sum(width.values())                             # 35 layers each read the group they use
    k_hi = k * upper / eq
    print(f"    chapter 2 (W 4096): {r1} -> {r2} tokens/s from 256 to 3072: {k * 1000:.3f} ms per 1000 written positions "
          f"= {eq / KIB:.1f} KiB; upper bound {upper / KIB:g} KiB -> {k_hi * 1000:.3f} ms per 1000")
    steps = json.loads((D / "android-e2b-ch3-steps-v0.17.0/summary.json").read_text())["gpu-gpusampler-max1"]
    sampler_s = (steps["first_request_decode_call_ms"] - steps["later_requests_decode_call_ms"]) / 1000   # chapter 6
    ctx = sorted((r["prefill"], r) for r in rows if r["group"] == "context")
    n0, r0 = ctx[0]
    t0 = 1000 / r0["it2_decode_tps_median"]
    print(f"    first request: GPU sampler creation {sampler_s:.3f} s is inside the first decode (chapter 6)")
    for n, r in ctx:
        pred = 1000 / (t0 + k * (n - n0))
        pred_hi = 1000 / (t0 + k_hi * (n - n0))
        d1 = r["it1_decode_tps_median"]
        d1c = r["decode"] / (r["decode"] / d1 - sampler_s)
        busy = r["it1_ttft_s_median"] + r["decode"] / d1 + r["it2_ttft_s_median"]
        runs = [x for x in man["runs"] if x["name"].endswith(f"-context-gpu-w32000-p{n}") and not x["warmup"]]
        print(f"    n={n:5d}: it2 decode {r['it2_decode_tps_median']} (runs {r['it2_decode_tps_runs']}); predicted {pred:.1f} "
              f"(upper-bound bytes {pred_hi:.1f}); it2 vs predicted {r['it2_decode_tps_median'] / pred - 1:+.1%}; "
              f"it1 {d1} -> {d1c:.1f} without the sampler creation ({d1c / pred - 1:+.1%}); "
              f"GPU busy before it2 decode about {busy:.0f} s, before it1 decode {r['it1_ttft_s_median']:.0f} s")
        print(f"           TTFT it1 {r['it1_ttft_s_median']} it2 {r['it2_ttft_s_median']} s; prefill it1 {r['it1_prefill_tps_median']} "
              f"it2 {r['it2_prefill_tps_median']}; thermal after {[x['after'].get('thermal_status') for x in runs]}; battery "
              f"{[(x['before'].get('battery_temp_c'), x['after'].get('battery_temp_c')) for x in runs]}; wall {[x['wall_s'] for x in runs]}")
STEADY = D / "mac-e2b-steady-v0.17.0/summary.json"
if STEADY.exists():
    mac = sources.mac_steady()
    cap = sorted((k[3], 1000 / v["decode_tps"]) for k, v in mac.items()
                 if k[1] == "cpu" and k[2] == 256 and k[0] in ("capacity_sweep", "baseline") and v["decode_tps"])
    print("== Mac CPU width sweep (steady, AC power):", [(w, round(1000 / m, 2)) for w, m in cap])
    slope_report("Mac CPU decode", [w for w, _ in cap], [m for _, m in cap], cpu_w)
    slope_report("Mac CPU decode (XNNPACK path)", [w for w, _ in cap], [m for _, m in cap], cpu_x)
    b = fit([w for w, _ in cap], [m for _, m in cap])[1]
    print(f"  Mac CPU: {cpu_w / KIB:.1f} KiB per position at the fitted slope means {cpu_w / (b / 1000) / 1e9:.0f} GB/s; "
          f"weight read rate at 1024 {weights / (cap[0][1] / 1000) / 1e9:.1f} GB/s")

GF = sources.DATA.parent / "2026-09-29/android-e2b-ch7-gpufreq-v0.17.0"
if (GF / "summary.json").exists():
    import re
    import statistics
    import sys
    sys.path.insert(0, str(sources.REPO / "experiments"))
    import pftrace_min
    print("== 7.2 re-test with the GPU frequency (android_ch7_gpufreq.py; perfetto power/gpu_frequency)")
    gman = json.loads((GF / "manifest.json").read_text())
    gsum = json.loads((GF / "summary.json").read_text())
    steps = json.loads((D / "android-e2b-ch3-steps-v0.17.0/summary.json").read_text())["gpu-gpusampler-max1"]
    sampler_s = (steps["first_request_decode_call_ms"] - steps["later_requests_decode_call_ms"]) / 1000
    ph = sources.phone_steady()
    r1, r2 = ph[("gpu", 256)]["decode_tps"], ph[("gpu", 3072)]["decode_tps"]
    k = (1000 / r2 - 1000 / r1) / (3072 - 256)
    ctx = [r for r in gsum if r["group"] == "context"]
    base = next(r for r in ctx if r["prefill"] == 1024)
    t0 = 1000 / base["it2_decode_tps_median"]
    print(f"  extrapolation from the 1024 it2 median {base['it2_decode_tps_median']} at {k * 1000:.3f} ms per 1000 positions; "
          f"sampler creation {sampler_s:.3f} s removed from the first request")
    for r in gsum:
        n = r["prefill"]
        pred = 1000 / (t0 + k * (n - 1024))
        cells = []
        for i in range(r["iterations"]):
            d = r[f"it{i + 1}_decode_tps_median"]
            dc = 128 / (128 / d - sampler_s) if i == 0 else d
            cells.append(f"it{i + 1} {d} ({dc:.1f}) busy {r[f'it{i + 1}_busy_before_decode_s_median']:.0f} s "
                         f"decode freq {r[f'it{i + 1}_decode_freq_mhz_median']} [{r[f'it{i + 1}_decode_freq_mhz_runs']}] "
                         f"vs extrapolation {dc / pred - 1:+.1%}")
        print(f"  {r['group']} n={n} valid {r['valid_runs']} extrapolated {pred:.1f}:")
        for c in cells:
            print("     ", c)
    request = re.compile(r"\d\d:\d\d:(\d+\.\d+)\s+\d+ litert_lm_lib\.cc:\d+\] Running single-turn conversation")
    drops, pairs = [], []
    for run in gman["runs"]:
        if run["warmup"] or run["errors"]:
            continue
        log = (GF / "raw" / f"{run['name']}.log").read_text(errors="replace")
        trace = pftrace_min.read(GF / "raw" / f"{run['name']}.pftrace")
        start = float(request.findall(log)[0])
        first_low = next((pftrace_min.to_wall(trace, t) - start for t, khz in trace["gpu_freq"]
                          if khz <= 734_000 and pftrace_min.to_wall(trace, t) > start), None)
        freqs = sorted({khz // 1000 for _, khz in trace["gpu_freq"]})
        drops.append((run["name"], None if first_low is None else round(first_low, 1), freqs))
        for req in run["gpu"]["requests"]:
            if req["decode_freq"]:
                pairs.append((req["busy_before_decode_s"], req["decode_freq"]["mean_mhz"]))
    for name, t, freqs in drops:
        print(f"    {name}: GPU first at 734 MHz {t} s after the first request started; levels seen {freqs}")
    hi = [b for b, f in pairs if f >= 1099]
    lo = [b for b, f in pairs if f <= 735]
    print(f"  decode at 1100 MHz: busy before decode up to {max(hi):.1f} s ({len(hi)} requests); "
          f"at 734 MHz: from {min(lo):.1f} s ({len(lo)} requests); mixed: {sorted(round(b, 1) for b, f in pairs if 735 < f < 1099)}")
    ts = [t for _, t, _ in drops if t is not None]
    print(f"  first 734 MHz: median {statistics.median(ts):.1f} s, range {min(ts):.1f} to {max(ts):.1f} s ({len(ts)} measured runs with a drop)")
    sus = next(r for r in gsum if r["group"] == "sustained")
    hi_d = [sus[f"it{i}_decode_tps_median"] for i in range(1, 7) if sus[f"it{i}_decode_freq_mhz_median"] >= 1099 and i > 1]
    lo_d = [sus[f"it{i}_decode_tps_median"] for i in range(1, 7) if sus[f"it{i}_decode_freq_mhz_median"] <= 735]
    if hi_d and lo_d:
        print(f"  sustained n=8192: decode at 1100 MHz (later requests) {hi_d}, at 734 MHz {lo_d}: "
              f"{statistics.median(lo_d) / statistics.median(hi_d) - 1:+.1%} for a {734 / 1100 - 1:+.1%} frequency change")

# --- NPU (SM8750 package): KV shapes from the QNN context-binary record, the cache-update step from the
# executor's own per-stage timing (same batch as chapter 6: second request on one engine, 1024 tokens, decode 128).
print("\n== NPU package")
BIN = json.loads((D / "e2b-npu-context-binary-info.json").read_text())
CTX = json.loads((D / "e2b-npu-context-summary.json").read_text())
STAGES = json.loads((D / "e2b-npu-stages-iter-summary.json").read_text())
dec = next(g["info"] for g in BIN["info"]["graphs"] if g["info"]["graphName"] == "qnn_partition_0")
kv = [t["info"] for t in dec["graphInputs"] if "_kv_cache_" in t["info"]["name"]]
lengths = {max(t["dimensions"][-2:]) for t in kv}
types = {t["dataType"] for t in kv}
per_pos = sum(min(t["dimensions"][-2:]) for t in kv)  # one byte per element (8-bit)
npu_len = max(lengths)
npu_const = next(g for g in CTX["graphs"].values() if g["signature"] == "decode")["constants_read_per_call"]
print(f"  KV inputs of the decode graph: {len(kv)} tensors ({len(kv) // 2} groups), lengths {sorted(lengths)}, types {sorted(types)}")
print(f"  bytes per position {per_pos} B = {per_pos / KIB:.0f} KiB; whole cache {per_pos * npu_len / MIB:.0f} MiB "
      f"= {per_pos * npu_len / npu_const:.1%} of the {npu_const / 1e6:.0f} MB of constants a decode step reads")
slices = [t["info"] for t in dec["graphOutputs"] if len(t["info"]["dimensions"]) == 4]
print(f"  decode graph outputs {len(slices)} K/V slices of one position each, e.g. {slices[0]['dimensions']}")
st = STAGES["conditions"]["p1024-request2"]
print(f"  cache update: {st['decode_ms_per_token cache update inference']:.3f} ms per decode step, "
      f"{st['prefill_ms_per_call cache update inference']:.3f} ms per prefill_128 call "
      f"(decode step total {st['decode_ms_per_token total']:.2f} ms)")
AUX = json.loads((sources.REPO / "experiments/data/2026-09-30/e2b-npu-aux-ops.json").read_text())
for sec in AUX["sections"]:
    for sig in sec["signatures"]:
        where = "NPU (precompiled dispatch)" if sig["ops"] == {"CUSTOM:DISPATCH_OP": 1} else "ordinary TFLite operators"
        print(f"  {sec['model_type']}/{sig['signature']}: {sig['ops']} -> {where}")
cu = next(s for sec in AUX["sections"] for s in sec["signatures"] if s["signature"] == "decode_cache_update")
print(f"  decode_cache_update: {len(cu['inputs'])} inputs (caches, slices, input_pos), {len(cu['outputs'])} outputs (the caches)")
