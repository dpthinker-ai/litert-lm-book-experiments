# -*- coding: utf-8 -*-
"""Print every number chapter 8 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch08_numbers.py
Sources: the model anatomy (e2b-anatomy.json); how the file quantizes weights and activations
(2026-09-29/e2b-quant.json, e2b_quant.py); the group-size demonstration (2026-09-29/ch8-group-error.json,
ch8_group_error.py); the measured decode throughput of table 5-1 (phone: second request, medians of 3;
Mac: mac-e2b-steady-v0.17.0); the XNNPACK weight cache listing of chapter 3 (android-e2b-ch3-v0.17.0);
the phone CPU peak memory of table 7-3 (android-e2b-ch7-width-v0.17.0).
"""
import collections
import json
import re

import sources

D, D29 = sources.DATA, sources.DATA.parent / "2026-09-29"
A = sources.anatomy()
Q = json.loads((D29 / "e2b-quant.json").read_text())
G = json.loads((D29 / "ch8-group-error.json").read_text())
MB, GB, MIB, GIB = 1e6, 1e9, 2 ** 20, 2 ** 30
dec = A["signatures"]["decode"]
fcs = Q["decode_fully_connected"]

print("== opening: bytes per decode step")
n_w, n_b = dec["fc_elements"], dec["constant_bytes"]
fp16 = 2 * n_w
print(f"  decode weights {n_w} ({n_w / 1e8:.2f} 亿), stored {n_b / MB:.0f} MB, {dec['fc_bytes'] * 8 / n_w:.2f} bits each; "
      f"FP16 {fp16 / GB:.2f} GB = {fp16 / n_b:.2f} x")
mac, ph = sources.mac_steady(), sources.phone_steady()
for label, tps in (("Mac CPU", mac[("baseline", "cpu", 1024, 4096)]["decode_tps"]),
                   ("Mac GPU", mac[("baseline", "gpu", 1024, 4096)]["decode_tps"]),
                   ("phone CPU", ph[("cpu", 1024)]["decode_tps"]), ("phone GPU", ph[("gpu", 1024)]["decode_tps"]),
                   ("phone NPU", ph[("npu", 1024)]["decode_tps"])):
    rate = tps * n_b
    print(f"  {label}: {tps:.2f} tokens/s -> {rate / GB:.1f} GB/s; FP16 at that rate: {rate / fp16:.1f} tokens/s "
          f"({fp16 / rate * 1000:.0f} ms per step)")

print("== 8.1 weights: one scale per output row")
axes = collections.Counter((f["weight"]["type"], f["weight"]["quant"]["axis"], f["weight"]["quant"]["count"] == f["weight"]["shape"][0],
                            f["weight"]["quant"]["zero_points_all_zero"], f["weight"]["quant"]["details_type"]) for f in fcs)
print("  (type, axis, one scale per row, zero points 0, blockwise details):", dict(axes))
rowlen = collections.Counter(f["weight"]["shape"][1] for f in fcs)
print("  row lengths (weights sharing one scale):", dict(rowlen))
for t, levels in Q["weight_levels_by_type"].items():
    total = sum(levels.values())
    lv = {int(k): v / total for k, v in levels.items()}
    print(f"  {t}: levels {min(lv)}..{max(lv)}; share at 0 {lv[0]:.3f}; extremes {min(lv)}: {lv[min(lv)]:.4f}, {max(lv)}: {lv[max(lv)]:.4f}")
    if t in ("INT2", "INT4"):
        print("     ", {k: round(v, 4) for k, v in sorted(lv.items())})
ref = G["reference"]
print(f"  demo reference: {ref['tensors']} INT8 tensors, {ref['rows']} rows of {ref['row_length']}, {ref['weights']} weights; "
      f"row max/rms median {ref['row_max_over_rms']['median']:.2f}, p90 {ref['row_max_over_rms']['p90']:.2f}, max {ref['row_max_over_rms']['max']:.2f}")
print(f"  INT4 step with max/rms {ref['row_max_over_rms']['median']:.2f}: {ref['row_max_over_rms']['median'] / 7:.2f} x rms; "
      f"rounding error rms if uniform: {ref['row_max_over_rms']['median'] / 7 / 12 ** 0.5:.3f} x rms")
print("  INT8 step vs INT4 step at the same range: 1/", round(127 / 7, 1))

print("== 8.1 activations: INT8, one scale per tensor")
acts = collections.Counter((f["activation"]["type"], (f["activation"]["quant"] or {}).get("count"),
                            (f["activation"]["quant"] or {}).get("zero_points_all_zero")) for f in fcs)
print("  activation (type, scales, zero points 0):", dict(acts))
combos = collections.Counter((f["activation"]["type"], f["weight"]["type"], f["output"]["type"]) for f in fcs)
print("  FC (activation, weight, output):", dict(combos))
scaled = [(f["activation"]["quant"]["scale_max"], f["layer"], f["role"]) for f in fcs if f["activation"]["quant"]]
lo, hi = min(scaled), max(scaled)
print(f"  activation scales {lo[0]:.5f} (layer {lo[1]} {lo[2]}) to {hi[0]:.2f} (layer {hi[1]} {hi[2]}); "
      f"representable max {127 * lo[0]:.3f} to {127 * hi[0]:.0f}; ratio {hi[0] / lo[0]:.0f}")
down = sorted((f["layer"], f["activation"]["quant"]["scale_max"]) for f in fcs if f["role"] == "down")
print("  down-projection input scales by layer:", [(l, round(s, 4)) for l, s in down])

print("== 8.2 mixed precision (decode FC weights and lookup tables)")
groups = collections.OrderedDict()
def put(key, weights, nbytes):
    g = groups.setdefault(key, [0, 0, 0])
    g[0] += 1; g[1] += weights; g[2] += nbytes
for f in fcs:
    role, layer, t = f["role"], f["layer"], f["weight"]["type"]
    n = f["weight"]["shape"][0] * f["weight"]["shape"][1]
    if role in ("q", "k", "v", "o"):
        key = ("attention q/k/v/o", t)
    elif role in ("gate", "up", "down"):
        key = (f"FFN layers {'0-14' if layer < 15 else '15-34'}", t)
    elif role in ("ple_gate", "ple_proj", "ple_model_proj"):
        key = ("per-layer embedding projections", t)
    elif role == "logits":
        key = ("output projection (logits)", t)
    else:
        key = (role, t)
    put(key, n, f["weight"]["bytes"])
total_b = sum(g[2] for g in groups.values())
for (name, t), (count, weights, nbytes) in groups.items():
    print(f"  {name:34s} {t}: {count:3d} matrices, {weights / 1e6:8.1f} M weights, {nbytes / MB:7.1f} MB, "
          f"{nbytes / total_b:.1%} of decode FC bytes")
print(f"  decode FC bytes {total_b / MB:.1f} MB (anatomy fc_bytes {dec['fc_bytes'] / MB:.1f})")
for name, e in Q["embedding_tables"].items():
    kinds = {(t["type"], tuple(t["shape"]), t["quant"]["count"] == t["shape"][0], t["quant"]["zero_points_all_zero"]) for t in e["tables"]}
    n = sum(t["shape"][0] * t["shape"][1] for t in e["tables"])
    lv = e["levels"]; tot = sum(lv.values())
    print(f"  tables {name}: {e['count']} x {kinds} (type, shape, one scale per row, zero points 0); {n / 1e6:.0f} M values; "
          f"share at 0 {lv['0'] / tot:.3f}")
print("  tied logits and embedder:", A["tied_logits_and_embedder"]["identical"])
print("  group-size demonstration (relative error, share rounded to 0, bits per weight with FP16 scales):")
for r in G["results"]:
    print(f"    {r['format']} {str(r['group']):>4s}: {r['relative_error']:.3f}  {r['zero_share']:.3f}  {r['bits_per_weight_with_fp16_scales']:.3f}")
row4 = next(r for r in G["results"] if r["format"] == "INT4" and r["group"] == "row")
g32 = next(r for r in G["results"] if r["format"] == "INT4" and r["group"] == 32)
print(f"  INT4 row -> 32: error {row4['relative_error']:.3f} -> {g32['relative_error']:.3f} "
      f"({g32['relative_error'] / row4['relative_error']:.2f} x), bits +{g32['bits_per_weight_with_fp16_scales'] - 4:.2f} "
      f"({(g32['bits_per_weight_with_fp16_scales'] - 4) / 4:.1%}); INT2 +{0.5 / 2:.0%}")
extra = sum(f["weight"]["shape"][0] * f["weight"]["shape"][1] for f in fcs) * 0.5 / 8
print(f"  group 32 with FP16 scales for every decode matrix: +{extra / MB:.0f} MB per step ({extra / n_b:.1%})")

print("== 8.4 file vs runtime representation")
man = json.loads((D / "android-e2b-ch3-v0.17.0/manifest.json").read_text())
listing = next(r["cache_listing"] for r in man["runs"] if r.get("backend") == "cpu" and r.get("state") == "P" and r.get("cache_listing"))
size = int(re.search(r"\s(\d+) \S+ \S+ \S+ \S+\.xnnpack_cache", listing).group(1))
print(f"  XNNPACK weight cache {size} B = {size / MB:.1f} MB; decode weights {n_b / MB:.1f} MB; FP32 unpacked would be {4 * n_w / GB:.2f} GB")

print("== 8.5 capacity")
for s in A["sections"]:
    print(f"  section {s['signatures'][:1]} {s['bytes'] / MB:.1f} MB")
emb = A["embedding_tables"]["embedder"][0]
ple = A["embedding_tables"]["per_layer_embedder"]
ple_n = sum(t["shape"][0] * t["shape"][1] for t in ple)
emb_n = emb["shape"][0] * emb["shape"][1]
print(f"  FP16: decode weights {fp16 / GB:.2f} GB, PLE tables {2 * ple_n / GB:.2f} GB, embedder {2 * emb_n / GB:.2f} GB; "
      f"sum {(fp16 + 2 * ple_n + 2 * emb_n) / GB:.2f} GB vs file {A['model']['bytes'] / GB:.2f} GB")
print(f"  stored: PLE tables {sum(t['bytes'] for t in ple) / MB:.0f} MB, embedder {emb['bytes'] / MB:.1f} MB")
rows = json.loads((D / "android-e2b-ch7-width-v0.17.0/summary.json").read_text())
peak = next(r["peak_footprint_mib_median"] for r in rows if r["group"] == "width" and r["backend"] == "cpu" and r["capacity"] == 4096)
print(f"  phone CPU peak at width 4096 (table 7-3): {peak / 1024:.2f} GiB; XNNPACK 36W^2 at 4096: {36 * 4096 ** 2 / GIB:.3f} GiB; "
      f"KV {9 * 4096 / 1024:.0f} MiB; phone MemTotal 15606144 kB = {15606144 / 2 ** 20:.2f} GiB")
