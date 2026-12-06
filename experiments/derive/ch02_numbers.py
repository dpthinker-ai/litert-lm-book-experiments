# -*- coding: utf-8 -*-
"""Print every number chapter 2 quotes, from the model file anatomy and the measurements.

Run from anywhere: python3 experiments/derive/ch02_numbers.py
Phone numbers are the second request on one engine (the rule in section 3.5), with the earlier one-request batch in
brackets where it differs; Mac numbers are the second request on one engine (mac_e2b_steady.py, AC power).
"""
import collections
import sources
A = sources.anatomy()
dec, pre = A["signatures"]["decode"], A["signatures"]["prefill_1024"]
MB = 1e6; MiB = 2**20
print("file bytes", A["model"]["bytes"], "=", round(A["model"]["bytes"] / 1e9, 2), "GB")
for s in A["sections"]: print("  section", s["signatures"][:1], round(s["bytes"] / MB, 1), "MB")
# --- layers
L = collections.defaultdict(dict)
for w in dec["weights"]: L[w["layer"]][w["role"]] = w
def layer_bytes(l): return sum(w["bytes"] for w in L[l].values())
def layer_elems(l): return sum(w["elements"] for w in L[l].values())
print("\n== table 2-1 (layers 0, 4, 15)")
for l in (0, 4, 15, 19):
    print(" layer", l, {r: (w["shape"], w["type"], round(w["bytes"] / MB, 2)) for r, w in L[l].items()}, "total MB", round(layer_bytes(l) / MB, 2), "weights M", round(layer_elems(l) / 1e6, 1))
first = sum(layer_bytes(l) for l in range(15)); last = sum(layer_bytes(l) for l in range(15, 35))
print("layers 0-14 MB", round(first / MB, 1), "layers 15-34 MB", round(last / MB, 1))
print("layers 0-14 weights M", round(sum(layer_elems(l) for l in range(15)) / 1e6, 1), "15-34", round(sum(layer_elems(l) for l in range(15, 35)) / 1e6, 1))
g = L[None]; print("global", {r: (w["shape"], w["type"], w["bytes"]) for r, w in g.items()})
other = dec["constant_bytes"] - dec["fc_bytes"]
print("decode constants", dec["constant_bytes"], "FC", dec["fc_bytes"], "other consts", other)
# --- decode / prefill accounting
for name, s in (("decode", dec), ("prefill", pre)):
    fl = 2 * s["fc_elements"]
    print(f"\n== {name}: matrices {len(s['weights'])} weights {s['fc_elements']} ({s['fc_elements']/1e8:.2f} 亿) bytes {s['constant_bytes']} ({s['constant_bytes']/MB:.1f} MB) FLOP/pos {fl/1e9:.3f} G  avg bits {s['fc_bytes']*8/s['fc_elements']:.2f}")
    for n in (1, 128, 1024):
        print(f"   N={n}: intensity {fl*n/s['constant_bytes']:.1f} FLOP/byte")
print("prefill/decode bytes", round(pre["constant_bytes"] / dec["constant_bytes"], 3), "flops", round(pre["fc_elements"] / dec["fc_elements"], 3))
print("logits share of decode bytes", round(g["logits"]["bytes"] / dec["constant_bytes"], 3), "of weights", round(g["logits"]["elements"] / dec["fc_elements"], 3))
eff = dec["fc_elements"]; print("effective (decode matmul weights incl. logits)", eff, "excl logits", eff - g["logits"]["elements"])
# --- KV
kv = [x for x in dec["io"]["inputs"] if x[0].startswith("kv_cache_k")]
dims = sorted(x[1][3] if x[1][2] > 1000 else x[1][2] for x in kv)
per_tok = 2 * sum(dims)
print("\n== KV groups", len(kv), collections.Counter(dims), "per token bytes", per_tok, "KiB", per_tok / 1024, "4096 pos MiB", per_tok * 4096 / MiB)
nolayers = 2 * (28 * 256 + 7 * 512); print("if every layer stored its own KV: bytes/token", nolayers, "saving", round(1 - per_tok / nolayers, 3))
print("decode per-step KV read: local windows", 28 * 2 * 512 * 256 / MiB, "MiB; global per position", 7 * 2 * 512, "B")
# --- attention FLOPs in one prefill_1024 call on the CPU decomposition
W = 4096; q = 8 * 1024
local = 12 * 4 * q * 1535 * 256; glob = 2 * 4 * q * 512 * W; fc = 1024 * 2 * pre["fc_elements"]
print("\n== prefill_1024 attention GFLOP local", local / 1e9, "global@4096", glob / 1e9, "fc", fc / 1e9, "ratio", round((local + glob) / fc, 3))
for W in (1024, 8192): print("   W", W, "ratio", round((local + 2 * 4 * q * 512 * W) / fc, 3))
# --- lookup tables
emb = A["embedding_tables"]["embedder"][0]; ple = A["embedding_tables"]["per_layer_embedder"]
ple_params = sum(t["shape"][0] * t["shape"][1] for t in ple); ple_bytes = sum(t["bytes"] for t in ple)
row = 1536 * 2 / 8 + len(ple) * 256 * 4 / 8
print("\n== tables embedder", emb, "PLE tables", len(ple), "params", ple_params, "bytes", ple_bytes, "row bytes/token", row)
print("   embedder+PLE params", emb["shape"][0] * emb["shape"][1] + ple_params)
print("   tied", A["tied_logits_and_embedder"]["identical"], A["tied_logits_and_embedder"]["logits_weight_sha256"][:16])
# --- measured yardsticks (same rows as table 5-1: 1024 tokens, width 4096)
mac = sources.mac_steady()
ph = {k: {"decode_tps_median": v["decode_tps"], "prefill_tps_median": v["prefill_tps"]} for k, v in sources.phone_steady().items()}
ph_old = {k: {"decode_tps_median": v["decode_tps"], "prefill_tps_median": v["prefill_tps"]} for k, v in sources.phone_single().items()}
Dw = dec["constant_bytes"]; Dw_npu = 1_171_722_368  # SM8750 NPU package decode main-backbone constants
Fd = 2 * dec["fc_elements"]; Fp = 2 * pre["fc_elements"]
rows = [("Mac CPU", float(mac[("baseline", "cpu", 1024, 4096)]["decode_tps"]), float(mac[("baseline", "cpu", 1024, 4096)]["prefill_tps"]), Dw),
        ("Mac GPU", float(mac[("baseline", "gpu", 1024, 4096)]["decode_tps"]), float(mac[("baseline", "gpu", 1024, 4096)]["prefill_tps"]), Dw),
        ("SM CPU", float(ph[("cpu", 1024)]["decode_tps_median"]), float(ph[("cpu", 1024)]["prefill_tps_median"]), Dw),
        ("SM GPU", float(ph[("gpu", 1024)]["decode_tps_median"]), float(ph[("gpu", 1024)]["prefill_tps_median"]), Dw)]
print("\n== yardsticks (1024 tokens, W 4096)")
rows += [("SM CPU [earlier]", float(ph_old[("cpu", 1024)]["decode_tps_median"]), float(ph_old[("cpu", 1024)]["prefill_tps_median"]), Dw),
         ("SM GPU [earlier]", float(ph_old[("gpu", 1024)]["decode_tps_median"]), float(ph_old[("gpu", 1024)]["prefill_tps_median"]), Dw),
         ("SM NPU", float(ph[("npu", 1024)]["decode_tps_median"]), float(ph[("npu", 1024)]["prefill_tps_median"]), Dw_npu),
         ("SM NPU [earlier]", float(ph_old[("npu", 1024)]["decode_tps_median"]), float(ph_old[("npu", 1024)]["prefill_tps_median"]), Dw_npu)]
for n, d, p, dw in rows:
    bw = d * dw; fl = p * Fp; i_dec = Fd / dw
    print(f"  {n}: decode {d:.2f} -> {bw/1e9:.1f} GB/s ; prefill {p:.2f} -> {fl/1e12:.2f} ({fl/1e12:.3f}) TFLOP/s ; "
          f"ridge {fl/bw:.0f} ({fl/bw:.1f}) FLOP/byte ; decode I={i_dec:.1f} ({i_dec:.2f}) -> {i_dec*bw/1e9:.0f} GFLOP/s")
print("  Mac GPU vs 307 GB/s:", round(rows[1][1] * Dw / 307e9, 3))
g256 = float(ph[("gpu", 256)]["prefill_tps_median"])
print(f"  SM GPU prefill_128 point: {g256:.2f} tokens/s x {Fp / 1e9:.4f} GFLOP = {g256 * Fp / 1e9:.0f} GFLOP/s,",
      f"{(1 - g256 * Fp / (float(ph[('gpu', 1024)]['prefill_tps_median']) * Fp)) * 100:.1f}% below the prefill_1024 ceiling")
# --- context / width sensitivity
print("\n== decode vs context (W 4096): Mac CPU", [round(float(mac[("baseline", "cpu", n, 4096)]["decode_tps"]), 2) for n in (256, 1024, 3072)])
for be in ("cpu", "gpu", "npu"):
    print(f"   SM8750 {be}", [ph[(be, n)]["decode_tps_median"] for n in (256, 1024, 3072)], "[earlier", [ph_old[(be, n)]["decode_tps_median"] for n in (256, 1024, 3072)], "]")
wd = {4096: float(mac[("baseline", "cpu", 256, 4096)]["decode_tps"])}
for w in (1024, 2048, 8192): wd[w] = float(mac[("capacity_sweep", "cpu", 256, w)]["decode_tps"])
print("   Mac CPU decode vs width (256 ctx)", {w: round(v, 2) for w, v in sorted(wd.items())})
t = {w: 1000 / v for w, v in wd.items()}
print("   per-token ms", {w: round(v, 2) for w, v in sorted(t.items())}, "slope us/position", round((t[8192] - t[1024]) / 7168 * 1000, 3), "time +", round(t[8192] / t[1024] - 1, 3))
pw = {4096: float(mac[("baseline", "cpu", 256, 4096)]["prefill_tps"])}
for w in (1024, 2048, 8192): pw[w] = float(mac[("capacity_sweep", "cpu", 256, w)]["prefill_tps"])
print("   Mac CPU prefill vs width", {w: round(v, 2) for w, v in sorted(pw.items())})
for n, a, b in (("Mac GPU", float(mac[("baseline", "gpu", 256, 4096)]["decode_tps"]), float(mac[("baseline", "gpu", 3072, 4096)]["decode_tps"])),
                ("SM GPU", float(ph[("gpu", 256)]["decode_tps_median"]), float(ph[("gpu", 3072)]["decode_tps_median"]))):
    d_eq = Dw * (a / b - 1) / (3072 - 256)
    print(f"   {n} decode 256->3072: {a:.2f} -> {b:.2f} ({b/a-1:+.3f}); equivalent bytes per context token {d_eq:.0f} B = {d_eq/1024:.1f} KiB; global KV per position {7*1024} B")

# --- table 2-3: parameter and byte ledger of the generic package
print("\n== table 2-3 (generic package ledger; MB = 1e6 bytes)")
sec = {tuple(x["signatures"]): x["bytes"] for x in A["sections"]}
def sec_bytes(*names): return sum(b for sig, b in sec.items() if any(nm in sig for nm in names))
def types(layers): return dict(collections.Counter(w["type"] for l in layers for w in L[l].values()))
emb_params = emb["shape"][0] * emb["shape"][1]
ledger = [
    ("token embedding", emb_params, emb["type"], emb["bytes"], f"{1536 * 2 // 8} B"),
    (f"per-layer embedding ({len(ple)} tables)", ple_params, ple[0]["type"], ple_bytes, f"{len(ple) * 256 * 4 // 8} B"),
    ("per-layer input projection", g["ple_model_proj"]["elements"], g["ple_model_proj"]["type"], g["ple_model_proj"]["bytes"], None),
    (f"layers 0-14 matrices {types(range(15))}", sum(layer_elems(l) for l in range(15)), "", first, None),
    (f"layers 15-34 matrices {types(range(15, 35))}", sum(layer_elems(l) for l in range(15, 35)), "", last, None),
    ("output projection", g["logits"]["elements"], g["logits"]["type"], g["logits"]["bytes"], None),
    ("norms and other small constants", None, "", other, None),
]
for name, params, typ, nbytes, read in ledger:
    p = "-" if params is None else (f"{params / 1e8:.2f} 亿" if params >= 1e8 else f"{params / 1e4:.0f} 万")
    print(f"  {name}: params {p} {typ}; file {nbytes / MB:.1f} MB; decode read {read or f'{nbytes / MB:.1f} MB'}")
check = first + last + g["ple_model_proj"]["bytes"] + g["logits"]["bytes"] + other
assert check == dec["constant_bytes"], (check, dec["constant_bytes"])
print(f"  decode path total: {dec['fc_elements'] / 1e8:.2f} 亿 (matrices), average {dec['fc_bytes'] * 8 / dec['fc_elements']:.2f} bit, "
      f"{dec['constant_bytes'] / MB:.1f} MB")
audio = sec_bytes("serving_default", "audio_adapter"); vision = sec_bytes("vision_70", "vision_adapter_70"); mtp = sec_bytes("mtp_drafter")
rest = A["model"]["bytes"] - (emb["bytes"] + ple_bytes + dec["constant_bytes"] + audio + vision + mtp)
print(f"  audio encoder and adapter {audio / MB:.1f} MB; vision encoder and adapter {vision / MB:.1f} MB; MTP drafter {mtp / MB:.1f} MB")
print(f"  rest of the sections and file header {rest / MB:.1f} MB; package total {A['model']['bytes'] / MB:.1f} MB")
print(f"  sections: per-layer embedding {sec_bytes('per_layer_embedder') / MB:.1f} MB, main {sec_bytes('decode') / MB:.1f} MB; "
      f"embedding tables {(emb_params + ple_params) / 1e8:.2f} 亿 params, {1536 * 2 // 8 + len(ple) * 256 * 4 // 8} B per token; "
      f"prefill call constants {pre['constant_bytes'] / MB:.1f} MB")
