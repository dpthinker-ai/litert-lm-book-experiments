# -*- coding: utf-8 -*-
"""Print every number chapter 12 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch12_numbers.py
Sources: the section directory of the two E2B packages (2026-09-29/e2b-sections.json, e2b_sections.py); the
quantization parameters of the embedding sections (e2b-anatomy.json and the per-row scale arrays counted there);
the Mac memory counters (2026-09-29/mac-e2b-ch12-memory-v0.17.0, ch12_mac_memory.py, medians of 3 processes); the
phone memory counters (2026-09-29/android-e2b-ch12-memory-v0.17.0, android_ch12_memory.py, medians of 3 processes);
the cache files on both devices (2026-09-29/e2b-cache-files.json, e2b_cache_files.py).
"""
import datetime
import json

import sources

D29 = sources.DATA.parent / "2026-09-29"
MB, GB, MIB, GIB = 1e6, 1e9, 2 ** 20, 2 ** 30
S = json.loads((D29 / "e2b-sections.json").read_text())
A = sources.anatomy()
generic, npu = S["packages"]

print("== 12.1 / 12.2 section directories")
for package in S["packages"]:
    print(f"  {package['path']}: {package['bytes']} bytes = {package['bytes'] / GB:.2f} GB = {package['bytes'] / GIB:.2f} GiB, "
          f"{len(package['sections'])} sections")
    for row in package["sections"]:
        print(f"    {row['index']:2d} {row['type']:17s} {row['bytes'] / MB:9.1f} MB {row['bytes'] / package['bytes']:6.1%} "
              f"{row['items']} {row['signatures']}")
main = next(r for r in generic["sections"] if r["items"].get("model_type") == "tf_lite_prefill_decode")
ple = next(r for r in generic["sections"] if r["items"].get("model_type") == "tf_lite_per_layer_embedder")
emb = next(r for r in generic["sections"] if r["items"].get("model_type") == "tf_lite_embedder")
text_sections = [r for r in generic["sections"] if r["type"] != "TFLiteModel"
                 or r["items"].get("model_type") in ("tf_lite_prefill_decode", "tf_lite_per_layer_embedder", "tf_lite_embedder")]
text_bytes = sum(r["bytes"] for r in text_sections)
print(f"  text request needs {len(text_sections)} sections, {text_bytes / MB:.0f} MB = {text_bytes / generic['bytes']:.1%} of the file; "
      f"the other {(generic['bytes'] - text_bytes) / MB:.0f} MB are audio, vision and the MTP drafter")
dec_bytes = A["signatures"]["decode"]["constant_bytes"]
print(f"  decode reads {dec_bytes / MB:.0f} MB per step = {dec_bytes / generic['bytes']:.1%} of the file, "
      f"{dec_bytes / main['bytes']:.1%} of the main section ({main['bytes'] / MB:.0f} MB)")
tables = sum(t["bytes"] for t in A["embedding_tables"]["per_layer_embedder"])
print(f"  per-layer section {ple['bytes'] / MB:.1f} MB: 35 tables {tables / MB:.1f} MB, the rest {(ple['bytes'] - tables) / MB:.1f} MB "
      f"(per-row scales FP32 36.7 MB + zero points INT64 73.4 MB, counted in the chapter-12 check)")
print(f"  NPU package minus generic: {(npu['bytes'] - generic['bytes']) / MB:.0f} MB")
npu_main = next(r for r in npu["sections"] if r["items"].get("model_type") == "tf_lite_prefill_decode")
print(f"  NPU main section {npu_main['bytes'] / MB:.1f} MB vs generic main {main['bytes'] / MB:.1f} MB")

print("== 12.3 Mac memory (CPU 8 threads / GPU, width 4096, prefill 1024, decode 128; medians of 3)")
M = json.loads((D29 / "mac-e2b-ch12-memory-v0.17.0/manifest.json").read_text())
for backend in ("cpu", "gpu"):
    stages = M["summary_median"][backend]
    base = stages["start"]
    for stage, row in stages.items():
        files = {k: f"{v['resident'] / MIB:.0f}/{v['virtual'] / MIB:.0f} MiB" for k, v in row["mapped_by_file"].items()}
        print(f"  {backend} {stage:13s} footprint {row['footprint'] / GIB:.2f} GiB ({row['footprint'] / MIB:.0f} MiB) "
              f"graphics {row['footprint_graphics'] / MIB:.0f} MiB; RSS {row['rss'] / GIB:.2f} GiB ({row['rss'] / MIB:.0f} MiB); "
              f"mapped files resident {row['mapped_file_resident'] / MIB:.0f} MiB; MALLOC_LARGE {row['malloc_large_resident'] / MIB:.0f} MiB; "
              f"system wired {(row['system_wired'] - base['system_wired']) / MIB:+.0f}, file-backed "
              f"{(row['system_file_backed'] - base['system_file_backed']) / MIB:+.0f} MiB; {files}")
cpu, gpu = M["summary_median"]["cpu"]["after_decode"], M["summary_median"]["gpu"]["after_decode"]
print(f"  CPU RSS - footprint = {(cpu['rss'] - cpu['footprint']) / MIB:.0f} MiB; clean file pages resident = "
      f"{cpu['mapped_file_resident'] / MIB:.0f} MiB (XNNPACK cache {cpu['mapped_by_file']['xnnpack_cache']['resident'] / MIB:.0f}, "
      f"model {cpu['mapped_by_file']['model']['resident'] / MIB:.0f})")
print(f"  GPU footprint - RSS = {(gpu['footprint'] - gpu['rss']) / MIB:.0f} MiB; graphics {gpu['footprint_graphics'] / MIB:.0f} MiB; "
      f"ML Drift weight cache mapped {gpu['mapped_by_file']['mldrift_weight_cache']['virtual'] / MIB:.0f} MiB, resident "
      f"{gpu['mapped_by_file']['mldrift_weight_cache']['resident'] / MIB:.1f} MiB")
for run in M["runs"]:
    s0, d, r = run["stages"]["start"], run["stages"]["after_decode"], run["stages"]["released"]
    print(f"    run {run['backend']} {run['repeat']}: file-backed {(d['system_file_backed'] - s0['system_file_backed']) / MIB:+.0f}, "
          f"wired {(d['system_wired'] - s0['system_wired']) / MIB:+.0f} MiB; after release file-backed "
          f"{(r['system_file_backed'] - s0['system_file_backed']) / MIB:+.0f}, wired {(r['system_wired'] - s0['system_wired']) / MIB:+.0f} MiB")
print("  per model-file region (CPU, after decode) is not split in the summary; section sizes in MiB for matching:",
      {r["signatures"][0] if r["signatures"] else r["type"]: round(r["bytes"] / MIB, 1) for r in generic["sections"]})

print("== 12.3 phone memory")
P = D29 / "android-e2b-ch12-memory-v0.17.0"
if (P / "summary.json").exists():
    import re
    import statistics

    def samples(name):
        base, rows = None, []
        for line in (P / "raw" / f"{name}.samples.txt").read_text().splitlines():
            vals = {k: int(v) / 1024 for k, v in re.findall(r"(\w+): (\d+) kB", line)}
            if line.startswith("base "):
                base = vals
            elif "Rss:" in line:
                rows.append(vals)
        return base, rows

    def mapping(name, match):
        s = json.loads((P / "raw" / f"{name}.smaps-by-mapping.json").read_text())
        hits = [v for k, v in s.items() if match(k)]
        return (sum(v["Size"] for v in hits), sum(v["Rss"] for v in hits)) if hits else (0.0, 0.0)

    def gfx_dev(name):
        m = re.search(r"Gfx dev\s+(\d+)", (P / "raw" / f"{name}.dumpsys.txt").read_text())
        return int(m[1]) / 1024 if m else 0.0

    def prefill_end_file(name, key="Pss_File"):
        """The counter in the last sample before the first prefill ends (log time of the request + prefill time)."""
        log = (P / "raw" / f"{name}.log").read_text()
        start = float(re.search(r"(\d+\.\d+)\s+\d+ litert_lm_lib\.cc:\d+\] Running single-turn conversation", log)[1])
        m = re.search(r"Prefill Turn 1: Processed \d+ tokens in ([0-9.]+)(ms|s) duration", log)
        end = start + float(m[1]) / (1000 if m[2] == "ms" else 1)
        rows = []
        for line in (P / "raw" / f"{name}.samples.txt").read_text().splitlines():
            m = re.match(r"^(\d+\.\d+) ", line)
            if m and "Rss:" in line and float(m[1]) <= end:
                rows.append(int(re.search(key + r": (\d+) kB", line)[1]) / 1024)
        return rows[-1]

    runs = [r for r in json.loads((P / "manifest.json").read_text())["runs"] if not r["warmup"] and not r["errors"]]
    for backend in ("cpu", "gpu", "npu"):
        rows = []
        for r in (r for r in runs if r["name"].endswith(backend)):
            base, rs = samples(r["name"])
            top = max(rs, key=lambda v: base["MemAvailable"] - v["MemAvailable"])
            d = {k: top[k] - base[k] for k in ("MemAvailable", "MemFree", "AnonPages", "Cached")}
            peak = r["stages"]["peak"]
            model = mapping(r["name"], lambda k: k.endswith(".litertlm"))
            rows.append({
                "rss": peak["Rss"], "anon": peak["Pss_Anon"], "file": peak["Pss_File"],
                "engine_ready_rss": r["stages"]["engine_ready"]["Rss"],
                "avail_drop": -d["MemAvailable"], "driver": -d["MemFree"] - d["AnonPages"] - d["Cached"],
                "d_anon": d["AnonPages"], "d_cached": d["Cached"],
                "kgsl_size": mapping(r["name"], lambda k: "kgsl" in k)[0], "kgsl_rss": mapping(r["name"], lambda k: "kgsl" in k)[1],
                "model_size": model[0], "model_rss": model[1],
                "xnn_rss": mapping(r["name"], lambda k: k.endswith(".xnnpack_cache"))[1],
                "gfx_dev": gfx_dev(r["name"]),
                "engine_ready_anon": r["stages"]["engine_ready"]["Pss_Anon"],
                "engine_ready_file": r["stages"]["engine_ready"]["Pss_File"],
                "prefill1_end_file": prefill_end_file(r["name"]),
                "prefill1_end_anon": prefill_end_file(r["name"], "Pss_Anon")})
        med = {k: statistics.median(x[k] for x in rows) for k in rows[0]}
        print(f"  {backend}: {len(rows)} runs; " + ", ".join(f"{k} {v:.0f}" for k, v in med.items()))
        print(f"    per run driver: {[round(x['driver']) for x in rows]}, avail_drop: {[round(x['avail_drop']) for x in rows]}")
else:
    print("  (phone batch not yet recorded)")

print("== 12.4 cache files")
C = json.loads((D29 / "e2b-cache-files.json").read_text())
for device in ("mac", "phone"):
    for f in C[device]["files"]:
        stamp = datetime.datetime.fromtimestamp(f["mtime"], datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        print(f"  {device} {f['bytes'] / MB:10.1f} MB {f['bytes'] / GIB:6.2f} GiB  mtime {f['mtime']} ({stamp})  {f['name'].split('/')[-1]}")
mac_total = sum(f["bytes"] for f in C["mac"]["files"] if "_" in f["name"].split("/")[-1][len("model.litertlm"):])
print(f"  Mac caches next to the model: {mac_total / GB:.2f} GB")
