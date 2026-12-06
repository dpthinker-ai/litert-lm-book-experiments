# -*- coding: utf-8 -*-
"""Print every number chapter 3 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch03_numbers.py
Sources (all under experiments/data/2026-09-28/):
  android-e2b-ch3-v0.17.0            table 3-4 (cache groups; each process measures one request)
  android-e2b-ch3-gpu-first-v0.17.0  section 3.4 and figure 3-2 (client timing, output cap 64)
  android-e2b-ch3-steps-v0.17.0      section 3.4 (decode call with output caps 1, 2 and 3)
  android-e2b-ch3-probe-v0.17.0      section 3.5 (CPU without cache, two requests per process)
  android-e2b-ch3-iterations-v0.17.0 table 3-5 (two requests on one engine)
  android-e2b-ch3-maxout-v0.17.0     section 3.4 (output caps 512 and 64)
  android-e2b-ch3-pause-v0.17.0      section 3.4 (a 20 s pause between requests)
  android-e2b-ch3-prevlen-v0.17.0    section 3.4 (length of the previous request: caps 64, 100, 216, 512)
  mac-cli-ch3-ac-v0.17.0, mac-e2b-steady-v0.17.0  section 3.3, the width-scan example and exercise 1 (AC power)
"""
import csv
import json
from pathlib import Path
import statistics

import sources

DATA = Path(__file__).resolve().parents[2] / "experiments/data/2026-09-28"
med = statistics.median


def measured(directory):
    rows = csv.DictReader((DATA / directory / "requests.csv").open())
    return [r for r in rows if r["warmup"] == "False" and r["gate_met"] == "True"]


def num(value):
    return None if value in ("", "None") else float(value)


print("== table 3-4 (phone cache groups, first request of each process)")
names = {"P": "P：首次生成", "W": "W：已有缓存", "N": "N：关闭缓存"}
summary = json.loads((DATA / "android-e2b-ch3-v0.17.0/summary.json").read_text())
for row in summary["cache"]:
    print(f"| {row['backend'].upper()} | {names[row['state']]} | {row['init_ms_median'] / 1000:.2f} | "
          f"{row['ttft_s_median']:.2f} | {row['decode_tps_median']:.1f} | "
          f"{row['peak_rss_swap_mib_median'] / 1024:.2f} |  battery before {row['battery_c_before']}")

print("== section 3.4: client timing, GPU sampler, new Session, output cap 64")
rows = [r for r in measured("android-e2b-ch3-gpu-first-v0.17.0") if r["condition"] == "gpu-gpusampler-new"]
first = [r for r in rows if r["request"] == "0"]
later = [r for r in rows if r["request"] != "0"]
for key in ("input_preparation_ms", "session_setup_ms", "prefill_api_ms", "decode_to_first_text_ms",
            "median_text_gap_ms", "first_text_ms", "prefill_turn_ms", "formula_ttft_ms"):
    print(f"  later {key}: median {med(num(r[key]) for r in later):.1f}  values {[round(num(r[key]), 1) for r in later]}")
for key in ("first_text_ms", "formula_ttft_ms", "load_ms", "process_to_first_text_ms"):
    print(f"  first {key}: median {med(num(r[key]) for r in first):.1f}")

print("== section 3.4: decode call with output caps 1, 2, 3 (5 requests per process)")
steps = json.loads((DATA / "android-e2b-ch3-steps-v0.17.0/summary.json").read_text())
for condition, s in steps.items():
    print(f"  {condition:22s} first request {s['first_request_decode_call_ms']:.1f} ms, "
          f"later {s['later_requests_decode_call_ms']:.1f} ms")

print("== section 3.4: output caps 512 and 64 (later requests, decode start to first text)")
rows = measured("android-e2b-ch3-maxout-v0.17.0")
for condition in dict.fromkeys(r["condition"] for r in rows):
    for request in ("1", "2"):
        values = [num(r["decode_to_first_text_ms"]) for r in rows if r["condition"] == condition and r["request"] == request]
        tokens = {r["decode_tokens"] for r in rows if r["condition"] == condition}
        print(f"  {condition:22s} request {request}: {[round(v, 1) for v in values]}  decode tokens {tokens}")

for directory, title in (("android-e2b-ch3-prevlen-v0.17.0", "previous request length (caps 64, 100, 216, 512)"),
                         ("android-e2b-ch3-pause-v0.17.0", "20 s pause between requests")):
    print(f"== section 3.4: {title}, later requests, medians")
    rows = [r for r in measured(directory) if r["request"] != "0"]
    for condition in dict.fromkeys(r["condition"] for r in rows):
        sub = [r for r in rows if r["condition"] == condition]
        print(f"  {condition:30s} decode tokens {sorted({r['decode_tokens'] for r in sub})}: "
              + ", ".join(f"{k} {med(num(r[k]) for r in sub):.1f}" for k in
                          ("first_text_ms", "prefill_api_ms", "decode_to_first_text_ms", "median_text_gap_ms",
                           "decode_cpu_temp_max_c")))

print("== section 3.5: CPU without cache, two requests per process (client)")
rows = [r for r in csv.DictReader((DATA / "android-e2b-ch3-probe-v0.17.0/requests.csv").open())
        if r["warmup"] == "False" and r["condition"].startswith("cpu")]
for condition in dict.fromkeys(r["condition"] for r in rows):
    for request in ("0", "1"):
        sub = [r for r in rows if r["condition"] == condition and r["request"] == request]
        print(f"  {condition:22s} request {request}: prefill {med(num(r['prefill_tps']) for r in sub):.1f} "
              f"decode {med(num(r['decode_tps']) for r in sub):.1f} tokens/s, "
              f"first text {med(num(r['decode_to_first_text_ms']) for r in sub) / 1000:.2f} s after decode start, "
              f"CPU caps {sorted({(r['decode_policy0_max_mhz'], r['decode_policy6_max_mhz']) for r in sub})}")

print("== table 3-5: two requests on one engine (tokens/s, medians of 3 processes)")
manifest = json.loads((DATA / "android-e2b-ch3-iterations-v0.17.0/manifest.json").read_text())
groups = {}
for run in manifest["runs"]:
    if not run["warmup"] and not run["errors"] and run["before"].get("gate_met"):
        groups.setdefault(run["name"].rsplit("-r", 1)[0], []).append(run["iterations"])
for name, runs in groups.items():
    backend, prefill = name.split("-")[1], int(name.split("-p")[1])
    col = lambda i, key: med(r[i][key] for r in runs)
    extra_prefill = med(prefill / r[0]["prefill_tps"] - prefill / r[1]["prefill_tps"] for r in runs)
    extra_decode = med(r[0]["decode_count"] / r[0]["decode_tps"] - r[1]["decode_count"] / r[1]["decode_tps"] for r in runs)
    print(f"| {backend.upper()} | {prefill} | {col(0, 'prefill_tps'):.2f} | {col(1, 'prefill_tps'):.2f} | "
          f"{col(0, 'decode_tps'):.2f} | {col(1, 'decode_tps'):.2f} |  ratio prefill {col(1, 'prefill_tps') / col(0, 'prefill_tps'):.3f} "
          f"decode {col(1, 'decode_tps') / col(0, 'decode_tps'):.3f}; first request extra: prefill {extra_prefill:.3f} s, "
          f"decode {extra_decode:.3f} s; second prefill turn {prefill / col(1, 'prefill_tps'):.3f} s; processes {len(runs)}")
    if backend == "npu":
        print(f"    per-process decode: first {[r[0]['decode_tps'] for r in runs]} second {[r[1]['decode_tps'] for r in runs]}")

print("== section 3.3, width-scan example and exercise 1 (Mac)")
mac = sources.mac_steady()
g1024 = mac[("baseline", "gpu", 1024, 4096)]
p, d, t = g1024["prefill_tps"], g1024["decode_tps"], g1024["ttft_s"]
print(f"  exercise 1: Mac GPU p1024 prefill {p:.2f} decode {d:.2f} TTFT {t:.4f}; 1024/p + 1/d = {1024 / p + 1 / d:.4f}")
width = {k[3]: v for k, v in mac.items() if k[1] == "cpu" and k[2] == 256 and k[0] in ("capacity_sweep", "baseline")}
print("  width scan decode", {k: round(v["decode_tps"], 2) for k, v in sorted(width.items())})
cli = (DATA / "mac-cli-ch3-ac-v0.17.0/benchmark-cpu8-p256-d128-k4096.stdout.txt").read_text()
pf, dc = float(cli.split("Prefill speed:")[1].split()[0]), float(cli.split("Decode speed:")[1].split()[0])
print(f"  CLI: prefill {pf} decode {dc}; 256/p + 1/d = {256 / pf + 1 / dc:.4f}; prefill/decode = {pf / dc:.1f}")
