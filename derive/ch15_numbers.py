# -*- coding: utf-8 -*-
"""Print every number chapter 15 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch15_numbers.py
Sources: cancellation latency on the Mac (2026-09-29/mac-e2b-ch14-threads-v0.17.0, ch14_mac_threads.py, 3
processes per part); the callback split (2026-09-30/mac-e2b-callback-threads-v0.17.0, mac_callback_threads.py, 3
processes per thread count; per-process means, median over processes) and the sleep durations on three threads
(2026-09-30/mac-e2b-callback-qos-v0.17.0, mac_callback_qos.py); the memory released by Engine.close on the Mac
(2026-09-29/mac-e2b-ch12-memory-v0.17.0); the cache files on both devices (2026-09-29/e2b-cache-files.json); the
three phone backends of table 5-1 (android-e2b-ch3-iterations-v0.17.0, second request); the sustained runs of
chapter 1 (android-e2b-sustained-v0.17.0) are quoted from chapter 1, not recomputed here.
"""
import json
import statistics

import sources

D29 = sources.DATA.parent / "2026-09-29"
MB, GB, MIB, GIB = 1e6, 1e9, 2 ** 20, 2 ** 30
T = json.loads((D29 / "mac-e2b-ch14-threads-v0.17.0/manifest.json").read_text())


def part(name):
    return [r["result"] for r in T["runs"] if r["part"] == name and r["result"]]


print("== 15.3 cancellation (Mac CPU 8 threads, width 4096; second request on each engine)")
pc = part("prefill_cancel")
ctrl = [r["control_prefill_s"] for r in pc]
ret = [r["return_after_cancel_s"] for r in pc]
print(f"  prefill 3072 tokens: control {statistics.median(ctrl):.2f} s ({', '.join(f'{v:.2f}' for v in ctrl)}); "
      f"cancel at {pc[0]['cancel_after_start_s']} s; call returned {statistics.median(ret):.2f} s after the cancel "
      f"({', '.join(f'{v:.2f}' for v in ret)}); whole call {statistics.median(r['prefill_call_s'] for r in pc):.2f} s; "
      f"outcomes {sorted({r['outcome'] for r in pc})}")
dc = part("decode_cancel")
fin = [r["final_after_cancel_s"] for r in dc]
gap = [r["median_gap_s"] for r in dc]
print(f"  decode: final callback {statistics.median(fin) * 1000:.1f} ms after the cancel ({', '.join(f'{v * 1000:.1f}' for v in fin)}); "
      f"median step {statistics.median(gap) * 1000:.1f} ms; final error {sorted({r['final_error'] for r in dc})}")
print("== 15.3 callback split (table 15-5: C API stream, 128 tokens; gap = callback + step, per-process means)")
D30 = sources.DATA.parent / "2026-09-30"
S = json.loads((D30 / "mac-e2b-callback-threads-v0.17.0/summary.json").read_text())
for threads in (8, 1):
    rows = {(r["delay_ms"], r["mode"]): r for r in S if r["threads"] == threads}
    base = rows[(0, "none")]
    print(f"  CPU {threads} thread(s):")
    for key in ((0, "none"), (5, "sleep"), (5, "busy"), (20, "sleep"), (20, "busy")):
        r = rows[key]
        print(f"    {key[1]:5s} {key[0]:2d} ms: callback {r['callback_ms_mean']:.2f} ms + step {r['step_ms_mean']:.2f} ms "
              f"= {r['gap_ms_mean']:.2f} ms per token, {r['chunks_per_s']:.2f} tokens/s; vs no wait "
              f"+{r['gap_ms_mean'] - base['gap_ms_mean']:.2f} ms (step +{r['step_ms_mean'] - base['step_ms_mean']:.2f} ms)")
Q = json.loads((D30 / "mac-e2b-callback-qos-v0.17.0/result.json").read_text())
print("== 15.3 time.sleep durations on three threads (median, p10-p90 ms) and the QoS class of each")
for name in ("main_thread", "python_thread", "decode_callback"):
    v = Q[name]
    print(f"  {name}: QoS {v['qos']['name']}; sleep 5 ms -> {v['sleep_5ms']['median_ms']:.2f} "
          f"({v['sleep_5ms']['p10_ms']:.2f}-{v['sleep_5ms']['p90_ms']:.2f}); sleep 20 ms -> {v['sleep_20ms']['median_ms']:.2f} "
          f"({v['sleep_20ms']['p10_ms']:.2f}-{v['sleep_20ms']['p90_ms']:.2f})")
for label, v in Q["taskpolicy"].items():
    print(f"  taskpolicy {label}: sleep 5 ms -> {v['sleep_5ms']['median_ms']:.2f}; sleep 20 ms -> {v['sleep_20ms']['median_ms']:.2f} "
          f"({v['sleep_20ms']['p10_ms']:.2f}-{v['sleep_20ms']['p90_ms']:.2f})")
print("== 14.3 memory released by Engine.close (Mac, chapter 12 batch)")
M = json.loads((D29 / "mac-e2b-ch12-memory-v0.17.0/manifest.json").read_text())["summary_median"]
for b in ("cpu", "gpu"):
    d, r = M[b]["after_decode"], M[b]["released"]
    print(f"  {b}: footprint {d['footprint'] / GIB:.2f} GiB -> {r['footprint'] / MIB:.0f} MiB after Session.close + Engine.close")
print("== 14.5 disk per model version")
C = json.loads((D29 / "e2b-cache-files.json").read_text())
for device in ("mac", "phone"):
    files = [f for f in C[device]["files"] if "npu" not in f["name"]]
    model = next(f for f in files if f["name"].endswith(".litertlm"))
    caches = [f for f in files if f is not model]
    main_caches = [f for f in caches if "mtp_drafter" not in f["name"]]
    print(f"  {device}: model {model['bytes'] / GB:.2f} GB; caches {sum(f['bytes'] for f in caches) / GB:.2f} GB "
          f"(without MTP drafter caches {sum(f['bytes'] for f in main_caches) / GB:.2f} GB); per version "
          f"{(model['bytes'] + sum(f['bytes'] for f in caches)) / GB:.2f} GB, two versions "
          f"{2 * (model['bytes'] + sum(f['bytes'] for f in caches)) / GB:.2f} GB")
print("== 14.1 the three phone backends (table 5-1, second request, prefill 1024, decode 128)")
ph = sources.phone_steady()
for b in ("cpu", "gpu", "npu"):
    v = ph[(b, 1024)]
    print(f"  {b}: prefill {v['prefill_tps']} tokens/s, decode {v['decode_tps']} tokens/s, TTFT {v['ttft_s']} s")
