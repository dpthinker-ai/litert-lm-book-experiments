# -*- coding: utf-8 -*-
"""Print every number chapter 5 quotes from measurements, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch05_numbers.py
Phone numbers are the second request on one engine (D11); the value in brackets is the earlier batch
with one request per process, for comparison. Mac numbers are the second request on one engine as well
(mac_e2b_steady.py, AC power).
"""
import sources

ph, old, mac = sources.phone_steady(), sources.phone_single(), sources.mac_steady()
f = float

print("== table 5-1 (prefill 1024, decode 128, width 4096; NPU package fixed at 4096)")
for name, r in (("Mac CPU 8 threads", mac[("baseline", "cpu", 1024, 4096)]),
                ("Mac GPU", mac[("baseline", "gpu", 1024, 4096)])):
    p, d = f(r["prefill_tps"]), f(r["decode_tps"])
    print(f"  {name:24s} prefill {p:8.2f} decode {d:6.2f} ratio {p / d:6.1f} TTFT {f(r['ttft_s']):.2f}")
for be in ("cpu", "gpu", "npu"):
    r, o = ph[(be, 1024)], old[(be, 1024)]
    p, d = r["prefill_tps"], r["decode_tps"]
    print(f"  SM8750 {be:17s} prefill {p:8.2f} [{o['prefill_tps']:.2f}] decode {d:6.2f} [{o['decode_tps']:.2f}] "
          f"ratio {p / d:6.1f} [{o['prefill_tps'] / o['decode_tps']:.1f}] TTFT {r['ttft_s']:.2f} [{o['ttft_s']:.2f}]")

print("== phone, all lengths (second request)")
for be in ("cpu", "gpu", "npu"):
    for n in (256, 1024, 3072):
        r, o = ph[(be, n)], old[(be, n)]
        print(f"  {be} {n:5d} prefill {r['prefill_tps']:8.2f} [{o['prefill_tps']:.2f}] decode {r['decode_tps']:6.2f} "
              f"[{o['decode_tps']:.2f}] TTFT {r['ttft_s']:.2f} [{o['ttft_s']:.2f}]")

print("== per-call costs on the phone (prefill_128 from the 256 run, two calls; prefill_1024 from the 1024 run)")
cost = {}
for be in ("cpu", "gpu"):
    for label, src in (("second", ph), ("earlier", old)):
        p128 = 256 / src[(be, 256)]["prefill_tps"] / 2
        p1024 = 1024 / src[(be, 1024)]["prefill_tps"]
        dstep = 1 / src[(be, 1024)]["decode_tps"]
        if label == "second":
            cost[be] = (p128, p1024, dstep)
        print(f"  {be} {label:7s} prefill_128 {p128:.4f} s, prefill_1024 {p1024:.4f} s, decode step {dstep:.4f} s; "
              f"throughput 256 is {(1 - src[(be, 256)]['prefill_tps'] / src[(be, 1024)]['prefill_tps']) * 100:+.1f}% below 1024")
npu128 = 256 / ph[("npu", 256)]["prefill_tps"] / 2
npu_d = 1 / ph[("npu", 1024)]["decode_tps"]
print(f"  npu prefill_128 {npu128:.4f} s, decode step {npu_d:.4f} s")


def chunks(n, greedy, sigs=(1024, 128)):
    groups, rem = [], n
    for i, size in enumerate(sigs):
        full = rem // size
        groups += [size] * full
        rem -= full * size
        if rem == 0:
            break
        if i == len(sigs) - 1:
            groups.append(size)
            break
        if greedy:
            continue
        nxt = sigs[i + 1]
        if nxt * 2 >= size and rem <= nxt:
            continue
        if rem * 2 >= size:
            groups.append(size)
            break
    return groups


print("== table 5-2: 700 tokens")
for be in ("cpu", "gpu"):
    p128, p1024, _ = cost[be]
    print(f"  {be}: greedy 6 x prefill_128 {6 * p128:.2f} s, threshold 1 x prefill_1024 {p1024:.2f} s, "
          f"greedy minus threshold {6 * p128 - p1024:+.2f} s")
print("== exercise 3: 1700 tokens")
for be in ("cpu", "gpu"):
    p128, p1024, _ = cost[be]
    print(f"  {be}: greedy prefill_1024 + 6 x prefill_128 {p1024 + 6 * p128:.2f} s, threshold 2 x prefill_1024 {2 * p1024:.2f} s")

print("== figure 5-2: 1300 tokens on the GPU")
p128, p1024, dstep = cost["gpu"]
print(f"  TTFT {p1024 + 3 * p128 + dstep:.3f} s = {p1024:.3f} + 3 x {p128:.3f} + {dstep:.3f}")


def budget(be, seconds, greedy):
    p128, p1024, dstep = cost[be]
    best = 0
    for n in range(2, 4001):
        t = sum(p1024 if size == 1024 else p128 for size in chunks(n, greedy)) + dstep
        if t <= seconds:
            best = n
    return best


print("== section 5.4: the longest prompt within a TTFT budget")
for seconds in (1, 2):
    for be, greedy in (("cpu", True), ("gpu", False)):
        print(f"  T={seconds} s {be}: chunked estimate {budget(be, seconds, greedy)} tokens, "
              f"T x R(1024) = {seconds * ph[(be, 1024)]['prefill_tps']:.0f}")
best = max((n for n in range(2, 4001) if -(-n // 128) * npu128 + npu_d <= 2), default=0)
print(f"  T=2 s npu (all prefill_128): {best} tokens, T x R(1024) = {2 * ph[('npu', 1024)]['prefill_tps']:.0f}")

print("== TTFT at 3072 on the phone")
for be in ("cpu", "gpu", "npu"):
    print(f"  {be} {ph[(be, 3072)]['ttft_s']:.2f} [{old[(be, 3072)]['ttft_s']:.2f}]")
print("== Mac GPU 256 vs 1024")
g256, g1024 = f(mac[("baseline", "gpu", 256, 4096)]["prefill_tps"]), f(mac[("baseline", "gpu", 1024, 4096)]["prefill_tps"])
print(f"  throughput 256 {g256:.1f}, 1024 {g1024:.1f}, lower by {(1 - g256 / g1024) * 100:.1f}%")
