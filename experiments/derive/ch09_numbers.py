# -*- coding: utf-8 -*-
"""Print every number chapter 9 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch09_numbers.py
Sources: the Mac MTP batch (2026-09-29/mac-e2b-ch9-mtp-v0.17.0, mac_ch9_mtp.py) and the phone MTP batch
(2026-09-29/android-e2b-ch9-mtp-v0.17.0, android_ch9_mtp.py), both reporting the second request on one engine
(D11); the verify and decode signatures and the drafter section from the model anatomy (e2b-anatomy.json);
the stack-sampling profile of one round (2026-09-29/mac-e2b-ch9-profile-v0.17.0, mac_ch9_profile.py).
q, the cost of one MTP round in units of one plain decode step, is inferred from the throughput ratio and the
drafter's aggregate success rate: speedup = (1 + G r) / q with G = 3.
"""
import json

import sources

D29 = sources.DATA.parent / "2026-09-29"
A = sources.anatomy()
G = A["signatures"]["verify"]["io"]["inputs"]
G = next(x[1][0] for x in G if x[0] == "input_pos") - 1
MB = 1e6

print("== 9.1 verify vs decode")
dec, ver = A["signatures"]["decode"], A["signatures"]["verify"]
print(f"  G = {G}; decode constants {dec['constant_bytes'] / MB:.1f} MB, verify constants {ver['constant_bytes'] / MB:.1f} MB")
drafter = next(s for s in A["sections"] if s["signatures"] == ["mtp_drafter"])
print(f"  drafter section {drafter['bytes'] / MB:.1f} MB; G drafter steps read at most {G * drafter['bytes'] / MB:.0f} MB")
print(f"  pure bandwidth estimate of q: (decode + G x drafter) / decode = {(dec['constant_bytes'] + G * drafter['bytes']) / dec['constant_bytes']:.2f}")
logits = next(x for x in ver["io"]["outputs"] if x[0] == "logits")
print(f"  verify logits {logits[1]} FP32 = {logits[1][1] * logits[1][2] * 4 / 2 ** 20:.0f} MiB")
ph = sources.phone_steady()
print(f"  phone GPU prefill_1024 {ph[('gpu', 1024)]['prefill_tps']} tokens/s -> {1024 / ph[('gpu', 1024)]['prefill_tps'] * 1000:.0f} ms per call; "
      f"decode step {1000 / ph[('gpu', 1024)]['decode_tps']:.1f} ms")


def rows(path, key):
    data = json.loads((D29 / path / "summary.json").read_text())
    out = {}
    for r in data:
        name = (r["group"], r.get("prompt") or "bench", r["backend"], bool(r["mtp"]))
        out[name] = r
    return out


def table(label, data, tps_key, count_key, rate_key, text_key):
    print(f"== 9.3 {label}")
    for group, prompt, backend in sorted({(k[0], k[1], k[2]) for k in data}):
        off, on = data.get((group, prompt, backend, False)), data.get((group, prompt, backend, True))
        if not off or not on:
            continue
        a, b = off[tps_key], on[tps_key]
        rate = on[rate_key] or 0.0
        speedup = b / a
        q = (1 + G * rate) / speedup
        same = off.get(text_key) == on.get(text_key) if text_key in off else None
        print(f"  {prompt:5s} {backend}: off {a:.2f} ({off[count_key]:.0f} tokens) on {b:.2f} ({on[count_key]:.0f} tokens) "
              f"speedup {speedup:.2f} rate {rate:.3f} -> tokens per round {1 + G * rate:.2f}, q {q:.2f}; "
              f"same text {same} valid {off['valid_runs']}/{on['valid_runs']}")


mac = D29 / "mac-e2b-ch9-mtp-v0.17.0/summary.json"
if mac.exists():
    table("Mac (second request, medians of 3)", rows("mac-e2b-ch9-mtp-v0.17.0", "mac"),
          "r2_last_decode_tokens_per_second_median", "r2_last_decode_token_count_median", "mtp_success_rate_median", "text_sha256")
phone = D29 / "android-e2b-ch9-mtp-v0.17.0/summary.json"
if phone.exists():
    table("phone (second request, medians of 3)", rows("android-e2b-ch9-mtp-v0.17.0", "phone"),
          "it2_decode_tps_median", "it2_decode_count_median", "mtp_success_rate_median", "stdout_text_sha256")

if phone.exists():
    # Long answers on the phone GPU: a request of about 36 s ends past the point where the GPU drops from 1100 to
    # 734 MHz (chapter 7, about 35 s of continuous GPU work), so the second request is throttled. Print the first
    # request too, with the GPU sampler creation (0.611 s, chapter 6) removed, and the decode time of each request.
    steps = json.loads((sources.DATA / "android-e2b-ch3-steps-v0.17.0/summary.json").read_text())["gpu-gpusampler-max1"]
    sampler_s = (steps["first_request_decode_call_ms"] - steps["later_requests_decode_call_ms"]) / 1000
    data = rows("android-e2b-ch9-mtp-v0.17.0", "phone")
    print(f"== 9.3 phone, first request (GPU minus the sampler creation {sampler_s:.3f} s) and decode time per request")
    for group, prompt, backend in sorted({(k[0], k[1], k[2]) for k in data}):
        off, on = data.get((group, prompt, backend, False)), data.get((group, prompt, backend, True))
        if not off or not on:
            continue
        cells = []
        for label, r in (("off", off), ("on", on)):
            n, t1, t2 = r["it1_decode_count_median"], r["it1_decode_tps_median"], r["it2_decode_tps_median"]
            t1c = n / (n / t1 - sampler_s) if backend == "gpu" else t1
            cells.append((label, n, t1, t1c, t2, n / t1, n / t2))
        (_, n0, a1, a1c, a2, d01, d02), (_, n1, b1, b1c, b2, d11, d12) = cells
        rate = on["mtp_success_rate_median"] or 0.0
        print(f"  {prompt:5s} {backend}: off it1 {a1:.2f} ({a1c:.2f}) it2 {a2:.2f}, {n0:.0f} tokens, {d01:.1f}/{d02:.1f} s; "
              f"on it1 {b1:.2f} ({b1c:.2f}) it2 {b2:.2f}, {n1:.0f} tokens, {d11:.1f}/{d12:.1f} s; "
              f"speedup it1 corrected {b1c / a1c:.2f}, it2 {b2 / a2:.2f}; q from it1 {(1 + G * rate) / (b1c / a1c):.2f}")

if phone.exists():
    # The batch stored the hash of the colour-coded stdout text, which is empty over adb; re-read the answers from the
    # raw stdout with android_text (plain text, two iterations back to back).
    import sys
    sys.path.insert(0, str(sources.REPO / "experiments"))
    import android_text
    raw = D29 / "android-e2b-ch9-mtp-v0.17.0/raw"
    print("== 9.3 phone, MTP off vs on answers (second request, rounds 1-3)")
    for prompt in ("story", "code"):
        for backend in ("cpu", "gpu"):
            texts = {m: [android_text.response_texts((raw / f"r{k}-conversation-{prompt}-{backend}-mtp{m}.stdout.txt").read_text(errors="replace"))[-1]
                         for k in (1, 2, 3)] for m in (0, 1)}
            steady = all(len(set(v)) == 1 for v in texts.values())
            a, b = texts[0][0], texts[1][0]
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            print(f"  {prompt:5s} {backend}: rounds identical {steady}; off == on {a == b}; first differing character {first}"
                  + (f": off {a[first - 12:first + 25]!r} / on {b[first - 12:first + 25]!r}" if first is not None else ""))

prof = D29 / "mac-e2b-ch9-profile-v0.17.0/profile.json"
if prof.exists():
    import statistics
    data = json.loads(prof.read_text())
    mac = sources.mac_steady()
    gpu = mac[("baseline", "gpu", 1024, 4096)]
    step, per = 1000 / gpu["decode_tps"], 1000 / gpu["prefill_tps"]
    print(f"== 9.1 estimate from table 5-1 (Mac GPU): prefill per position {per:.3f} ms, decode step {step:.2f} ms, "
          f"3 extra positions {3 * per:.2f} ms, verify about {(step + 3 * per) / step:.2f} steps")
    print("== 9.3 table 9-2: one round, from stack sampling of the execution thread")
    ex = lambda r: next(t for t in r["threads"].values() if "execution" in t["label"])
    for backend in ("cpu", "gpu"):
        on = [r for r in data["runs"] if r["backend"] == backend and r["mtp"] == "on"]
        off = [r for r in data["runs"] if r["backend"] == backend and r["mtp"] == "off"]
        ton = statistics.mean(r["result"]["decode_tps"] for r in on)
        toff = statistics.mean(r["result"]["decode_tps"] for r in off)
        rate = statistics.mean(r["success_rate"] or 0.0 for r in on)
        share = lambda key: statistics.mean(ex(r)["frames"].get(key, 0) / ex(r)["frames"]["LlmLiteRtMtpDrafter::Draft("] for r in on)
        ver, dra = share("LlmLiteRtMtpDrafter::RunVerification("), share("LlmLiteRtMtpDrafter::RunDraftingLoop(")
        rnd, st = (1 + G * rate) / ton * 1000, 1000 / toff
        print(f"  {backend}: rate {rate:.3f}; round {rnd:.1f} ms; verification {ver:.1%} = {ver * rnd:.1f} ms ({ver * rnd / st:.2f} steps); "
              f"drafting {dra:.1%} = {dra * rnd:.1f} ms ({dra * rnd / st:.2f} steps); decode step {st:.2f} ms; q {rnd / st:.2f}")
