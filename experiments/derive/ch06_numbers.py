# -*- coding: utf-8 -*-
"""Print every number chapter 6 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch06_numbers.py
Sources: experiments/data/2026-09-28/mac-e2b-sampling-v0.17.0/{sampling.json, constrained-extra.json}
(ch6_sampling.py, ch6_constrained_extra.py); the NPU per-stage batch (e2b-npu-stages-iter-summary.json);
the phone GPU first-steps batch (android-e2b-ch3-steps-v0.17.0) and the output-cap batch
(android-e2b-ch3-maxout-v0.17.0); the model anatomy (e2b-anatomy.json) and the NPU context summary; the SM8750
checks of 2026-09-30 (android_npu_checks.py): android-e2b-npu-checks-draw-v0.17.0 (first token, 100 fresh sessions,
seeds 1-100, CPU/GPU/NPU) and android-e2b-npu-checks-v0.17.0 (checkpoint sampling on CPU/GPU, the 12 JSON sentences
on GPU and NPU).
"""
import itertools
import json

import sources

D = sources.DATA
S = json.loads((D / "mac-e2b-sampling-v0.17.0/sampling.json").read_text())
X = json.loads((D / "mac-e2b-sampling-v0.17.0/constrained-extra.json").read_text())
A = sources.anatomy()
NPU = json.loads((D / "e2b-npu-stages-iter-summary.json").read_text())["conditions"]["p1024-request2"]
CTX = json.loads((D / "e2b-npu-context-summary.json").read_text())["graphs"]
STEPS = json.loads((D / "android-e2b-ch3-steps-v0.17.0/summary.json").read_text())
MAXOUT = json.loads((D / "android-e2b-ch3-maxout-v0.17.0/summary.json").read_text())
VOCAB = 262144


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def settings():
    return {s["name"]: s for s in S["settings"]}


print("== opening and 6.2: sampler settings, 40 output tokens each (Mac CPU)")
st = settings()
same = len({st[n]["outputs"][0]["text"] for n in ("default", "T0", "T1-no-k")})
print(f"  default, T0, T1-no-k: {same} distinct text(s) across the three settings")
for name in ("k40-p0.95-T0.3", "k40-p0.95-T1.0", "k40-p0.95-T1.5"):
    texts = [o["text"] for o in st[name]["outputs"] if not o.get("repeat")]
    pref = [common_prefix(a, b) for a, b in itertools.combinations(texts, 2)]
    print(f"  {name}: {st[name]['distinct']} distinct of {len(texts)}; pairwise common prefix {min(pref)} to {max(pref)} characters")
o = st["k40-p0.95-T1.0"]["outputs"]
print(f"  seed 1 repeated at T1.0: identical = {o[0]['text'] == o[-1]['text']}")
print(f"  prefix of the question's answer: {S['prefix']!r} ({len(S['prefix'])} characters)")

print("== 6.1: one decode step on the SM8750 NPU (second request, prefill 1024, decode 128)")
total = NPU["decode_ms_per_token total"]
main = NPU["decode_ms_per_token llm inference"]
others = {k.replace("decode_ms_per_token ", ""): v for k, v in NPU.items()
          if k.startswith("decode_ms_per_token ") and k not in ("decode_ms_per_token total", "decode_ms_per_token llm inference")}
print(f"  step {total:.2f} ms, main model {main:.2f} ms ({main / total:.1%}); other stages {sum(others.values()):.3f} ms, "
      f"unattributed {total - main - sum(others.values()):.3f} ms")
for k, v in sorted(others.items(), key=lambda kv: -kv[1]):
    print(f"    {k}: {v * 1000:.1f} us")
dec = A["signatures"]["decode"]
logits = [o for o in dec["io"]["outputs"] if o[0] == "logits"][0]
fp32 = VOCAB * 4
npu_read = CTX["qnn_partition_0"]["constants_read_per_call"]
print(f"  generic package logits {logits[1]} {logits[2]}: {fp32} B = {fp32 / 2**20:.0f} MiB; per-step weights {dec['constant_bytes'] / 1e6:.0f} MB "
      f"-> {fp32 / dec['constant_bytes']:.2%}")
print(f"  NPU package logits INT8: {VOCAB} B = {VOCAB // 1024} KiB; per-step weights {npu_read / 1e6:.0f} MB -> {VOCAB / npu_read:.3%}")
g = {n: STEPS[f"gpu-gpusampler-max{n}"] for n in (1, 2, 3)}
c = {n: STEPS[f"gpu-cpusampler-max{n}"] for n in (1, 2, 3)}
gs = (g[3]["later_requests_decode_call_ms"] - g[1]["later_requests_decode_call_ms"]) / 2
cs = (c[3]["later_requests_decode_call_ms"] - c[1]["later_requests_decode_call_ms"]) / 2
print("  phone GPU decode call, later requests (1/2/3 tokens): GPU sampler "
      + "/".join(f"{g[n]['later_requests_decode_call_ms']:.1f}" for n in (1, 2, 3)) + " ms; CPU sampler "
      + "/".join(f"{c[n]['later_requests_decode_call_ms']:.1f}" for n in (1, 2, 3)) + " ms")
print(f"  per step: GPU sampler {gs:.1f} ms, CPU sampler {cs:.1f} ms, difference {cs - gs:.1f} ms")
gfirst = g[1]["first_request_decode_call_ms"] - g[1]["later_requests_decode_call_ms"]
cfirst = c[1]["first_request_decode_call_ms"] - c[1]["later_requests_decode_call_ms"]
print(f"  first request extra: GPU sampler {gfirst:.0f} ms, CPU sampler {cfirst:.1f} ms; "
      f"break-even after {(gfirst - cfirst) / (cs - gs):.1f} steps")
print(f"  fallback markers: GPU {g[1]['markers']}, CPU {c[1]['markers']}")
for bw in (10e9,):
    print(f"  1 MiB at {bw / 1e9:.0f} GB/s: {fp32 / bw * 1000:.2f} ms")

print("== 6.2: first token after the prefix, 200 fresh sessions per setting (seeds 1-200)")
dist = S["distribution"]
base = dict(dist["T1.0"]["counts"])
n = dist["T1.0"]["samples"]
for name in ("T1.0", "T0.5", "T2.0", "k2", "p0.9", "greedy"):
    d = dist[name]
    top = d["counts"][:4]
    rest = d["samples"] - sum(v for _, v in top)
    print(f"  {name:6s} {d['sampler']} distinct {len(d['counts'])}: "
          + ", ".join(f"{t!r} {v}" for t, v in top) + f", others {rest}")
p1 = {t: v / n for t, v in base.items()}
top4 = ["需要的", "需要", "（", "，"]


def show(name, pred):
    obs = dict(dist[name]["counts"])
    m = dist[name]["samples"]
    print(f"  {name}: " + "; ".join(f"{t} predicted {pred.get(t, 0):.1%} observed {obs.get(t, 0) / m:.1%}" for t in top4))


sq = {t: p ** 2 for t, p in p1.items()}
show("T0.5", {t: v / sum(sq.values()) for t, v in sq.items()})
k2 = {t: p1[t] / (p1["需要的"] + p1["需要"]) for t in ("需要的", "需要")}
show("k2", k2)
order = sorted(p1.items(), key=lambda kv: -kv[1])
keep, cum = [], 0.0
for t, p in order:
    keep.append(t)
    cum += p
    if cum >= 0.9:
        break
print(f"  p0.9 keeps {keep} (cumulative {cum:.1%} of the T1.0 frequencies)")
show("p0.9", {t: p1[t] / cum for t in keep})
t2 = dict(dist["T2.0"]["counts"])
print(f"  T2.0: 需要的/（ observed {t2['需要的'] / t2['（']:.2f}, predicted sqrt ratio {(base['需要的'] / base['（']) ** 0.5:.2f}; "
      f"distinct first tokens {len(t2)} (T1.0 {len(base)}, T0.5 {len(dict(dist['T0.5']['counts']))})")
print("  T2.0 tokens seen once:", [t for t, v in dist["T2.0"]["counts"] if v == 1])
se = (p1["需要的"] * (1 - p1["需要的"]) / n) ** 0.5
print(f"  standard error of a 44% frequency from 200 samples: {se:.1%}")

print("== 6.3: JSON extraction, 12 sentences (Mac CPU, default sampling)")
rows = S["constrained"]
for mode in ("off", "on"):
    strict = sum(r[mode]["strict_json"] for r in rows)
    fenced = sum(r[mode]["fenced_json"] for r in rows)
    schema = sum(r[mode]["schema"] for r in rows)
    print(f"  {mode}: strict JSON {strict}/12, JSON inside a code fence {fenced}/12, schema {schema}/12")
    for r in rows:
        if not r[mode]["schema"]:
            print(f"    schema fails: {r['sentence']} -> {json.dumps(r[mode].get('object'), ensure_ascii=False)}")
determinable = sum(e is not None for r in rows for e in r["expected"])
right_on = sum(v is True for r in rows for v in (r["on"]["values"] or []))
print(f"  on: {right_on}/{determinable} determinable values right")
sz = next(r for r in rows if r["sentence"].startswith("深圳"))
print(f"  Shenzhen on: {json.dumps(sz['on']['object'], ensure_ascii=False)}")
print(f"  first characters off: {sorted({r['off']['text'][:3] for r in rows})}, on: {sorted({r['on']['text'][:2] for r in rows})}")
spaces = sum(r["on"]["text"].count(" ") for r in rows)
newline_after_colon = sum(r["on"]["text"].count('":\n') for r in rows)
print(f"  on outputs: {spaces} spaces in total, '\":' followed by a newline {newline_after_colon} times")
for part in ("nullable", "instructed"):
    got = [(r["sentence"][:6], r["object"]) for r in X[part]]
    diff = [(s, o) for (s, o), r in zip(got, rows) if o != r["on"]["object"]]
    print(f"  {part}: differs from the plain schema run in {len(diff)} sentence(s): {json.dumps(diff, ensure_ascii=False)}")
print(f"  instructed instruction: {X['instructed_instruction']}")
pos = X["position"]
print(f"  position after {pos['prefix'][-8:]!r}: {pos['counts']} of {pos['samples']}")
print(f"  bitmap: {VOCAB} bits = {VOCAB // 8 // 1024} KiB per step")
sp = X["space"]
for j in sp["json"]:
    print(f"  space json: {json.dumps(j['text'], ensure_ascii=False)}")
print(f"  space enum: error {sp['enum']['error']!r}; log {sp['enum']['log']}")
print(f"  space regex {sp['regex']['pattern']!r}: {sp['regex']['text'][:60]!r}... ({len(sp['regex']['text'])} characters); "
      f"unconstrained {sp['regex']['unconstrained']!r}")
pc = X["pieces"]
print("  vocabulary entries:", json.dumps(pc["texts"], ensure_ascii=False))
print(f"  of {pc['entries']} entries: {pc['entries_starting_with_u2581']} start with U+2581, {pc['entries_with_ascii_space']} contain "
      f"an ASCII space, {pc['entries_starting_with_tab_cr_lf']} start with a tab, CR or LF; space byte token {pc['space_byte']}")

print("== 6.2 and 6.3 on the SM8750 phone (2026-09-30)")
D30 = D.parent / "2026-09-30"
DRAW = json.loads((D30 / "android-e2b-npu-checks-draw-v0.17.0/summary.json").read_text())
CHK = json.loads((D30 / "android-e2b-npu-checks-v0.17.0/summary.json").read_text())
for r in DRAW["draw"]:
    ranked = sorted(r["counts"].items(), key=lambda kv: -kv[1])
    print(f"  draw {r['backend']} {r['prompt']:6s}: {r['distinct']} distinct first tokens of {r['n']}: {ranked}")
for r in CHK["sampling"]:
    ranked = sorted(r["counts"].items(), key=lambda kv: -kv[1])[:3]
    print(f"  checkpoint sampling {r['backend']} {r['prompt']:6s} seed {r['seed']}: {r['distinct']} distinct, top {ranked}, ok {r['ok']}")
print(f"  JSON totals: {json.dumps(CHK['json_totals'], ensure_ascii=False)}")
by = {}
for r in CHK["json"]:
    by.setdefault(r["sentence"], {})[r["backend"]] = r
for mode in ("on", "off"):
    same = [s for s, d in by.items() if d["gpu"][mode]["text"] == d["npu"][mode]["text"]]
    print(f"  {mode}: GPU and NPU identical in {len(same)}/{len(by)} sentences")
    for s, d in by.items():
        if d["gpu"][mode]["text"] != d["npu"][mode]["text"]:
            g, n = d["gpu"][mode], d["npu"][mode]
            print(f"    differs: {s[:12]} gpu {json.dumps(g.get('object'), ensure_ascii=False)} | npu "
                  f"{json.dumps(n.get('object'), ensure_ascii=False)}")

print("== 6.4: stop and streaming")
for cap in (512, 64):
    r = MAXOUT[f"gpu-gpusampler-cap{cap}"]["later_requests"]
    print(f"  phone GPU, cap {cap}: decode tokens {r['decode_tokens']:.0f}, text callbacks {r['text_callbacks']:.0f}, "
          f"decode start to first text {r['decode_to_first_text_ms']:.1f} ms, median gap {r['median_text_gap_ms']:.1f} ms")
u = S["utf8"]
print(f"  {u['char']}: {u['utf8_bytes']} UTF-8 bytes, ids {u['ids']}, prefix decodes {u['prefix_decodes']}")
