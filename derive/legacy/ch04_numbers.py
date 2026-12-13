# -*- coding: utf-8 -*-
"""Print every number chapter 4 quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch04_numbers.py
Sources: experiments/data/2026-09-28/mac-e2b-tokens-v0.17.0/{tokens.json, vocab.json} (ch4_tokens.py,
e2b_vocab.py), e2b-llm-metadata.json (e2b_llm_metadata.py), the model anatomy (e2b-anatomy.json), the NPU per-stage batch
(e2b-npu-stages-iter-summary.json) and the phone's second-request throughput (sources.phone_steady).
"""
import json

import sources

R = json.loads((sources.DATA / "mac-e2b-tokens-v0.20.0/tokens.json").read_text())
V = json.loads((sources.DATA / "mac-e2b-tokens-v0.20.0/vocab.json").read_text())
A = sources.anatomy()

print("== opening and 4.1: the running example")
ex = R["example"]
print(f"  message: {ex['message']['han_chars']} Han characters, {ex['message']['tokens']} tokens; rendered first turn {ex['rendered']['tokens']} tokens")
print("  pieces:", "|".join(ex["message"]["pieces"]))
for e in R["effect"]:
    print(f"  {e['case']:18s} prefill {e['prefill_tokens']:3d} decode {e['decode_tokens']:3d} output starts {json.dumps(e['output'][:24], ensure_ascii=False)}")
print("  special ids:", R["special"])
M = json.loads((sources.STATIC / "e2b-llm-metadata.json").read_text())
print(f"  metadata: fields {M['fields_set']}; start {M['start_token']}, stop {M['stop_tokens']}; "
      f"chat template {M['jinja_prompt_template_chars']} characters; sampler params present: {M['has_sampler_params']}")
overhead = {r["zh"]["rendered_tokens"] - r["zh"]["tokens"] for r in R["parallel"]} | {r["en"]["rendered_tokens"] - r["en"]["tokens"] for r in R["parallel"]}
print("  template overhead per turn over all 24 texts:", overhead)

print("== 4.2: two turns")
t1, t2 = R["turns"]
print(f"  turn 1 rendered {t1['rendered_tokens']}, conversation tokens after it {t1['conversation_token_count']} "
      f"(generated {t1['conversation_token_count'] - 1 - t1['rendered_tokens']}); turn 2 rendered {t2['rendered_tokens']}")
print(f"  from scratch about {t1['conversation_token_count'] + t2['rendered_tokens']} positions")
n, T, chars = 10, 100, 500
print(f"  n={n}, T={T}: reuse {n * T} tokens in total, from scratch {n * (n + 1) * T // 2}")
print(f"  rendering {chars} characters per turn: turn {n} renders {chars * (n - 1)} and {chars * n}; first {n} turns "
      f"{sum(chars * (k - 1) + chars * k for k in range(1, n + 1))} characters against {chars * n} new")

print("== 4.3: vocabulary")
print(f"  {V['trainer_spec']}; pieces {V['pieces']}; by type {V['by_type']}")
c = V["content"]
print(f"  ASCII letters {c['ascii_letters']} ({c['ascii_letters'] / V['pieces']:.1%}); contains Han {c['contains_han']} "
      f"({c['contains_han'] / V['pieces']:.1%}); pure Han {c['pure_han']} by length {V['pure_han_by_length']}")
for name, stats in R["chars"].items():
    print(f"  {name}: {stats['chars']} characters, one token {stats['one_token']}, histogram {stats['tokens_histogram']}")
for d in R["chars"]["rare"]["detail"]:
    print(f"    {d['text']} -> {d['tokens']} tokens, {d['utf8_bytes']} UTF-8 bytes")

print("== 4.3: parallel texts (table 4-1)")
cats = {}
for r in R["parallel"]:
    row = cats.setdefault(r["category"], [0, 0, 0])
    row[0] += 1
    row[1] += r["zh"]["tokens"]
    row[2] += r["en"]["tokens"]
for name, (k, zh, en) in cats.items():
    print(f"  | {name} | {k} | {zh} | {en} | {zh / en:.2f} |")
zh = sum(r["zh"]["tokens"] for r in R["parallel"])
en = sum(r["en"]["tokens"] for r in R["parallel"])
ratios = [r["zh"]["tokens"] / r["en"]["tokens"] for r in R["parallel"]]
print(f"  total {zh} / {en} = {zh / en:.3f}; per pair {min(ratios):.2f} to {max(ratios):.2f}; Chinese {1 - zh / en:.1%} fewer")
pure = [r for r in R["parallel"] if r["id"] in ("polite", "weather", "battery", "travel", "email-summary", "email-reply")]
zt, zc = sum(r["zh"]["tokens"] for r in pure), sum(r["zh"]["han_chars"] for r in pure)
et, ew = sum(r["en"]["tokens"] for r in pure), sum(r["en"]["words"] for r in pure)
print(f"  pure Chinese requests: {zc} Han characters -> {zt} tokens ({zt / zc:.2f} per character); "
      f"English {ew} words -> {et} tokens ({et / ew:.2f} per word)")
d = sources.phone_steady()[("gpu", 1024)]["decode_tps"]
print(f"  phone GPU decode {d} tokens/s: 100 more tokens = {100 / d:.2f} s")
emb = A["embedding_tables"]["embedder"][0]
dec = A["signatures"]["decode"]
proj = next(w for w in dec["weights"] if w["layer"] is None and w["role"] == "logits")
han_bytes = proj["bytes"] * c["contains_han"] / V["pieces"]
print(f"  output projection {proj['bytes'] / 1e6:.1f} MB = {proj['bytes'] / dec['constant_bytes']:.1%} of {dec['constant_bytes'] / 1e6:.0f} MB per step; "
      f"Han entries {han_bytes / 1e6:.1f} MB = {han_bytes / dec['constant_bytes']:.1%}; byte fallback 3 tokens vs {zt / zc:.2f} -> {3 / (zt / zc):.2f}x")

print("== 4.4: embedding lookup")
for n_pos in (128, 1024):
    e_bytes, p_bytes = n_pos * 1536 * 4, n_pos * 35 * 256 * 4
    print(f"  prefill_{n_pos}: embeddings {e_bytes / 1e6:.2f} MB + per-layer {p_bytes / 1e6:.2f} MB = {(e_bytes + p_bytes) / 1e6:.2f} MB")
S = json.loads((sources.DATA / "e2b-npu-stages-iter-summary-v0.20.0.json").read_text())["conditions"]["p1024-request2"]
look_p = S["prefill_ms_per_call embedder inference"] + S["prefill_ms_per_call embedder per layer inference"]
look_d = S["decode_ms_per_token embedder inference"] + S["decode_ms_per_token embedder per layer inference"]
print(f"  NPU second request: lookups {look_p:.3f} ms of {S['prefill_ms_per_call total']:.2f} ms per prefill_128 call "
      f"({look_p / S['prefill_ms_per_call total']:.1%}); {look_d:.3f} ms of {S['decode_ms_per_token total']:.2f} ms per decode step")
