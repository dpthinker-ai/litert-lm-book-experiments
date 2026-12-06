#!/usr/bin/env python3
"""Per-stage NPU timings from the e2b-npu-stages raw logs of android_bench.py.

With --enable_npu_debug_logging, the v0.17.0 NPU executor logs its accumulated per-stage
latencies when the session is reset (runtime/executor/llm_litert_npu_compiled_model_executor.cc:1735).
This script parses that block from each measured run (repeat 1..3; repeat 0 is the warmup),
converts totals to milliseconds per prefill_128 call and per decode token, takes the median over
the three runs, and keeps the benchmark's own prefill and decode throughput for comparison with
the e2b-main batch that ran without the debug flag.

Usage: python3 experiments/e2b_npu_stages_summary.py <android-e2b-npu-stages dir> OUT.json
"""
import json
import re
import statistics
import sys
from pathlib import Path

LINE = re.compile(r"Total (prefill|decode) ?(.*?) latency \[us\]: (\d+)")
COUNT = re.compile(r"\(e2e\) (Prefill|Decode) num tokens: (\d+)")
SPEED = {"prefill_tps": r"Prefill Speed:\s*([0-9.]+)", "decode_tps": r"Decode Speed:\s*([0-9.]+)"}


def parse(text):
    block = text[text.index("Custom NPU execution latency stats"):]
    stages, counts = {}, {}
    for phase, stage, value in LINE.findall(block):
        stages[f"{phase} {stage or 'total'}"] = int(value)
    for phase, value in COUNT.findall(block):
        counts[phase.lower()] = int(value)
    speed = {k: float(re.search(p, text).group(1)) for k, p in SPEED.items()}
    return stages, counts, speed


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    conditions = {}
    for log in sorted((root / "raw").glob("*-e2b-npu-stages-npu-p*-r[123].log")):
        prefill = int(re.search(r"-p(\d+)-", log.name).group(1))
        stages, counts, speed = parse(log.read_text())
        calls = -(-prefill // 128)  # prefill_128 calls; the benchmark prompt is chunked on all tokens
        row = {"run": log.name, **speed, "prefill_tokens": counts["prefill"], "decode_tokens": counts["decode"]}
        for key, total in stages.items():
            phase, stage = key.split(" ", 1)
            if phase == "prefill":
                row[f"prefill_ms_per_call {stage}"] = total / 1000 / calls
            else:
                row[f"decode_ms_per_token {stage}"] = total / 1000 / counts["decode"]
        conditions.setdefault(prefill, []).append(row)
    summary = {}
    for prefill, rows in sorted(conditions.items()):
        keys = [k for k in rows[0] if k not in ("run",)]
        summary[prefill] = {"runs": len(rows),
                            **{k: statistics.median(r[k] for r in rows) for k in keys}}
    out.write_text(json.dumps({"source": str(root), "conditions": summary, "runs": conditions}, indent=1))
    for prefill, s in summary.items():
        print(f"prefill {prefill}: runs {s['runs']}, prefill {s['prefill_tps']:.2f} tok/s, decode {s['decode_tps']:.2f} tok/s")
        for k, v in s.items():
            if k.startswith(("prefill_ms_per_call", "decode_ms_per_token")) and v >= 0.005:
                print(f"   {k}: {v:.3f}")


if __name__ == "__main__":
    main()
