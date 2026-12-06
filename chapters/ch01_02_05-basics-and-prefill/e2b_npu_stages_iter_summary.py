#!/usr/bin/env python3
"""Per-stage NPU timings of each request from android_npu_stages_iter.py (two requests per engine).

Each log holds, per request, a BenchmarkInfo block followed by the NPU executor's stats block, which
the executor prints and clears when the session is reset (llm_litert_npu_compiled_model_executor.cc:1735).
This script pairs the two blocks of every request, converts stage totals to milliseconds per
prefill_128 call and per decode token (as e2b_npu_stages_summary.py does for one request), and takes
the median over the three measured processes for each request index. Runs whose start gate was not
met, or that failed, are left out.

Usage: python3 experiments/e2b_npu_stages_iter_summary.py <android-e2b-npu-stages-iter dir> OUT.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import json
from pathlib import Path
import re
import statistics
import sys

import e2b_npu_stages_summary as base


def requests(text):
    out = []
    for part in text.split("BenchmarkInfo:")[1:]:
        at = part.find("Custom NPU execution latency stats")
        bench, stats = part[:at], part[at:]
        stages = {f"{phase} {stage or 'total'}": int(value) for phase, stage, value in base.LINE.findall(stats)}
        counts = {phase.lower(): int(value) for phase, value in base.COUNT.findall(stats)}
        speed = {k: float(re.search(p, bench).group(1)) for k, p in base.SPEED.items()}
        out.append((stages, counts, speed))
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    manifest = json.loads((root / "manifest.json").read_text())
    rows = {}
    for run in manifest["runs"]:
        if run["warmup"] or run["errors"]:
            continue
        prefill = int(re.search(r"-p(\d+)-", run["name"]).group(1))
        calls = -(-prefill // 128)
        for index, (stages, counts, speed) in enumerate(requests((root / "raw" / f"{run['name']}.log").read_text())):
            row = {"run": run["name"], "request": index + 1, **speed,
                   "prefill_tokens": counts["prefill"], "decode_tokens": counts["decode"]}
            for key, total in stages.items():
                phase, stage = key.split(" ", 1)
                if phase == "prefill":
                    row[f"prefill_ms_per_call {stage}"] = total / 1000 / calls
                else:
                    row[f"decode_ms_per_token {stage}"] = total / 1000 / counts["decode"]
            rows.setdefault(f"p{prefill}-request{index + 1}", []).append(row)
    summary = {}
    for key, group in sorted(rows.items()):
        fields = [k for k in group[0] if k not in ("run", "request")]
        summary[key] = {"runs": len(group), **{k: statistics.median(r[k] for r in group) for k in fields}}
    out.write_text(json.dumps({"source": str(root), "conditions": summary, "runs": rows}, indent=1))
    for key, s in summary.items():
        pc, dt = s["prefill_ms_per_call total"], s["decode_ms_per_token total"]
        print(f"{key:16s} runs {s['runs']}: prefill {s['prefill_tps']:.2f} decode {s['decode_tps']:.2f} tokens/s; "
              f"prefill_128 call {pc:.2f} ms (main {s['prefill_ms_per_call llm inference']:.2f}); "
              f"decode token {dt:.2f} ms (main {s['decode_ms_per_token llm inference']:.2f})")


if __name__ == "__main__":
    main()
