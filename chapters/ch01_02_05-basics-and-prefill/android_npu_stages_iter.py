#!/usr/bin/env python3
"""NPU per-stage timings on the SM8750 phone with two requests per engine (decision D11).

Same conditions as android_bench.py group e2b-npu-stages (Gemma 4 E2B SM8750 package, prefill 256,
1024 and 3072, decode 128, --enable_npu_debug_logging=true), with --num_iterations=2 and the strict
start gate (phone_gate.cool_down_strict). The v0.17.0 NPU executor logs its per-stage latencies and
clears them each time the session is reset (llm_litert_npu_compiled_model_executor.cc:1735), so the
log holds one stats block per request, after that request's BenchmarkInfo block.
1 warmup + 3 measured fresh processes per condition. OUT must not exist.
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)


import argparse
import json
from pathlib import Path
import time

import android_bench as ab
import android_ch3_iterations as iterations
import phone_gate


def cases():
    return [dict(group="e2b-npu-stages", backend="npu", prefill=prefill, decode=128, capacity=0, mtp=False,
                 threads=0, prompt="", model="e2b-npu", npu_debug=True) for prefill in (256, 1024, 3072)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_npu_stages_iter.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main {ab.NPU_MODEL}",
                                        timeout=600).stdout,
        "protocol": {"warmups_per_case": 1, "repetitions": 3, "num_iterations": 2,
                     "start_gate": "phone_gate.cool_down_strict", "prompt": ab.PROMPT},
        "cases": cases(), "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    for index, case in enumerate(manifest["cases"]):
        for repeat in range(4):
            name = f"{index:02d}-npu-p{case['prefill']}-r{repeat}"
            before = phone_gate.cool_down_strict(args.serial)
            command = ab.command_line(case).replace("--benchmark=true", "--benchmark=true --num_iterations=2")
            started = time.monotonic()
            result = ab.shell(args.serial, command + " 2>&1", timeout=1800)
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(args.serial)
            output = result.stdout + result.stderr
            (args.out / "raw" / f"{name}.log").write_text(output)
            its = iterations.parse(output)
            blocks = output.count("Custom NPU execution latency stats")
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(its) != 2:
                errors.append(f"{len(its)} benchmark blocks")
            if blocks < 2:
                errors.append(f"{blocks} NPU stats blocks")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, repeat=repeat, warmup=repeat == 0, name=name, command=command,
                                         wall_s=wall, before=before, after=after, iterations=its, stats_blocks=blocks,
                                         errors=errors))
            save()
            print(f"{name}: " + " | ".join(f"it{i + 1} dec {it['decode_tps']} pre {it['prefill_tps']}"
                                           for i, it in enumerate(its)) + f" blocks={blocks} errors={errors}", flush=True)
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
