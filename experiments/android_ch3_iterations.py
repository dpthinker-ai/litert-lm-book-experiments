#!/usr/bin/env python3
"""Two benchmark iterations per process on the SM8750 phone (chapter 3 follow-up).

The chapter 5 batch (android_bench.py, group e2b-main) ran one benchmark iteration per fresh
process, so any one-time work that the runtime defers to the first prefill or decode call is
counted in that iteration's throughput. Here litert_lm_advanced_main runs the same conditions
with --num_iterations=2: both iterations share one engine, and each creates its own
conversation. Iteration 1 reproduces the chapter 5 measurement; iteration 2 shows the same
request once the one-time work is done. Conditions: Gemma 4 E2B, prefill 256, 1024 and 3072,
decode 128; CPU (default 4 threads) and GPU with the generic package at width 4096, NPU with the
SM8750 package. 1 warmup + 3 measured fresh processes per condition. Start gate:
phone_gate.cool_down_strict (thermal status 0, battery <= 33 C, the cool CPU caps). OUT must not exist.
"""

import argparse
import json
from pathlib import Path
import re
import statistics
import time

import android_bench as ab
import phone_gate

METRICS = {
    "init_ms": r"Init Total:\s*([0-9.]+)\s*ms",
    "ttft_s": r"Time to first token:\s*([0-9.]+)\s*s",
    "prefill_tps": r"Prefill Speed:\s*([0-9.]+)\s*tokens/sec",
    "decode_tps": r"Decode Speed:\s*([0-9.]+)\s*tokens/sec",
}


def cases():
    result = []
    for prefill in (256, 1024, 3072):
        for backend, model, capacity in (("cpu", "e2b", 4096), ("gpu", "e2b", 4096), ("npu", "e2b-npu", 0)):
            result.append(dict(group="iterations", backend=backend, prefill=prefill, decode=128,
                               capacity=capacity, mtp=False, threads=0, prompt="", model=model))
    return result


def parse(output):
    """Split the log into one block per BenchmarkInfo and read every metric in each."""
    blocks = output.split("BenchmarkInfo:")[1:]
    parsed = []
    for block in blocks:
        values = {}
        for name, pattern in METRICS.items():
            found = re.findall(pattern, block)
            values[name] = float(found[0]) if found else None
        counts = re.findall(r"(Prefill|Decode) Turn \d+: Processed (\d+) tokens", block)
        values["prefill_count"] = next((int(n) for k, n in counts if k == "Prefill"), None)
        values["decode_count"] = next((int(n) for k, n in counts if k == "Decode"), None)
        parsed.append(values)
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_ch3_iterations.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm {ab.NPU_MODEL}", timeout=600).stdout,
        "protocol": {"warmups_per_case": 1, "repetitions": 3, "num_iterations": 2,
                     "start_gate": "phone_gate.cool_down_strict: thermal status 0, battery <= 33 C, CPU caps 2400/1958.4 MHz, rest >= 30 s",
                     "prompt": ab.PROMPT},
        "cases": cases(), "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    summary = []
    for index, case in enumerate(manifest["cases"]):
        measured = []
        for repeat in range(4):
            name = f"{index:02d}-{case['backend']}-p{case['prefill']}-r{repeat}"
            before = phone_gate.cool_down_strict(args.serial)
            command = ab.command_line(case).replace("--benchmark=true", "--benchmark=true --num_iterations=2")
            started = time.monotonic()
            result = ab.shell(args.serial, command + " 2>&1", timeout=1800)
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(args.serial)
            output = result.stdout + result.stderr
            (args.out / "raw" / f"{name}.log").write_text(output)
            iterations = parse(output)
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            for it in iterations:
                if it["prefill_count"] != case["prefill"] or it["decode_count"] != case["decode"]:
                    errors.append(f"token counts {it['prefill_count']}/{it['decode_count']}")
            record = dict(case_index=index, repeat=repeat, warmup=repeat == 0, name=name,
                          command=command, wall_s=wall, before=before, after=after,
                          iterations=iterations, errors=errors)
            manifest["runs"].append(record)
            save()
            print(f"{name}: " + " | ".join(
                f"it{i + 1} dec {it['decode_tps']} pre {it['prefill_tps']} ttft {it['ttft_s']}"
                for i, it in enumerate(iterations)) + f" errors={errors}", flush=True)
            if not before.get("gate_met"):
                errors.append("start gate not met")
            if repeat and not errors:
                measured.append(iterations)
        row = {k: case[k] for k in ("backend", "prefill", "decode", "capacity", "model")}
        row["valid_runs"] = len(measured)
        for i in (0, 1):
            for metric in ("decode_tps", "prefill_tps", "ttft_s"):
                series = [m[i][metric] for m in measured if m[i][metric] is not None]
                row[f"it{i + 1}_{metric}_median"] = statistics.median(series) if series else None
                row[f"it{i + 1}_{metric}_runs"] = ";".join(f"{v:g}" for v in series)
        summary.append(row)
        (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
