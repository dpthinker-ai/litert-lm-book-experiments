#!/usr/bin/env python3
"""Reserved-width sweep and long contexts on the SM8750 phone (chapter 7, sections 7.2 and 7.3).

Gemma 4 E2B generic package. Group width: prefill 256, decode 128, --max_num_tokens 1024, 2048, 4096
and 8192 on CPU (default 4 threads) and additionally 16384 and 32000 on GPU (32000 is the largest
width the model's placeholder 32003 allows). The CPU stops at 8192: in an earlier attempt
(android-e2b-ch7-width-aborted-v0.17.0) the CPU process at 16384 peaked at about 11 GB and the one at
32000 exited during the first decode call, after which the phone dropped off adb. Group context:
GPU, width 32000, prefill 1024, 8192, 16384 and 30000, decode 128. Each process runs litert_lm_advanced_main with --num_iterations=2 (decision D11:
the second iteration on one engine is the reported reading) and --report_peak_memory_footprint.
Rounds interleave the conditions: round 0 is the warmup, rounds 1-3 are measured. Start gate:
phone_gate.cool_down_strict (thermal status 0, battery <= 33 C, the cool CPU caps, rest >= 30 s).
The batch stops if the thermal status after a run reaches 4. OUT must not exist.
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)


import argparse
import json
from pathlib import Path
import re
import statistics
import time

import android_bench as ab
import android_ch3_iterations as it
import phone_gate

CPU_WIDTHS = (1024, 2048, 4096, 8192)
GPU_WIDTHS = (1024, 2048, 4096, 8192, 16384, 32000)
CONTEXTS = (1024, 8192, 16384, 30000)
ROUNDS = 4
FOOTPRINT = r"Peak private footprint:\s*([0-9.]+)\s*MB"


def cases():
    def case(group, backend, prefill, width):
        return dict(group=group, backend=backend, prefill=prefill, decode=128, capacity=width, mtp=False,
                    threads=0, prompt="", model="e2b")
    return ([case("width", "cpu", 256, w) for w in CPU_WIDTHS] + [case("width", "gpu", 256, w) for w in GPU_WIDTHS]
            + [case("context", "gpu", n, 32000) for n in CONTEXTS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_ch7_width.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "iterations_sha256": ab.sha256(it.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm", timeout=600).stdout,
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "num_iterations": 2,
                     "start_gate": "phone_gate.cool_down_strict: thermal status 0, battery <= 33 C, CPU caps 2400/1958.4 MHz, rest >= 30 s",
                     "stop": "thermal status >= 4 after a run", "prompt": ab.PROMPT},
        "cases": cases(), "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    stopped = None
    for rnd in range(ROUNDS):
        for index, case in enumerate(manifest["cases"]):
            name = f"r{rnd}-{case['group']}-{case['backend']}-w{case['capacity']}-p{case['prefill']}"
            before = phone_gate.cool_down_strict(args.serial)
            command = ab.command_line(case).replace("--benchmark=true", "--benchmark=true --num_iterations=2")
            started = time.monotonic()
            result = ab.shell(args.serial, command + " 2>&1", timeout=3600)
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(args.serial)
            output = result.stdout + result.stderr
            (args.out / "raw" / f"{name}.log").write_text(output)
            iterations = it.parse(output)
            footprints = [float(v) for v in re.findall(FOOTPRINT, output)]
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            for values in iterations:
                if values["prefill_count"] != case["prefill"] or values["decode_count"] != case["decode"]:
                    errors.append(f"token counts {values['prefill_count']}/{values['decode_count']}")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=command,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         peak_footprint_mib=footprints, errors=errors))
            save()
            print(f"{name}: " + " | ".join(
                f"it{i + 1} dec {v['decode_tps']} pre {v['prefill_tps']}" for i, v in enumerate(iterations))
                + f" peak {footprints} thermal {after.get('thermal_status')} errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    summary = []
    for index, case in enumerate(manifest["cases"]):
        runs = [r for r in manifest["runs"] if r["case_index"] == index and not r["warmup"] and not r["errors"]]
        row = {k: case[k] for k in ("group", "backend", "prefill", "decode", "capacity", "model")}
        row["valid_runs"] = len(runs)
        for i in (0, 1):
            for metric in ("decode_tps", "prefill_tps", "ttft_s"):
                series = [r["iterations"][i][metric] for r in runs if r["iterations"][i][metric] is not None]
                row[f"it{i + 1}_{metric}_median"] = statistics.median(series) if series else None
                row[f"it{i + 1}_{metric}_runs"] = ";".join(f"{v:g}" for v in series)
        peaks = [max(r["peak_footprint_mib"]) for r in runs if r["peak_footprint_mib"]]
        row["peak_footprint_mib_median"] = statistics.median(peaks) if peaks else None
        row["peak_footprint_mib_runs"] = ";".join(f"{v:g}" for v in peaks)
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
