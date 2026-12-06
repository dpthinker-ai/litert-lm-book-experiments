#!/usr/bin/env python3
"""Sustained Gemma 4 E2B runs on the SM8750 phone: back-to-back benchmark runs per backend.

For each backend, the runner waits until the phone is cool (thermal status 0 and battery
temperature <= --cool-c, after --min-rest-s), then starts litert_lm_advanced_main (v0.17.0,
same binary and flags as android_bench.py) back to back for --seconds, with no rest between runs.
Each run is prefill 128 and decode 1024 tokens; CPU and GPU use the generic E2B package at a
reserved width of 4096, NPU uses the SM8750 package. After each run it records the benchmark's
prefill and decode throughput, the system thermal status and the HAL temperatures (skin, battery,
and the maximum over the CPU, GPU and NSP sensors). Raw logs are kept. The phone stays on the
power supply that android_bench.py used; power draw is not measured.

Usage: python3 experiments/android_sustained.py --serial SERIAL --backends gpu,npu \
  --seconds 900 --out data/<date>/android-e2b-sustained-v0.17.0
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import csv
import json
import re
import time
from pathlib import Path

import android_bench as ab

TEMP = re.compile(r"Temperature\{mValue=([-0-9.]+), mType=\d+, mName=([A-Za-z0-9_]+)")


def temperatures(serial):
    text = ab.shell(serial, "dumpsys thermalservice").stdout
    hal = text.split("Current temperatures from HAL:")[-1].split("Current cooling devices")[0]
    values = {name: float(value) for value, name in TEMP.findall(hal)}

    def top(prefix):
        group = [v for k, v in values.items() if k.lower().startswith(prefix)]
        return max(group) if group else None

    return {"skin_c": values.get("skin"), "battery_hal_c": values.get("battery"),
            "cpu_max_c": top("cpu"), "gpu_max_c": top("gpu"), "nsp_max_c": top("nsp")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backends", default="gpu,npu")
    parser.add_argument("--seconds", type=float, default=900)
    parser.add_argument("--decode", type=int, default=1024)
    parser.add_argument("--cool-c", type=float, default=36.0)
    parser.add_argument("--max-wait-s", type=float, default=1800)
    parser.add_argument("--min-rest-s", type=float, default=120)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    raw = args.out / "raw"
    raw.mkdir()
    manifest = {
        "runner": {"path": "experiments/android_sustained.py", "sha256": ab.sha256(__file__),
                   "helpers": {"path": "experiments/android_bench.py", "sha256": ab.sha256(ab.__file__)}},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main "
                                        f"*.so model-e2b.litertlm npu/*.so {ab.NPU_MODEL}").stdout,
        "protocol": {"prefill": 128, "decode": args.decode, "seconds_per_backend": args.seconds,
                     "rest_between_runs_s": 0, "start_gate": "thermal status 0 and battery <= cool_c",
                     "cool_c": args.cool_c, "min_rest_s": args.min_rest_s, "prompt": ab.PROMPT},
        "backends": {},
    }
    rows = []
    for backend in args.backends.split(","):
        case = dict(group="sustained", backend=backend, prefill=128, decode=args.decode,
                    capacity=0 if backend == "npu" else 4096, mtp=False, threads=0, prompt="",
                    model="e2b-npu" if backend == "npu" else "e2b", npu_debug=False)
        start_state = ab.cool_down(args.serial, args.cool_c, args.max_wait_s, args.min_rest_s)
        start_state.update(temperatures(args.serial))
        manifest["backends"][backend] = {"command": ab.command_line(case), "start": start_state}
        print(backend, "start", json.dumps(start_state), flush=True)
        t0 = time.monotonic()
        index = 0
        while time.monotonic() - t0 < args.seconds:
            begin = time.monotonic() - t0
            result = ab.shell(args.serial, ab.command_line(case), timeout=900)
            end = time.monotonic() - t0
            output = result.stdout + result.stderr
            name = f"{backend}-{index:03d}"
            (raw / f"{name}.log").write_text(output)
            values, errors = ab.parse(output, result.returncode, case)
            state = ab.device_state(args.serial)
            state.update(temperatures(args.serial))
            row = {"backend": backend, "run": index, "t_start_s": round(begin, 1), "t_end_s": round(end, 1),
                   "prefill_tps": values.get("prefill_tps"), "decode_tps": values.get("decode_tps"),
                   "decode_count": values.get("decode_count"), "errors": ";".join(errors),
                   "thermal_status_after": state["thermal_status"], "battery_temp_after_c": state["battery_temp_c"],
                   **{f"{k}_after": v for k, v in state.items() if k.endswith("_c") and k != "battery_temp_c"}}
            rows.append(row)
            print(json.dumps(row), flush=True)
            index += 1
        manifest["backends"][backend]["runs"] = index
    manifest["finished_utc"] = ab.utc()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with (args.out / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
