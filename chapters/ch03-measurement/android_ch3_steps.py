#!/usr/bin/env python3
"""Measure the first decode steps on the SM8750 GPU directly (chapter 3 follow-up).

The streaming detokenizer releases text one step late, so the first text callback marks the end
of the second decode step. Here each request is capped at 1, 2 or 3 output tokens
(ch3_probe.cc, tenth argument): the decode call then returns after that many steps, and the
decode call's duration measures them. Conditions: GPU sampler and CPU sampler (the bundle without
the two top-k sampler libraries), a new Session per request, 5 requests per process. Each
condition gets 1 warmup round and 3 measured rounds; rounds interleave the conditions. The start
gate is phone_gate.cool_down_strict (thermal status 0, battery <= 33 C, the cool CPU caps);
the resource sampling is that of android_ch3_probe.py. OUT must not exist.
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)


import argparse
import json
from pathlib import Path
import threading
import time

import android_bench as ab
import android_ch3_probe as probe
import phone_gate

PROBE_V2 = Path("tmp/v017-android/ch3-probe/ch3_probe_v2")
CONDITIONS = [
    (f"gpu-{sampler}-max{n}", directory, n)
    for n in (1, 2, 3)
    for sampler, directory in (("gpusampler", probe.GPU_DIR), ("cpusampler", probe.CPU_SAMPLER_DIR))
]


def run_process(serial, out, name, directory, max_output, cool):
    events = f"{directory}/{name}.jsonl"
    command = (f"cd {directory} && LD_LIBRARY_PATH={directory} ./ch3_probe {probe.MODEL} gpu "
               f"{probe.GPU_CACHE} {directory}/prompt.txt {events} 5 new 0 0 {max_output}")
    before = cool()
    stop = threading.Event()
    thread = threading.Thread(target=probe.sampler_loop,
                              args=(serial, directory, stop, out / "raw" / f"{name}.resources.jsonl"))
    thread.start()
    started = time.monotonic()
    result = ab.shell(serial, command + " 2>&1", timeout=1800)
    wall = round(time.monotonic() - started, 3)
    stop.set()
    thread.join()
    after = ab.device_state(serial)
    output = result.stdout + result.stderr
    (out / "raw" / f"{name}.log").write_text(output)
    ab.adb(serial, "pull", events, str(out / "raw" / f"{name}.jsonl"), check=True)
    markers = {
        "gpu_context_from_serialized": output.count("Initialized InferenceContext from serialized data"),
        "gpu_sampler_fallback": output.count("GPU sampler unavailable. Falling back to CPU sampling"),
    }
    return dict(name=name, command=command, wall_s=wall, returncode=result.returncode,
                before=before, after=after, markers=markers,
                events_sha256=probe.sha256_bytes(out / "raw" / f"{name}.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4, help="first round is the warmup")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    binary = probe.sha256_bytes(PROBE_V2)
    for directory in (probe.GPU_DIR, probe.CPU_SAMPLER_DIR):
        ab.adb(args.serial, "push", str(PROBE_V2), f"{directory}/ch3_probe", check=True)
        observed = ab.shell(args.serial, f"sha256sum {directory}/ch3_probe", check=True).stdout.split()[0]
        if observed != binary:
            raise RuntimeError(f"probe hash mismatch in {directory}")
        present = ab.shell(args.serial, f"ls {directory}").stdout.split()
        has_sampler = any(lib in present for lib in probe.SAMPLER_LIBS)
        if has_sampler != (directory == probe.GPU_DIR):
            raise RuntimeError(f"unexpected sampler libraries in {directory}")
    manifest = {
        "runner": {"path": "experiments/android_ch3_steps.py", "sha256": ab.sha256(__file__),
                   "probe_runner_sha256": ab.sha256(probe.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "probe": {"binary_sha256": binary, "source_sha256": probe.sha256_bytes("common/ch3_probe.cc")},
        "protocol": {"rounds": args.rounds, "warmup_rounds": 1, "requests_per_process": 5,
                     "session_mode": "new", "cache_dir": probe.GPU_CACHE,
                     "start_gate": "phone_gate.cool_down_strict: thermal status 0, battery <= 33 C, CPU caps 2400/1958.4 MHz, rest >= 30 s",
                     "conditions": [list(c) for c in CONDITIONS]},
        "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    def cool():
        return phone_gate.cool_down_strict(args.serial)

    save()
    for round_index in range(args.rounds):
        for name, directory, max_output in CONDITIONS:
            run_name = f"{name}-r{round_index}"
            record = run_process(args.serial, args.out, run_name, directory, max_output, cool)
            record.update(condition=name, max_output=max_output, round=round_index,
                          warmup=round_index == 0)
            manifest["runs"].append(record)
            save()
            print(f"{run_name}: exit={record['returncode']} markers={record['markers']} "
                  f"wall={record['wall_s']}", flush=True)
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
