#!/usr/bin/env python3
"""GPU frequency during the long-context runs of chapter 7 (section 7.2) on the SM8750 phone.

Gemma 4 E2B generic package, GPU, --max_num_tokens 32000, decode 128. Group context repeats the long-context
cases of android_ch7_width.py: prefill 1024, 8192, 16384 and 30000 with --num_iterations=2. Group sustained
keeps the context at 8192 and runs --num_iterations=6, so that the later requests start their decode after a
longer stretch of GPU work at the same context length. Each run records a perfetto trace with the ftrace
events power/gpu_frequency, thermal/thermal_temperature and thermal/cdev_update; the trace starts before the
process (perfetto --background-wait) and stops after it (kill -TERM). The request windows come from the
wall-clock time of each "Running single-turn conversation" log line, the TTFT and the decode time; the
trace's clock snapshot maps boot time to wall-clock time (pftrace_min.py). Rounds interleave the cases:
round 0 is the warmup, rounds 1-3 are measured. Start gate: phone_gate.cool_down_strict. The batch stops if
the thermal status after a run reaches 4. OUT must not exist.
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
import subprocess
import time

import android_bench as ab
import android_ch3_iterations as it
import pftrace_min
import phone_gate

ROUNDS = 4
CASES = ([dict(group="context", prefill=n, iterations=2) for n in (1024, 8192, 16384, 30000)]
         + [dict(group="sustained", prefill=8192, iterations=6)])
REMOTE = "/data/misc/perfetto-traces/ch7-gpufreq.pftrace"
TRACE_CONFIG = """buffers: { size_kb: 32768 fill_policy: RING_BUFFER }
data_sources: {
  config {
    name: "linux.ftrace"
    ftrace_config {
      ftrace_events: "power/gpu_frequency"
      ftrace_events: "thermal/thermal_temperature"
      ftrace_events: "thermal/cdev_update"
    }
  }
}
duration_ms: 900000
"""
REQUEST = re.compile(r"\d\d:\d\d:(\d+\.\d+)\s+\d+ litert_lm_lib\.cc:\d+\] Running single-turn conversation")


def adb(serial, command, timeout=120, stdin=None):
    return subprocess.run(["adb", "-s", serial, "shell", command], input=stdin, capture_output=True,
                          text=True, timeout=timeout)


def start_trace(serial):
    adb(serial, f"rm -f {REMOTE}")
    result = adb(serial, f"perfetto --txt -c - -o {REMOTE} --background-wait", stdin=TRACE_CONFIG)
    pid = result.stdout.strip().splitlines()[-1].strip() if result.stdout.strip() else ""
    if result.returncode != 0 or not pid.isdigit():
        raise RuntimeError(f"perfetto did not start: {result.stdout} {result.stderr}")
    return pid


def stop_trace(serial, pid, local):
    adb(serial, f"kill -TERM {pid}; while kill -0 {pid} 2>/dev/null; do sleep 0.2; done")
    last, stable = -1, 0
    for _ in range(100):                  # wait until the file size stops changing
        out = adb(serial, f"stat -c %s {REMOTE} 2>/dev/null").stdout.strip()
        size = int(out) if out.isdigit() else -1
        stable = stable + 1 if size == last and size > 0 else 0
        if stable >= 2:
            break
        last = size
        time.sleep(0.5)
    subprocess.run(["adb", "-s", serial, "pull", REMOTE, str(local)], capture_output=True, timeout=120, check=True)
    adb(serial, f"rm -f {REMOTE}")


def windows(output, iterations):
    """Wall-clock prefill and decode windows of each request."""
    starts = [float(s) for s in REQUEST.findall(output)]
    result = []
    for start, values in zip(starts, iterations):
        ttft = values["ttft_s"]
        decode_s = values["decode_count"] / values["decode_tps"]
        result.append({"prefill": (start, start + ttft), "decode": (start + ttft, start + ttft + decode_s)})
    return result


def analyse(trace_path, output, iterations):
    trace = pftrace_min.read(trace_path)
    per_request = []
    first = None
    for w in windows(output, iterations):
        first = first if first is not None else w["prefill"][0]
        row = {"busy_before_decode_s": round(w["decode"][0] - first, 2)}
        for phase in ("prefill", "decode"):
            f = pftrace_min.freq_in(trace, *w[phase])
            row[f"{phase}_freq"] = None if f is None else {k: round(v, 1) for k, v in f.items()}
        temps = [(z, c) for t, z, c in trace["temps"]
                 if w["decode"][0] <= pftrace_min.to_wall(trace, t) <= w["decode"][1]]
        row["decode_max_temp_c"] = {z: max(c for zz, c in temps if zz == z) / 1000 for z in {z for z, _ in temps}}
        per_request.append(row)
    others = [(round(pftrace_min.to_wall(trace, t), 3), f, s) for t, f, s in trace["other"]]
    return {"requests": per_request, "gpu_freq_events": len(trace["gpu_freq"]), "other_events": others[:200]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_ch7_gpufreq.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "iterations_sha256": ab.sha256(it.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__), "pftrace_sha256": ab.sha256(pftrace_min.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm", timeout=600).stdout,
        "perfetto": adb(args.serial, "perfetto --version").stdout.strip(),
        "trace_config": TRACE_CONFIG,
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "width": 32000, "decode": 128,
                     "start_gate": "phone_gate.cool_down_strict: thermal status 0, battery <= 33 C, CPU caps 2400/1958.4 MHz, rest >= 30 s",
                     "stop": "thermal status >= 4 after a run", "prompt": ab.PROMPT},
        "cases": CASES, "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    stopped = None
    for rnd in range(ROUNDS):
        for index, spec in enumerate(CASES):
            case = dict(group=spec["group"], backend="gpu", prefill=spec["prefill"], decode=128, capacity=32000,
                        mtp=False, threads=0, prompt="", model="e2b")
            n_it = spec["iterations"]
            name = f"r{rnd}-{spec['group']}-gpu-w32000-p{spec['prefill']}-i{n_it}"
            before = phone_gate.cool_down_strict(args.serial)
            command = ab.command_line(case).replace("--benchmark=true", f"--benchmark=true --num_iterations={n_it}")
            pid = start_trace(args.serial)
            started = time.monotonic()
            result = ab.shell(args.serial, command + " 2>&1", timeout=3600)
            wall = round(time.monotonic() - started, 3)
            trace_path = args.out / "raw" / f"{name}.pftrace"
            stop_trace(args.serial, pid, trace_path)
            after = ab.device_state(args.serial)
            output = result.stdout + result.stderr
            (args.out / "raw" / f"{name}.log").write_text(output)
            iterations = it.parse(output)
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != n_it:
                errors.append(f"{len(iterations)} benchmark blocks")
            for values in iterations:
                if values["prefill_count"] != case["prefill"] or values["decode_count"] != case["decode"]:
                    errors.append(f"token counts {values['prefill_count']}/{values['decode_count']}")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            try:
                freq = analyse(trace_path, output, iterations)
            except Exception as exc:          # keep the run; the trace stays in raw/ for later analysis
                freq = {"error": repr(exc)}
                errors.append(f"trace analysis: {exc!r}")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=command,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         gpu=freq, errors=errors))
            save()
            parts = []
            for i, v in enumerate(iterations):
                req = freq.get("requests", [])[i] if i < len(freq.get("requests", [])) else {}
                df = (req.get("decode_freq") or {}).get("mean_mhz")
                parts.append(f"it{i + 1} dec {v['decode_tps']} busy {req.get('busy_before_decode_s')} s freq {df}")
            print(f"{name}: " + " | ".join(parts) + f" thermal {after.get('thermal_status')} errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    summary = []
    for index, spec in enumerate(CASES):
        runs = [r for r in manifest["runs"] if r["case_index"] == index and not r["warmup"] and not r["errors"]]
        row = dict(spec, valid_runs=len(runs))
        for i in range(spec["iterations"]):
            for metric in ("decode_tps", "prefill_tps", "ttft_s"):
                series = [r["iterations"][i][metric] for r in runs if r["iterations"][i][metric] is not None]
                row[f"it{i + 1}_{metric}_median"] = statistics.median(series) if series else None
                row[f"it{i + 1}_{metric}_runs"] = ";".join(f"{v:g}" for v in series)
            for key in ("busy_before_decode_s",):
                series = [r["gpu"]["requests"][i][key] for r in runs]
                row[f"it{i + 1}_{key}_median"] = statistics.median(series) if series else None
            for phase in ("prefill", "decode"):
                series = [r["gpu"]["requests"][i][f"{phase}_freq"]["mean_mhz"] for r in runs
                          if r["gpu"]["requests"][i][f"{phase}_freq"]]
                row[f"it{i + 1}_{phase}_freq_mhz_median"] = statistics.median(series) if series else None
                row[f"it{i + 1}_{phase}_freq_mhz_runs"] = ";".join(f"{v:g}" for v in series)
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
