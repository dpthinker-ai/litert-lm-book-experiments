#!/usr/bin/env python3
"""Serial v0.20.0 Android benchmarks on one phone; keep raw logs and provenance.

Each case uses one discarded warmup and three measured fresh processes of
litert_lm_advanced_main (android_arm64, built from LiteRT-LM v0.20.0).
Before every run the script waits until the battery temperature is at or
below --cool-c (or --max-wait-s passes) and records battery and thermal state.
OUT must not exist.
"""

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

DEVICE_DIR = "/data/local/tmp/litertlm-v020"
NPU_DIR = DEVICE_DIR + "/npu"  # dispatch library rebuilt at the v0.20.0 LiteRT pin + QAIRT 2.51.1 libraries
NPU_MODEL = "/data/local/tmp/litertlm/model-e2b-npu.litertlm"  # Gemma 4 E2B, litert-community sm8750 package
MODELS = {
    "e4b": DEVICE_DIR + "/model.litertlm",  # Gemma 4 E4B, litert-community generic package
    "e2b": DEVICE_DIR + "/model-e2b.litertlm",  # Gemma 4 E2B, litert-community generic package
    "e2b-npu": NPU_MODEL,
}
ADSP_PATH = NPU_DIR + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/odm/lib/rfsa/adsp;/system/lib/rfsa/adsp"
PROMPT = "Write a short story about the ocean."
CONVERSATION_PROMPTS = {
    "creative": "Write a 100-word story about a robot learning to paint.",
    "code": "Write a Python function that computes the fibonacci sequence, then explain how it works.",
}
METRICS = {
    "init_ms": r"Init Total:\s*([0-9.]+)\s*ms",
    "ttft_s": r"Time to first token:\s*([0-9.]+)\s*s",
    "prefill_tps": r"Prefill Speed:\s*([0-9.]+)\s*tokens/sec",
    "decode_tps": r"Decode Speed:\s*([0-9.]+)\s*tokens/sec",
    # Printed as "MB" but computed as bytes/1024/1024 from peak RSS plus swap.
    "peak_rss_swap_mib": r"Peak private footprint:\s*([0-9.]+)\s*MB",
}
OPTIONAL = {"mtp_success_rate": r"MTP Drafter - Success rate:\s*([0-9.]+)"}


def cases(groups):
    result = []

    def add(group, backend, prefill, decode=128, capacity=8192, mtp=False, threads=0, prompt="",
            model="e4b", npu_debug=False):
        result.append(dict(group=group, backend=backend, prefill=prefill, decode=decode,
                           capacity=capacity, mtp=mtp, threads=threads, prompt=prompt, model=model,
                           npu_debug=npu_debug))

    if "baseline" in groups:
        for backend in ("cpu", "gpu"):
            for prefill in (256, 1024, 4096):
                add("baseline", backend, prefill)
    if "mtp" in groups:
        # The baseline 1024 cases supply the speculative-decoding-off condition.
        for backend in ("cpu", "gpu"):
            add("mtp", backend, 1024, mtp=True)
    if "conversation" in groups:
        # Conversation path (chat template), decode until the model stop token.
        for prompt in CONVERSATION_PROMPTS:
            for backend in ("gpu", "cpu"):
                for mtp in (False, True):
                    add("conversation", backend, 0, decode=0, mtp=mtp, prompt=prompt)
    if "npu" in groups:
        # Capacity 0 lets benchmark mode size the context to prefill + decode.
        for prefill in (128, 1024):
            add("npu", "npu", prefill, capacity=0, model="e2b-npu")
    if "e2b" in groups:
        # One model on all three backends: the generic E2B package on CPU and GPU, the SM8750
        # package on NPU. The NPU package fixes its KV cache at 4096 positions, so CPU and GPU
        # reserve 4096 too. (Capacity 0 gives 256 at prefill 128, and the generic package then
        # fails to allocate tensors while preparing prefill_128.) CPU also runs at 8 threads.
        # NPU keeps the npu group's flags.
        for prefill in (128, 1024):
            add("e2b", "cpu", prefill, capacity=4096, model="e2b")
            add("e2b", "cpu", prefill, capacity=4096, threads=8, model="e2b")
            add("e2b", "gpu", prefill, capacity=4096, model="e2b")
            add("e2b", "npu", prefill, capacity=0, model="e2b-npu")
    if "threads" in groups:
        for threads in (1, 2, 4, 8):
            add("threads", "cpu", 1024, threads=threads)
    if "e2b-main" in groups:
        # Chapter 5 batch for Gemma 4 E2B (ROADMAP 3.2): CPU (default 4 threads) and GPU with the
        # generic package at capacity 4096, NPU with the SM8750 package and the npu group's flags.
        # The long input is 3072 so that prefill + decode fits the NPU package's 4096 KV length.
        for prefill in (256, 1024, 3072):
            add("e2b-main", "cpu", prefill, capacity=4096, model="e2b")
            add("e2b-main", "gpu", prefill, capacity=4096, model="e2b")
            add("e2b-main", "npu", prefill, capacity=0, model="e2b-npu")
    if "e2b-npu-stages" in groups:
        # Same NPU conditions as e2b-main, with --enable_npu_debug_logging so that the v0.17.0 NPU
        # executor logs its own per-stage latency totals when the session is reset
        # (runtime/executor/llm_litert_npu_compiled_model_executor.cc:1735).
        for prefill in (256, 1024, 3072):
            add("e2b-npu-stages", "npu", prefill, capacity=0, model="e2b-npu", npu_debug=True)
    if "e2b-threads" in groups:
        for threads in (1, 2, 4, 8):
            add("e2b-threads", "cpu", 1024, capacity=4096, threads=threads, model="e2b")
    return result


def run(argv, check=False, timeout=None):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError(f"{argv}: {result.stderr.strip()}")
    return result


ADB = shutil.which("adb") or str(Path.home() / "Library/Android/sdk/platform-tools/adb")


def adb(serial, *args, check=False, timeout=None):
    return run([ADB, "-s", serial, *args], check=check, timeout=timeout)


def shell(serial, command, check=False, timeout=None):
    return adb(serial, "shell", command, check=check, timeout=timeout)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def device_state(serial):
    battery = shell(serial, "dumpsys battery").stdout
    thermal = shell(serial, "dumpsys thermalservice").stdout

    def pick(pattern, text):
        match = re.search(pattern, text)
        return match.group(1).strip() if match else None

    temp = pick(r"temperature:\s*(\d+)", battery)
    return {
        "time_utc": utc(),
        "battery_level": pick(r"level:\s*(\d+)", battery),
        "battery_temp_c": int(temp) / 10 if temp else None,
        "battery_status": pick(r"status:\s*(\d+)", battery),
        "ac_powered": pick(r"AC powered:\s*(\w+)", battery),
        "usb_powered": pick(r"USB powered:\s*(\w+)", battery),
        "thermal_status": pick(r"Thermal Status:\s*(\d+)", thermal),
    }


def cool_down(serial, cool_c, max_wait_s, min_rest_s=0.0):
    """Rest at least min_rest_s, then wait for thermal status 0 and battery temp <= cool_c."""
    start = time.monotonic()
    time.sleep(min_rest_s)
    state = device_state(serial)

    def hot(s):
        return ((s["battery_temp_c"] is not None and s["battery_temp_c"] > cool_c)
                or s["thermal_status"] != "0")

    while hot(state) and time.monotonic() - start < max_wait_s:
        time.sleep(15)
        state = device_state(serial)
    state["waited_s"] = round(time.monotonic() - start, 1)
    state["gate_met"] = not hot(state)
    return state


def command_line(case):
    flags = [
        f"--backend={case['backend']}", f"--model_path={MODELS[case['model']]}", "--benchmark=true",
        f"--benchmark_prefill_tokens={case['prefill']}",
        f"--benchmark_decode_tokens={case['decode']}",
        "--report_peak_memory_footprint=true",
        f"--enable_speculative_decoding={'true' if case['mtp'] else 'false'}",
    ]
    if case["capacity"]:
        flags.append(f"--max_num_tokens={case['capacity']}")
    if case["threads"]:
        flags.append(f"--num_cpu_threads={case['threads']}")
    if case.get("npu_debug"):
        flags.append("--enable_npu_debug_logging=true")
    env = f"LD_LIBRARY_PATH={DEVICE_DIR}"
    if case["backend"] == "npu":
        flags.append(f"--litert_dispatch_lib_dir={NPU_DIR}")
        env = f"LD_LIBRARY_PATH={DEVICE_DIR}:{NPU_DIR} ADSP_LIBRARY_PATH='{ADSP_PATH}'"
    joined = " ".join(flags)
    return (f"cd {DEVICE_DIR} && {env} ./litert_lm_advanced_main "
            f"{joined} --input_prompt='{prompt_for(case)}'")


def prompt_for(case):
    if case["group"] == "conversation":
        return CONVERSATION_PROMPTS[case["prompt"]]
    return PROMPT


def parse(output, returncode, case):
    errors = []
    values = {}
    if returncode != 0:
        errors.append(f"process exit {returncode}")
    for name, pattern in METRICS.items():
        found = re.findall(pattern, output)
        if len(found) != 1:
            errors.append(f"{name}: {len(found)} matches")
            continue
        values[name] = float(found[0])
        if values[name] <= 0:
            errors.append(f"{name} not positive")
    for label, expected in (("Prefill", case["prefill"]), ("Decode", case["decode"])):
        counts = [int(c) for c in re.findall(rf"{label} Turn \d+: Processed (\d+) tokens", output)]
        values[f"{label.lower()}_count"] = counts[0] if len(counts) == 1 else None
        if len(counts) != 1:
            errors.append(f"{label} turns {counts}")
        elif label == "Prefill" and expected and counts[0] != expected:
            errors.append(f"prefill count {counts[0]} != {expected}")
        elif label == "Decode" and expected and (counts[0] < expected if case["mtp"] else counts[0] != expected):
            errors.append(f"decode count {counts[0]} vs {expected}")
    for name, pattern in OPTIONAL.items():
        found = re.findall(pattern, output)
        if found:
            values[name] = float(found[-1])
    if re.search(r"^(?:ERROR:|E\d{4}\s|F\d{4}\s)", output, re.MULTILINE):
        errors.append("native error line in output")
    return values, errors


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", default="baseline,mtp,threads")
    parser.add_argument("--cool-c", type=float, default=36.0)
    parser.add_argument("--max-wait-s", type=float, default=900)
    parser.add_argument("--min-rest-s", type=float, default=30)
    args = parser.parse_args()
    groups = set(args.groups.split(","))
    args.out.mkdir(parents=True)
    raw = args.out / "raw"
    raw.mkdir()
    hashed = ["*.so", "litert_lm_advanced_main", "model.litertlm"]
    if groups & {"e2b", "e2b-main", "e2b-threads"}:
        hashed.append("model-e2b.litertlm")
    if groups & {"npu", "e2b", "e2b-main", "e2b-npu-stages"}:
        hashed += ["npu/*.so", NPU_MODEL]

    props = {}
    for prop in ("ro.product.manufacturer", "ro.product.model", "ro.soc.manufacturer",
                 "ro.soc.model", "ro.board.platform", "ro.build.version.release",
                 "ro.build.version.sdk", "ro.build.fingerprint"):
        props[prop] = shell(args.serial, f"getprop {prop}").stdout.strip()
    manifest = {
        "runner": {"path": "experiments/android_bench.py", "sha256": sha256(__file__)},
        "started_utc": utc(),
        "serial": args.serial,
        "device": props,
        "meminfo_head": shell(args.serial, "head -3 /proc/meminfo").stdout,
        "kernel": shell(args.serial, "uname -a").stdout.strip(),
        "device_files_sha256": shell(args.serial, f"cd {DEVICE_DIR} && sha256sum {' '.join(hashed)}").stdout,
        "protocol": {"warmups_per_case": 1, "repetitions": 3,
                     "order": "listed cases, serial fresh processes",
                     "prompt": PROMPT, "cool_c": args.cool_c, "max_wait_s": args.max_wait_s,
                     "min_rest_s": args.min_rest_s,
                     "start_gate": "thermal status 0 and battery temperature <= cool_c"},
        "cases": cases(groups),
        "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    summary = []
    for index, case in enumerate(manifest["cases"]):
        measured = []
        for repeat in range(4):
            name = (f"{index:02d}-{case['group']}{('-' + case['prompt']) if case['prompt'] else ''}-{case['backend']}-p{case['prefill']}"
                    f"-k{case['capacity']}-t{case['threads']}-mtp{int(case['mtp'])}-r{repeat}")
            before = cool_down(args.serial, args.cool_c, args.max_wait_s, args.min_rest_s)
            started = time.monotonic()
            result = shell(args.serial, command_line(case) + " 2>&1", timeout=1800)
            wall = round(time.monotonic() - started, 3)
            after = device_state(args.serial)
            (raw / f"{name}.log").write_text(result.stdout + result.stderr)
            values, errors = parse(result.stdout + result.stderr, result.returncode, case)
            record = dict(case_index=index, repeat=repeat, warmup=repeat == 0, name=name,
                          wall_s=wall, before=before, after=after, values=values, errors=errors)
            manifest["runs"].append(record)
            save()
            print(f"{name}: {values} errors={errors} temp {before['battery_temp_c']}->{after['battery_temp_c']}", flush=True)
            if repeat and not errors:
                measured.append(values)
        row = dict(case)
        row["valid_runs"] = len(measured)
        for metric in list(METRICS) + list(OPTIONAL) + ["prefill_count", "decode_count"]:
            series = [v[metric] for v in measured if v.get(metric) is not None]
            row[f"{metric}_median"] = statistics.median(series) if series else None
            row[f"{metric}_runs"] = ";".join(f"{v:g}" for v in series if v is not None)
        summary.append(row)
        with (args.out / "summary.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    manifest["finished_utc"] = utc()
    save()


if __name__ == "__main__":
    main()
