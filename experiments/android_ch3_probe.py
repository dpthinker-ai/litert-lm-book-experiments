#!/usr/bin/env python3
"""Follow-up probes for chapter 3 on the SM8750 phone (LiteRT-LM v0.20.0, Gemma 4 E2B).

Two questions from the first chapter 3 batch (android_ch3.py):
  cpu-cache   Why does the CPU backend run slower and use more memory with the weight cache
              disabled? Conditions: nocache (":nocache"), file (the cache the P runs wrote),
              memory (":memory", an in-memory XNNPACK weight cache), and nocache with a 60 s
              pause between engine load and the first request (a hot CPU after the long
              packing would slow the requests; a memory cause would not recover).
  gpu-first   Why does the first decode step on the GPU take longer than the others?
              Conditions: GPU sampler vs CPU sampler (the same client and libraries, minus the
              two top-k sampler libraries, so the runtime falls back to CPU sampling), each with
              a new Session per request or one Session for all requests.

Every process runs the probe client experiments/ch3_probe.cc (C API only, runtime unmodified).
Each condition gets 1 warmup round and 3 measured rounds; rounds interleave the conditions.
Before every process the script rests at least 30 s and waits for thermal status 0 and a battery
temperature of at most 36 C. While a process runs, the host samples the CPU frequencies (current
and cap of both clusters) and the thermal HAL temperatures about once per second. OUT must not
exist.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import threading
import time

import android_bench as ab

MODEL = ab.MODELS["e2b"]
MODEL_SHA256 = "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c"
GPU_DIR = ab.DEVICE_DIR + "/ch3-capi"                 # C API bundle with the GPU sampler libraries
CPU_SAMPLER_DIR = ab.DEVICE_DIR + "/ch3-capi-cpusampler"  # same bundle without them
SAMPLER_LIBS = ("libLiteRtTopKOpenClSampler.so", "libLiteRtTopKWebGpuSampler.so")
PROBE = Path("tmp/v020-android/ch3-probe/ch3_probe")
PROMPT_FILE = Path("experiments/m3_prompt.txt")
FILE_CACHE_CPU = ab.DEVICE_DIR + "/ch3-cache/cpu-p3"
GPU_CACHE = ab.DEVICE_DIR + "/m3-cache"
FREQ = ("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq "
        "/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq "
        "/sys/devices/system/cpu/cpufreq/policy6/scaling_cur_freq "
        "/sys/devices/system/cpu/cpufreq/policy6/scaling_max_freq")

CONDITIONS = {
    "cpu-cache": [
        # name, directory, backend, cache dir, requests, session mode, pause after load, between
        ("cpu-nocache", GPU_DIR, "cpu", ":nocache", 2, "new", 0, 0),
        ("cpu-file", GPU_DIR, "cpu", FILE_CACHE_CPU, 2, "new", 0, 0),
        ("cpu-memory", GPU_DIR, "cpu", ":memory", 2, "new", 0, 0),
        ("cpu-nocache-pause60", GPU_DIR, "cpu", ":nocache", 2, "new", 60000, 0),
    ],
    "gpu-first": [
        ("gpu-gpusampler-new", GPU_DIR, "gpu", GPU_CACHE, 5, "new", 0, 0),
        ("gpu-cpusampler-new", CPU_SAMPLER_DIR, "gpu", GPU_CACHE, 5, "new", 0, 0),
        ("gpu-gpusampler-same", GPU_DIR, "gpu", GPU_CACHE, 5, "same", 0, 0),
        ("gpu-cpusampler-same", CPU_SAMPLER_DIR, "gpu", GPU_CACHE, 5, "same", 0, 0),
    ],
}


def sha256_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(serial, manifest):
    bundle = Path("tmp/v017-android/capi-bundle")
    libs = sorted(f for f in bundle.iterdir() if f.suffix == ".so")
    expected = {f.name: sha256_bytes(f) for f in libs}
    expected["ch3_probe"] = sha256_bytes(PROBE)
    for directory, skip in ((GPU_DIR, ()), (CPU_SAMPLER_DIR, SAMPLER_LIBS)):
        ab.shell(serial, f"mkdir -p {directory}", check=True)
        for lib in libs:
            if lib.name in skip:
                continue
            ab.adb(serial, "push", str(lib), f"{directory}/{lib.name}", check=True, timeout=300)
        for name in skip:  # the CPU-sampler directory must not contain the sampler libraries
            ab.shell(serial, f"rm -f {directory}/{name}")
        ab.adb(serial, "push", str(PROBE), f"{directory}/ch3_probe", check=True)
        ab.adb(serial, "push", str(PROMPT_FILE), f"{directory}/prompt.txt", check=True)
        listing = ab.shell(serial, f"cd {directory} && sha256sum *.so ch3_probe", check=True).stdout
        observed = {l.split()[1]: l.split()[0] for l in listing.splitlines() if l.strip()}
        for name, digest in expected.items():
            if name in skip:
                if name in observed:
                    raise RuntimeError(f"{name} must be absent from {directory}")
            elif observed.get(name) != digest:
                raise RuntimeError(f"hash mismatch for {directory}/{name}")
        manifest["directories"][directory] = observed
    manifest["probe"] = {"binary_sha256": expected["ch3_probe"],
                         "source_sha256": sha256_bytes("experiments/ch3_probe.cc"),
                         "prompt_sha256": sha256_bytes(PROMPT_FILE)}


def sampler_loop(serial, directory, stop, out):
    command = (f"LD_LIBRARY_PATH={directory} {directory}/ch3_probe --clock; cat {FREQ}; "
               "dumpsys thermalservice | sed -n '/Current temperatures from HAL/,/Current cooling/p'")
    with out.open("w") as stream:
        while not stop.is_set():
            started = time.monotonic()
            result = ab.shell(serial, command, timeout=20)
            lines = result.stdout.splitlines()
            record = {"host_monotonic": started, "returncode": result.returncode}
            try:
                record["device_ns"] = int(lines[0])
                record["freq_khz"] = {"policy0_cur": int(lines[1]), "policy0_max": int(lines[2]),
                                      "policy6_cur": int(lines[3]), "policy6_max": int(lines[4])}
            except (IndexError, ValueError):
                record["raw"] = result.stdout[:2000]
            record["temps"] = {n: float(v) for v, n in
                               re.findall(r"mValue=([\d.]+), mType=\d+, mName=([^,}]+)", result.stdout)}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            stop.wait(max(0.0, 1.0 - (time.monotonic() - started)))


def run_process(serial, out, name, cond, cool):
    _, directory, backend, cache_dir, requests, mode, pause_load, pause_between = cond
    events = f"{directory}/{name}.jsonl"
    command = (f"cd {directory} && LD_LIBRARY_PATH={directory} ./ch3_probe {MODEL} {backend} "
               f"{cache_dir} {directory}/prompt.txt {events} {requests} {mode} "
               f"{pause_load} {pause_between}")
    before = cool()
    stop = threading.Event()
    thread = threading.Thread(target=sampler_loop,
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
        "xnnpack_cache_loaded": output.count("XNNPack weight cache loaded from"),
        "gpu_context_from_serialized": output.count("Initialized InferenceContext from serialized data"),
        "gpu_sampler_fallback": output.count("GPU sampler unavailable. Falling back to CPU sampling"),
    }
    return dict(name=name, command=command, wall_s=wall, returncode=result.returncode,
                before=before, after=after, markers=markers,
                events_sha256=sha256_bytes(out / "raw" / f"{name}.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", default="cpu-cache,gpu-first")
    parser.add_argument("--rounds", type=int, default=4, help="first round is the warmup")
    parser.add_argument("--cool-c", type=float, default=36.0)
    parser.add_argument("--max-wait-s", type=float, default=900)
    parser.add_argument("--min-rest-s", type=float, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    device_model = ab.shell(args.serial, f"sha256sum {MODEL}", timeout=300).stdout.split()[0]
    if device_model != MODEL_SHA256:
        raise RuntimeError("model sha256 mismatch")
    manifest = {
        "runner": {"path": "experiments/android_ch3_probe.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device": {p: ab.shell(args.serial, f"getprop {p}").stdout.strip()
                   for p in ("ro.soc.model", "ro.build.version.release", "ro.build.fingerprint")},
        "model": {"path": MODEL, "sha256": device_model},
        "protocol": {"groups": args.groups, "rounds": args.rounds, "warmup_rounds": 1,
                     "cool_c": args.cool_c, "min_rest_s": args.min_rest_s,
                     "start_gate": "thermal status 0 and battery temperature <= cool_c",
                     "conditions": {g: [list(c) for c in CONDITIONS[g]] for g in args.groups.split(",")}},
        "directories": {}, "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    def cool():
        return ab.cool_down(args.serial, args.cool_c, args.max_wait_s, args.min_rest_s)

    prepare(args.serial, manifest)
    save()
    for group in args.groups.split(","):
        for round_index in range(args.rounds):
            for cond in CONDITIONS[group]:
                name = f"{cond[0]}-r{round_index}"
                record = run_process(args.serial, args.out, name, cond, cool)
                record.update(group=group, condition=cond[0], round=round_index,
                              warmup=round_index == 0)
                manifest["runs"].append(record)
                save()
                print(f"{name}: exit={record['returncode']} markers={record['markers']} "
                      f"wall={record['wall_s']} temp {record['before']['battery_temp_c']}->"
                      f"{record['after']['battery_temp_c']}", flush=True)
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
