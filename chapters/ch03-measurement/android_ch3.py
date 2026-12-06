#!/usr/bin/env python3
"""Chapter 3 measurements on the SM8750 phone with LiteRT-LM v0.17.0 and Gemma 4 E2B.

Group "cache": litert_lm_advanced_main in benchmark mode (prefill 256, decode 128, width 4096,
MTP off; CPU at the default 4 threads, and GPU), with three backend-cache states. Every run is a
fresh process.
  P  each run gets a new, empty --cache_dir, so the run has to generate the cache files;
  N  --disable_cache=true, so no cache is read or written;
  W  --cache_dir pointing at the directory the last P run filled.
P runs first (1 warmup + 3 measured); then N and W alternate (1 warmup pair + 3 measured pairs).
Cache hits are judged from the log: "XNNPack weight cache loaded from" (CPU) and
"Initialized InferenceContext from serialized data" (GPU). The cache directory is listed after
every P and W run so that rewrites are visible.

Group "first-text": the C API client m3_observe (common/m3_observe.cc, unchanged) on the
GPU, 1 warmup process + 3 measured processes, 5 requests each, no memory sampling. The warmup
process leaves the client's GPU cache in place for the measured ones.

Before every process the script rests at least 30 s and waits for thermal status 0 and a battery
temperature of at most 36 C (android_bench.cool_down). OUT must not exist.
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)


import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

import android_bench as ab

MODEL = ab.MODELS["e2b"]
MODEL_SHA256 = "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c"
CACHE_ROOT = ab.DEVICE_DIR + "/ch3-cache"
CAPI_DIR = ab.DEVICE_DIR + "/ch3-capi"
BUNDLE = Path("tmp/v017-android/capi-bundle")
PROMPT_FILE = Path("experiments/m3_prompt.txt")
MARKERS = {
    "xnnpack_cache_loaded": "XNNPack weight cache loaded from",
    "gpu_context_from_serialized": "Initialized InferenceContext from serialized data",
}


def bench_command(backend, cache_flag):
    flags = [
        f"--backend={backend}", f"--model_path={MODEL}", "--benchmark=true",
        "--benchmark_prefill_tokens=256", "--benchmark_decode_tokens=128",
        "--report_peak_memory_footprint=true", "--enable_speculative_decoding=false",
        "--max_num_tokens=4096", cache_flag,
    ]
    return (f"cd {ab.DEVICE_DIR} && LD_LIBRARY_PATH={ab.DEVICE_DIR} ./litert_lm_advanced_main "
            f"{' '.join(flags)} --input_prompt='{ab.PROMPT}'")


def list_dir(serial, path):
    return ab.shell(serial, f"ls -l --full-time {path}").stdout


def cache_runs(serial, out, manifest, save, cool):
    raw = out / "raw"
    for backend in ("cpu", "gpu"):
        plan = [("P", r, f"--cache_dir={CACHE_ROOT}/{backend}-p{r}") for r in range(4)]
        filled = f"{CACHE_ROOT}/{backend}-p3"
        for r in range(4):
            plan += [("N", r, "--disable_cache=true"), ("W", r, f"--cache_dir={filled}")]
        for state, repeat, flag in plan:
            name = f"cache-{backend}-{state}-r{repeat}"
            directory = flag.split("=", 1)[1] if flag.startswith("--cache_dir") else None
            if state == "P":
                listing = ab.shell(serial, f"ls -A {directory} 2>/dev/null").stdout.strip()
                if listing:
                    raise RuntimeError(f"{directory} is not empty")
                ab.shell(serial, f"mkdir -p {directory}", check=True)
            before = cool()
            started = time.monotonic()
            result = ab.shell(serial, bench_command(backend, flag) + " 2>&1", timeout=1800)
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(serial)
            output = result.stdout + result.stderr
            (raw / f"{name}.log").write_text(output)
            case = dict(prefill=256, decode=128, mtp=False)
            values, errors = ab.parse(output, result.returncode, case)
            values.update({k: output.count(v) for k, v in MARKERS.items()})
            record = dict(group="cache", backend=backend, state=state, repeat=repeat,
                          warmup=repeat == 0, name=name, flag=flag, wall_s=wall,
                          before=before, after=after, values=values, errors=errors,
                          cache_listing=list_dir(serial, directory) if directory else None)
            manifest["runs"].append(record)
            save()
            print(f"{name}: init={values.get('init_ms')} ttft={values.get('ttft_s')} "
                  f"hits={values['xnnpack_cache_loaded']}/{values['gpu_context_from_serialized']} "
                  f"errors={errors} temp {before['battery_temp_c']}->{after['battery_temp_c']}",
                  flush=True)


def sha256_bytes(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_text_runs(serial, out, manifest, save, cool):
    raw = out / "raw"
    bundle = {f.name: sha256_bytes(f) for f in sorted(BUNDLE.iterdir())
              if f.is_file() and (f.suffix == ".so" or f.name == "m3_observe")}
    ab.shell(serial, f"mkdir -p {CAPI_DIR}", check=True)
    for name in bundle:
        ab.adb(serial, "push", str(BUNDLE / name), f"{CAPI_DIR}/{name}", check=True, timeout=300)
    ab.adb(serial, "push", str(PROMPT_FILE), f"{CAPI_DIR}/prompt.txt", check=True)
    device = ab.shell(serial, f"cd {CAPI_DIR} && sha256sum *", check=True).stdout
    observed = {line.split()[1]: line.split()[0] for line in device.splitlines() if line.strip()}
    for name, digest in bundle.items():
        if observed.get(name) != digest:
            raise RuntimeError(f"device hash mismatch for {name}")
    manifest["first_text"] = {
        "bundle_sha256": bundle, "client_source_sha256": sha256_bytes(Path("common/m3_observe.cc")),
        "prompt_sha256": sha256_bytes(PROMPT_FILE), "client_cache_dir": ab.DEVICE_DIR + "/m3-cache",
        "requests_per_process": 5, "sample_ms": 0,
    }
    save()
    for process in range(4):
        name = f"first-text-gpu-p{process}"
        events = f"{CAPI_DIR}/{name}.jsonl"
        command = (f"cd {CAPI_DIR} && LD_LIBRARY_PATH={CAPI_DIR} ./m3_observe {MODEL} gpu "
                   f"{CAPI_DIR}/prompt.txt {events} 600 5 0")
        before = cool()
        started = time.monotonic()
        result = ab.shell(serial, command + " 2>&1", timeout=1200)
        wall = round(time.monotonic() - started, 3)
        after = ab.device_state(serial)
        output = result.stdout + result.stderr
        (raw / f"{name}.log").write_text(output)
        ab.adb(serial, "pull", events, str(raw / f"{name}.jsonl"), check=True)
        errors = [] if result.returncode == 0 else [f"process exit {result.returncode}"]
        record = dict(group="first-text", backend="gpu", process=process, warmup=process == 0,
                      name=name, command=command, wall_s=wall, before=before, after=after,
                      errors=errors, markers={k: output.count(v) for k, v in MARKERS.items()},
                      events_sha256=sha256_bytes(raw / f"{name}.jsonl"))
        manifest["runs"].append(record)
        save()
        print(f"{name}: exit={result.returncode} markers={record['markers']} "
              f"temp {before['battery_temp_c']}->{after['battery_temp_c']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", default="cache,first-text")
    parser.add_argument("--cool-c", type=float, default=36.0)
    parser.add_argument("--max-wait-s", type=float, default=900)
    parser.add_argument("--min-rest-s", type=float, default=30)
    args = parser.parse_args()
    groups = args.groups.split(",")
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    props = {p: ab.shell(args.serial, f"getprop {p}").stdout.strip()
             for p in ("ro.soc.model", "ro.board.platform", "ro.build.version.release",
                       "ro.build.version.sdk", "ro.build.fingerprint")}
    device_model = ab.shell(args.serial, f"sha256sum {MODEL}", timeout=300).stdout.split()[0]
    if device_model != MODEL_SHA256:
        raise RuntimeError(f"model sha256 {device_model} != {MODEL_SHA256}")
    manifest = {
        "runner": {"path": "experiments/android_ch3.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__)},
        "started_utc": ab.utc(), "serial": args.serial, "device": props,
        "model": {"path": MODEL, "sha256": device_model,
                  "mtime": ab.shell(args.serial, f"stat -c %y {MODEL}").stdout.strip()},
        "binary_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main *.so").stdout,
        "protocol": {"groups": groups, "cool_c": args.cool_c, "max_wait_s": args.max_wait_s,
                     "min_rest_s": args.min_rest_s,
                     "start_gate": "thermal status 0 and battery temperature <= cool_c",
                     "cache_markers": MARKERS},
        "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    def cool():
        return ab.cool_down(args.serial, args.cool_c, args.max_wait_s, args.min_rest_s)

    save()
    if "cache" in groups:
        cache_runs(args.serial, args.out, manifest, save, cool)
    if "first-text" in groups:
        first_text_runs(args.serial, args.out, manifest, save, cool)
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
