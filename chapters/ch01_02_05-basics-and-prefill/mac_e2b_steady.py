#!/usr/bin/env python3
"""Mac steady-state measurements for Gemma 4 E2B on LiteRT-LM v0.20.0.
Exact same 16 cases and output schema as experiments/mac_e2b_steady.py, using v0.20.0 litert_lm.Benchmark context manager.
"""

import argparse
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import sys


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def worker(model, backend_name, prefill, decode, capacity, threads=8):
    import litert_lm
    backend = litert_lm.Backend.CPU(thread_count=threads) if backend_name == "cpu" else litert_lm.Backend.GPU()
    results = []
    with litert_lm.Benchmark(
        model_path=str(model),
        backend=backend,
        prefill_tokens=prefill,
        decode_tokens=decode,
        max_num_tokens=capacity,
        enable_speculative_decoding=False,
        prompt="benchmark",
    ) as bench:
        for _ in range(2):
            info = bench.run()
            results.append(dataclasses.asdict(info))
    print("ITER_RESULT " + json.dumps(results), flush=True)


def cases():
    result = []
    for backend in ("cpu", "gpu"):
        for prefill in (256, 1024, 3072):
            result.append(("baseline", backend, prefill, 128, 4096))
    for prefill in (100, 250, 500, 1000, 2000, 3000, 3900):
        result.append(("prefill_sweep", "cpu", prefill, 32, 4096))
    for capacity in (1024, 2048, 8192):
        result.append(("capacity_sweep", "cpu", 256, 128, capacity))
    return result


def power():
    return subprocess.run(["pmset", "-g", "batt"], text=True, capture_output=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=4)
    args = parser.parse_args()
    if args.worker:
        backend, prefill, decode, capacity = args.worker
        worker(args.model, backend, int(prefill), int(decode), int(capacity))
        return
    if "AC Power" not in power().splitlines()[0]:
        sys.exit("The Mac is not on AC power; the chapter protocol requires it.")
    args.out.mkdir(parents=True)
    model = args.model.resolve(strict=True)
    manifest = {
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
        "litert_lm_version": importlib.metadata.version("litert-lm"),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version,
        "model": {"path": str(model), "sha256": sha256(model)},
        "power_start": power(),
        "protocol": {
            "warmups_per_case": 1, "repetitions": 3, "iterations_per_engine": 2,
            "reported_iteration": 2, "cpu_threads": 8, "prompt": "benchmark",
            "cache": "disk, files alongside model",
        },
        "cases": [list(c) for c in cases()],
        "runs": [],
    }
    summary = []
    for group, backend, prefill, decode, capacity in cases():
        measured = []
        for repeat in range(4):
            argv = [
                sys.executable, str(Path(__file__).resolve()),
                "--model", str(model),
                "--worker", backend, str(prefill), str(decode), str(capacity),
            ]
            result = subprocess.run(argv, text=True, capture_output=True)
            name = f"{group}-{backend}-p{prefill}-d{decode}-k{capacity}-r{repeat}"
            (args.out / f"{name}.stdout.log").write_text(result.stdout)
            (args.out / f"{name}.stderr.log").write_text(result.stderr)
            lines = [l for l in result.stdout.splitlines() if l.startswith("ITER_RESULT ")]
            its = json.loads(lines[0][len("ITER_RESULT "):]) if len(lines) == 1 else None
            errors = [] if result.returncode == 0 and its else [f"exit {result.returncode}"]
            for it in its or []:
                if it["last_prefill_token_count"] != prefill or it["last_decode_token_count"] != decode:
                    errors.append("token counts differ from the request")
            manifest["runs"].append(dict(name=name, warmup=repeat == 0, iterations=its, errors=errors))
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(
                name,
                [(round(i["last_prefill_tokens_per_second"], 1), round(i["last_decode_tokens_per_second"], 2))
                 for i in its or []],
                errors, flush=True,
            )
            if repeat and not errors:
                measured.append(its)
        row = {
            "group": group, "backend": backend, "prefill": prefill, "decode": decode,
            "capacity": capacity, "valid_runs": len(measured),
        }
        for i in (0, 1):
            for key, metric in (
                ("prefill_tps", "last_prefill_tokens_per_second"),
                ("decode_tps", "last_decode_tokens_per_second"),
                ("ttft_s", "time_to_first_token_in_second"),
                ("init_s", "init_time_in_second"),
            ):
                series = [m[i][metric] for m in measured]
                row[f"it{i + 1}_{key}_median"] = statistics.median(series) if series else None
        summary.append(row)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest["power_end"] = power()
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
