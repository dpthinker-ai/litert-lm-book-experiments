#!/usr/bin/env python3
"""Mac CPU thread sweep for Gemma 4 E2B on LiteRT-LM v0.20.0 (Ch 12)."""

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

THREADS = (1, 2, 4, 6, 8, 10, 12, 15)
FIELDS = ("time_to_first_token_in_second", "last_prefill_tokens_per_second", "last_decode_tokens_per_second")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def worker(model, threads):
    import litert_lm
    results = []
    with litert_lm.Benchmark(
        model_path=str(model),
        backend=litert_lm.Backend.CPU(thread_count=threads),
        prefill_tokens=1024,
        decode_tokens=128,
        max_num_tokens=4096,
        enable_speculative_decoding=False,
        prompt="benchmark",
    ) as bench:
        for _ in range(2):
            info = dataclasses.asdict(bench.run())
            results.append({field: info[field] for field in FIELDS})
    print("ITER_RESULT " + json.dumps(results), flush=True)


def power():
    return subprocess.run(["pmset", "-g", "batt"], text=True, capture_output=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker:
        worker(args.model, args.worker)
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
        "cores": subprocess.run(
            ["sysctl", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu",
             "hw.perflevel0.name", "hw.perflevel1.name"], text=True, capture_output=True
        ).stdout,
        "protocol": {
            "warmups_per_case": 1, "repetitions": 3, "requests_per_engine": 2, "reported_request": 2,
            "prefill": 1024, "decode": 128, "capacity": 4096, "threads": THREADS,
        },
        "runs": [],
    }
    summary = []
    for threads in THREADS:
        measured = []
        for repeat in range(4):
            name = f"cpu-t{threads}-r{repeat}"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--model", str(model), "--worker", str(threads)],
                text=True, capture_output=True, timeout=1800,
            )
            (args.out / f"{name}.stdout.log").write_text(result.stdout)
            (args.out / f"{name}.stderr.log").write_text(result.stderr)
            lines = [l for l in result.stdout.splitlines() if l.startswith("ITER_RESULT ")]
            requests = json.loads(lines[0][len("ITER_RESULT "):]) if len(lines) == 1 else None
            errors = [] if result.returncode == 0 and requests else [f"exit {result.returncode}"]
            manifest["runs"].append(dict(
                threads=threads, repeat=repeat, warmup=repeat == 0, name=name,
                requests=requests, errors=errors, power=power().splitlines()[0],
            ))
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(name, [(round(r["last_prefill_tokens_per_second"], 1), round(r["last_decode_tokens_per_second"], 2))
                         for r in requests or []], errors, flush=True)
            if repeat and not errors:
                measured.append(requests)
        row = {"threads": threads, "valid_runs": len(measured)}
        for i in (0, 1):
            for field in FIELDS:
                series = [m[i][field] for m in measured]
                row[f"r{i + 1}_{field}_median"] = statistics.median(series) if series else None
        summary.append(row)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest["power_end"] = power()
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
