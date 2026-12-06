#!/usr/bin/env python3
"""MTP off and on for Gemma 4 E2B on the Mac (Ch 9), LiteRT-LM v0.20.0."""

import argparse
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

PROMPTS = {
    "story": "Write a 100-word story about a robot learning to paint.",
    "code": "Write a Python function that computes the fibonacci sequence, then explain how it works.",
}
FIELDS = ("time_to_first_token_in_second", "last_prefill_token_count", "last_prefill_tokens_per_second",
          "last_decode_token_count", "last_decode_tokens_per_second")
CAPACITY = 4096


def cases():
    result = [dict(group="synthetic", prompt=None, backend=b, mtp=m) for b in ("cpu", "gpu") for m in (False, True)]
    result += [dict(group="conversation", prompt=p, backend=b, mtp=m) for p in PROMPTS for b in ("cpu", "gpu")
               for m in (False, True)]
    return result


def synthetic(model, case):
    import litert_lm
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.INFO)
    backend = litert_lm.Backend.CPU(thread_count=8) if case["backend"] == "cpu" else litert_lm.Backend.GPU()
    results = []
    with litert_lm.Benchmark(
        model_path=str(model),
        backend=backend,
        prefill_tokens=1024,
        decode_tokens=128,
        max_num_tokens=CAPACITY,
        enable_speculative_decoding=case["mtp"],
        prompt="benchmark",
    ) as bench:
        for _ in range(2):
            info = dataclasses.asdict(bench.run())
            results.append({field: info[field] for field in FIELDS})
    return results


def conversation(model, case):
    import litert_lm
    from litert_lm.interfaces import CPU, GPU
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.INFO)
    backend = CPU(thread_count=8) if case["backend"] == "cpu" else GPU()
    engine = litert_lm.Engine(
        model_path=str(Path(model).resolve()), backend=backend, max_num_tokens=CAPACITY,
        enable_benchmark=True, enable_speculative_decoding=case["mtp"],
    )
    results = []
    for _ in range(2):
        conv = engine.create_conversation()
        response = conv.send_message(PROMPTS[case["prompt"]])
        info = conv.get_benchmark_info()
        text = "".join(part.get("text", "") for part in response.get("content", []) if isinstance(part, dict))
        record = {field: getattr(info, field) for field in FIELDS}
        record["text"] = text
        record["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        results.append(record)
        del conv
    del engine
    return results


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def power():
    return subprocess.run(["pmset", "-g", "batt"], text=True, capture_output=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        case = json.loads(args.worker)
        results = synthetic(args.model, case) if case["group"] == "synthetic" else conversation(args.model, case)
        print("ITER_RESULT " + json.dumps(results, ensure_ascii=False), flush=True)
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
        "prompts": PROMPTS,
        "protocol": {
            "warmups_per_case": 1, "repetitions": 3, "requests_per_engine": 2, "reported_request": 2,
            "cpu_threads": 8, "capacity": CAPACITY, "synthetic": "benchmark mode, prefill 1024, decode 128",
            "conversation": "chat template, engine default sampler, model stop token",
        },
        "runs": [],
    }
    summary = []
    for index, case in enumerate(cases()):
        measured = []
        timeout_s = 120 if (case["group"] == "synthetic" and case["backend"] == "gpu" and case["mtp"]) else 1200
        for repeat in range(4):
            name = f"{index:02d}-{case['group']}-{case['prompt'] or 'bench'}-{case['backend']}-mtp{int(case['mtp'])}-r{repeat}"
            try:
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--model", str(model), "--worker", json.dumps(case)],
                    text=True, capture_output=True, timeout=timeout_s,
                )
            except subprocess.TimeoutExpired as exc:
                result = subprocess.CompletedProcess(exc.cmd, -9, exc.stdout or "", exc.stderr or "")
            (args.out / f"{name}.stdout.log").write_text(result.stdout)
            (args.out / f"{name}.stderr.log").write_text(result.stderr)
            lines = [l for l in result.stdout.splitlines() if l.startswith("ITER_RESULT ")]
            requests = json.loads(lines[0][len("ITER_RESULT "):]) if len(lines) == 1 else None
            rates = re.findall(r"MTP Drafter - Success rate:\s*([0-9.]+)", result.stderr + result.stdout)
            errors = [] if result.returncode == 0 and requests else [f"exit {result.returncode}"]
            if requests and case["group"] == "conversation" and requests[0]["text_sha256"] != requests[1]["text_sha256"]:
                errors.append("the two requests produced different text")
            manifest["runs"].append(dict(
                case_index=index, repeat=repeat, warmup=repeat == 0, name=name,
                requests=requests, mtp_success_rate=float(rates[-1]) if rates else None,
                errors=errors, power=power().splitlines()[0],
            ))
            (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
            print(name, [(round(r["last_decode_tokens_per_second"], 2), r["last_decode_token_count"])
                         for r in requests or []], rates[-1:] if rates else None, errors, flush=True)
            if repeat and not errors:
                measured.append(manifest["runs"][-1])
            if errors and timeout_s == 120 and repeat == 0:
                # If GPU synthetic MTP still hangs on warmup, don't waste 3x120s
                break
        row = dict(case, valid_runs=len(measured))
        for i in (0, 1):
            for field in FIELDS:
                series = [m["requests"][i][field] for m in measured]
                row[f"r{i + 1}_{field}_median"] = statistics.median(series) if series else None
        row["decode_tps_runs"] = [m["requests"][1]["last_decode_tokens_per_second"] for m in measured]
        rates = [m["mtp_success_rate"] for m in measured if m["mtp_success_rate"] is not None]
        row["mtp_success_rate_median"] = statistics.median(rates) if rates else None
        if case["group"] == "conversation":
            row["text_sha256"] = sorted({m["requests"][1]["text_sha256"] for m in measured})
        summary.append(row)
        (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["power_end"] = power()
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
