#!/usr/bin/env python3
"""Chapter 6 P0-01: SM8750 GPU main executor with explicit --sampler_backend=gpu vs cpu.

Uses the pinned LiteRT-LM v0.20.0 litert_lm_advanced_main binary on SM8750 with:
  - fixed --backend=gpu, --max_num_tokens=4096, --benchmark=true
  - --benchmark_prefill_tokens=128, --benchmark_decode_tokens=64, --num_iterations=2
  - isolated cache directories per sampler_backend
  - 1 warmup process + 3 timed processes per config under common/phone_gate.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))
import phone_gate  # noqa: E402

DEVICE_DIR = "/data/local/tmp/litertlm-v020"
CACHE_ROOT = "/data/local/tmp/ch6-sampler-v020"
MODEL = "model-e2b.litertlm"
BIN = "./litert_lm_advanced_main"


def adb_shell(serial: str, cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["adb", "-s", serial, "shell", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def parse_duration_ms(val: str, unit: str) -> float:
    x = float(val)
    return x * 1000.0 if unit == "s" else x


def parse_stderr(text: str) -> dict:
    # Check sampler evidence
    m_handles = re.search(
        r"Sampler handles decode input:\s*(\w+)\s*\(([^)]+)\)", text
    )
    sampler_line = m_handles.group(0) if m_handles else None
    can_handle_input = None
    if m_handles:
        m_chi = re.search(r"can_handle_input=(\w+)", m_handles.group(2))
        if m_chi:
            can_handle_input = m_chi.group(1) == "true"

    # Extract individual BenchmarkInfo blocks (exclude Aggregated BenchmarkInfo)
    # Split on lines ending with "BenchmarkInfo:" that are not "Aggregated BenchmarkInfo"
    blocks = []
    parts = re.split(r"(?m)^.*?(?<!Aggregated )BenchmarkInfo:\s*$", text)
    for part in parts[1:]:
        # Truncate before Aggregated BenchmarkInfo if present
        sub = re.split(r"(?m)^.*Aggregated BenchmarkInfo.*$", part)[0]
        blocks.append(sub)

    turns = []
    for idx, blk in enumerate(blocks, 1):
        m_init = re.search(r"- Init Total:\s*([0-9.]+)\s*(ms|s)", blk)
        m_ttft = re.search(r"Time to first token:\s*([0-9.]+)\s*(ms|s)", blk)
        m_pre_dur = re.search(
            r"Prefill Turn 1:\s*Processed\s+(\d+)\s+tokens\s+in\s+([0-9.]+)(ms|s)", blk
        )
        m_pre_tps = re.search(r"Prefill Speed:\s*([0-9.]+)\s*tokens/sec", blk)
        m_dec_dur = re.search(
            r"Decode Turn 1:\s*Processed\s+(\d+)\s+tokens\s+in\s+([0-9.]+)(ms|s)", blk
        )
        m_dec_tps = re.search(r"Decode Speed:\s*([0-9.]+)\s*tokens/sec", blk)
        if not (m_pre_dur and m_dec_dur):
            continue
        dec_tokens = int(m_dec_dur.group(1))
        dec_ms = parse_duration_ms(m_dec_dur.group(2), m_dec_dur.group(3))
        turns.append(
            {
                "req_idx": idx,
                "init_total_ms": parse_duration_ms(m_init.group(1), m_init.group(2))
                if m_init
                else None,
                "ttft_ms": parse_duration_ms(m_ttft.group(1), m_ttft.group(2))
                if m_ttft
                else None,
                "prefill_tokens": int(m_pre_dur.group(1)),
                "prefill_ms": parse_duration_ms(m_pre_dur.group(2), m_pre_dur.group(3)),
                "prefill_tps": float(m_pre_tps.group(1)) if m_pre_tps else None,
                "decode_tokens": dec_tokens,
                "decode_ms": dec_ms,
                "decode_ms_per_token": dec_ms / dec_tokens if dec_tokens else None,
                "decode_tps": float(m_dec_tps.group(1)) if m_dec_tps else None,
            }
        )

    cache_hits = len(
        re.findall(r"Initialized InferenceContext from serialized data", text)
    )
    return {
        "sampler_line": sampler_line,
        "can_handle_input": can_handle_input,
        "gpu_cache_hits": cache_hits,
        "turns": turns,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--prefill-tokens", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=64)
    args = parser.parse_args()

    out = args.out
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)

    adb_shell(args.serial, f"mkdir -p {CACHE_ROOT}/cache_gpu {CACHE_ROOT}/cache_cpu")
    sha_out = adb_shell(
        args.serial,
        f"cd {DEVICE_DIR} && sha256sum litert_lm_advanced_main libLiteRt.so {MODEL}",
    ).stdout.strip()

    manifest = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "serial": args.serial,
        "device_dir": DEVICE_DIR,
        "model": MODEL,
        "prefill_tokens": args.prefill_tokens,
        "decode_tokens": args.decode_tokens,
        "num_iterations": 2,
        "max_num_tokens": 4096,
        "runs": args.runs,
        "device_files_sha256": sha_out,
    }

    configs = [
        ("gpu_sampler", "gpu", f"{CACHE_ROOT}/cache_gpu"),
        ("cpu_sampler", "cpu", f"{CACHE_ROOT}/cache_cpu"),
    ]

    all_records = {}
    summary = {}
    last_end = 0.0

    for name, sampler_backend, cache_dir in configs:
        all_records[name] = []
        # 1 warmup (r0) + args.runs timed runs (r1..rN)
        for run_idx in range(0, args.runs + 1):
            if run_idx > 0:
                gate_info = phone_gate.cool_down_strict(args.serial, cool_c=33.0, min_rest_s=30)
            else:
                gate_info = {"warmup": True}
            cmd = (
                f"cd {DEVICE_DIR} && LD_LIBRARY_PATH=. {BIN} "
                f"--backend=gpu --sampler_backend={sampler_backend} "
                f"--model_path={MODEL} --cache_dir={cache_dir} "
                f"--max_num_tokens=4096 --benchmark=true "
                f"--benchmark_prefill_tokens={args.prefill_tokens} "
                f"--benchmark_decode_tokens={args.decode_tokens} "
                f"--num_iterations=2"
            )
            t0 = time.time()
            proc = adb_shell(args.serial, cmd, timeout=300)
            elapsed = time.time() - t0
            last_end = time.time()

            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            (raw_dir / f"{name}-r{run_idx}.log").write_text(combined, encoding="utf-8")
            parsed = parse_stderr(combined)
            rec = {
                "run_idx": run_idx,
                "is_warmup": run_idx == 0,
                "returncode": proc.returncode,
                "wall_s": round(elapsed, 3),
                "gate": gate_info,
                **parsed,
            }
            all_records[name].append(rec)
            print(
                f"[{name} r{run_idx}] rc={proc.returncode} chi={parsed['can_handle_input']} "
                f"turns={[(t['req_idx'], round(t['decode_ms'],1), t['decode_tps']) for t in parsed['turns']]}",
                flush=True,
            )

        timed = [r for r in all_records[name] if not r["is_warmup"] and len(r["turns"]) >= 2]
        req1 = [r["turns"][0] for r in timed]
        req2 = [r["turns"][1] for r in timed]
        extra_ms = [a["decode_ms"] - b["decode_ms"] for a, b in zip(req1, req2)]
        summary[name] = {
            "sampler_backend": sampler_backend,
            "processes": len(timed),
            "can_handle_input_all": [r["can_handle_input"] for r in timed],
            "req1_init_total_ms_median": statistics.median([t["init_total_ms"] for t in req1]),
            "req1_prefill_ms_median": statistics.median([t["prefill_ms"] for t in req1]),
            "req1_decode_ms_median": statistics.median([t["decode_ms"] for t in req1]),
            "req1_decode_tps_median": statistics.median([t["decode_tps"] for t in req1]),
            "req1_ttft_ms_median": statistics.median([t["ttft_ms"] for t in req1]),
            "req2_prefill_ms_median": statistics.median([t["prefill_ms"] for t in req2]),
            "req2_prefill_tps_median": statistics.median([t["prefill_tps"] for t in req2]),
            "req2_decode_ms_median": statistics.median([t["decode_ms"] for t in req2]),
            "req2_decode_ms_per_token_median": statistics.median([t["decode_ms_per_token"] for t in req2]),
            "req2_decode_tps_median": statistics.median([t["decode_tps"] for t in req2]),
            "req2_ttft_ms_median": statistics.median([t["ttft_ms"] for t in req2]),
            "first_request_decode_extra_ms_median": statistics.median(extra_ms),
            "first_request_decode_extra_ms_runs": [round(x, 2) for x in extra_ms],
            "req2_decode_ms_per_token_runs": [round(t["decode_ms_per_token"], 3) for t in req2],
            "req2_decode_tps_runs": [t["decode_tps"] for t in req2],
        }

    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (out / "runs.json").write_text(json.dumps(all_records, indent=2, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
