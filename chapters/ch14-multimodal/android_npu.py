#!/usr/bin/env python3
"""Image and audio input with the main model on the SM8750 NPU (chapter 13), second request on one engine (D11).

Same fixtures, prompts and cases as android_ch13_multimodal.py (text, image70, image140, image280, audio), but the
main backend is the NPU with the SM8750 package and its dispatch library. In that package the vision and audio
encoders are ordinary TFLite graphs (data/2026-09-30/e2b-npu-aux-ops.json lists only the auxiliary and
main models; the encoder sections have no DISPATCH_OP), so the vision encoder runs on the GPU and the audio encoder on
the CPU, as in the GPU batch. The package's vision encoder has only the vision_280 signature: the three budgets
show whether the encoder time follows the budget or stays at the vision_280 shape. Benchmark mode with the real
prompt (--benchmark_prefill_tokens=0 --benchmark_decode_tokens=0), --num_iterations=2. Rounds interleave the cases:
round 0 is the warmup, rounds 1-3 are measured. Start gate: phone_gate.cool_down_strict; the batch stops if the
thermal status after a run reaches 4. OUT must not exist.
  python3 experiments/android_ch13_npu.py --serial <serial> --out data/<date>/android-e2b-ch13-npu-v0.17.0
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
import subprocess
import time

import android_bench as ab
import android_multimodal as mm
import android_ch3_iterations as it
import android_text
import phone_gate

ROUNDS = 4


def cases():
    out = []
    for case in mm.cases():
        flags = [f for f in case["flags"]]
        out.append(dict(name=case["name"], prompt=case["prompt"], flags=flags))
    return out


def command(case):
    flags = ["--backend=npu", f"--model_path={ab.NPU_MODEL}", f"--litert_dispatch_lib_dir={ab.NPU_DIR}",
             "--benchmark=true", "--num_iterations=2", "--benchmark_prefill_tokens=0", "--benchmark_decode_tokens=0",
             "--max_num_tokens=4096", "--max_num_images=1", "--enable_speculative_decoding=false"] + case["flags"]
    env = f"LD_LIBRARY_PATH={ab.DEVICE_DIR}:{ab.NPU_DIR} ADSP_LIBRARY_PATH='{ab.ADSP_PATH}'"
    return (f"cd {ab.DEVICE_DIR} && {env} ./litert_lm_advanced_main {' '.join(flags)} "
            f"--input_prompt='{case['prompt']}'")


def encoder_marks(stderr):
    """Executor times (in ms) of the second request's ordinary BenchmarkInfo block."""
    blocks = re.split(r"(?m)^.*?(?<!Aggregated )BenchmarkInfo:\s*$", stderr)[1:]
    if len(blocks) <= 1:
        return {}
    block = re.split(r"(?m)^.*Aggregated BenchmarkInfo.*$", blocks[1])[0]
    out = {}
    for name, val, unit in re.findall(r"- (\w+_executor): ([0-9.]+)(ms|s)\b", block):
        out[name] = float(val) * (1000.0 if unit == "s" else 1.0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    ab.shell(args.serial, f"mkdir -p {mm.REMOTE}")
    for name, path in mm.FIXTURES.items():
        subprocess.run(["adb", "-s", args.serial, "push", str(path), f"{mm.REMOTE}/{name}"], check=True, capture_output=True)
    manifest = {
        "runner": {"path": "experiments/android_ch13_npu.py", "sha256": ab.sha256(__file__),
                   "cases_from_sha256": ab.sha256(mm.__file__), "helpers_sha256": ab.sha256(ab.__file__),
                   "iterations_sha256": ab.sha256(it.__file__), "gate_sha256": ab.sha256(phone_gate.__file__),
                   "text_sha256": ab.sha256(android_text.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main {ab.NPU_MODEL}; "
                                                     f"sha256sum {mm.REMOTE}/*", timeout=900).stdout,
        "fixtures_sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in mm.FIXTURES.items()},
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "num_iterations": 2, "reported_iteration": 2,
                     "main_backend": "npu (SM8750 package)", "start_gate": "phone_gate.cool_down_strict",
                     "stop": "thermal status >= 4 after a run"},
        "cases": cases(), "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    stopped = None
    for rnd in range(ROUNDS):
        for index, case in enumerate(manifest["cases"]):
            name = f"r{rnd}-{case['name']}"
            before = phone_gate.cool_down_strict(args.serial)
            cmd = command(case)
            started = time.monotonic()
            try:
                result = subprocess.run(["adb", "-s", args.serial, "shell", cmd], capture_output=True, text=True,
                                        errors="replace", timeout=900)
            except subprocess.TimeoutExpired as exc:
                subprocess.run(["adb", "-s", args.serial, "shell", "pkill -f litert_lm_advanced_main"], capture_output=True)
                out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                result = subprocess.CompletedProcess(exc.cmd, -9, out, err + "\nTIMEOUT after 900 s")
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(args.serial)
            (args.out / "raw" / f"{name}.stdout.txt").write_text(result.stdout)
            (args.out / "raw" / f"{name}.stderr.txt").write_text(result.stderr)
            iterations = it.parse(result.stdout + result.stderr)
            texts = android_text.response_texts(result.stdout)
            text = texts[-1] if texts else ""
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=cmd,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         encoders=encoder_marks(result.stderr), text=text,
                                         text_sha256=hashlib.sha256(text.encode()).hexdigest(), errors=errors))
            save()
            print(f"{name}: " + " | ".join(f"it{i + 1} prefill {v['prefill_count']} ttft {v['ttft_s']} pre {v['prefill_tps']} "
                                           f"dec {v['decode_tps']} ({v['decode_count']})" for i, v in enumerate(iterations))
                  + f" enc {manifest['runs'][-1]['encoders']} text {text[:60]!r} thermal {after.get('thermal_status')} "
                  f"errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    summary = []
    for index, case in enumerate(manifest["cases"]):
        runs = [r for r in manifest["runs"] if r["case_index"] == index and not r["warmup"] and not r["errors"]]
        row = {"name": case["name"], "valid_runs": len(runs),
               "failed_runs": [dict(name=r["name"], errors=r["errors"]) for r in manifest["runs"]
                               if r["case_index"] == index and r["errors"]]}
        for i in (0, 1):
            for metric in ("prefill_count", "ttft_s", "prefill_tps", "decode_tps", "decode_count", "init_ms"):
                series = [r["iterations"][i][metric] for r in runs if r["iterations"][i].get(metric) is not None]
                row[f"it{i + 1}_{metric}_median"] = statistics.median(series) if series else None
        marks = {}
        for r in runs:
            for k, v in r["encoders"].items():
                marks.setdefault(k, []).append(v)
        row["encoders_ms_median"] = {k: statistics.median(v) for k, v in marks.items()}
        row["texts"] = sorted({r["text"] for r in runs})
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
