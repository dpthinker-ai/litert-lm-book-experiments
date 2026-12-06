#!/usr/bin/env python3
"""CPU thread sweep and NPU outputs for Gemma 4 E2B on the SM8750 phone (chapter 11), second request (D11).

Group threads: CPU with --num_cpu_threads 1, 2, 4, 6 and 8 (the SoC has 6 cores in one cluster and 2 in the
other), prefill 1024 and decode 128 in benchmark mode, --max_num_tokens 4096, MTP off. Group npu_text: the story
and code prompts of chapter 9 on the NPU package through the Conversation path (chat template, engine default
sampler, stop at the model's stop token), so the text can be compared with the CPU and GPU outputs of
android_ch9_mtp.py. Every process runs litert_lm_advanced_main with --num_iterations=2; the summary reports the
second request. The response text is printed on stdout (plain text over adb, see android_text.py) and the logs on stderr; both are kept.
Rounds interleave the cases: round 0 is the warmup, rounds 1-3 are measured. Start gate:
phone_gate.cool_down_strict. The batch stops if the thermal status after a run reaches 4. OUT must not exist.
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
import android_ch3_iterations as it
import android_text
import phone_gate

ROUNDS = 4
THREADS = (1, 2, 4, 6, 8)


def cases():
    result = [dict(group="threads", backend="cpu", prefill=1024, decode=128, capacity=4096, mtp=False, threads=t,
                   prompt="", model="e2b") for t in THREADS]
    result += [dict(group="conversation", backend="npu", prefill=0, decode=0, capacity=4096, mtp=False, threads=0,
                    prompt=p, model="e2b-npu") for p in ("creative", "code")]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_ch11_threads.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "iterations_sha256": ab.sha256(it.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm {ab.NPU_MODEL}", timeout=900).stdout,
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "num_iterations": 2, "reported_iteration": 2,
                     "start_gate": "phone_gate.cool_down_strict: thermal status 0, battery <= 33 C, CPU caps 2400/1958.4 MHz, rest >= 30 s",
                     "stop": "thermal status >= 4 after a run"},
        "cases": cases(), "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    stopped = None
    for rnd in range(ROUNDS):
        for index, case in enumerate(manifest["cases"]):
            label = f"t{case['threads']}" if case["group"] == "threads" else case["prompt"]
            name = f"r{rnd}-{case['group']}-{case['backend']}-{label}"
            before = phone_gate.cool_down_strict(args.serial)
            cmd = ab.command_line(case).replace("--benchmark=true", "--benchmark=true --num_iterations=2")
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
            text_sha = None
            if case["group"] == "conversation":
                text_sha = hashlib.sha256(android_text.response_texts(result.stdout)[-1].encode()).hexdigest()
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            if case["group"] == "threads":
                for v in iterations:
                    if v["prefill_count"] != 1024 or v["decode_count"] != 128:
                        errors.append(f"token counts {v['prefill_count']}/{v['decode_count']}")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=cmd,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         stdout_text_sha256=text_sha, errors=errors))
            save()
            print(f"{name}: " + " | ".join(f"it{i + 1} pre {v['prefill_tps']} dec {v['decode_tps']} ({v['decode_count']})"
                                           for i, v in enumerate(iterations))
                  + f" thermal {after.get('thermal_status')} errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    summary = []
    for index, case in enumerate(manifest["cases"]):
        runs = [r for r in manifest["runs"] if r["case_index"] == index and not r["warmup"] and not r["errors"]]
        row = dict(case, valid_runs=len(runs))
        for i in (0, 1):
            for metric in ("decode_tps", "prefill_tps", "ttft_s", "decode_count", "prefill_count"):
                series = [r["iterations"][i][metric] for r in runs if r["iterations"][i][metric] is not None]
                row[f"it{i + 1}_{metric}_median"] = statistics.median(series) if series else None
                row[f"it{i + 1}_{metric}_runs"] = ";".join(f"{v:g}" for v in series)
        row["stdout_text_sha256"] = sorted({r["stdout_text_sha256"] for r in runs if r["stdout_text_sha256"]})
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
