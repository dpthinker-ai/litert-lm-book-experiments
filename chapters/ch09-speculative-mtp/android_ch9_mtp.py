#!/usr/bin/env python3
"""MTP off and on for Gemma 4 E2B on the SM8750 phone (chapter 9), second request on one engine (decision D11).

Group synthetic: benchmark mode, prefill 1024 (the prompt ids are padded with 0), decode fixed at 128 steps; the
drafted tokens never match, so every round returns one token. Group conversation: the story and code prompts go
through the Conversation path of litert_lm_advanced_main (chat template, engine default sampler, stop at the
model's stop token; --benchmark_prefill_tokens=0 --benchmark_decode_tokens=0), so the MTP-on and MTP-off outputs
can be compared. CPU (default 4 threads) and GPU, --max_num_tokens 4096, --num_iterations=2. The NPU package has
no verify signature and no drafter, so the NPU is not measured. The response text is printed on stdout (plain
text over adb, see android_text.py) and the logs on stderr; both are kept. Rounds interleave the cases: round 0 is the warmup, rounds 1-3
are measured. Start gate: phone_gate.cool_down_strict. The batch stops if the thermal status after a run reaches 4.
OUT must not exist.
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
PROMPTS = {
    "story": "Write a 100-word story about a robot learning to paint.",
    "code": "Write a Python function that computes the fibonacci sequence, then explain how it works.",
}
RATE = re.compile(r"MTP Drafter - Success rate:\s*([0-9.]+)")


def cases():
    result = [dict(group="synthetic", prompt=None, backend=b, mtp=m, prefill=1024, decode=128)
              for b in ("cpu", "gpu") for m in (False, True)]
    result += [dict(group="conversation", prompt=p, backend=b, mtp=m, prefill=0, decode=0)
               for p in PROMPTS for b in ("cpu", "gpu") for m in (False, True)]
    return result


def command(case):
    flags = [f"--backend={case['backend']}", f"--model_path={ab.DEVICE_DIR}/model-e2b.litertlm", "--benchmark=true",
             "--num_iterations=2", f"--benchmark_prefill_tokens={case['prefill']}",
             f"--benchmark_decode_tokens={case['decode']}", "--max_num_tokens=4096",
             f"--enable_speculative_decoding={'true' if case['mtp'] else 'false'}"]
    prompt = PROMPTS[case["prompt"]] if case["prompt"] else ab.PROMPT
    return (f"cd {ab.DEVICE_DIR} && LD_LIBRARY_PATH={ab.DEVICE_DIR} ./litert_lm_advanced_main {' '.join(flags)} "
            f"--input_prompt='{prompt}'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_ch9_mtp.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "iterations_sha256": ab.sha256(it.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm", timeout=600).stdout,
        "prompts": PROMPTS,
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "num_iterations": 2, "reported_iteration": 2, "width": 4096,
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
            name = f"r{rnd}-{case['group']}-{case['prompt'] or 'bench'}-{case['backend']}-mtp{int(case['mtp'])}"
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
            output = result.stdout + result.stderr
            iterations = it.parse(output)
            rates = RATE.findall(output)
            texts = []
            if case["group"] == "conversation":
                joined = android_text.response_texts(result.stdout)[-1]
                texts = [hashlib.sha256(joined.encode()).hexdigest()]
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            if case["group"] == "synthetic":
                for v in iterations:
                    if v["prefill_count"] != 1024 or v["decode_count"] is None or v["decode_count"] < 128:
                        errors.append(f"token counts {v['prefill_count']}/{v['decode_count']}")
            if case["mtp"] and not rates:
                errors.append("no MTP success rate in the log")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=cmd,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         mtp_success_rate=float(rates[-1]) if rates else None,
                                         stdout_text_sha256=texts[0] if texts else None, errors=errors))
            save()
            print(f"{name}: " + " | ".join(f"it{i + 1} dec {v['decode_tps']} ({v['decode_count']})"
                                           for i, v in enumerate(iterations))
                  + f" rate {rates[-1] if rates else None} thermal {after.get('thermal_status')} errors={errors}", flush=True)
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
        rates = [r["mtp_success_rate"] for r in runs if r["mtp_success_rate"] is not None]
        row["mtp_success_rate_median"] = statistics.median(rates) if rates else None
        row["stdout_text_sha256"] = sorted({r["stdout_text_sha256"] for r in runs if r["stdout_text_sha256"]})
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
