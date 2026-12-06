#!/usr/bin/env python3
"""Image and audio input for Gemma 4 E2B on the SM8750 phone (chapter 13), second request on one engine (D11).

GPU main backend with the generic package, --max_num_tokens 4096, --max_num_images 1, benchmark mode with the real
prompt (--benchmark_prefill_tokens=0 --benchmark_decode_tokens=0, so the Conversation path and the chat template
apply and generation stops at the model's stop token), --num_iterations=2. Cases:
  text        the image prompt without the image
  image70     the image with --visual_token_budget 70, vision encoder on the GPU
  image140    budget 140
  image280    budget 280
  audio       "Transcribe the audio." with a 5.1 s synthetic speech clip, audio encoder on the CPU
The inputs are fixtures/vision/shapes.png (640 x 480, red square, blue circle, green triangle from left to
right) and fixtures/multimodal/speech.wav (macOS say, 16 kHz mono). The response text is printed on stdout
(plain text over adb, see android_text.py) and the logs on stderr; both are kept. Rounds interleave the cases: round 0 is the warmup,
rounds 1-3 are measured. Start gate: phone_gate.cool_down_strict. The batch stops if the thermal status after a run
reaches 4. OUT must not exist.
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
REMOTE = "/data/local/tmp/ch13"
FIXTURES = {"shapes.png": Path(__file__).resolve().parent / "fixtures/vision/shapes.png",
            "speech.wav": Path(__file__).resolve().parent / "fixtures/multimodal/speech.wav"}
IMAGE_PROMPT = ("Name the three colored shapes from left to right. For each shape give its color and shape. "
                "Answer in one short sentence.")


def cases():
    return [
        dict(name="text", prompt=IMAGE_PROMPT, flags=[]),
        dict(name="image70", prompt=f"{IMAGE_PROMPT} [image:{REMOTE}/shapes.png]",
             flags=["--vision_backend=gpu", "--visual_token_budget=70"]),
        dict(name="image140", prompt=f"{IMAGE_PROMPT} [image:{REMOTE}/shapes.png]",
             flags=["--vision_backend=gpu", "--visual_token_budget=140"]),
        dict(name="image280", prompt=f"{IMAGE_PROMPT} [image:{REMOTE}/shapes.png]",
             flags=["--vision_backend=gpu", "--visual_token_budget=280"]),
        dict(name="audio", prompt=f"Transcribe the audio. [audio:{REMOTE}/speech.wav]", flags=["--audio_backend=cpu"]),
    ]


def command(case):
    flags = ["--backend=gpu", f"--model_path={ab.DEVICE_DIR}/model-e2b.litertlm", "--benchmark=true", "--num_iterations=2",
             "--benchmark_prefill_tokens=0", "--benchmark_decode_tokens=0", "--max_num_tokens=4096",
             "--max_num_images=1", "--enable_speculative_decoding=false"] + case["flags"]
    return (f"cd {ab.DEVICE_DIR} && LD_LIBRARY_PATH={ab.DEVICE_DIR} ./litert_lm_advanced_main {' '.join(flags)} "
            f"--input_prompt='{case['prompt']}'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    ab.shell(args.serial, f"mkdir -p {REMOTE}")
    for name, path in FIXTURES.items():
        subprocess.run(["adb", "-s", args.serial, "push", str(path), f"{REMOTE}/{name}"], check=True, capture_output=True)
    manifest = {
        "runner": {"path": "experiments/android_ch13_multimodal.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "iterations_sha256": ab.sha256(it.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__), "text_sha256": ab.sha256(android_text.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm; sha256sum {REMOTE}/*", timeout=900).stdout,
        "fixtures_sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in FIXTURES.items()},
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "num_iterations": 2, "reported_iteration": 2, "width": 4096,
                     "start_gate": "phone_gate.cool_down_strict", "stop": "thermal status >= 4 after a run"},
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
            text = android_text.response_texts(result.stdout)[-1]
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=cmd,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(), errors=errors))
            save()
            print(f"{name}: " + " | ".join(f"it{i + 1} prefill {v['prefill_count']} ttft {v['ttft_s']} pre {v['prefill_tps']} "
                                           f"dec {v['decode_tps']} ({v['decode_count']})" for i, v in enumerate(iterations))
                  + f" text {text[:60]!r} thermal {after.get('thermal_status')} errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    summary = []
    for index, case in enumerate(manifest["cases"]):
        runs = [r for r in manifest["runs"] if r["case_index"] == index and not r["warmup"] and not r["errors"]]
        row = {"name": case["name"], "valid_runs": len(runs)}
        for i in (0, 1):
            for metric in ("prefill_count", "ttft_s", "prefill_tps", "decode_tps", "decode_count", "init_ms"):
                series = [r["iterations"][i][metric] for r in runs if r["iterations"][i].get(metric) is not None]
                row[f"it{i + 1}_{metric}_median"] = statistics.median(series) if series else None
                row[f"it{i + 1}_{metric}_runs"] = ";".join(f"{v:g}" for v in series)
        row["texts"] = sorted({r["text"] for r in runs})
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
