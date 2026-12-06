#!/usr/bin/env python3
"""Image and audio input for Gemma 4 E2B on the Mac (chapter 13), second request on one engine (D11).

v0.17.0 Python interface; main model and vision encoder on the GPU, audio encoder on the CPU, --max_num_tokens 4096,
max_num_images 1, benchmark info on. The visual token budget is set per message through the C function
litert_lm_conversation_optional_args_set_visual_token_budget, which the Python binding does not wrap: the binding's
optional-args builder is wrapped so that every message carries the budget. Cases (same inputs as the phone script
android_ch13_multimodal.py):
  text        the image prompt without the image
  image70     experiments/fixtures/m4/shapes.png with budget 70
  image140    budget 140
  image280    budget 280
  audio       "Transcribe the audio." with experiments/fixtures/ch13/speech.wav
Each process sends the message twice, each time in a new Conversation, and records for both: the wall time of
send_message, the benchmark info (TTFT, prefill and decode token counts and rates), the answer, and the preprocessing
log line (resized size and patch count). 3 processes per case. The Mac must be on AC power.
  tmp/upgrade-v0.17.0-venv/bin/python experiments/ch13_mac_multimodal.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-ch13-multimodal-v0.17.0
OUT must not exist.
"""
import argparse
import ctypes
import datetime
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "fixtures/m4/shapes.png"
AUDIO = ROOT / "fixtures/ch13/speech.wav"
IMAGE_PROMPT = ("Name the three colored shapes from left to right. For each shape give its color and shape. "
                "Answer in one short sentence.")
CASES = {"text": 0, "image70": 70, "image140": 140, "image280": 280, "audio": 0}


def message(case):
    if case == "text":
        return {"role": "user", "content": [{"type": "text", "text": IMAGE_PROMPT}]}
    if case == "audio":
        return {"role": "user", "content": [{"type": "audio", "path": str(AUDIO)},
                                            {"type": "text", "text": "Transcribe the audio."}]}
    return {"role": "user", "content": [{"type": "image", "path": str(IMAGE)},
                                        {"type": "text", "text": IMAGE_PROMPT}]}


def worker(model, case):
    import litert_lm
    from litert_lm import _ffi
    from litert_lm import conversation as conv_mod
    from litert_lm import interfaces
    budget = CASES[case]
    lib = _ffi._get_lib()
    lib.litert_lm_conversation_optional_args_set_visual_token_budget.argtypes = [ctypes.c_void_p, ctypes.c_int]
    original = conv_mod.Conversation._create_optional_args

    def with_budget(self, *args, **kwargs):
        kwargs["max_output_tokens"] = kwargs.get("max_output_tokens") or 256
        ptr = original(self, *args, **kwargs)
        if budget:
            lib.litert_lm_conversation_optional_args_set_visual_token_budget(ptr, budget)
        return ptr

    conv_mod.Conversation._create_optional_args = with_budget
    t0 = time.monotonic()
    engine = litert_lm.Engine(str(model), backend=interfaces.GPU(), vision_backend=interfaces.GPU(),
                              audio_backend=interfaces.CPU(), max_num_tokens=4096, max_num_images=1,
                              enable_benchmark=True)
    rows = {"engine_s": round(time.monotonic() - t0, 3), "requests": []}
    for _ in range(2):
        conversation = engine.create_conversation()
        start = time.monotonic()
        reply = conversation.send_message(message(case))
        wall = time.monotonic() - start
        info = conversation.get_benchmark_info()
        content = reply.get("content")
        text = "".join(c.get("text", "") for c in content) if isinstance(content, list) else str(content)
        rows["requests"].append({
            "wall_s": round(wall, 4), "ttft_s": info.time_to_first_token_in_second,
            "prefill_tokens": info.last_prefill_token_count, "prefill_tps": info.last_prefill_tokens_per_second,
            "decode_tokens": info.last_decode_token_count, "decode_tps": info.last_decode_tokens_per_second,
            "init_s": info.init_time_in_second, "text": text})
        conversation.close()
    engine.close()
    print("RESULT " + json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        worker(args.model.resolve(), args.worker)
        return
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    if "AC Power" not in power.splitlines()[0]:
        sys.exit("not on AC power")
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    model = args.model.resolve(strict=True)
    manifest = {"runner": {"path": "experiments/ch13_mac_multimodal.py",
                           "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
                "power": power.splitlines()[0], "model": {"path": str(model), "bytes": model.stat().st_size},
                "fixtures_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (IMAGE, AUDIO)},
                "cases": CASES, "runs": []}
    for repeat in range(3):
        for case in CASES:
            name = f"{case}-p{repeat}"
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", str(model), "--worker", case],
                                    capture_output=True, text=True, timeout=1800)
            (args.out / "raw" / f"{name}.stderr.txt").write_text(result.stderr)
            found = [l for l in result.stdout.splitlines() if l.startswith("RESULT ")]
            row = json.loads(found[0][len("RESULT "):]) if found else None
            resize = re.findall(r"Resize image from (\d+)x(\d+) to (\d+)x(\d+) which will result in (\d+) patches to fit "
                                r"the max_num_patches: (\d+) limit", result.stderr)
            manifest["runs"].append({"case": case, "repeat": repeat, "result": row,
                                     "resize": [list(map(int, r)) for r in resize],
                                     "errors": [] if row else [f"exit {result.returncode}", result.stderr[-2000:]]})
            (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
            if row:
                second = row["requests"][1]
                print(name, {k: second[k] for k in ("wall_s", "ttft_s", "prefill_tokens", "decode_tokens", "decode_tps")},
                      repr(second["text"][:70]), resize[:1], flush=True)
            else:
                print(name, "FAILED", result.stderr[-400:], flush=True)
    summary = {}
    for case in CASES:
        seconds = [r["result"]["requests"][1] for r in manifest["runs"] if r["case"] == case and r["result"]]
        firsts = [r["result"]["requests"][0] for r in manifest["runs"] if r["case"] == case and r["result"]]
        if not seconds:
            continue
        med = lambda rows, k: statistics.median(x[k] for x in rows)
        summary[case] = {**{f"{k}_median": med(seconds, k) for k in ("wall_s", "ttft_s", "prefill_tokens", "prefill_tps",
                                                                     "decode_tokens", "decode_tps")},
                         "first_wall_s_median": med(firsts, "wall_s"), "texts": sorted({x["text"] for x in seconds}),
                         "valid_runs": len(seconds)}
    manifest["summary"] = summary
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
