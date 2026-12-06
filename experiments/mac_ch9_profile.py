#!/usr/bin/env python3
"""Where one MTP round spends its time on the Mac: stack sampling of an unmodified v0.17.0 process (chapter 9).

The worker builds one engine and, after printing ENGINE_READY, runs one request:
  cpu   benchmark mode, CPU 8 threads, prefill 1024, decode 1024, MTP on or off (drafts never match)
  gpu   Conversation path, GPU, the code prompt of mac_ch9_mtp.py, MTP on or off
The parent waits for ENGINE_READY, lets the prefill finish, then runs macOS `sample <pid> <seconds> 1` (1 ms
interval) during the decode. The call graph is parsed per thread: the samples inside
LlmLiteRtMtpDrafter::Draft and inside its children RunDraftingLoop, RunVerification and
PrepareVerifierInputBuffers give the split of one round on the thread that runs it. Worker threads of the CPU
thread pool are counted separately. Stack sampling needs no change to the runtime. Run with the v0.17.0
interpreter, with no builds or other heavy load, on AC power:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/mac_ch9_profile.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-ch9-profile-v0.17.0
OUT must not exist.
"""

import argparse
import ctypes
import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time

CODE = "Write a Python function that computes the fibonacci sequence, then explain how it works."
FRAMES = ("LlmLiteRtMtpDrafter::Draft(", "LlmLiteRtMtpDrafter::RunDraftingLoop(",
          "LlmLiteRtMtpDrafter::RunVerification(", "LlmLiteRtMtpDrafter::PrepareVerifierInputBuffers(",
          "LlmLiteRtCompiledModelExecutorBase::Decode", "SampleToIdAndScoreBuffer")
LINE = re.compile(r"^(?P<indent>[\s+!:|]*)(?P<count>\d+)\s+(?P<frame>.+?)\s+\(in (?P<lib>[^)]+)\)")


def worker(model, backend, mtp):
    import litert_lm
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.INFO)
    if backend == "cpu":
        from litert_lm import interfaces
        from litert_lm._ffi import InputDataType
        from litert_lm.benchmark import _get_lib
        lib = _get_lib()
        settings = lib.litert_lm_engine_settings_create(str(model), "cpu", None, None)
        lib.litert_lm_engine_settings_enable_benchmark(settings)
        lib.litert_lm_engine_settings_set_num_threads(settings, 8)
        lib.litert_lm_engine_settings_set_max_num_tokens(settings, 4096)
        lib.litert_lm_engine_settings_set_num_prefill_tokens(settings, 1024)
        lib.litert_lm_engine_settings_set_num_decode_tokens(settings, 1024)
        lib.litert_lm_engine_settings_set_enable_speculative_decoding(settings, mtp)
        engine = lib.litert_lm_engine_create(settings)
        lib.litert_lm_engine_settings_delete(settings)
        print("ENGINE_READY", flush=True)
        session = lib.litert_lm_engine_create_session(engine, None)
        prompt = b"benchmark"
        data = lib.litert_lm_input_data_create(InputDataType.TEXT, prompt, len(prompt))
        inputs = (ctypes.c_void_p * 1)(data)
        responses = lib.litert_lm_session_generate_content(session, inputs, 1)
        if responses:
            lib.litert_lm_responses_delete(responses)
        info_ptr = lib.litert_lm_session_get_benchmark_info(session)
        info = interfaces.create_benchmark_info(lib, info_ptr)
        print("RESULT " + json.dumps({"decode_tps": info.last_decode_tokens_per_second,
                                      "decode_count": info.last_decode_token_count}), flush=True)
        lib.litert_lm_benchmark_info_delete(info_ptr)
        lib.litert_lm_session_delete(session)
        lib.litert_lm_engine_delete(engine)
    else:
        from litert_lm.interfaces import GPU
        engine = litert_lm.Engine(model_path=str(Path(model).resolve()), backend=GPU(), max_num_tokens=4096,
                                  enable_benchmark=True, enable_speculative_decoding=mtp)
        print("ENGINE_READY", flush=True)
        conv = engine.create_conversation()
        conv.send_message(CODE)
        info = conv.get_benchmark_info()
        print("RESULT " + json.dumps({"decode_tps": info.last_decode_tokens_per_second,
                                      "decode_count": info.last_decode_token_count}), flush=True)
        del conv
        del engine


THREAD = re.compile(r"^\s+(?P<count>\d+)\s+(?P<name>Thread_\d+)(?P<rest>.*)$")


def parse(text):
    """Per thread: total samples, and the samples on the lines of the frames of interest. A frame counts once per
    subtree: nested lines of the same frame (a recursive or repeated call below it) are not added again."""
    threads = {}
    current = None
    for raw in text.splitlines():
        t = THREAD.match(raw)
        if t and "(in " not in raw:
            current = threads.setdefault(t.group("name"), {"label": t.group("rest").strip(": "), "total": 0,
                                                           "frames": {}, "open": []})
            current["total"] += int(t.group("count"))
            continue
        m = LINE.match(raw)
        if not m or current is None:
            continue
        depth = len(m.group("indent"))
        count, frame = int(m.group("count")), m.group("frame")
        current["open"] = [(d, f) for d, f in current["open"] if d < depth]
        for key in FRAMES:
            if key in frame and not any(key == f for _, f in current["open"]):
                current["frames"][key] = current["frames"].get(key, 0) + count
                current["open"].append((depth, key))
    return {name: {"label": t["label"], "total": t["total"], "frames": t["frames"]} for name, t in threads.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=2)
    parser.add_argument("--reparse", action="store_true", help="parse the sample files already in OUT again")
    args = parser.parse_args()
    if args.reparse:
        data = json.loads((args.out / "profile.json").read_text())
        for record in data["runs"]:
            record["threads"] = parse((args.out / f"{record['name']}.sample.txt").read_text(errors="replace"))
        (args.out / "profile.json").write_text(json.dumps(data, indent=2))
        return
    if args.worker:
        worker(args.model, args.worker[0], args.worker[1] == "on")
        return
    power = subprocess.run(["pmset", "-g", "batt"], text=True, capture_output=True).stdout
    if "AC Power" not in power.splitlines()[0]:
        sys.exit("The Mac is not on AC power.")
    args.out.mkdir(parents=True)
    plan = [("cpu", "on", 3.0, 20), ("cpu", "off", 3.0, 10), ("gpu", "on", 1.0, 5), ("gpu", "off", 1.0, 5)]
    results = []
    for backend, mtp, delay, seconds in plan:
        for repeat in range(2):
            name = f"{backend}-mtp{mtp}-r{repeat}"
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--model", str(args.model.resolve()),
                                     "--worker", backend, mtp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for line in proc.stdout:
                if line.startswith("ENGINE_READY"):
                    break
            time.sleep(delay)
            sample_file = args.out / f"{name}.sample.txt"
            subprocess.run(["sample", str(proc.pid), str(seconds), "1", "-file", str(sample_file)],
                           capture_output=True, text=True)
            out, err = proc.communicate(timeout=1800)
            (args.out / f"{name}.stderr.log").write_text(err)
            found = [l for l in out.splitlines() if l.startswith("RESULT ")]
            result = json.loads(found[0][len("RESULT "):]) if found else None
            threads = parse(sample_file.read_text(errors="replace")) if sample_file.exists() else {}
            rates = re.findall(r"MTP Drafter - Success rate:\s*([0-9.]+)", err)
            record = {"name": name, "backend": backend, "mtp": mtp, "warmup": repeat == 0, "result": result,
                      "success_rate": float(rates[-1]) if rates else None, "sample_seconds": seconds,
                      "threads": threads}
            results.append(record)
            busiest = max(threads.items(), key=lambda kv: kv[1]["frames"].get(FRAMES[0], 0), default=(None, {}))
            print(name, result, busiest[0], busiest[1].get("frames") if busiest[0] else None, flush=True)
            (args.out / "profile.json").write_text(json.dumps(
                {"started": datetime.datetime.now(datetime.timezone.utc).isoformat(), "power": power,
                 "plan": plan, "frames": FRAMES, "runs": results}, indent=2))


if __name__ == "__main__":
    main()
