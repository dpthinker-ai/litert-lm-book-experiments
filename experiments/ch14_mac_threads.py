#!/usr/bin/env python3
"""Cancellation latency and streaming-callback backpressure on the Mac (chapter 14, section 14.3).

Gemma 4 E2B generic package, CPU 8 threads, --max_num_tokens 4096, v0.17.0 Python package; the decode stream is
driven through the C API (litert_lm_session_run_decode_async) with a ctypes callback, so the callback runs where the
runtime calls it. One engine per process; the first request on each engine is a warm-up and is not recorded (D11).
Parts, each in 3 fresh processes:
  prefill_cancel  a Session prefills a 3072-token prompt on a worker thread; the main thread calls
                  Session.cancel_process() 0.3 s after the prefill starts. Recorded: when the blocking prefill call
                  returns, and its outcome. A control prefill of the same prompt on a fresh Session runs first.
  decode_cancel   after a short prefill, the decode stream runs with a callback that only records the time; the
                  main thread cancels 1.0 s after the stream starts. Recorded: time from the cancel to the final
                  callback, and the last gap between text callbacks.
  callback_delay  the same decode stream with a callback that sleeps 0, 5 or 20 ms for every text chunk; the output
                  limit is 128 tokens. Recorded: chunk count and the rate between the first and the last chunk.
The Mac must be on AC power with no other heavy load. Run with the v0.17.0 interpreter:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/ch14_mac_threads.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-ch14-threads-v0.17.0
OUT must not exist.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

COUNT_PROMPT = "Count from 1 to 400, separated by commas: 1, 2, 3, 4, 5,"
BASE = "The cache keeps the keys and values of every earlier position so each step reads them back. "


def worker(model, part):
    import litert_lm
    from litert_lm import _ffi
    from litert_lm import interfaces
    engine = litert_lm.Engine(str(model), backend=interfaces.CPU(thread_count=8), max_num_tokens=4096)
    lib = _ffi._get_lib()

    def long_prompt(n):
        return engine.detokenize(engine.tokenize(BASE * 400)[:n])

    def stream(session, delay_s=0.0, cancel_after_s=None):
        times, finals, done = [], [], threading.Event()

        def callback(unused, chunk_ptr):
            now = time.monotonic()
            import ctypes
            err_p, txt_p, is_fin = ctypes.c_char_p(), ctypes.c_char_p(), ctypes.c_bool()
            lib.litert_lm_stream_chunk_get_error(chunk_ptr, ctypes.byref(err_p))
            lib.litert_lm_stream_chunk_get_text(chunk_ptr, ctypes.byref(txt_p))
            lib.litert_lm_stream_chunk_is_final(chunk_ptr, ctypes.byref(is_fin))
            error, text = err_p.value, txt_p.value
            if is_fin.value or error:
                finals.append((now, error.decode() if error else None))
                done.set()
                return
            if text:
                times.append(now)
                if delay_s:
                    time.sleep(delay_s)

        c_callback = _ffi.STREAM_CALLBACK_TYPE(callback)
        started = time.monotonic()
        status = lib.litert_lm_session_run_decode_async(session._ptr, c_callback, None)
        cancelled_at = None
        if cancel_after_s is not None:
            time.sleep(cancel_after_s)
            cancelled_at = time.monotonic()
            session.cancel_process()
        done.wait(300)
        return {"status": status, "started": started, "times": times, "finals": finals, "cancelled_at": cancelled_at,
                "callback": c_callback}

    # warm-up request on this engine
    warm = engine.create_session(apply_prompt_template=False, max_output_tokens=16)
    warm.run_prefill([long_prompt(256)])
    stream(warm)
    warm.close()
    result = {"part": part}
    if part == "prefill_cancel":
        prompt = long_prompt(3072)
        control = engine.create_session(apply_prompt_template=False, max_output_tokens=16)
        t0 = time.monotonic()
        control.run_prefill([prompt])
        result["control_prefill_s"] = round(time.monotonic() - t0, 4)
        control.close()
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=16)
        outcome = {}

        def run():
            outcome["start"] = time.monotonic()
            try:
                session.run_prefill([prompt])
                outcome["result"] = "returned normally"
            except Exception as exc:          # the binding raises on a non-zero status
                outcome["result"] = f"{type(exc).__name__}: {exc}"
            outcome["end"] = time.monotonic()

        thread = threading.Thread(target=run)
        thread.start()
        while "start" not in outcome:
            time.sleep(0.001)
        time.sleep(0.3)
        cancel_at = time.monotonic()
        session.cancel_process()
        thread.join(600)
        result.update(cancel_after_start_s=round(cancel_at - outcome["start"], 4),
                      return_after_cancel_s=round(outcome["end"] - cancel_at, 4),
                      prefill_call_s=round(outcome["end"] - outcome["start"], 4), outcome=outcome["result"])
        session.close()
    elif part == "decode_cancel":
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=2000)
        session.run_prefill([COUNT_PROMPT])
        s = stream(session, cancel_after_s=1.0)
        gaps = [b - a for a, b in zip(s["times"], s["times"][1:])]
        result.update(chunks_before_final=len(s["times"]),
                      final_after_cancel_s=round(s["finals"][0][0] - s["cancelled_at"], 4) if s["finals"] else None,
                      final_error=s["finals"][0][1] if s["finals"] else None,
                      median_gap_s=round(statistics.median(gaps), 5) if gaps else None,
                      last_text_after_cancel_s=round(s["times"][-1] - s["cancelled_at"], 4) if s["times"] else None)
        session.close()
    else:
        rows = []
        for delay_ms in (0, 5, 20):
            session = engine.create_session(apply_prompt_template=False, max_output_tokens=128)
            session.run_prefill([COUNT_PROMPT])
            s = stream(session, delay_s=delay_ms / 1000)
            n = len(s["times"])
            rate = (n - 1) / (s["times"][-1] - s["times"][0]) if n > 1 else None
            rows.append({"delay_ms": delay_ms, "chunks": n, "chunks_per_s": round(rate, 3) if rate else None,
                         "final_error": s["finals"][0][1] if s["finals"] else None})
            session.close()
        result["rows"] = rows
    engine.close()
    print("RESULT " + json.dumps(result), flush=True)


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
    model = args.model.resolve(strict=True)
    manifest = {"runner": {"path": "experiments/ch14_mac_threads.py",
                           "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
                "power": power.splitlines()[0], "model": {"path": str(model), "bytes": model.stat().st_size},
                "runs": []}
    for repeat in range(3):
        for part in ("prefill_cancel", "decode_cancel", "callback_delay"):
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", str(model), "--worker", part],
                                    capture_output=True, text=True, timeout=1800)
            found = [l for l in result.stdout.splitlines() if l.startswith("RESULT ")]
            row = json.loads(found[0][len("RESULT "):]) if found else None
            manifest["runs"].append({"part": part, "repeat": repeat, "result": row,
                                     "errors": [] if row else [f"exit {result.returncode}", result.stderr[-3000:]]})
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(part, repeat, json.dumps(row)[:400] if row else result.stderr[-800:], flush=True)
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
