#!/usr/bin/env python3
"""Where the extra time of a slow streaming callback goes (chapter 15, section 15.3).

The chapter 15 batch (ch14_mac_threads.py, part callback_delay: CPU 8 threads, a callback that sleeps 0, 5 or 20 ms
for every text chunk) found each token slower by more than the sleep: +7.6 ms for 5 ms, +31.2 ms for 20 ms. The
callback runs on the execution thread, so the time between two text callbacks is the callback itself plus one
decode step. This batch records when every text callback is entered and when it returns (raw times are kept per row), so the
two parts separate; for consecutive chunks, gap = callback + step, and the means add up exactly:
  callback  entry to return of one text callback (the wait plus its overshoot)
  step      return of one text callback to entry of the next (the decode step and the runtime around it)
Summary values are the median over processes of each process's mean (and, separately, of its median).
Two factors vary: the CPU thread count (1 or 8; with 1 thread there is no XNNPACK worker pool to wake up) and the
way the callback waits (sleep, which leaves the thread idle, or a busy loop of the same length, which keeps it
running). Everything else is as in ch14_mac_threads.py: Gemma 4 E2B generic package, --max_num_tokens 4096,
v0.17.0 Python package, the decode stream driven through the C API (litert_lm_session_run_decode_async) with a
ctypes callback, a warm-up request of a 256-token prompt first on every engine (D11), then for every case a fresh
session with the counting prompt and 128 output tokens. Per thread count 3 fresh processes; each runs the cases
0 ms, 5 ms sleep, 5 ms busy, 20 ms sleep, 20 ms busy in this order.
The Mac must be on AC power with no other heavy load. Run with the v0.17.0 interpreter from the repository root:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/mac_callback_threads.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-callback-threads-v0.17.0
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
CASES = [(0, "none"), (5, "sleep"), (5, "busy"), (20, "sleep"), (20, "busy")]
THREADS = (1, 8)
PROCESSES = 3


def worker(model, threads):
    import litert_lm
    from litert_lm import _ffi
    from litert_lm import interfaces
    engine = litert_lm.Engine(str(model), backend=interfaces.CPU(thread_count=threads), max_num_tokens=4096)
    lib = _ffi._get_lib()

    def stream(session, delay_s, mode):
        entries, exits, finals, done = [], [], [], threading.Event()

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
                entries.append(now)
                if delay_s and mode == "sleep":
                    time.sleep(delay_s)
                elif delay_s and mode == "busy":
                    end = now + delay_s
                    while time.monotonic() < end:
                        pass
                exits.append(time.monotonic())

        c_callback = _ffi.STREAM_CALLBACK_TYPE(callback)
        status = lib.litert_lm_session_run_decode_async(session._ptr, c_callback, None)
        done.wait(600)
        return {"status": status, "entries": entries, "exits": exits, "finals": finals, "callback": c_callback}

    warm = engine.create_session(apply_prompt_template=False, max_output_tokens=16)
    warm.run_prefill([engine.detokenize(engine.tokenize(BASE * 400)[:256])])
    stream(warm, 0, "none")
    warm.close()
    rows = []
    for delay_ms, mode in CASES:
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=128)
        session.run_prefill([COUNT_PROMPT])
        s = stream(session, delay_ms / 1000, mode)
        entries, exits = s["entries"], s["exits"]
        n = len(entries)
        # gap i = callback i + step i, for i = 0 .. n-2; the last callback has no following step
        gaps = [b - a for a, b in zip(entries, entries[1:])]
        callbacks = [b - a for a, b in zip(entries[:-1], exits[:-1])]
        steps = [b - a for a, b in zip(exits, entries[1:])]
        med = lambda xs: round(1000 * statistics.median(xs), 3) if xs else None
        mean = lambda xs: round(1000 * statistics.fmean(xs), 3) if xs else None
        rows.append({"delay_ms": delay_ms, "mode": mode, "chunks": n,
                     "chunks_per_s": round((n - 1) / (entries[-1] - entries[0]), 3) if n > 1 else None,
                     "gap_ms_mean": mean(gaps), "callback_ms_mean": mean(callbacks), "step_ms_mean": mean(steps),
                     "gap_ms_median": med(gaps), "callback_ms_median": med(callbacks), "step_ms_median": med(steps),
                     "entries_ms": [round(1000 * (t - entries[0]), 3) for t in entries],
                     "exits_ms": [round(1000 * (t - entries[0]), 3) for t in exits],
                     "final_error": s["finals"][0][1] if s["finals"] else None})
        session.close()
    engine.close()
    print("RESULT " + json.dumps({"threads": threads, "rows": rows}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker:
        worker(args.model, args.worker)
        return
    args.out.mkdir(parents=True)
    manifest = {"runner": {"path": "experiments/mac_callback_threads.py",
                           "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
                "model": str(args.model),
                "power": subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip(),
                "protocol": {"cases": CASES, "threads": THREADS, "processes_per_thread_count": PROCESSES,
                             "output_tokens": 128},
                "runs": []}
    for i in range(PROCESSES):
        for threads in THREADS:
            proc = subprocess.run([sys.executable, __file__, "--model", str(args.model), "--worker", str(threads)],
                                  capture_output=True, text=True, timeout=1800)
            (args.out / f"threads{threads}-r{i}.stderr.txt").write_text(proc.stderr)
            line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
            result = json.loads(line[7:]) if line else {"threads": threads, "error": proc.returncode}
            result["round"] = i
            manifest["runs"].append(result)
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
            print(json.dumps(result), flush=True)
    summary = []
    for threads in THREADS:
        for delay_ms, mode in CASES:
            rows = [r for run in manifest["runs"] if run.get("threads") == threads for r in run.get("rows", [])
                    if r["delay_ms"] == delay_ms and r["mode"] == mode]
            med = lambda key: round(statistics.median([r[key] for r in rows if r[key] is not None]), 3) \
                if any(r[key] is not None for r in rows) else None
            summary.append({"threads": threads, "delay_ms": delay_ms, "mode": mode, "runs": len(rows),
                            "chunks_per_s": med("chunks_per_s"), "gap_ms_mean": med("gap_ms_mean"),
                            "callback_ms_mean": med("callback_ms_mean"), "step_ms_mean": med("step_ms_mean"),
                            "gap_ms_median": med("gap_ms_median"), "callback_ms_median": med("callback_ms_median"),
                            "step_ms_median": med("step_ms_median")})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
