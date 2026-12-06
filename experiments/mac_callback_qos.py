#!/usr/bin/env python3
"""Mac decode-callback QoS class and timer-leeway check for LiteRT-LM v0.20.0 (C API 1.0/1.1)."""
import argparse
import ctypes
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
QOS_NAMES = {0x21: "USER_INTERACTIVE", 0x19: "USER_INITIATED", 0x15: "DEFAULT", 0x11: "UTILITY", 0x09: "BACKGROUND",
             0x00: "UNSPECIFIED"}
libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libsystem.qos_class_self.restype = ctypes.c_uint


def qos():
    value = libsystem.qos_class_self()
    return {"value": value, "name": QOS_NAMES.get(value, hex(value))}


def sleeps(delay_s, n=40):
    out = []
    for _ in range(n):
        t = time.monotonic()
        time.sleep(delay_s)
        out.append(time.monotonic() - t)
    return out


def summary(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median_ms": round(1000 * statistics.median(xs), 3),
            "p10_ms": round(1000 * xs[len(xs) // 10], 3),
            "p90_ms": round(1000 * xs[len(xs) * 9 // 10], 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    result = {"runner": {"path": "experiments/mac_callback_qos.py",
                         "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
              "power": subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip()}
    result["main_thread"] = {"qos": qos(), "sleep_5ms": summary(sleeps(0.005)), "sleep_20ms": summary(sleeps(0.020))}
    child = ("import json, sys; sys.path.insert(0, %r); import mac_callback_qos as m; "
             "print(json.dumps({'qos': m.qos(), 'sleep_5ms': m.summary(m.sleeps(0.005)), "
             "'sleep_20ms': m.summary(m.sleeps(0.020))}))" % str(Path(__file__).resolve().parent))
    result["taskpolicy"] = {}
    for label, flags in (("l0_t0", ["-l", "0", "-t", "0"]), ("l5", ["-l", "5"])):
        out = subprocess.run(["taskpolicy", *flags, sys.executable, "-c", child], capture_output=True, text=True)
        result["taskpolicy"][label] = json.loads(out.stdout) if out.returncode == 0 else {"error": out.stderr[-500:]}
    holder = {}

    def py_thread():
        holder["qos"] = qos()
        holder["sleep_5ms"] = summary(sleeps(0.005))
        holder["sleep_20ms"] = summary(sleeps(0.020))

    t = threading.Thread(target=py_thread)
    t.start()
    t.join()
    result["python_thread"] = holder

    import litert_lm
    from litert_lm import _ffi
    from litert_lm import interfaces
    engine = litert_lm.Engine(str(args.model), backend=interfaces.CPU(thread_count=8), max_num_tokens=4096)
    lib = _ffi._get_lib()

    def stream(session, delay_s):
        info = {"qos": None, "durations": [], "thread_ids": set()}
        done = threading.Event()

        def callback(unused, chunk_ptr):
            err_p, txt_p, is_fin = ctypes.c_char_p(), ctypes.c_char_p(), ctypes.c_bool()
            lib.litert_lm_stream_chunk_get_error(chunk_ptr, ctypes.byref(err_p))
            lib.litert_lm_stream_chunk_get_text(chunk_ptr, ctypes.byref(txt_p))
            lib.litert_lm_stream_chunk_is_final(chunk_ptr, ctypes.byref(is_fin))
            error, text = err_p.value, txt_p.value
            if is_fin.value or error:
                done.set()
                return
            if text:
                info["thread_ids"].add(threading.get_native_id())
                if info["qos"] is None:
                    info["qos"] = qos()
                if delay_s:
                    t0 = time.monotonic()
                    time.sleep(delay_s)
                    info["durations"].append(time.monotonic() - t0)

        c_callback = _ffi.STREAM_CALLBACK_TYPE(callback)
        lib.litert_lm_session_run_decode_async(session._ptr, c_callback, None)
        done.wait(600)
        info["callback"] = c_callback
        return info

    warm = engine.create_session(apply_prompt_template=False, max_output_tokens=16)
    warm.run_prefill([engine.detokenize(engine.tokenize(BASE * 400)[:256])])
    stream(warm, 0)
    warm.close()
    callback_rows = {}
    for delay_ms in (5, 20):
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=128)
        session.run_prefill([COUNT_PROMPT])
        info = stream(session, delay_ms / 1000)
        callback_rows[f"sleep_{delay_ms}ms"] = summary(info["durations"])
        callback_rows["qos"] = info["qos"]
        callback_rows.setdefault("native_thread_ids", set()).update(info["thread_ids"])
        session.close()
    engine.close()
    callback_rows["native_thread_ids"] = sorted(callback_rows["native_thread_ids"])
    callback_rows["main_thread_native_id"] = threading.get_native_id()
    result["decode_callback"] = callback_rows
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
