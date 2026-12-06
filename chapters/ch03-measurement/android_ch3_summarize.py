#!/usr/bin/env python3
"""Recompute the chapter 3 phone results from the raw records of android_ch3.py.

Usage: python3 experiments/android_ch3_summarize.py data/2026-09-28/android-e2b-ch3-v0.17.0
Writes cache-summary.csv, first-text-requests.csv and summary.json next to manifest.json.
Only measured runs enter the medians; warmups stay in the raw records.
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)


import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import android_bench as ab

CACHE_METRICS = ("init_ms", "ttft_s", "prefill_tps", "decode_tps", "peak_rss_swap_mib")


def cache_summary(directory, manifest):
    rows = []
    runs = [r for r in manifest["runs"] if r["group"] == "cache"]
    for backend in ("cpu", "gpu"):
        for state in ("P", "N", "W"):
            chosen = [r for r in runs if r["backend"] == backend and r["state"] == state]
            measured = [r for r in chosen if not r["warmup"] and not r["errors"]]
            if not chosen:
                continue
            row = {"backend": backend, "state": state, "measured_runs": len(measured),
                   "errors": sum(bool(r["errors"]) for r in chosen)}
            for metric in CACHE_METRICS:
                # Re-parse the raw log instead of trusting the stored values.
                series = []
                for r in measured:
                    text = (directory / "raw" / f"{r['name']}.log").read_text()
                    values, _ = ab.parse(text, 0, dict(prefill=256, decode=128, mtp=False))
                    series.append(values[metric])
                row[f"{metric}_median"] = statistics.median(series) if series else None
                row[f"{metric}_runs"] = ";".join(f"{v:g}" for v in series)
            for marker in ("xnnpack_cache_loaded", "gpu_context_from_serialized"):
                row[marker] = ";".join(str(r["values"][marker]) for r in chosen)
            row["battery_c_before"] = ";".join(f"{r['before']['battery_temp_c']:g}" for r in chosen)
            row["thermal_before"] = ";".join(r["before"]["thermal_status"] for r in chosen)
            rows.append(row)
    return rows


def cache_files(manifest):
    """Size and modification time of every cache file listed after P and W runs."""
    listing = {}
    for r in manifest["runs"]:
        if r["group"] != "cache" or not r.get("cache_listing"):
            continue
        files = []
        for line in r["cache_listing"].splitlines():
            parts = line.split()
            if len(parts) >= 9 and parts[0].startswith("-"):
                files.append({"name": parts[-1], "bytes": int(parts[4]),
                              "mtime": " ".join(parts[5:8])})
        listing[r["name"]] = files
    return listing


def span(events, start, end):
    a = next((e["ns"] for e in events if e["event"] == start), None)
    b = next((e["ns"] for e in events if e["event"] == end), None)
    return (b - a) / 1e6 if a is not None and b is not None else None


def first_text(directory, manifest):
    rows = []
    for r in manifest["runs"]:
        if r["group"] != "first-text":
            continue
        path = directory / "raw" / f"{r['name']}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["events_sha256"]:
            raise ValueError(f"event log hash mismatch: {path}")
        events = sorted((json.loads(line) for line in path.read_text().splitlines()),
                        key=lambda e: e["ns"])
        load_ms = span(events, "load_start", "load_end")
        process_start = next(e["ns"] for e in events if e["event"] == "process_start")
        for request in sorted({e["request"] for e in events if e["request"] >= 0}):
            sub = [e for e in events if e["request"] == request]
            turns = {e["kind"]: e for e in sub if e["event"] == "benchmark_turn" and e["turn"] == 0}
            first = next(e["ns"] for e in sub if e["event"] == "first_text")
            prefill, decode = turns["prefill"], turns["decode"]
            prefill_s = prefill["tokens"] / prefill["tokens_per_second"]
            rows.append({
                "process": r["process"], "warmup": r["warmup"], "request": request,
                "load_ms": load_ms,
                "process_to_first_text_ms": (first - process_start) / 1e6 if request == 0 else None,
                "first_text_ms": span(sub, "request_start", "first_text"),
                "input_preparation_ms": span(sub, "request_start", "input_prepared"),
                "session_setup_ms": span(sub, "input_prepared", "prefill_api_start"),
                "prefill_api_ms": span(sub, "prefill_api_start", "prefill_api_end"),
                "decode_start_to_first_text_ms": span(sub, "decode_api_start", "first_text"),
                "formula_ttft_ms": 1000 * (prefill_s + 1 / decode["tokens_per_second"]),
                "prefill_turn_ms": 1000 * prefill_s,
                "prefill_tokens": prefill["tokens"],
                "decode_tokens": decode["tokens"],
                "decode_tps": decode["tokens_per_second"],
                "request_ms": span(sub, "request_start", "request_end"),
                "error": next((e.get("error") for e in sub if e["event"] == "request_end"), "missing"),
            })
    return rows


def describe(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "min": min(values), "median": statistics.median(values),
            "max": max(values)} if values else {"n": 0}


def main():
    directory = Path(sys.argv[1])
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = {"cache": cache_summary(directory, manifest), "cache_files": cache_files(manifest)}
    if summary["cache"]:
        with (directory / "cache-summary.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary["cache"][0]))
            writer.writeheader()
            writer.writerows(summary["cache"])
    rows = first_text(directory, manifest)
    if rows:
        with (directory / "first-text-requests.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        measured = [r for r in rows if not r["warmup"]]
        firsts = [r for r in measured if r["request"] == 0]
        later = [r for r in measured if r["request"] > 0]
        keys = ("first_text_ms", "formula_ttft_ms", "input_preparation_ms", "session_setup_ms",
                "prefill_api_ms", "decode_start_to_first_text_ms", "prefill_turn_ms",
                "decode_tps", "prefill_tokens", "decode_tokens")
        summary["first_text"] = {
            "load_ms": describe([r["load_ms"] for r in firsts]),
            "process_to_first_text_ms": describe([r["process_to_first_text_ms"] for r in firsts]),
            "first_request": {k: describe([r[k] for r in firsts]) for k in keys},
            "later_requests": {k: describe([r[k] for r in later]) for k in keys},
            "errors": [r for r in rows if r["error"]],
        }
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cache_files"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
