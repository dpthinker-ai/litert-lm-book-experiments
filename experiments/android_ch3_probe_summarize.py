#!/usr/bin/env python3
"""Recompute the chapter 3 follow-up probes (android_ch3_probe.py) from the raw records.

Usage: python3 experiments/android_ch3_probe_summarize.py experiments/data/2026-09-28/android-e2b-ch3-probe-v0.17.0
Writes requests.csv and summary.json next to manifest.json. Medians use measured rounds only.
"""

import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys


def kib(raw, field):
    m = re.search(rf"^{field}:\s+(\d+) kB$", raw, re.M)
    return int(m[1]) if m else None


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def one_run(directory, run):
    path = directory / "raw" / f"{run['name']}.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != run["events_sha256"]:
        raise ValueError(f"hash mismatch: {path}")
    events = sorted((json.loads(l) for l in path.read_text().splitlines()), key=lambda e: e["ns"])
    samples = [json.loads(l) for l in (directory / "raw" / f"{run['name']}.resources.jsonl").read_text().splitlines()]
    samples = [s for s in samples if "device_ns" in s]
    first = lambda sub, name: next((e["ns"] for e in sub if e["event"] == name), None)
    load_ms = (first(events, "load_end") - first(events, "load_start")) / 1e6
    process_start = first(events, "process_start")
    load_mem = next(e for e in events if e["event"] == "smaps_rollup" and e["at"] == "load_end")["raw"]
    rows = []
    for request in sorted({e["request"] for e in events if e["request"] >= 0}):
        sub = [e for e in events if e["request"] == request]
        d0, d1 = first(sub, "decode_api_start"), first(sub, "decode_api_end")
        texts = [e["ns"] for e in sub if e["event"] == "callback" and e["text"]]
        gaps = [(b - a) / 1e6 for a, b in zip(texts, texts[1:])]
        turns = {e["kind"]: e for e in sub if e["event"] == "benchmark_turn"}
        mem = next(e for e in sub if e["event"] == "smaps_rollup")["raw"]
        window = [s for s in samples if d0 <= s["device_ns"] <= d1]
        rows.append({
            "name": run["name"], "condition": run["condition"], "round": run["round"],
            "warmup": run["warmup"], "request": request, "load_ms": load_ms,
            "input_preparation_ms": (first(sub, "input_prepared") - first(sub, "request_start")) / 1e6,
            "session_setup_ms": (first(sub, "session_ready") - first(sub, "input_prepared")) / 1e6,
            "first_text_ms": (texts[0] - first(sub, "request_start")) / 1e6 if texts else None,
            "process_to_first_text_ms": (texts[0] - process_start) / 1e6 if texts and request == 0 else None,
            "prefill_api_ms": (first(sub, "prefill_api_end") - first(sub, "prefill_api_start")) / 1e6,
            "decode_to_first_text_ms": (texts[0] - d0) / 1e6 if texts else None,
            "second_text_gap_ms": gaps[0] if gaps else None,
            "median_text_gap_ms": med(gaps[1:]),
            "text_callbacks": len(texts),
            "prefill_tokens": turns["prefill"]["tokens"], "prefill_tps": turns["prefill"]["tokens_per_second"],
            "decode_tokens": turns["decode"]["tokens"], "decode_tps": turns["decode"]["tokens_per_second"],
            "prefill_turn_ms": 1000 * turns["prefill"]["tokens"] / turns["prefill"]["tokens_per_second"],
            "formula_ttft_ms": 1000 * (turns["prefill"]["tokens"] / turns["prefill"]["tokens_per_second"]
                                       + 1 / turns["decode"]["tokens_per_second"]),
            "rss_mib": kib(mem, "Rss") / 1024, "anon_mib": kib(mem, "Anonymous") / 1024,
            "file_rss_mib": (kib(mem, "Rss") - kib(mem, "Anonymous")) / 1024,
            "swap_mib": (kib(mem, "Swap") or 0) / 1024,
            "load_rss_mib": kib(load_mem, "Rss") / 1024, "load_anon_mib": kib(load_mem, "Anonymous") / 1024,
            "decode_policy0_cur_mhz": med([s["freq_khz"]["policy0_cur"] / 1000 for s in window]),
            "decode_policy0_max_mhz": med([s["freq_khz"]["policy0_max"] / 1000 for s in window]),
            "decode_policy6_cur_mhz": med([s["freq_khz"]["policy6_cur"] / 1000 for s in window]),
            "decode_policy6_max_mhz": med([s["freq_khz"]["policy6_max"] / 1000 for s in window]),
            "decode_cpu_temp_max_c": max((max(v for k, v in s["temps"].items() if k.startswith("CPU"))
                                          for s in window if s["temps"]), default=None),
            "decode_samples": len(window),
            "markers": json.dumps(run["markers"]),
            "gate_met": run["before"].get("gate_met", False),
        })
    return rows


def main():
    directory = Path(sys.argv[1])
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = [row for run in manifest["runs"] for row in one_run(directory, run)]
    with (directory / "requests.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = [k for k in rows[0] if k not in ("name", "condition", "round", "warmup", "request", "markers")]
    summary = {}
    for condition in dict.fromkeys(r["condition"] for r in rows):
        measured = [r for r in rows if r["condition"] == condition and not r["warmup"] and r["gate_met"]]
        summary[condition] = {
            "processes": len({r["name"] for r in measured}),
            "first_request": {k: med([r[k] for r in measured if r["request"] == 0]) for k in keys},
            "later_requests": {k: med([r[k] for r in measured if r["request"] > 0]) for k in keys},
            "markers": sorted({r["markers"] for r in measured}),
        }
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    for condition, s in summary.items():
        f, l = s["first_request"], s["later_requests"]
        fmt = lambda v: "-" if v is None else f"{v:.1f}"
        print(f"{condition:24s} load {fmt(f['load_ms'])} | first: d2ft {fmt(f['decode_to_first_text_ms'])} "
              f"gap2 {fmt(f['second_text_gap_ms'])} dec {fmt(f['decode_tps'])} pre {fmt(f['prefill_tps'])} "
              f"| later: d2ft {fmt(l['decode_to_first_text_ms'])} dec {fmt(l['decode_tps'])} "
              f"| rss {fmt(f['rss_mib'])} anon {fmt(f['anon_mib'])} file {fmt(f['file_rss_mib'])} swap {fmt(f['swap_mib'])} "
              f"| p0 {fmt(f['decode_policy0_cur_mhz'])}/{fmt(f['decode_policy0_max_mhz'])} "
              f"p6 {fmt(f['decode_policy6_cur_mhz'])}/{fmt(f['decode_policy6_max_mhz'])} T {fmt(f['decode_cpu_temp_max_c'])} "
              f"{s['markers']}")


if __name__ == "__main__":
    main()
