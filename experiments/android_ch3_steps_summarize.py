#!/usr/bin/env python3
"""Recompute the first-decode-step measurements (android_ch3_steps.py) from the raw event logs.

For each request, the decode call's duration (decode_api_start to decode_api_end) covers the
1, 2 or 3 decode steps the request was capped at. Medians use measured rounds only; the first
request of a process (the first sampling after engine load) is kept apart from the later ones.
Usage: python3 experiments/android_ch3_steps_summarize.py experiments/data/2026-09-28/android-e2b-ch3-steps-v0.17.0
"""

import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys


def main():
    directory = Path(sys.argv[1])
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = []
    for run in manifest["runs"]:
        path = directory / "raw" / f"{run['name']}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["events_sha256"]:
            raise ValueError(f"hash mismatch: {path}")
        events = sorted((json.loads(l) for l in path.read_text().splitlines()), key=lambda e: e["ns"])
        for request in sorted({e["request"] for e in events if e["request"] >= 0}):
            sub = [e for e in events if e["request"] == request]
            at = lambda name: next(e["ns"] for e in sub if e["event"] == name)
            texts = [e for e in sub if e["event"] == "callback" and e["text"]]
            decode = next(e for e in sub if e["event"] == "benchmark_turn" and e["kind"] == "decode")
            rows.append({
                "name": run["name"], "condition": run["condition"], "max_output": run["max_output"],
                "warmup": run["warmup"], "request": request,
                "decode_call_ms": (at("decode_api_end") - at("decode_api_start")) / 1e6,
                "first_text_after_decode_start_ms":
                    (texts[0]["ns"] - at("decode_api_start")) / 1e6 if texts else None,
                "decode_tokens": decode["tokens"],
                "prefill_api_ms": (at("prefill_api_end") - at("prefill_api_start")) / 1e6,
                "markers": json.dumps(run["markers"]),
                "gate_met": run["before"].get("gate_met", False),
            })
    with (directory / "requests.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for condition in dict.fromkeys(r["condition"] for r in rows):
        measured = [r for r in rows if r["condition"] == condition and not r["warmup"] and r["gate_met"]]
        pick = lambda first, key: statistics.median(
            [r[key] for r in measured if (r["request"] == 0) == first and r[key] is not None])
        summary[condition] = {
            "max_output": measured[0]["max_output"],
            "first_request_decode_call_ms": pick(True, "decode_call_ms"),
            "later_requests_decode_call_ms": pick(False, "decode_call_ms"),
            "later_requests_first_text_ms": pick(False, "first_text_after_decode_start_ms"),
            "decode_tokens": sorted({r["decode_tokens"] for r in measured}),
            "markers": sorted({r["markers"] for r in measured}),
            "processes": len({r["name"] for r in measured}),
        }
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    for condition, s in summary.items():
        print(f"{condition:24s} first {s['first_request_decode_call_ms']:8.1f} ms | later {s['later_requests_decode_call_ms']:6.1f} ms"
              f" | first text {s['later_requests_first_text_ms']:6.1f} | tokens {s['decode_tokens']} {s['markers']}")


if __name__ == "__main__":
    main()
