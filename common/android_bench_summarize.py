#!/usr/bin/env python3
"""Re-summarize an android_bench.py run from its raw logs.

Recomputes every metric from raw/*.log, accepts decode counts above the request
when MTP is on, and classifies the cache state of each run:
  CPU: "XNNPack weight cache loaded from" (hit) vs "written to" (write)
  GPU: "Initialized InferenceContext from serialized data" present (hit) or not (miss)
Only measured runs that started at thermal status 0 count; runs whose status rose
during the run are counted in ended_hot_runs. Init medians use cache-hit runs only. Usage: android_bench_summarize.py <run-dir>
"""

import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

METRICS = {
    "init_ms": r"Init Total:\s*([0-9.]+)\s*ms",
    "ttft_s": r"Time to first token:\s*([0-9.]+)\s*s",
    "prefill_tps": r"Prefill Speed:\s*([0-9.]+)\s*tokens/sec",
    "decode_tps": r"Decode Speed:\s*([0-9.]+)\s*tokens/sec",
    "peak_rss_swap_mib": r"Peak private footprint:\s*([0-9.]+)\s*MB",
    "mtp_success_rate": r"MTP Drafter - Success rate:\s*([0-9.]+)",
}


def cache_state(text, backend):
    if backend == "npu":
        return "n/a"  # QNN contexts are created from the bytecode in the model file
    if backend == "cpu":
        if "XNNPack weight cache build" in text or "XNNPack weight cache: written" in text:
            return "write"
        return "hit" if "XNNPack weight cache loaded from" in text else "unknown"
    return "hit" if "Initialized InferenceContext from serialized data" in text else "miss"


LOG_PREFIX = re.compile(r"^(?:[IWEF]\d{4} |INFO:|VERBOSE:|WARNING:|ERROR:)")


def response_text(text):
    """Conversation runs print the answer between the settings dump and BenchmarkInfo."""
    if "BenchmarkInfo:" not in text or "error_on_invalid_sampled_token_id:" not in text:
        return None
    body = text.split("BenchmarkInfo:", 1)[0].rsplit("error_on_invalid_sampled_token_id:", 1)[1]
    lines = [line for line in body.splitlines()[1:] if not LOG_PREFIX.match(line)]
    return "\n".join(lines).strip()


def parse(text, case):
    values, errors = {}, []
    for name, pattern in METRICS.items():
        found = re.findall(pattern, text)
        if found:
            values[name] = float(found[-1])
        elif name != "mtp_success_rate":
            errors.append(f"missing {name}")
    for label, expected in (("Prefill", case["prefill"]), ("Decode", case["decode"])):
        counts = [int(c) for c in re.findall(rf"{label} Turn \d+: Processed (\d+) tokens", text)]
        values[f"{label.lower()}_count"] = counts[0] if len(counts) == 1 else None
        if len(counts) != 1:
            errors.append(f"{label} turns {counts}")
        elif label == "Prefill" and expected and counts[0] != expected:
            errors.append(f"prefill count {counts[0]} != {expected}")
        elif label == "Decode" and expected and (counts[0] < expected if case["mtp"] else counts[0] != expected):
            errors.append(f"decode count {counts[0]} vs {expected}")
    if re.search(r"^(?:ERROR:|E\d{4}\s|F\d{4}\s)", text, re.MULTILINE):
        errors.append("native error line")
    return values, errors


def main():
    run_dir = Path(sys.argv[1])
    manifest = json.loads((run_dir / "manifest.json").read_text())
    rows, per_run = [], []
    for index, case in enumerate(manifest["cases"]):
        measured = []
        for record in manifest["runs"]:
            if record["case_index"] != index:
                continue
            text = (run_dir / "raw" / f"{record['name']}.log").read_text(errors="replace")
            values, errors = parse(text, case)
            answer = response_text(text) if case.get("group") == "conversation" else None
            values["text_sha256"] = hashlib.sha256(answer.encode()).hexdigest()[:16] if answer else None
            state = cache_state(text, case["backend"])
            per_run.append(dict(name=record["name"], warmup=record["warmup"], cache=state,
                                temp_before=record["before"]["battery_temp_c"],
                                temp_after=record["after"]["battery_temp_c"],
                                thermal_before=record["before"]["thermal_status"],
                                errors=";".join(errors), **values))
            started_cool = str(record["before"]["thermal_status"]) == "0"
            if not record["warmup"] and not errors and started_cool:
                measured.append(dict(values, cache=state,
                                     ended_hot=str(record["after"]["thermal_status"]) != "0"))
        row = dict(case, valid_runs=len(measured), ended_hot_runs=sum(m["ended_hot"] for m in measured),
                   text_sha256=";".join(sorted({m["text_sha256"] for m in measured if m.get("text_sha256")})))
        for metric in list(METRICS) + ["prefill_count", "decode_count"]:
            series = [m[metric] for m in measured if m.get(metric) is not None]
            if metric == "init_ms":
                series = [m[metric] for m in measured if m["cache"] in ("hit", "n/a") and m.get(metric) is not None]
                row["init_hit_runs"] = len(series)
            row[f"{metric}_median"] = round(statistics.median(series), 3) if series else None
            row[f"{metric}_runs"] = ";".join(f"{v:g}" for v in series)
        rows.append(row)
    for name, data in (("summary-recomputed.csv", rows), ("runs-recomputed.csv", per_run)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        with (run_dir / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    for row in rows:
        print(row["group"], row.get("model", ""), row["backend"], row["prefill"], "t", row["threads"], "mtp", row["mtp"],
              "valid", row["valid_runs"], "prefill", row["prefill_tps_median"], "decode", row["decode_tps_median"],
              "ttft", row["ttft_s_median"], "init(hit)", row["init_ms_median"], f"n={row['init_hit_runs']}",
              "mem", row["peak_rss_swap_mib_median"], "r", row["mtp_success_rate_median"],
              "dcount", row["decode_count_median"])


if __name__ == "__main__":
    main()
