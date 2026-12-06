#!/usr/bin/env python3
"""Process memory of Gemma 4 E2B on the SM8750 phone over the life of one engine (chapter 12, section 12.3).

CPU (default 4 threads) and GPU with the generic package, NPU with the SM8750 package; benchmark mode, prefill 1024,
decode 256, --max_num_tokens 4096, --num_iterations=2. A shell loop on the phone starts the process in the
background and, until it exits, reads /proc/<pid>/smaps_rollup (Rss, Pss, Pss_Anon, Pss_File, Pss_Shmem,
Private_Dirty, Swap) and /proc/<pid>/status (VmRSS, RssAnon, RssFile, RssShmem) every 0.2 s, stamped with
`date +%s.%N`. The request windows come from the wall-clock times of the "Running single-turn conversation" log
lines, the TTFT and the decode time. GPU and NPU driver allocations need not appear in these per-process counters,
so each sample also reads the machine-wide /proc/meminfo (MemAvailable, MemFree, Cached, AnonPages, Mapped) against
a baseline taken just before the process starts, and every 10th sample (about 2.5 s) takes `dumpsys meminfo <pid>`
(which reports graphics memory through memtrack: "GL mtrack", "EGL mtrack", "Gfx dev") and /proc/<pid>/smaps. The
snapshot taken last inside the decode of the second request is kept: the dumpsys text as is and the smaps grouped
by mapping name. The snapshots cost CPU time, so the decode rates of this batch are not used as throughput data.
Rounds interleave the backends: round 0 is the warmup, rounds 1-3 are measured. Start gate:
phone_gate.cool_down_strict. The batch stops if the thermal status after a run reaches 4. OUT must not exist.
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)


import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import android_bench as ab
import android_ch3_iterations as it
import phone_gate

ROUNDS = 4
REMOTE = "/data/local/tmp/ch12-memory"
FIELDS = ("Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Dirty", "Swap", "VmRSS", "RssAnon", "RssFile",
          "RssShmem")
SYSTEM = ("MemAvailable", "MemFree", "Cached", "AnonPages", "Mapped")
SNAPSHOT_EVERY = 10
REQUEST = re.compile(r"\d\d:\d\d:(\d+\.\d+)\s+\d+ litert_lm_lib\.cc:\d+\] Running single-turn conversation")


def cases():
    return [dict(group="memory", backend=b, prefill=1024, decode=256, capacity=4096, mtp=False, threads=0, prompt="",
                 model="e2b-npu" if b == "npu" else "e2b") for b in ("cpu", "gpu", "npu")]


def sampler(command):
    """A device-side script: run COMMAND in the background and sample its memory until it exits."""
    return f"""mkdir -p {REMOTE}; rm -f {REMOTE}/samples.txt {REMOTE}/log.txt {REMOTE}/dump_* {REMOTE}/smaps_*
B=$(grep -E '^(MemTotal|MemAvailable|MemFree|Cached|AnonPages|Mapped):' /proc/meminfo | tr -s ' ' | tr '\\n' ' ')
echo "base $(date +%s.%N) $B" > {REMOTE}/samples.txt
( {command} > {REMOTE}/log.txt 2>&1 ) &
sleep 0.05
PID=$(pidof litert_lm_advanced_main)
echo "pid $PID" >> {REMOTE}/samples.txt
I=0
while [ -n "$PID" ] && [ -d /proc/$PID ]; do
  T=$(date +%s.%N)
  R=$(grep -E '^(Rss|Pss|Pss_Anon|Pss_File|Pss_Shmem|Private_Dirty|Swap):' /proc/$PID/smaps_rollup 2>/dev/null | tr -s ' ' | tr '\\n' ' ')
  S=$(grep -E '^(VmRSS|RssAnon|RssFile|RssShmem):' /proc/$PID/status 2>/dev/null | tr -s ' \\t' '  ' | tr '\\n' ' ')
  M=$(grep -E '^(MemAvailable|MemFree|Cached|AnonPages|Mapped):' /proc/meminfo | tr -s ' ' | tr '\\n' ' ')
  echo "$T $R $S $M" >> {REMOTE}/samples.txt
  I=$((I + 1))
  if [ $((I % {SNAPSHOT_EVERY})) -eq 1 ]; then
    T2=$(date +%s.%N)
    dumpsys meminfo $PID > {REMOTE}/dump_$T2.txt 2>&1
    cat /proc/$PID/smaps > {REMOTE}/smaps_$T2.txt 2>/dev/null
  fi
  sleep 0.2
done
wait
"""


def parse_samples(text):
    rows, base = [], {}
    for line in text.splitlines():
        if line.startswith("base "):
            base = {name: int(value) / 1024 for name, value in re.findall(r"(\w+):\s+(\d+)\s+kB", line)}
            continue
        if line.startswith("pid") or not line.strip():
            continue
        parts = line.split()
        row = {"t": float(parts[0])}
        for name, value in re.findall(r"(\w+):\s+(\d+)\s+kB", line):
            row[name] = int(value) / 1024          # MiB
        if "Rss" in row:
            for name in SYSTEM:
                if name in row and name in base:
                    row[f"sys_{name}_delta"] = row[name] - base[name]
            rows.append(row)
    return rows, base


DUMPSYS_ROW = re.compile(r"^\s*([A-Za-z.][A-Za-z .]*?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", re.M)


def parse_dumpsys(text):
    """Pss Total, Private Dirty, Private Clean, SwapPss Dirty and Rss Total per category, in MiB."""
    table = text.split("App Summary")[0]
    rows = {}
    for m in DUMPSYS_ROW.finditer(table):
        rows[m.group(1).strip()] = {k: int(m.group(i)) / 1024 for i, k in
                                    enumerate(("pss", "private_dirty", "private_clean", "swap_pss", "rss"), start=2)}
    summary = {}
    for name in ("Native Heap", "Code", "Graphics", "Private Other", "System", "Unknown"):
        m = re.search(r"^\s*" + re.escape(name) + r":\s+(\d+)(?:\s+(\d+))?", text, re.M)
        if m:
            summary[name] = {"pss": int(m.group(1)) / 1024, "rss": int(m.group(2)) / 1024 if m.group(2) else None}
    total = re.search(r"TOTAL PSS:\s+(\d+)\s+TOTAL RSS:\s+(\d+)", text)
    return {"rows": rows, "summary": summary,
            "total_pss": int(total.group(1)) / 1024 if total else None,
            "total_rss": int(total.group(2)) / 1024 if total else None}


def smaps_by_mapping(text):
    """Sum Size, Rss, Pss, Private_Dirty and Swap per mapping name (MiB); anonymous regions without a name are grouped."""
    groups, current = {}, None
    header = re.compile(r"^[0-9a-f]+-[0-9a-f]+\s+\S+\s+[0-9a-f]+\s+\S+\s+\d+\s*(.*)$")
    for line in text.splitlines():
        m = header.match(line)
        if m:
            name = m.group(1).strip() or "[anon]"
            current = groups.setdefault(name, {"regions": 0, "Size": 0.0, "Rss": 0.0, "Pss": 0.0,
                                               "Private_Dirty": 0.0, "Swap": 0.0})
            current["regions"] += 1
            continue
        f = re.match(r"^(Size|Rss|Pss|Private_Dirty|Swap):\s+(\d+)\s+kB", line)
        if f and current is not None:
            current[f.group(1)] += int(f.group(2)) / 1024
    return dict(sorted(groups.items(), key=lambda kv: -kv[1]["Rss"]))


def keep_snapshot(serial, out_dir, name, window):
    """Pull the last dumpsys/smaps snapshot inside WINDOW (start, end) and delete the rest on the device."""
    listing = ab.shell(serial, f"ls {REMOTE}").stdout.split()
    stamps = sorted((float(n[5:-4]), n[5:-4]) for n in listing if n.startswith("dump_") and n.endswith(".txt"))
    inside = [s for s in stamps if window and window[0] <= s[0] <= window[1]]
    chosen = inside[-1] if inside else None
    result = None
    if chosen:
        dump = ab.shell(serial, f"cat {REMOTE}/dump_{chosen[1]}.txt").stdout
        smaps = ab.shell(serial, f"cat {REMOTE}/smaps_{chosen[1]}.txt", timeout=120).stdout
        (out_dir / "raw" / f"{name}.dumpsys.txt").write_text(dump)
        grouped = smaps_by_mapping(smaps)
        (out_dir / "raw" / f"{name}.smaps-by-mapping.json").write_text(json.dumps(grouped, indent=1))
        result = {"t": chosen[0], "dumpsys": parse_dumpsys(dump), "smaps_top": dict(list(grouped.items())[:25])}
    ab.shell(serial, f"rm -f {REMOTE}/dump_* {REMOTE}/smaps_*")
    return result, len(stamps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    manifest = {
        "runner": {"path": "experiments/android_ch12_memory.py", "sha256": ab.sha256(__file__),
                   "helpers_sha256": ab.sha256(ab.__file__), "iterations_sha256": ab.sha256(it.__file__),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"cd {ab.DEVICE_DIR} && sha256sum litert_lm_advanced_main model-e2b.litertlm {ab.NPU_MODEL}", timeout=900).stdout,
        "memtotal": ab.shell(args.serial, "head -1 /proc/meminfo").stdout.strip(),
        "protocol": {"rounds": ROUNDS, "warmup_rounds": 1, "num_iterations": 2, "sample_period_s": 0.2,
                     "snapshot_every_samples": SNAPSHOT_EVERY,
                     "start_gate": "phone_gate.cool_down_strict", "stop": "thermal status >= 4 after a run"},
        "cases": cases(), "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    save()
    stopped = None
    for rnd in range(ROUNDS):
        for index, case in enumerate(manifest["cases"]):
            name = f"r{rnd}-memory-{case['backend']}"
            before = phone_gate.cool_down_strict(args.serial)
            command = ab.command_line(case).replace("--benchmark=true", "--benchmark=true --num_iterations=2")
            started = time.monotonic()
            try:
                result = subprocess.run(["adb", "-s", args.serial, "shell", sampler(command)], capture_output=True,
                                        text=True, errors="replace", timeout=900)
            except subprocess.TimeoutExpired as exc:
                subprocess.run(["adb", "-s", args.serial, "shell", "pkill -f litert_lm_advanced_main"], capture_output=True)
                result = subprocess.CompletedProcess(exc.cmd, -9, "", "TIMEOUT after 900 s")
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(args.serial)
            log = ab.shell(args.serial, f"cat {REMOTE}/log.txt").stdout
            samples_text = ab.shell(args.serial, f"cat {REMOTE}/samples.txt").stdout
            (args.out / "raw" / f"{name}.log").write_text(log)
            (args.out / "raw" / f"{name}.samples.txt").write_text(samples_text)
            iterations = it.parse(log)
            samples, base = parse_samples(samples_text)
            starts = [float(s) for s in REQUEST.findall(log)]
            stages = {"system_base": base}
            decode2 = None
            if len(starts) == 2 and len(iterations) == 2 and iterations[1].get("decode_tps"):
                v = iterations[1]
                decode2 = (starts[1] + v["ttft_s"], starts[1] + v["ttft_s"] + v["decode_count"] / v["decode_tps"])
            snapshot, snapshots_taken = keep_snapshot(args.serial, args.out, name, decode2)
            stages["snapshot_decode2"] = snapshot
            stages["snapshots_taken"] = snapshots_taken
            if samples and len(starts) == 2 and len(iterations) == 2:
                t0 = samples[0]["t"]
                before_first = [s for s in samples if s["t"] < starts[0]]
                stages["engine_ready"] = before_first[-1] if before_first else None
                for i, (start, v) in enumerate(zip(starts, iterations)):
                    end_prefill = start + v["ttft_s"]
                    end_decode = end_prefill + v["decode_count"] / v["decode_tps"]
                    window = [s for s in samples if start <= s["t"] <= end_decode]
                    stages[f"request{i + 1}_max"] = {k: max(s.get(k, 0) for s in window) for k in FIELDS} if window else None
                    if window:
                        stages[f"request{i + 1}_system_used_max"] = max(-s.get("sys_MemAvailable_delta", 0) for s in window)
                    after_req = [s for s in samples if s["t"] >= end_decode]
                    stages[f"request{i + 1}_end"] = after_req[0] if after_req else None
                stages["peak"] = {k: max(s.get(k, 0) for s in samples) for k in FIELDS}
                stages["system_used_peak"] = max(-s.get("sys_MemAvailable_delta", 0) for s in samples)
                stages["process_s"] = round(samples[-1]["t"] - t0, 2)
            errors = []
            if len(iterations) != 2:
                errors.append(f"{len(iterations)} benchmark blocks")
            if not samples:
                errors.append("no memory samples")
            if len(starts) != 2:
                errors.append(f"{len(starts)} request start lines")
            warnings = [] if snapshot else ["no dumpsys snapshot inside the second decode"]
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(case_index=index, round=rnd, warmup=rnd == 0, name=name, command=command,
                                         wall_s=wall, before=before, after=after, iterations=iterations,
                                         samples=len(samples), stages=stages, errors=errors, warnings=warnings))
            save()
            peak = stages.get("peak") or {}
            print(f"{name}: samples {len(samples)} peak Rss {peak.get('Rss', 0):.0f} Pss {peak.get('Pss', 0):.0f} "
                  f"Pss_Anon {peak.get('Pss_Anon', 0):.0f} Pss_File {peak.get('Pss_File', 0):.0f} MiB; "
                  f"system used peak {stages.get('system_used_peak', 0):.0f} MiB; "
                  f"dumpsys total pss {((snapshot or {}).get('dumpsys') or {}).get('total_pss')}; "
                  + " | ".join(f"it{i + 1} dec {v['decode_tps']}" for i, v in enumerate(iterations))
                  + f" thermal {after.get('thermal_status')} errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    summary = []
    for index, case in enumerate(manifest["cases"]):
        runs = [r for r in manifest["runs"] if r["case_index"] == index and not r["warmup"] and not r["errors"]]
        row = dict(case, valid_runs=len(runs))
        for stage in ("engine_ready", "request1_max", "request1_end", "request2_max", "request2_end", "peak"):
            for field in FIELDS:
                series = [r["stages"][stage][field] for r in runs if r["stages"].get(stage) and field in r["stages"][stage]]
                row[f"{stage}_{field}_median"] = statistics.median(series) if series else None
        for key in ("request1_system_used_max", "request2_system_used_max", "system_used_peak"):
            series = [r["stages"][key] for r in runs if r["stages"].get(key) is not None]
            row[f"{key}_median"] = statistics.median(series) if series else None
        snaps = [r["stages"]["snapshot_decode2"]["dumpsys"] for r in runs if r["stages"].get("snapshot_decode2")]
        for key in ("total_pss", "total_rss"):
            series = [d[key] for d in snaps if d.get(key) is not None]
            row[f"decode2_dumpsys_{key}_median"] = statistics.median(series) if series else None
        for category in ("Native Heap", "Gfx dev", "EGL mtrack", "GL mtrack", "Other dev", ".so mmap", "Other mmap", "Unknown"):
            series = [d["rows"][category]["pss"] for d in snaps if category in d["rows"]]
            row[f"decode2_dumpsys_{category}_pss_median"] = statistics.median(series) if series else None
        for metric in ("decode_tps", "prefill_tps"):
            series = [r["iterations"][1][metric] for r in runs]
            row[f"it2_{metric}_median"] = statistics.median(series) if series else None
        summary.append(row)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
