#!/usr/bin/env python3
"""Memory counters of one Gemma 4 E2B process on the Mac (chapter 12, section 12.3).

CPU (8 threads) and GPU, --max_num_tokens 4096, Session prefill of 1024 tokens and 128 decode steps, v0.17.0 Python
API. At each stage (start, engine created, after prefill, after decode, after Session.close and Engine.close) the
worker records:
  footprint   `footprint -p <pid>`: dirty memory by category, including GPU allocations (macOS accounting);
              footprint_graphics is the "Owned physical footprint (unmapped) (graphics)" line
  rss         `ps -o rss= -p <pid>`: resident pages, clean file pages included
  vmmap       `vmmap <pid>`: the summary rows (mapped file, owned unmapped graphics, MALLOC_LARGE, TOTAL) and every
              "mapped file" region of the model and cache files, listed and grouped by file (model, XNNPACK weight
              cache, ML Drift weight and program cache)
  system      `vm_stat`: machine-wide wired, file-backed and anonymous pages; other processes add noise, so only the
              differences between stages of one process are used
Nothing is timed, so the power state does not matter. One fresh process per measurement, 3 per backend.
Run with the v0.17.0 interpreter:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/ch12_mac_memory.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-ch12-memory-v0.17.0
OUT must not exist.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

UNITS = {"B": 1, "K": 1024, "KB": 1024, "M": 1024 ** 2, "MB": 1024 ** 2, "G": 1024 ** 3, "GB": 1024 ** 3}


def size(text):
    m = re.match(r"([0-9.]+)\s*([KMG]?B?)", text.strip())
    return round(float(m.group(1)) * UNITS.get(m.group(2) or "B", 1)) if m else None


def region_kind(path):
    name = Path(path).name
    for key in ("xnnpack_cache", "mldrift_weight_cache", "mldrift_program_cache"):
        if key in name:
            return ("mtp_drafter_" if "mtp_drafter" in name else "") + key
    return "model" if name.endswith(".litertlm") else None


def counters():
    pid = str(os.getpid())
    fp = subprocess.run(["footprint", "-p", pid], capture_output=True, text=True).stdout
    total = re.search(r"Footprint:\s*([0-9.]+\s*(?:B|KB|MB|GB))", fp)
    graphics = re.search(r"^\s*([0-9.]+\s*(?:B|KB|MB|GB))\s.*Owned physical footprint \(unmapped\) \(graphics\)", fp, re.M)
    rss_kb = int(subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True).stdout.strip())
    vm = subprocess.run(["vmmap", pid], capture_output=True, text=True).stdout
    row = {"footprint": size(total.group(1)) if total else None,
           "footprint_graphics": size(graphics.group(1)) if graphics else 0,
           "rss": rss_kb * 1024}
    head = re.search(r"^REGION TYPE\s+SIZE", vm, re.M)
    table = vm[head.start():] if head else ""
    for label, key in (("mapped file", "mapped_file"), ("owned unmapped (graphics)", "owned_unmapped_graphics"),
                       ("MALLOC_LARGE", "malloc_large"), ("TOTAL", "vm_total")):
        m = re.search(r"^" + re.escape(label) + r"\s+([0-9.]+[KMGB]?)\s+([0-9.]+[KMGB]?)\s+([0-9.]+[KMGB]?)\s", table, re.M)
        row[key + "_virtual"] = size(m.group(1)) if m else 0
        row[key + "_resident"] = size(m.group(2)) if m else 0
        row[key + "_dirty"] = size(m.group(3)) if m else 0
    files, regions = {}, []
    for m in re.finditer(r"^mapped file\s+(\S+)\s+\[\s*(\S+)\s+(\S+)\s+(\S+)\s+\S+\]\s.*?(/\S.*)$", vm, re.M):
        kind = region_kind(m.group(5).strip())
        if kind:
            entry = files.setdefault(kind, {"regions": 0, "virtual": 0, "resident": 0, "dirty": 0})
            entry["regions"] += 1
            entry["virtual"] += size(m.group(2))
            entry["resident"] += size(m.group(3))
            entry["dirty"] += size(m.group(4))
            regions.append({"kind": kind, "range": m.group(1), "virtual": size(m.group(2)),
                            "resident": size(m.group(3)), "dirty": size(m.group(4))})
    row["mapped_by_file"] = files
    row["mapped_regions"] = sorted(regions, key=lambda r: (r["kind"], -r["virtual"]))
    vs = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", vs).group(1))
    for label, key in (("Pages wired down", "system_wired"), ("File-backed pages", "system_file_backed"),
                       ("Anonymous pages", "system_anonymous"), ("Pages free", "system_free")):
        row[key] = int(re.search(re.escape(label) + r":\s+(\d+)", vs).group(1)) * page
    return row


def worker(model, backend):
    import litert_lm
    from litert_lm import interfaces
    rows = {"start": counters()}
    be = interfaces.CPU(thread_count=8) if backend == "cpu" else interfaces.GPU()
    engine = litert_lm.Engine(str(model), backend=be, max_num_tokens=4096)
    rows["engine"] = counters()
    base = "The cache keeps the keys and values of every earlier position so each step reads them back. "
    ids = engine.tokenize(base * 80)[:1024]
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=128)
    session.run_prefill([engine.detokenize(ids)])
    rows["after_prefill"] = counters()
    for _ in session.run_decode_async():
        pass
    rows["after_decode"] = counters()
    session.close()
    engine.close()
    time.sleep(1)
    rows["released"] = counters()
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
    args.out.mkdir(parents=True)
    model = args.model.resolve(strict=True)
    manifest = {"runner": {"path": "experiments/ch12_mac_memory.py",
                           "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
                "model": {"path": str(model), "bytes": model.stat().st_size}, "runs": []}
    for backend in ("cpu", "gpu"):
        for repeat in range(3):
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", str(model), "--worker", backend],
                                    capture_output=True, text=True, timeout=1800)
            found = [l for l in result.stdout.splitlines() if l.startswith("RESULT ")]
            rows = json.loads(found[0][len("RESULT "):]) if found else None
            manifest["runs"].append({"backend": backend, "repeat": repeat, "stages": rows,
                                     "errors": [] if rows else [f"exit {result.returncode}", result.stderr[-2000:]]})
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            if rows:
                print(backend, repeat, {k: {c: round(v / 2 ** 20) for c, v in st.items()
                                            if c in ("footprint", "rss", "mapped_file_resident", "footprint_graphics")}
                                        for k, st in rows.items()}, flush=True)
    summary = {}
    for backend in ("cpu", "gpu"):
        runs = [r["stages"] for r in manifest["runs"] if r["backend"] == backend and r["stages"]]
        if not runs:
            summary[backend] = None
            continue
        summary[backend] = {}
        for stage in runs[0]:
            row = {c: statistics.median(r[stage][c] for r in runs) for c in runs[0][stage]
                   if c not in ("mapped_by_file", "mapped_regions")}
            kinds = sorted({k for r in runs for k in r[stage]["mapped_by_file"]})
            row["mapped_by_file"] = {k: {f: statistics.median(r[stage]["mapped_by_file"].get(k, {}).get(f, 0) for r in runs)
                                         for f in ("regions", "virtual", "resident", "dirty")} for k in kinds}
            summary[backend][stage] = row
    manifest["summary_median"] = summary
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
