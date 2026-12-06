#!/usr/bin/env python3
"""The derived cache files of Gemma 4 E2B on the Mac and on the SM8750 phone (chapter 12, section 12.4).

Lists the model file and every cache file next to it (XNNPACK weight cache, ML Drift program and weight cache),
with size and modification time, on the Mac (local directory) and on the phone (`adb shell stat`). The cache names
carry the identifier <mtime seconds>_<size> of the model file. Nothing is run or changed.
Usage: python3 experiments/e2b_cache_files.py --mac-dir tmp/bench-v0.17.0-e2b --serial SERIAL \
         --phone-model /data/local/tmp/litertlm-v017/model-e2b.litertlm \
         --phone-model /data/local/tmp/litertlm/model-e2b-npu.litertlm OUT.json
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess


def row(name, size, mtime):
    return {"name": name, "bytes": size, "mtime": mtime,
            "mtime_utc": datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac-dir", type=Path, required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--phone-model", action="append", required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    mac = [row(p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in sorted(args.mac_dir.iterdir())
           if p.name.startswith("model.litertlm")]
    phone = []
    for model in args.phone_model:
        listing = subprocess.run(["adb", "-s", args.serial, "shell", f"stat -c '%s %Y %n' {model}*"],
                                 capture_output=True, text=True, check=True).stdout
        for line in listing.splitlines():
            size, mtime, name = line.split(" ", 2)
            phone.append(row(name, int(size), int(mtime)))
    result = {"mac": {"dir": str(args.mac_dir), "files": mac},
              "phone": {"models": args.phone_model, "files": phone},
              "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    args.out.write_text(json.dumps(result, indent=1))
    for device in ("mac", "phone"):
        for f in result[device]["files"]:
            print(device, f["bytes"], f["mtime"], f["name"])


if __name__ == "__main__":
    main()
