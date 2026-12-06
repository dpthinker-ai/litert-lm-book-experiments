#!/usr/bin/env python3
"""Laya multilingual on the Mac (decision-model chapter, ROADMAP appendix 5, decisions D13a-c).

Runs laya_run.cc, built against liblitert-lm.dylib of the litert-lm 0.17.0 wheel (the LiteRT runtime that
LiteRT-LM v0.17.0 ships), on the embedding-input graphs of litert-community/Laya-Multilingual-LiteRT at revision
laya_common.REVISION. Every process first answers the model card's example once (the warmup, not counted), then
answers every question of the request file once. Requests: the card example, then the 105 questions of the
notification set (35 notifications x alert, category, urgency) in each variant of laya_common.VARIANTS.
Configurations: CPU with 4 threads (the card's desktop setting) and GPU with FP32 arithmetic, each at window 256 and
512; CPU with 8 threads at window 256 as a check. Three processes per configuration. The Mac must be on AC power.

  tmp/laya-venv/bin/python experiments/laya_mac.py --out experiments/data/<date>/mac-laya-ml-v0.17.0
OUT must not exist. Build the runner first (see laya_run.cc; the Mac binary is tmp/laya/bin/laya_run_mac).
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import laya_common as lc

REPEATS = 3
CONFIGS = [("cpu", 256, 4), ("gpu", 256, 4), ("cpu", 512, 4), ("gpu", 512, 4), ("cpu", 256, 8)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_requests(tok, window, calibration):
    """Return (request text, question index). The card example comes first."""
    lines, index = [], []
    ex = lc.CARD_EXAMPLE
    q = lc.to_internal(ex["question"])
    ids, markers = lc.build_sequence(tok, ex["state"], q, window)
    t, _ = lc.temperature(calibration, "choice", 2)
    lines.append(" ".join(map(str, ["q", "card", 0, t, len(ids), len(markers), *ids, *markers, "|",
                                    *ex["question"]["criteria"]])))
    index.append({"qid": "card", "tokens": len(ids)})
    for variant, (schema, language) in lc.VARIANTS.items():
        for it in lc.ITEMS:
            for kind in lc.KINDS:
                qdef = lc.SCHEMAS[schema][kind]
                q = lc.to_internal(qdef)
                ids, markers = lc.build_sequence(tok, lc.text_of(it, language), q, window)
                t, bucket = lc.temperature(calibration, qdef["type"], len(markers))
                qid = f"{variant}/{kind}/{it['id']}"
                labels = lc.display_labels(schema, kind)
                lines.append(" ".join(map(str, ["q", qid, lc.QTYPES[qdef["type"]], t, len(ids), len(markers),
                                                *ids, *markers, "|", *labels])))
                index.append({"qid": qid, "variant": variant, "schema": schema, "language": language, "kind": kind,
                              "id": it["id"], "tokens": len(ids),
                              "markers": markers, "bucket": bucket, "label": str(it[kind])})
    return "\n".join(lines) + "\n", index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--binary", default=str(lc.REPO / "tmp/laya/bin/laya_run_mac"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    batt = subprocess.run(["pmset", "-g", "batt"], text=True, capture_output=True).stdout
    if "AC Power" not in batt:
        sys.exit("not on AC power")

    tok = lc.load_tokenizer()
    calibration = lc.load_calibration()
    files = {name: lc.ASSETS / name for name in (
        "laya_ml_s256_embeds_wfp16.tflite", "laya_ml_s512_embeds_wfp16.tflite", "laya_ml_act_head_fp32.tflite",
        "token_embeddings_fp16.bin", "tokenizer.json", "laya_ml_calibration.json")}
    manifest = {
        "script": "experiments/laya_mac.py", "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_repository": "litert-community/Laya-Multilingual-LiteRT", "revision": lc.REVISION,
        "checkpoint": lc.CHECKPOINT, "files": {k: sha256(v) for k, v in files.items()},
        "runner_sha256": sha256(lc.ROOT / "laya_run.cc"), "binary_sha256": sha256(args.binary),
        "machine": platform.machine(), "macos": platform.mac_ver()[0], "power": batt.strip(),
        "configs": CONFIGS, "repeats": REPEATS, "runs": [],
    }
    for window in (256, 512):
        text, index = build_requests(tok, window, calibration)
        (out / f"requests-s{window}.txt").write_text(text)
        (out / f"index-s{window}.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    for rep in range(REPEATS):
        for backend, window, threads in CONFIGS:
            name = f"{backend}-s{window}-t{threads}-r{rep}"
            cmd = [args.binary, "--backend", backend, "--threads", str(threads),
                   "--main", str(files[f"laya_ml_s{window}_embeds_wfp16.tflite"]),
                   "--act", str(files["laya_ml_act_head_fp32.tflite"]),
                   "--table", str(files["token_embeddings_fp16.bin"]),
                   "--requests", str(out / f"requests-s{window}.txt"), "--out", str(out / f"{name}.jsonl")]
            with open(out / f"{name}.stderr.log", "w") as err:
                rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err).returncode
            manifest["runs"].append({"name": name, "backend": backend, "window": window, "threads": threads,
                                     "repeat": rep, "returncode": rc, "cmd": cmd})
            print(name, "rc", rc, flush=True)
    manifest["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
