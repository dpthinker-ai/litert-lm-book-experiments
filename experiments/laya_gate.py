#!/usr/bin/env python3
"""Check this book's Laya host and runner against the 201 gate rows of the model package (chapter 14).

The gate file is fixtures/gate_rows_s256.json of litert-community/Laya-Multilingual-LiteRT at revision
laya_common.REVISION (English and Japanese rows; each row keeps the question, the state, the token ids and marker
positions built by the upstream host, and the scores of the official laya 0.3.4 fp32 CPU run at temperature 1).
Two checks:
  builder  rebuild every row with laya_common.build_sequence (tokenizers 0.23.2) and compare ids and markers
  runner   feed the gate's own ids and markers to laya_run.cc (window 256) on the Mac CPU (4 threads) and GPU, and,
           with --serial, on the SM8750 phone CPU (4 threads) and GPU; compare the marker scores, the T=1
           probabilities, the argmax of choice and score rows, and the act probability with the gate values
Each runner process answers the card example once (not counted) and then every gate row once. The phone runs start
behind phone_gate.cool_down_strict. OUT must not exist.
  tmp/laya-venv/bin/python experiments/laya_gate.py --out experiments/data/<date>/laya-gate-v0.17.0 [--serial <serial>]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import laya_common as lc

GATE = lc.ASSETS / "fixtures/gate_rows_s256.json"
GATE_SHA256 = "037bd3c83f02f5aade4c559984a55d31cd4c231af493aee5fb880a4af35a7aa8"
MAC_BIN = lc.REPO / "tmp/laya/bin/laya_run_mac"
REMOTE = "/data/local/tmp/laya"
LIB = "/data/local/tmp/litertlm-v017/ch3-capi"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def request_text(rows, calibration):
    card = lc.CARD_EXAMPLE
    q = lc.to_internal(card["question"])
    ids, markers = lc.build_sequence(lc.load_tokenizer(), card["state"], q, 256)
    t, _ = lc.temperature(calibration, "choice", 2)
    lines = [" ".join(map(str, ["q", "card", 0, t, len(ids), len(markers), *ids, *markers, "|", "refund", "help"]))]
    for r in rows:
        ids = json.loads(r["sequence_ids"]) if isinstance(r["sequence_ids"], str) else r["sequence_ids"]
        markers = r["marker_positions"]
        lines.append(" ".join(map(str, ["q", r["row_id"], r["qtype"], 1.0, len(ids), len(markers), *ids, *markers])))
    return "\n".join(lines) + "\n"


def compare(rows, events):
    got = {e["qid"]: e for e in events if e.get("event") == "question"}
    out = {"rows": 0, "max_score_diff": 0.0, "max_prob_diff": 0.0, "max_act_diff": 0.0,
           "argmax_rows": 0, "argmax_same": 0, "all_argmax_same": 0}
    for r in rows:
        e = got[r["row_id"]]
        diff = max(abs(a - b) for a, b in zip(e["raw"], r["raw_logits"]))
        p = lc.softmax(e["raw"])
        pdiff = max(abs(a - b) for a, b in zip(p, r["probabilities"]))
        act = lc.softmax(e["act"])[0]
        same = max(range(len(p)), key=lambda i: p[i]) == max(range(len(r["probabilities"])),
                                                             key=lambda i: r["probabilities"][i])
        out["rows"] += 1
        out["max_score_diff"] = max(out["max_score_diff"], diff)
        out["max_prob_diff"] = max(out["max_prob_diff"], pdiff)
        out["max_act_diff"] = max(out["max_act_diff"], abs(act - r["act_probability"]))
        out["all_argmax_same"] += same
        if r["qtype"] in (0, 1):
            out["argmax_rows"] += 1
            out["argmax_same"] += same
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--serial")
    args = ap.parse_args()
    args.out.mkdir(parents=True)
    assert sha256(GATE) == GATE_SHA256, "gate file hash mismatch"
    gate = json.loads(GATE.read_text())
    rows = gate["rows"]
    tok = lc.load_tokenizer()

    builder = {"rows": len(rows), "ids_equal": 0, "markers_equal": 0, "mismatches": []}
    for r in rows:
        q = lc.to_internal(r["question"])
        ids, markers = lc.build_sequence(tok, r["state"], q, gate["window"], gate["head_max_len"])
        want = json.loads(r["sequence_ids"]) if isinstance(r["sequence_ids"], str) else r["sequence_ids"]
        builder["ids_equal"] += ids == want
        builder["markers_equal"] += markers == r["marker_positions"]
        if ids != want or markers != r["marker_positions"]:
            builder["mismatches"].append(r["row_id"])

    calibration = lc.load_calibration()
    (args.out / "requests.txt").write_text(request_text(rows, calibration))
    runs = {}
    common = ["--main", str(lc.ASSETS / "laya_ml_s256_embeds_wfp16.tflite"),
              "--act", str(lc.ASSETS / "laya_ml_act_head_fp32.tflite"),
              "--table", str(lc.ASSETS / "token_embeddings_fp16.bin"), "--requests", str(args.out / "requests.txt")]
    for backend in ("cpu", "gpu"):
        name = f"mac-{backend}"
        with open(args.out / f"{name}.stderr.log", "w") as err:
            rc = subprocess.run([str(MAC_BIN), "--backend", backend, "--threads", "4", *common,
                                 "--out", str(args.out / f"{name}.jsonl")], stdout=subprocess.DEVNULL, stderr=err).returncode
        events = [json.loads(l) for l in (args.out / f"{name}.jsonl").read_text().splitlines()]
        runs[name] = {"returncode": rc, **compare(rows, events)}
        print(name, runs[name], flush=True)

    if args.serial:
        import android_bench as ab
        import phone_gate
        subprocess.run(["adb", "-s", args.serial, "push", str(args.out / "requests.txt"), f"{REMOTE}/gate.txt"],
                       check=True, capture_output=True)
        for backend in ("cpu", "gpu"):
            name = f"phone-{backend}"
            before = phone_gate.cool_down_strict(args.serial)
            log = f"{REMOTE}/gate-{backend}.jsonl"
            cmd = (f"cd {LIB} && LD_LIBRARY_PATH={LIB} ./laya_run --backend {backend} --threads 4 "
                   f"--main {REMOTE}/laya_ml_s256_embeds_wfp16.tflite --act {REMOTE}/laya_ml_act_head_fp32.tflite "
                   f"--table {REMOTE}/token_embeddings_fp16.bin --requests {REMOTE}/gate.txt --out {log}")
            result = subprocess.run(["adb", "-s", args.serial, "shell", cmd], capture_output=True, text=True, errors="replace")
            after = ab.device_state(args.serial)
            subprocess.run(["adb", "-s", args.serial, "pull", log, str(args.out / f"{name}.jsonl")], capture_output=True)
            (args.out / f"{name}.stderr.log").write_text(result.stderr)
            events = [json.loads(l) for l in (args.out / f"{name}.jsonl").read_text().splitlines()]
            runs[name] = {"returncode": result.returncode, "gate_met": before.get("gate_met"),
                          "thermal_after": after.get("thermal_status"), **compare(rows, events)}
            print(name, runs[name], flush=True)

    summary = {"script": "experiments/laya_gate.py", "gate_file": str(GATE.relative_to(lc.REPO)), "gate_sha256": GATE_SHA256,
               "revision": lc.REVISION, "runner_sha256": sha256(lc.ROOT / "laya_run.cc"),
               "languages": sorted({r["language"] for r in rows}), "builder": builder, "runs": runs}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({"builder": {k: v for k, v in builder.items() if k != "mismatches"},
                      "builder_mismatches": builder["mismatches"][:10]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
