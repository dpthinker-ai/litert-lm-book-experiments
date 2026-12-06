#!/usr/bin/env python3
"""Laya multilingual on the SM8750 phone (decision-model chapter, ROADMAP appendix 5, decisions D13a and D13e).

Runs laya_run.cc, cross-compiled against the libLiteRt.so of the v0.17.0 C API bundle (LiteRT 9fe5be4, the runtime
LiteRT-LM v0.17.0 links), on the embedding-input graphs of litert-community/Laya-Multilingual-LiteRT at revision
laya_common.REVISION. Tokenization and the prompt builder run on the Mac (laya_mac.py writes the request files, the
same ones as the Mac runs); the phone gathers the token-table rows, runs both graphs and decodes.
Part `bench`: CPU 4 threads and GPU (OpenCL, FP32 arithmetic) at window 256 and 512, on the card example plus the
105 questions of the `zh` variant (a short process keeps the phone from heating up during a run). Each
configuration runs one warmup process and three measured processes; every process answers the card example once
untimed, then every question once. Part `all`: GPU at window 256, one process over every variant (421 requests), to
check agreement with the Mac. Start gate: phone_gate.cool_down_strict; the batch stops if the thermal status after
a run reaches 4.
Part `demo`: GPU, window 256, five notifications with the three `zh` questions, printed with --print (the terminal
output is kept as demo-gpu.stdout.txt).
  python3 experiments/android_laya.py --serial <serial> --requests experiments/data/<date>/mac-laya-ml-v0.17.0 \
      --out experiments/data/<date>/android-laya-ml-v0.17.0
OUT must not exist.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

import android_bench as ab
import android_ch3_probe as probe
import laya_common as lc
import phone_gate

ROUNDS = 4  # the first is the warmup round
CLIENT = Path("tmp/laya/bin/laya_run_android")
REMOTE = "/data/local/tmp/laya"
CONFIGS = [("cpu", 256), ("gpu", 256), ("cpu", 512), ("gpu", 512)]
FILES = ("laya_ml_s256_embeds_wfp16.tflite", "laya_ml_s512_embeds_wfp16.tflite", "laya_ml_act_head_fp32.tflite",
         "token_embeddings_fp16.bin")
DEMO_IDS = (1, 8, 16, 22, 29)
DEMO_QUESTION = {"alert": "需要立即提醒？", "category": "属于哪一类？", "urgency": "紧急程度（1–5）？"}


def adb(serial, *args, check=True):
    return subprocess.run(["adb", "-s", serial, *args], check=check, capture_output=True, text=True)


def demo_requests(tok, calibration):
    lines = []
    ex = lc.CARD_EXAMPLE
    q = lc.to_internal(ex["question"])
    ids, markers = lc.build_sequence(tok, ex["state"], q, 256)
    t, _ = lc.temperature(calibration, "choice", 2)
    lines.append(" ".join(map(str, ["q", "card", 0, t, len(ids), len(markers), *ids, *markers, "|",
                                    *ex["question"]["criteria"]])))
    for iid in DEMO_IDS:
        text = next(x for x in lc.ITEMS if x["id"] == iid)["text"]
        for n, kind in enumerate(lc.KINDS):
            qdef = lc.SCHEMAS["zh"][kind]
            q = lc.to_internal(qdef)
            ids, markers = lc.build_sequence(tok, text, q, 256)
            t, _ = lc.temperature(calibration, qdef["type"], len(markers))
            if n == 0:
                lines.append("# ")
                lines.append(f"# 通知：{text}")
            lines.append(f"# {DEMO_QUESTION[kind]}（{len(ids)} 个 token）")
            lines.append(" ".join(map(str, ["q", f"zh/{kind}/{iid}", lc.QTYPES[qdef["type"]], t, len(ids),
                                            len(markers), *ids, *markers, "|", *lc.display_labels("zh", kind)])))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serial", required=True)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="bench,all,demo")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True)
    lib_dir = probe.GPU_DIR
    adb(args.serial, "shell", f"mkdir -p {REMOTE}")
    have = adb(args.serial, "shell", f"ls -l {REMOTE}", check=False).stdout
    for name in FILES:
        size = (lc.ASSETS / name).stat().st_size
        if f" {size} " not in " ".join(l for l in have.splitlines() if l.endswith(name)) + " ":
            adb(args.serial, "push", str(lc.ASSETS / name), f"{REMOTE}/{name}")
    adb(args.serial, "push", str(CLIENT), f"{lib_dir}/laya_run")
    for w in (256, 512):
        lines = (args.requests / f"requests-s{w}.txt").read_text().splitlines()
        zh = [l for l in lines if l.split()[1] == "card" or l.split()[1].startswith("zh/")]
        (args.out / f"requests-zh-s{w}.txt").write_text("\n".join(zh) + "\n")
        adb(args.serial, "push", str(args.out / f"requests-zh-s{w}.txt"), f"{REMOTE}/requests-zh-s{w}.txt")
        adb(args.serial, "push", str(args.requests / f"requests-s{w}.txt"), f"{REMOTE}/requests-s{w}.txt")
    tok = lc.load_tokenizer()
    (args.out / "requests-demo.txt").write_text(demo_requests(tok, lc.load_calibration()))
    adb(args.serial, "push", str(args.out / "requests-demo.txt"), f"{REMOTE}/requests-demo.txt")
    manifest = {
        "script": "experiments/android_laya.py", "sha256": ab.sha256(__file__),
        "common_sha256": ab.sha256(lc.__file__), "client_sha256": ab.sha256(CLIENT),
        "client_source_sha256": ab.sha256(Path("experiments/laya_run.cc")), "gate_sha256": ab.sha256(phone_gate.__file__),
        "model_repository": "litert-community/Laya-Multilingual-LiteRT", "revision": lc.REVISION,
        "started_utc": ab.utc(), "serial": args.serial, "smoke": args.smoke,
        "device_files_sha256": adb(args.serial, "shell", "sha256sum " + " ".join(f"{REMOTE}/{f}" for f in FILES)
                                   + f" {lib_dir}/laya_run {lib_dir}/libLiteRt.so").stdout,
        "protocol": {"rounds": 1 if args.smoke else ROUNDS, "warmup_rounds": 0 if args.smoke else 1,
                     "threads": 4, "start_gate": "phone_gate.cool_down_strict",
                     "stop": "thermal status >= 4 after a run"},
        "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))

    def run(name, backend, window, requests, extra=""):
        before = phone_gate.cool_down_strict(args.serial)
        log = f"{REMOTE}/{name}.jsonl"
        cmd = (f"cd {lib_dir} && LD_LIBRARY_PATH={lib_dir} ./laya_run --backend {backend} --threads 4 "
               f"--main {REMOTE}/laya_ml_s{window}_embeds_wfp16.tflite --act {REMOTE}/laya_ml_act_head_fp32.tflite "
               f"--table {REMOTE}/token_embeddings_fp16.bin --requests {REMOTE}/{requests} --out {log}{extra}")
        started = time.monotonic()
        try:
            result = subprocess.run(["adb", "-s", args.serial, "shell", cmd], capture_output=True, text=True,
                                    errors="replace", timeout=1800)
        except subprocess.TimeoutExpired as exc:
            adb(args.serial, "shell", "pkill -f laya_run", check=False)
            result = subprocess.CompletedProcess(exc.cmd, -9, "", "TIMEOUT after 1800 s")
        wall = round(time.monotonic() - started, 3)
        after = ab.device_state(args.serial)
        adb(args.serial, "pull", log, str(args.out / f"{name}.jsonl"), check=False)
        (args.out / f"{name}.stdout.txt").write_text(result.stdout)
        (args.out / f"{name}.stderr.txt").write_text(result.stderr)
        errors = [] if result.returncode == 0 else [f"process exit {result.returncode}"]
        if not before.get("gate_met"):
            errors.append("start gate not met")
        return dict(name=name, backend=backend, window=window, threads=4, command=cmd, wall_s=wall, before=before,
                    after=after, returncode=result.returncode, errors=errors), after

    stopped = None
    parts = args.parts.split(",")
    if "bench" in parts:
        for rnd in range(1 if args.smoke else ROUNDS):
            for backend, window in CONFIGS:
                name = f"{backend}-s{window}-t4-r{rnd}"
                record, after = run(name, backend, window, f"requests-zh-s{window}.txt")
                record.update(repeat=rnd, warmup=(rnd == 0 and not args.smoke))
                manifest["runs"].append(record)
                save()
                print(f"{name}: rc {record['returncode']} wall {record['wall_s']} s thermal "
                      f"{after.get('thermal_status')} errors={record['errors']}", flush=True)
                if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                    stopped = f"thermal status {after.get('thermal_status')} after {name}"
                    break
            if stopped:
                break
    if "all" in parts and not stopped:
        record, after = run("all-gpu-s256", "gpu", 256, "requests-s256.txt")
        record.update(repeat=0, warmup=False, all_variants=True)
        manifest["all"] = record
        save()
        print("all:", record["returncode"], flush=True)
    if "demo" in parts and not stopped:
        record, after = run("demo-gpu", "gpu", 256, "requests-demo.txt", " --print")
        record.update(repeat=0, warmup=False, demo=True)
        manifest["demo"] = record
        save()
        print("demo:", record["returncode"], flush=True)
    manifest["stopped"] = stopped
    manifest["finished_utc"] = ab.utc()
    save()


if __name__ == "__main__":
    main()
