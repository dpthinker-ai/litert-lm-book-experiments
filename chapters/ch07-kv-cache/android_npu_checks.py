#!/usr/bin/env python3
"""NPU functional checks on the SM8750 phone for chapter 6: are the sampling parameters ignored, does constrained
decoding work (LiteRT-LM v0.20.0, unmodified runtime, C API 1.0/1.1 only).

Runs experiments/decide_probe (the chapter 14 client) with generated plans. Parts:
  sampling  three prompts; for each, `sample 100 <seed>` with seeds 1 and 2: a bare Session at temperature 1.0,
            top-k 1000, top-p 1.0 prefills the rendered user turn once, then 100 times rewinds and decodes one token.
            CPU and GPU (generic package) are the controls: under these settings they should give several distinct
            first tokens. If the NPU executor ignores the session's sampler, every draw on the NPU is the same token.
            On the NPU this part fails at the first rewind: the v0.17.0 NPU executor rolls back at most one token.
  draw      the same three prompts without checkpoints: `draw 100 1`, 100 fresh bare Sessions with seeds 1-100,
            each prefills the rendered user turn and decodes one token (CPU, GPU and NPU).
  json      the 12 weather sentences of chapter 6 (instruction, sentences and JSON schema read from
            experiments/ch6_sampling.py, maximum 160 output tokens); every sentence in a fresh conversation, once
            with llguidance and the JSON-schema constraint, once without. GPU is the control on the same phone.
One process per part and backend (functional checks, nothing is timed). Start gate: phone_gate.cool_down_strict;
the batch stops if the thermal status after a run reaches 4. OUT must not exist.
  python3 experiments/android_npu_checks.py --serial <serial> --out data/<date>/android-e2b-npu-checks-v0.17.0
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import ast
import collections
import json
from pathlib import Path
import re
import subprocess
import time

import android_bench as ab
import android_ch3_probe as probe
import phone_gate

CLIENT = Path("tmp/v020-capi/decide_probe")
REMOTE = "/data/local/tmp/npu-checks-v020"
CACHE = f"{REMOTE}/cache"
SAMPLES = 100
SEEDS = ("1", "2")
PROMPTS = {
    "number": "从 1 到 20 中随机选一个整数，只回答这个数字。",
    "fruit": "随便说一种水果，只回答它的名称。",
    "ch4": "为什么手机上运行的语言模型，需要的内存比模型文件还大？用两三句话回答。",
}
PARTS = {"sampling": ("cpu", "gpu", "npu"), "draw": ("cpu", "gpu", "npu"), "json": ("gpu", "npu")}
CH6 = Path(__file__).resolve().parent / "ch6_sampling.py"


def ch6_constants():
    """INSTRUCTION, WEATHER and SCHEMA exactly as the Mac experiment defines them (read, not imported: that script
    imports the Mac-only litert_lm package)."""
    tree = ast.parse(CH6.read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("INSTRUCTION", "WEATHER", "SCHEMA"):
                values[name] = ast.literal_eval(node.value)
    return values["INSTRUCTION"], values["WEATHER"], values["SCHEMA"]


INSTRUCTION, WEATHER, SCHEMA = ch6_constants()


def esc(text):
    return text.replace("\t", " ").replace("\n", "\\n")


def check(text, expected):
    """Same rules as check() in experiments/ch6_sampling.py."""
    result = {"strict_json": False, "fenced_json": False, "schema": False, "values": None}
    obj = None
    try:
        obj = json.loads(text)
        result["strict_json"] = True
    except json.JSONDecodeError:
        m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(1))
                result["fenced_json"] = True
            except json.JSONDecodeError:
                pass
    if isinstance(obj, dict):
        keys_ok = set(obj) == set(SCHEMA["properties"])
        types_ok = keys_ok and isinstance(obj["city"], str) and isinstance(obj["date"], str) \
            and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", obj["date"]) is not None \
            and isinstance(obj["temperature_c"], (int, float)) and not isinstance(obj["temperature_c"], bool) \
            and isinstance(obj["rain"], bool)
        result["schema"] = bool(types_ok)
        if keys_ok:
            got = [obj["city"], obj["date"], obj["temperature_c"], obj["rain"]]
            result["values"] = [None if e is None else (g == e) for g, e in zip(got, expected)]
        result["object"] = obj
    return result


def plan(part):
    ops = []
    if part == "sampling":
        for key, text in PROMPTS.items():
            for seed in SEEDS:
                ops += [("mark", f"{key}|{seed}"), ("sample", str(SAMPLES), seed, esc(text))]
    elif part == "draw":
        for key, text in PROMPTS.items():
            ops += [("mark", f"{key}|1-{SAMPLES}"), ("draw", str(SAMPLES), "1", esc(text))]
    else:
        schema = json.dumps(SCHEMA, ensure_ascii=False)
        for i, (sentence, _) in enumerate(WEATHER):
            ops += [("mark", f"{i}|on"), ("new", "c", "1"), ("send", "c", "160", "-", schema, esc(INSTRUCTION + sentence)),
                    ("close", "c"),
                    ("mark", f"{i}|off"), ("new", "u", "0"), ("send", "u", "160", "-", "-", esc(INSTRUCTION + sentence)),
                    ("close", "u")]
    ops.append(("mark", "end"))
    return ops


def command(backend, plan_path, log):
    model = ab.NPU_MODEL if backend == "npu" else f"{ab.DEVICE_DIR}/model-e2b.litertlm"
    env = f"LD_LIBRARY_PATH={probe.GPU_DIR}"
    extra = ""
    if backend == "npu":
        env = f"LD_LIBRARY_PATH={probe.GPU_DIR}:{ab.NPU_DIR} ADSP_LIBRARY_PATH='{ab.ADSP_PATH}'"
        extra = f" {ab.NPU_DIR}"
    return f"cd {probe.GPU_DIR} && {env} ./decide_probe {model} {backend} {CACHE}/{backend} {plan_path} {log}{extra}"


def summarize(manifest, out):
    summary = {"sampling": [], "draw": [], "json": []}
    for run in manifest["runs"]:
        events = [json.loads(l) for l in (out / "raw" / f"{run['name']}.jsonl").read_text().splitlines()] \
            if (out / "raw" / f"{run['name']}.jsonl").exists() else []
        label = None
        answers = {}
        for e in events:
            if e["op"] == "mark":
                label = e["label"]
            elif e["op"] in ("sample", "draw") and run["part"] in ("sampling", "draw"):
                key, seed = label.split("|")
                counts = e.get("counts", {})
                top = max(counts.items(), key=lambda kv: kv[1]) if counts else (None, 0)
                summary[run["part"]].append(dict(backend=run["backend"], prompt=key, seed=seed, n=e.get("n"),
                                                 distinct=len(counts), top_token=top[0], top_count=top[1],
                                                 counts=counts, ok=e.get("ok", True)))
            elif e["op"] == "send" and run["part"] == "json":
                answers[label] = e.get("answer", "")
        if run["part"] == "json":
            for i, (sentence, expected) in enumerate(WEATHER):
                row = {"backend": run["backend"], "sentence": sentence, "expected": expected}
                for mode in ("on", "off"):
                    text = answers.get(f"{i}|{mode}")
                    row[mode] = None if text is None else {"text": text, "spaces": text.count(" "), **check(text, expected)}
                summary["json"].append(row)
    totals = collections.defaultdict(dict)
    for row in summary["json"]:
        for mode in ("on", "off"):
            r = row[mode]
            if r is None:
                continue
            t = totals[f"{row['backend']}|{mode}"]
            t["answers"] = t.get("answers", 0) + 1
            t["strict_json"] = t.get("strict_json", 0) + int(r["strict_json"])
            t["schema"] = t.get("schema", 0) + int(r["schema"])
            t["answers_with_spaces"] = t.get("answers_with_spaces", 0) + int(r["spaces"] > 0)
    summary["json_totals"] = totals
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", default="sampling,json")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    ab.shell(args.serial, f"mkdir -p {REMOTE} {CACHE}/cpu {CACHE}/gpu {CACHE}/npu")
    subprocess.run(["adb", "-s", args.serial, "push", str(CLIENT), f"{probe.GPU_DIR}/decide_probe"], check=True,
                   capture_output=True)
    plans = {}
    for part in args.parts.split(","):
        local = args.out / f"plan-{part}.tsv"
        local.write_text("".join("\t".join(op) + "\n" for op in plan(part)), encoding="utf-8")
        subprocess.run(["adb", "-s", args.serial, "push", str(local), f"{REMOTE}/plan-{part}.tsv"], check=True,
                       capture_output=True)
        plans[part] = f"{REMOTE}/plan-{part}.tsv"
    manifest = {
        "runner": {"path": "experiments/android_npu_checks.py", "sha256": ab.sha256(__file__),
                   "ch6_inputs_sha256": ab.sha256(CH6), "client_sha256": ab.sha256(CLIENT),
                   "client_source_sha256": ab.sha256(Path("common/decide_probe.cc")),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial,
        "device_files_sha256": ab.shell(args.serial, f"sha256sum {probe.GPU_DIR}/decide_probe {probe.GPU_DIR}/liblitert-lm.so "
                                                     f"{ab.DEVICE_DIR}/model-e2b.litertlm {ab.NPU_MODEL}", timeout=900).stdout,
        "protocol": {"samples": SAMPLES, "seeds": SEEDS, "prompts": PROMPTS, "parts": {p: PARTS[p] for p in plans},
                     "start_gate": "phone_gate.cool_down_strict", "stop": "thermal status >= 4 after a run"},
        "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))

    save()
    stopped = None
    for part in plans:
        for backend in PARTS[part]:
            name = f"{part}-{backend}"
            log = f"{REMOTE}/{name}.jsonl"
            before = phone_gate.cool_down_strict(args.serial)
            cmd = command(backend, plans[part], log)
            started = time.monotonic()
            try:
                result = subprocess.run(["adb", "-s", args.serial, "shell", cmd], capture_output=True, text=True,
                                        errors="replace", timeout=3600)
            except subprocess.TimeoutExpired as exc:
                subprocess.run(["adb", "-s", args.serial, "shell", "pkill -f decide_probe"], capture_output=True)
                result = subprocess.CompletedProcess(exc.cmd, -9, "", "TIMEOUT after 3600 s")
            wall = round(time.monotonic() - started, 3)
            after = ab.device_state(args.serial)
            subprocess.run(["adb", "-s", args.serial, "pull", log, str(args.out / "raw" / f"{name}.jsonl")],
                           capture_output=True)
            (args.out / "raw" / f"{name}.stdout.txt").write_text(result.stdout)
            (args.out / "raw" / f"{name}.stderr.txt").write_text(result.stderr)
            errors = []
            if result.returncode != 0:
                errors.append(f"process exit {result.returncode}")
            if not before.get("gate_met"):
                errors.append("start gate not met")
            manifest["runs"].append(dict(part=part, backend=backend, name=name, command=cmd, wall_s=wall,
                                         before=before, after=after, errors=errors))
            save()
            print(f"{name}: {wall} s, thermal {after.get('thermal_status')}, errors={errors}", flush=True)
            if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                stopped = f"thermal status {after.get('thermal_status')} after {name}"
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    manifest["finished_utc"] = ab.utc()
    save()
    summary = summarize(manifest, args.out)
    for part in ("sampling", "draw"):
        for row in summary[part]:
            print(f"{part} {row['backend']} {row['prompt']} seed {row['seed']}: {row['distinct']} distinct, "
                  f"top {row['top_token']!r} {row['top_count']}/{row['n']}")
    for key, t in summary["json_totals"].items():
        print(f"json {key}: {t}")


if __name__ == "__main__":
    main()
