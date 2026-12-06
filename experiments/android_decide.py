#!/usr/bin/env python3
"""Decision chapter on the SM8750 phone (ROADMAP appendix 5): E2, E3 and the terminal demo E5.

Runs experiments/decide_probe (C API only, v0.17.0 unmodified) with plans generated from decide_common.py, so the
phone sends exactly the Mac's messages. Backends: CPU (default 4 threads) and GPU with the generic package, NPU with
the SM8750 package; --max_num_tokens 4096. Parts:
  e2    the five ways of decide_mac.py to answer the three questions of a notification (20 notifications); the NPU
        skips steps_shared, because v0.17.0 does not implement cloning a conversation on the NPU executor
  e3    digest of K notifications with q alert questions: `separate` versus `shared` (clone), no constraint;
        the NPU runs `separate` only
  demo  GPU only: per notification, prefill it once and answer the three questions in clones, printing every answer
        with its time; then 50 samples of the first token for one question (the terminal output is kept)
Each part and backend runs 1 warmup process and 3 measured processes; inside a process a small case runs untimed
first (decision D11). Start gate: phone_gate.cool_down_strict; the batch stops if the thermal status after a run
reaches 4. Times come from the client's CLOCK_MONOTONIC stamps: a `mark` starts a section that lasts until the next
mark. OUT must not exist.
  python3 experiments/android_decide.py --serial <serial> --out experiments/data/<date>/android-e2b-decide-v0.17.0
  (--parts e2,e3,demo; --smoke runs one short process per backend and part)
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

import android_bench as ab
import android_ch3_probe as probe
import decide_common as dc
import phone_gate

ROUNDS = 4
CLIENT = Path("tmp/v017-android/decide/decide_probe")
REMOTE = "/data/local/tmp/decide"
CACHE = f"{REMOTE}/cache"
BACKENDS = ("cpu", "gpu", "npu")


def esc(text):
    return text.replace("\t", " ").replace("\n", "\\n")


def ops_json_free(text):
    return [("new", "c", "0"), ("send", "c", "64", "-", "-", esc(dc.json_message(text))), ("close", "c")]


def ops_json_constrained(text):
    schema = json.dumps(dc.JSON_SCHEMA, ensure_ascii=False)
    return [("new", "c", "1"), ("send", "c", "64", "-", schema, esc(dc.json_message(text))), ("close", "c")]


def ops_steps_free(text):
    ops = []
    for kind in dc.KINDS:
        ops += [("new", "c", "0"), ("send", "c", "1", "-", "-", esc(dc.question_message(text, kind))), ("close", "c")]
    return ops


def ops_steps_shared(text):
    ops = [("new", "b", "0"), ("send", "b", "1", "-", "-", esc(dc.state_message(text)))]
    for kind in dc.KINDS:
        ops += [("clone", "b", "c"), ("send", "c", "1", "-", "-", esc(dc.followup_message(kind))), ("close", "c")]
    return ops + [("close", "b")]


def ops_steps_multiturn(text):
    ops = [("new", "c", "1")]
    for n, kind in enumerate(dc.KINDS):
        message = dc.question_message(text, kind) if n == 0 else dc.followup_message(kind)
        ops.append(("send", "c", "1", dc.regex(kind), "-", esc(message)))
    return ops + [("close", "c")]


E2_METHODS = {"json_free": ops_json_free, "json_constrained": ops_json_constrained, "steps_free": ops_steps_free,
              "steps_shared": ops_steps_shared, "steps_multiturn": ops_steps_multiturn}


def ops_e3(method, k, q):
    if method == "separate":
        ops = []
        for n in range(1, q + 1):
            ops += [("new", "c", "0"), ("send", "c", "1", "-", "-", esc(dc.digest_separate_message(k, n))), ("close", "c")]
        return ops
    ops = [("new", "b", "0"), ("send", "b", "1", "-", "-", esc(dc.digest_message(k)))]
    for n in range(1, q + 1):
        ops += [("clone", "b", "c"), ("send", "c", "1", "-", "-", esc(dc.digest_question(n))), ("close", "c")]
    return ops + [("close", "b")]


def plan_e2(smoke, backend):
    ops = []
    ids = dc.E2_IDS[:2] if smoke else dc.E2_IDS
    for warm, group in ((True, [dc.E2_IDS[0]]), (False, ids)):
        for iid in group:
            for method, fn in E2_METHODS.items():
                if backend == "npu" and method == "steps_shared":
                    continue  # v0.17.0: cloning a conversation is UNIMPLEMENTED on the NPU executor
                ops.append(("mark", f"{'warm' if warm else 'e2'}|{iid}|{method}"))
                ops += fn(dc.item(iid)["text"])
    return ops + [("mark", "end")]


def plan_e3(smoke, backend):
    ops = []
    cases = [(12, 1)] + ([(12, 4)] if smoke else [(k, q) for k in dc.E3_SIZES for q in dc.E3_QUESTIONS])
    for n, (k, q) in enumerate(cases):
        for method in (("separate",) if backend == "npu" else ("separate", "shared")):
            ops.append(("mark", f"{'warm' if n == 0 else 'e3'}|{k}|{q}|{method}"))
            ops += ops_e3(method, k, q)
    return ops + [("mark", "end")]


DEMO_IDS = (1, 8, 16, 22, 29)
LABEL = {"alert": "需要立即提醒？", "category": "属于哪一类？", "urgency": "紧急程度（1–5）？"}


def plan_demo():
    ops = [("say", "模型已载入：{load_ms} ms"), ("say", "")]
    for iid in DEMO_IDS:
        text = dc.item(iid)["text"]
        ops += [("mark", f"demo|{iid}"), ("say", esc(f"通知：{text}")),
                ("new", "b", "0"), ("send", "b", "1", "-", "-", esc(dc.state_message(text))),
                ("say", "  读入通知：{ms} ms")]
        for kind in dc.KINDS:
            ops += [("clone", "b", "c"), ("send", "c", "1", "-", "-", esc(dc.followup_message(kind))),
                    ("say", f"  {LABEL[kind]} {{answer}}（{{ms}} ms）"), ("close", "c")]
        ops += [("close", "b"), ("say", "")]
    text = dc.item(8)["text"]
    ops += [("mark", "demo|sample"), ("sample", "50", "8", esc(dc.question_message(text, "alert"))),
            ("say", esc(f"通知：{text}")), ("say", "  “需要立即提醒？”抽样 50 次（{ms} ms）：{counts}"), ("mark", "end")]
    return ops


def write_plan(path, ops):
    path.write_text("".join("\t".join(op) + "\n" for op in ops))


def command(backend, plan, log):
    model = ab.NPU_MODEL if backend == "npu" else f"{ab.DEVICE_DIR}/model-e2b.litertlm"
    env = f"LD_LIBRARY_PATH={probe.GPU_DIR}"
    extra = ""
    if backend == "npu":
        env = f"LD_LIBRARY_PATH={probe.GPU_DIR}:{ab.NPU_DIR} ADSP_LIBRARY_PATH='{ab.ADSP_PATH}'"
        extra = f" {ab.NPU_DIR}"
    return (f"cd {probe.GPU_DIR} && {env} ./decide_probe {model} {backend} {CACHE}/{backend} {plan} {log}{extra}")


def sections(events):
    """Duration of every marked section in ms, from its mark to the next mark."""
    marks = [e for e in events if e["op"] == "mark"]
    out = {}
    for a, b in zip(marks, marks[1:]):
        out[a["label"]] = (b["t0"] - a["t0"]) / 1e6
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", default="e2,e3,demo")
    parser.add_argument("--backends", default=",".join(BACKENDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "raw").mkdir()
    ab.shell(args.serial, f"mkdir -p {REMOTE} {CACHE}/cpu {CACHE}/gpu {CACHE}/npu")
    subprocess.run(["adb", "-s", args.serial, "push", str(CLIENT), f"{probe.GPU_DIR}/decide_probe"], check=True,
                   capture_output=True)
    plans = {}
    for part in args.parts.split(","):
        for backend in args.backends.split(","):
            if part == "demo" and backend != "gpu":
                continue
            ops = (plan_e2(args.smoke, backend) if part == "e2" else plan_e3(args.smoke, backend) if part == "e3"
                   else plan_demo())
            local = args.out / f"plan-{part}-{backend}.tsv"
            write_plan(local, ops)
            subprocess.run(["adb", "-s", args.serial, "push", str(local), f"{REMOTE}/plan-{part}-{backend}.tsv"],
                           check=True, capture_output=True)
            plans[(part, backend)] = f"{REMOTE}/plan-{part}-{backend}.tsv"
    manifest = {
        "runner": {"path": "experiments/android_decide.py", "sha256": ab.sha256(__file__),
                   "common_sha256": ab.sha256(dc.__file__), "client_sha256": ab.sha256(CLIENT),
                   "client_source_sha256": ab.sha256(Path("experiments/decide_probe.cc")),
                   "gate_sha256": ab.sha256(phone_gate.__file__)},
        "started_utc": ab.utc(), "serial": args.serial, "smoke": args.smoke,
        "device_files_sha256": ab.shell(args.serial, f"sha256sum {probe.GPU_DIR}/decide_probe {probe.GPU_DIR}/liblitert-lm.so "
                                                     f"{ab.DEVICE_DIR}/model-e2b.litertlm {ab.NPU_MODEL}", timeout=900).stdout,
        "protocol": {"rounds": 1 if args.smoke else ROUNDS, "warmup_rounds": 0 if args.smoke else 1,
                     "start_gate": "phone_gate.cool_down_strict", "stop": "thermal status >= 4 after a run"},
        "runs": [],
    }

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))

    save()
    stopped = None
    rounds = 1 if args.smoke else ROUNDS
    for rnd in range(rounds):
        for part in args.parts.split(","):
            for backend in args.backends.split(","):
                if part == "demo" and backend != "gpu":
                    continue
                name = f"r{rnd}-{part}-{backend}"
                log = f"{REMOTE}/{name}.jsonl"
                before = phone_gate.cool_down_strict(args.serial)
                cmd = command(backend, plans[(part, backend)], log)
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
                events_path = args.out / "raw" / f"{name}.jsonl"
                events = [json.loads(l) for l in events_path.read_text().splitlines()] if events_path.exists() else []
                errors = []
                if result.returncode != 0:
                    errors.append(f"process exit {result.returncode}")
                if not before.get("gate_met"):
                    errors.append("start gate not met")
                answers = [e.get("answer") for e in events if e["op"] == "send"]
                manifest["runs"].append(dict(name=name, round=rnd, part=part, backend=backend,
                                             warmup=(rnd == 0 and not args.smoke), command=cmd, wall_s=wall,
                                             before=before, after=after, sections=sections(events),
                                             sends=len(answers), errors=errors))
                save()
                print(f"{name}: sends {len(answers)} wall {wall} s thermal {after.get('thermal_status')} errors={errors}",
                      flush=True)
                if after.get("thermal_status") not in (None, "0", "1", "2", "3"):
                    stopped = f"thermal status {after.get('thermal_status')} after {name}"
                    break
            if stopped:
                break
        if stopped:
            break
    manifest["stopped"] = stopped
    manifest["finished_utc"] = ab.utc()
    save()
    summary = {}
    for run in manifest["runs"]:
        if run["warmup"] or run["errors"]:
            continue
        for label, ms in run["sections"].items():
            if label.startswith(("e2|", "e3|")):
                key = run["backend"] + "|" + (label.split("|", 2)[2] if label.startswith("e2|") else label[3:])
                summary.setdefault(key, []).append(ms)
    (args.out / "summary.json").write_text(json.dumps(
        {k: {"n": len(v), "median_ms": statistics.median(v)} for k, v in sorted(summary.items())}, indent=1))


if __name__ == "__main__":
    main()
