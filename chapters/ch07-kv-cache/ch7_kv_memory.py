#!/usr/bin/env python3
"""Chapter 7 memory measurements with Gemma 4 E2B on the Mac (LiteRT-LM v0.20.0)."""
import argparse
import collections
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys

WIDTHS = (1024, 4096, 8192, 16384, 32000)
CLONE_WIDTHS = (4096, 8192)
ALLOC_WIDTHS = (1024, 2048, 4096, 8192)
PROMPT_WORDS = 256
QUESTION = "为什么手机上运行的语言模型，需要的内存比模型文件还大？用两三句话回答。"
FOLLOW_B = "换一种说法，用一句话回答。"
FOLLOW_A = "请用英文回答同一个问题，一句话即可。"
FOLLOW_B2 = "再举一个具体的数字例子。"
FOLLOW_A2 = "用中文再说一遍，不超过二十个字。"
FOLLOW_B3 = "谢谢，最后总结成一句话。"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def footprint():
    out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    units = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}
    total = re.search(r"Footprint:\s*([0-9.]+)\s*(B|KB|MB|GB)", out)
    cats = {}
    for m in re.finditer(r"^\s*([0-9.]+)\s*(B|KB|MB|GB)\s+[0-9.]+\s*(?:B|KB|MB|GB)\s+[0-9.]+\s*(?:B|KB|MB|GB)\s+\d+\s+(.+?)\s*$",
                         out, re.M):
        cats[m.group(3)] = round(float(m.group(1)) * units[m.group(2)])
    return {"total": round(float(total.group(1)) * units[total.group(2)]) if total else None, "dirty_by_category": cats}


def prompt_text(engine):
    base = "The cache keeps the keys and values of every earlier position so each step reads them back. "
    ids = engine.tokenize(base * 40)[:PROMPT_WORDS]
    return engine.detokenize(ids), len(ids)


def run_width(model, backend, width):
    import litert_lm
    from litert_lm import interfaces
    rows = {"backend": backend, "width": width, "start": footprint()}
    be = interfaces.CPU() if backend == "cpu" else interfaces.GPU()
    engine = litert_lm.Engine(model, backend=be, max_num_tokens=width)
    rows["engine"] = footprint()
    text, n = prompt_text(engine)
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=16)
    session.run_prefill([text])
    rows["prefill_tokens"] = n
    rows["after_prefill"] = footprint()
    decoded = "".join(r.texts[0] for r in session.run_decode_async())
    rows["after_decode"] = footprint()
    rows["decoded_chars"] = len(decoded)
    session.close()
    return rows


def run_alloc(model, width):
    import litert_lm
    from litert_lm import interfaces
    engine = litert_lm.Engine(model, backend=interfaces.CPU(), max_num_tokens=width)
    text, n = prompt_text(engine)
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=2)
    session.run_prefill([text])
    for _ in session.run_decode_async():
        pass
    out = subprocess.run(["malloc_history", str(os.getpid()), "-allEvents"], capture_output=True, text=True).stdout
    sizes = collections.Counter()
    for line in out.splitlines():
        if line.startswith("ALLOC ") and "reshape_convert_operator" in line:
            m = re.search(r"size=(\d+)", line)
            if m:
                sizes[int(m.group(1))] += 1
    session.close()
    return {"width": width, "convert_allocations": sorted(([k, v] for k, v in sizes.items()), reverse=True),
            "footprint": footprint()}


def run_clone(model, width):
    import litert_lm
    engine = litert_lm.Engine(model, max_num_tokens=width)
    steps = [{"step": "engine", **footprint()}]

    def text_of(reply):
        return "".join(c.get("text", "") for c in reply.get("content", []))

    a = engine.create_conversation(max_output_tokens=48)
    first = text_of(a.send_message(QUESTION))
    steps.append({"step": "A answers the question", **footprint(), "reply_chars": len(first)})
    b = a.clone()
    steps.append({"step": "B = clone(A)", **footprint()})
    reply = text_of(b.send_message(FOLLOW_B))
    steps.append({"step": "B sends a follow-up (B is the longest branch)", **footprint(), "reply_chars": len(reply)})
    reply = text_of(a.send_message(FOLLOW_A))
    steps.append({"step": "A sends a different follow-up (A is shorter)", **footprint(), "reply_chars": len(reply)})
    for who, conv, msg in (("B", b, FOLLOW_B2), ("A", a, FOLLOW_A2), ("B", b, FOLLOW_B3)):
        reply = text_of(conv.send_message(msg))
        steps.append({"step": f"{who} sends another message (switch to {who})", **footprint(), "reply_chars": len(reply)})
    b.close()
    a.close()
    return {"width": width, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        case = json.loads(args.case)
        if case["part"] == "width":
            result = run_width(str(args.model), case["backend"], case["width"])
        elif case["part"] == "alloc":
            result = run_alloc(str(args.model), case["width"])
        else:
            result = run_clone(str(args.model), case["width"])
        print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    result = {
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
        "litert_lm_version": importlib.metadata.version("litert-lm"),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version,
        "model": {"path": str(args.model), "sha256": sha256(args.model)},
        "width": [], "alloc": [], "clone": [],
    }
    cases = [{"part": "width", "backend": b, "width": w} for b in ("cpu", "gpu") for w in WIDTHS]
    cases += [{"part": "alloc", "width": w} for w in ALLOC_WIDTHS]
    cases += [{"part": "clone", "width": w} for w in CLONE_WIDTHS]
    for case in cases:
        env = dict(os.environ, MallocStackLogging="1") if case["part"] == "alloc" else None
        proc = subprocess.run([sys.executable, __file__, "--model", str(args.model), "--case", json.dumps(case)],
                              capture_output=True, text=True, env=env)
        line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            entry = {**case, "error": proc.returncode, "stderr_tail": proc.stderr[-2000:]}
        else:
            entry = json.loads(line[len("RESULT "):])
        result[case["part"]].append(entry)
        print(case, "ok" if line else f"failed ({proc.returncode})", flush=True)
        (args.out / "memory.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "memory.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
