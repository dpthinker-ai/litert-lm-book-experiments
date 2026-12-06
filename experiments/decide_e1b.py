#!/usr/bin/env python3
"""E1b of the planned decision chapter (ROADMAP appendix 5): the generation-path tools for a one-step decision.

Mac, v0.17.0 Python interface, CPU 8 threads, nothing is timed. Three notifications, three question types each
(true/false with 是/否, a category out of 工作/私人/快递/安全/广告, urgency 1-5); every label is one token after the
model-turn prefix (checked in part `labels`). Parts:
  labels     each label tokenized after the rendered model-turn prefix
  free       Conversation, engine default sampler (greedy), no constraint, up to 12 output tokens
  decide     Conversation with an llguidance regex allowing only the labels, greedy, 1 output token
  sampled    bare Session on the same rendered text (template off), temperature 1.0, top-k 1000, prefill once, save a
             checkpoint, then N times: rewind and decode one token; the counts of every first token
  constrained  Conversation with the regex, temperature 1.0, top-k 1000, one fresh conversation per seed (100
             seeds for the urgency question, 20 for the other two, whose answers are nearly certain)
  clone      a base conversation holds the three notifications (the model's reply is constrained to 好); every
             question is sent once to a clone of the base (C function litert_lm_conversation_clone) and once to a
             fresh conversation that repeats the same first turn; the two answers and token counts are compared
Run with the v0.17.0 interpreter from the repository root:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/decide_e1b.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-decide-e1b-v0.17.0
"""
import argparse
import collections
import ctypes
import datetime
import hashlib
import json
from pathlib import Path
import sys

import litert_lm
from litert_lm import conversation as conv_mod
from litert_lm import interfaces

NOTIFICATIONS = [
    "【工商银行】您尾号 8812 的账户于 21:47 在异地登录，如非本人操作请立即致电 95588。",
    "【优选商城】双十一预售开启，爆款低至 5 折，点击领取 200 元优惠券。",
    "妈妈：你爸刚被送进医院了，你现在能过来吗？",
]
QUESTIONS = [
    ("bool", "这条通知需要立即提醒用户吗？", "“是”或“否”", ["是", "否"]),
    ("choice", "这条通知属于哪一类？", "“工作”“私人”“快递”“安全”“广告”中的一个", ["工作", "私人", "快递", "安全", "广告"]),
    ("score", "这条通知的紧急程度是几级？1 最低，5 最高。", "1 到 5 中的一个数字", ["1", "2", "3", "4", "5"]),
]
SAMPLER = dict(top_k=1000, top_p=1.0, temperature=1.0)
LLG = dict(enable=True, provider=None)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def user_text(notification, question, options):
    return f"下面是一条手机通知。\n通知：{notification}\n问题：{question}\n只回答{options}。"


def regex(labels):
    return "|".join(labels)


def text_of(reply):
    return "".join(c.get("text", "") for c in reply.get("content", []))


def constrained_config():
    return litert_lm.ConstrainedDecodingConfig(enable=True, provider=litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE)


def ask(engine, message, labels=None, sampler=None, max_tokens=1):
    kw = {}
    if labels is not None:
        kw["constrained_decoding_config"] = constrained_config()
    if sampler is not None:
        kw["sampler_config"] = litert_lm.SamplerConfig(**sampler)
    conversation = engine.create_conversation(**kw)
    try:
        args = {"max_output_tokens": max_tokens}
        if labels is not None:
            args["response_format"] = interfaces.ResponseFormat.regex(regex(labels))
        return text_of(conversation.send_message(message, **args))
    finally:
        conversation.close()


def rendered(engine, message):
    conversation = engine.create_conversation()
    try:
        return conversation.render_message_to_string(message)
    finally:
        conversation.close()


def sampled(engine, lib, text, n):
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=1,
                                    sampler_config=litert_lm.SamplerConfig(**SAMPLER, seed=1))
    counts = collections.Counter()
    try:
        session.run_prefill([text])
        lib.litert_lm_session_save_checkpoint(session._ptr, b"q")
        for _ in range(n):
            lib.litert_lm_session_rewind_to_checkpoint(session._ptr, b"q")
            counts["".join(r.texts[0] for r in session.run_decode_async())] += 1
    finally:
        session.close()
    return counts


def clone_part(engine, lib):
    state = "下面是今天的三条手机通知。\n" + "\n".join(f"{i + 1}. {n}" for i, n in enumerate(NOTIFICATIONS)) + "\n先只回答“好”。"
    base = engine.create_conversation(constrained_decoding_config=constrained_config())
    rows = []
    try:
        ack = text_of(base.send_message(state, max_output_tokens=1, response_format=interfaces.ResponseFormat.regex("好")))
        base_tokens = base.token_count
        for k in range(len(NOTIFICATIONS)):
            for kind, question, options, labels in QUESTIONS:
                message = f"关于第 {k + 1} 条通知：{question}\n只回答{options}。"
                ptr = lib.litert_lm_conversation_clone(base._ptr)
                # The Python wrapper checks its own copy of the constraint config; the clone inherits the C-side one.
                clone = conv_mod.Conversation(lib, ptr, engine=engine,
                                              constrained_decoding_config=base.constrained_decoding_config)
                try:
                    a = text_of(clone.send_message(message, max_output_tokens=1,
                                                   response_format=interfaces.ResponseFormat.regex(regex(labels))))
                    a_tokens = clone.token_count
                finally:
                    clone.close()
                fresh = engine.create_conversation(constrained_decoding_config=constrained_config())
                try:
                    fresh.send_message(state, max_output_tokens=1, response_format=interfaces.ResponseFormat.regex("好"))
                    b = text_of(fresh.send_message(message, max_output_tokens=1,
                                                   response_format=interfaces.ResponseFormat.regex(regex(labels))))
                    b_tokens = fresh.token_count
                finally:
                    fresh.close()
                rows.append({"notification": k + 1, "kind": kind, "clone": a, "fresh": b, "same": a == b,
                             "clone_tokens": a_tokens, "fresh_tokens": b_tokens})
    finally:
        base.close()
    return {"ack": ack, "base_tokens": base_tokens, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--constrained-seeds", type=int, default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    engine = litert_lm.Engine(str(args.model), backend=interfaces.CPU(thread_count=8), max_num_tokens=4096)
    lib = engine._lib
    for name in ("litert_lm_session_save_checkpoint", "litert_lm_session_rewind_to_checkpoint"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        getattr(lib, name).restype = ctypes.c_int
    lib.litert_lm_conversation_clone.restype = ctypes.c_void_p
    lib.litert_lm_conversation_clone.argtypes = [ctypes.c_void_p]
    result = {"runner": {"path": "experiments/decide_e1b.py", "sha256": sha256(__file__)},
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
              "model": {"path": str(args.model), "sha256": sha256(args.model)},
              "notifications": NOTIFICATIONS, "questions": [q[:2] + (q[3],) for q in QUESTIONS], "sampler": SAMPLER}

    prefix = rendered(engine, "测试")
    base_ids = engine.tokenize(prefix)
    result["labels"] = {}
    for _, _, _, labels in QUESTIONS:
        for label in labels:
            ids = engine.tokenize(prefix + label)
            result["labels"][label] = ids[len(base_ids):]
    print("labels single-token:", all(len(v) == 1 for v in result["labels"].values()), flush=True)

    result["items"] = []
    for k, notification in enumerate(NOTIFICATIONS):
        for kind, question, options, labels in QUESTIONS:
            message = user_text(notification, question, options)
            row = {"notification": k + 1, "kind": kind, "labels": labels}
            row["free"] = ask(engine, message, max_tokens=12)
            row["decide"] = ask(engine, message, labels=labels)
            counts = sampled(engine, lib, rendered(engine, message), args.samples)
            inside = {label: counts.get(label, 0) for label in labels}
            n_inside = sum(inside.values())
            row["sampled"] = {"n": args.samples, "counts": counts.most_common(), "inside": n_inside,
                              "conditional": {l: (v / n_inside if n_inside else None) for l, v in inside.items()}}
            row["sampled_argmax"] = max(inside, key=inside.get) if n_inside else None
            seeds = args.constrained_seeds if kind == "score" else args.constrained_seeds // 5
            cons = collections.Counter(ask(engine, message, labels=labels, sampler=dict(SAMPLER, seed=s))
                                       for s in range(1, seeds + 1))
            row["constrained"] = {"n": seeds, "counts": cons.most_common()}
            result["items"].append(row)
            print(k + 1, kind, "free", repr(row["free"]), "decide", row["decide"], "sampled", row["sampled"]["conditional"],
                  f"(inside {n_inside}/{args.samples})", "constrained", cons.most_common(), flush=True)

    (args.out / "e1b.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    result["clone"] = clone_part(engine, lib)
    print("clone same:", sum(r["same"] for r in result["clone"]["rows"]), "/", len(result["clone"]["rows"]),
          "ack", repr(result["clone"]["ack"]), flush=True)
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "e1b.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
