#!/usr/bin/env python3
"""Chapter 6 sampling and constrained-decoding measurements with Gemma 4 E2B (Mac, LiteRT-LM v0.17.0).

Nothing is timed, so the results do not depend on the power source. Parts:
  distribution  the chapter's example question rendered as the first turn, followed by the model's
                own first words "手机上运行的语言模型"; one token is sampled per fresh Session, 200
                seeds per setting (temperature 1.0, 0.5 and 2.0 with top-k 1000 and top-p 1.0; top-k 2;
                top-p 0.9), and the first-token texts are counted.
  settings      40 output tokens for the same question under the default sampler, temperature 0,
                temperature 1.0 without top-k, and top-k 40 / top-p 0.95 at temperature 0.3, 1.0 and
                1.5 with seeds 1 to 10 (seed 1 twice at 1.0), counting distinct outputs.
  constrained   12 Chinese weather sentences; the model extracts city, date, highest temperature and
                rain as JSON, once with a JSON-schema constraint (llguidance) and once without; each
                output is checked for strict JSON, JSON inside a code fence, the schema, and the values.
  utf8          prefixes of the byte tokens of a character outside the vocabulary, decoded one by one.
Sampling uses a bare Session (no session template) fed with the text the chat template renders;
the constrained part uses Conversation. Run with the v0.17.0 interpreter from the repository root:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/ch6_sampling.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-sampling-v0.17.0
"""
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

import litert_lm
from litert_lm import interfaces

QUESTION = "为什么手机上运行的语言模型，需要的内存比模型文件还大？用两三句话回答。"
PREFIX = "手机上运行的语言模型"
DIST = [("T1.0", dict(top_k=1000, top_p=1.0, temperature=1.0)),
        ("T0.5", dict(top_k=1000, top_p=1.0, temperature=0.5)),
        ("T2.0", dict(top_k=1000, top_p=1.0, temperature=2.0)),
        ("k2", dict(top_k=2, top_p=1.0, temperature=1.0)),
        ("p0.9", dict(top_k=1000, top_p=0.9, temperature=1.0))]
SCHEMA = {"type": "object", "properties": {
    "city": {"type": "string"}, "date": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
    "temperature_c": {"type": "number"}, "rain": {"type": "boolean"}},
    "required": ["city", "date", "temperature_c", "rain"], "additionalProperties": False}
INSTRUCTION = ("从下面这句话中提取城市、日期（YYYY-MM-DD）、当天最高气温（摄氏度）和当天是否下雨，"
               "只输出 JSON，键为 city、date、temperature_c、rain：")
WEATHER = [  # sentence, expected (None: the sentence does not determine the value)
    ("北京 2026 年 9 月 28 日，最高气温 23 度，傍晚有小雨。", ["北京", "2026-09-28", 23, True]),
    ("上海 2026 年 10 月 3 日晴，最高 27 摄氏度。", ["上海", "2026-10-03", 27, False]),
    ("2026 年 12 月 1 日哈尔滨最高气温零下 8 度，有小雪，没有下雨。", ["哈尔滨", "2026-12-01", -8, False]),
    ("广州，2026/07/15，最高温 34°C，午后雷阵雨。", ["广州", "2026-07-15", 34, True]),
    ("成都 2026 年 11 月 20 日阴，气温 12 到 17 度。", ["成都", "2026-11-20", 17, False]),
    ("深圳明天最高 30 度，可能有阵雨。", ["深圳", None, 30, None]),
    ("杭州 2026 年 3 月 8 日，最高气温 15 度，全天小雨转中雨。", ["杭州", "2026-03-08", 15, True]),
    ("西安 2026 年 5 月 1 日，最高气温 26 度，天气晴朗，无降水。", ["西安", "2026-05-01", 26, False]),
    ("2026 年 8 月 9 日，重庆最高气温 39 度，夜间有雷阵雨。", ["重庆", "2026-08-09", 39, True]),
    ("南京 2026 年 4 月 5 日，最高气温 20 度，当天下了雨。", ["南京", "2026-04-05", 20, True]),
    ("天津 2026 年 1 月 10 日最低气温零下 6 度，最高 2 度，晴。", ["天津", "2026-01-10", 2, False]),
    ("武汉 2026 年 9 月 1 日，气温 32 度，无雨；次日有雨。", ["武汉", "2026-09-01", 32, False]),
]
RARE = "𠮷"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rendered(engine, text):
    conversation = engine.create_conversation()
    try:
        return conversation.render_message_to_string(text)
    finally:
        conversation.close()


def generate(engine, text, sampler, max_tokens):
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=max_tokens,
                                    sampler_config=litert_lm.SamplerConfig(**sampler) if sampler is not None else None)
    try:
        session.run_prefill([text])
        return "".join(r.texts[0] for r in session.run_decode_async())
    finally:
        session.close()


def check(text, expected):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    engine = litert_lm.Engine(str(args.model), max_num_tokens=4096)
    result = {"runner": {"path": "experiments/ch6_sampling.py", "sha256": sha256(__file__)},
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
              "model": {"path": str(args.model), "sha256": sha256(args.model)}}
    prompt = rendered(engine, QUESTION)
    result["question"] = QUESTION
    result["prefix"] = PREFIX

    result["distribution"] = {}
    for name, sampler in DIST:
        counts = collections.Counter()
        for seed in range(1, args.samples + 1):
            counts[generate(engine, prompt + PREFIX, dict(sampler, seed=seed), 1)] += 1
        result["distribution"][name] = {"sampler": sampler, "samples": args.samples, "counts": counts.most_common()}
        print("distribution", name, json.dumps(counts.most_common(8), ensure_ascii=False), flush=True)
    result["distribution"]["greedy"] = {"sampler": None, "samples": 1,
                                        "counts": [[generate(engine, prompt + PREFIX, None, 1), 1]]}

    settings = [("default", None, [None]), ("T0", dict(temperature=0.0), [None]), ("T1-no-k", dict(temperature=1.0), [None])]
    for temp in (0.3, 1.0, 1.5):
        settings.append((f"k40-p0.95-T{temp}", dict(top_k=40, top_p=0.95, temperature=temp), list(range(1, 11))))
    result["settings"] = []
    for name, sampler, seeds in settings:
        outputs = []
        for seed in seeds:
            cfg = None if sampler is None else (dict(sampler) if seed is None else dict(sampler, seed=seed))
            outputs.append({"seed": seed, "text": generate(engine, prompt, cfg, 40)})
        if name == "k40-p0.95-T1.0":
            outputs.append({"seed": 1, "repeat": True, "text": generate(engine, prompt, dict(sampler, seed=1), 40)})
        result["settings"].append({"name": name, "sampler": sampler, "outputs": outputs,
                                   "distinct": len({o["text"] for o in outputs if not o.get("repeat")})})
        print("settings", name, result["settings"][-1]["distinct"], flush=True)

    result["constrained"] = []
    for sentence, expected in WEATHER:
        row = {"sentence": sentence, "expected": expected}
        for mode in ("off", "on"):
            kw = {}
            if mode == "on":
                kw["constrained_decoding_config"] = litert_lm.ConstrainedDecodingConfig(
                    enable=True, provider=litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE)
            conversation = engine.create_conversation(max_output_tokens=160, **kw)
            try:
                if mode == "on":
                    reply = conversation.send_message(INSTRUCTION + sentence,
                                                      response_format=interfaces.ResponseFormat.json(SCHEMA))
                else:
                    reply = conversation.send_message(INSTRUCTION + sentence)
            finally:
                conversation.close()
            text = "".join(c.get("text", "") for c in reply.get("content", []))
            row[mode] = {"text": text, **check(text, expected)}
        result["constrained"].append(row)
        print("constrained", json.dumps(sentence, ensure_ascii=False)[:30],
              {m: {k: row[m][k] for k in ("strict_json", "fenced_json", "schema", "values")} for m in ("off", "on")}, flush=True)

    ids = engine.tokenize(RARE)
    result["utf8"] = {"char": RARE, "ids": ids, "utf8_bytes": len(RARE.encode("utf-8")),
                      "prefix_decodes": [engine.detokenize(ids[:n]) for n in range(1, len(ids) + 1)]}
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "sampling.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print("utf8", json.dumps(result["utf8"], ensure_ascii=False))


if __name__ == "__main__":
    main()
