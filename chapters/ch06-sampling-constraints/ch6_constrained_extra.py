#!/usr/bin/env python3
"""Two follow-ups to ch6_sampling.py for section 6.3 (Gemma 4 E2B, Mac CPU, LiteRT-LM v0.17.0).

Nothing is timed, so the results do not depend on the power source. Parts:
  nullable    the 12 weather sentences of ch6_sampling.py again with the JSON-schema constraint, but the
              schema lets date and rain be null; the instruction is unchanged (the schema only reaches
              the constraint, not the prompt).
  instructed  the same, with the instruction also asking for null where the sentence gives no value.
  position    the Hangzhou sentence: the unconstrained answer is rendered up to '"rain":' and one token
              is sampled per fresh Session (temperature 1.0, top-k 1000, top-p 1.0, seeds 1 to 200);
              the first-token texts are counted. The token pieces of both recorded answers are listed.
  space       spaces under a constraint: two weather sentences whose city names contain a space (JSON
              schema), the first again with the city restricted to an enum of names with spaces, and a
              regular expression that needs a space between two lowercase words (80 output tokens).
  pieces      the vocabulary entries, as stored in the model's SentencePiece section, of a few tokens
              that begin with a space, and of the byte token for the space character (e2b_vocab.py's
              reader), with counts of entries that contain an ASCII space, start with U+2581, or start
              with a tab, CR or LF. LlgConstraintProvider hands these entries to llguidance unchanged.
Default sampling (the engine default for this model, greedy) and 160 output tokens unless noted.
Run with the v0.17.0 interpreter from the repository root:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/ch6_constrained_extra.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm \
    --sampling data/<date>/mac-e2b-sampling-v0.17.0/sampling.json \
    --out data/<date>/mac-e2b-sampling-v0.17.0/constrained-extra.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import collections
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import litert_lm
from litert_lm import interfaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch6_sampling as base  # noqa: E402
import e2b_vocab  # noqa: E402

NULLABLE = copy.deepcopy(base.SCHEMA)
NULLABLE["properties"]["date"] = {"anyOf": [base.SCHEMA["properties"]["date"], {"type": "null"}]}
NULLABLE["properties"]["rain"] = {"type": ["boolean", "null"]}
INSTRUCTED = base.INSTRUCTION[:-1] + "；句中没有给出的值填 null："
CUT = '"rain":'
SPACE_SENTENCES = ["New York 2026 年 9 月 28 日，最高气温 23 度，有小雨。", "San Francisco 2026 年 10 月 3 日晴，最高 20 度。"]
REGEX_PROMPT = "Answer with exactly two words: what color is the sky on a clear day, and what color is grass?"
REGEX = "[a-z]+ [a-z]+"
PIECE_TEXTS = [' "', " true", "true", " false", "false", "\n", " York", " green", "green"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pieces(engine, text):
    ids = engine.tokenize(text)
    return [[i, engine.detokenize([i])] for i in ids]


def constrained(engine, text, fmt, max_tokens=160):
    conversation = engine.create_conversation(
        max_output_tokens=max_tokens,
        constrained_decoding_config=litert_lm.ConstrainedDecodingConfig(
            enable=True, provider=litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE))
    try:
        reply = conversation.send_message(text, response_format=fmt)
    finally:
        conversation.close()
    return "".join(c.get("text", "") for c in reply.get("content", []))


def capturing_stderr(fn):
    """Runs fn with file descriptor 2 redirected; returns (value, exception text, runtime log lines)."""
    with tempfile.TemporaryFile() as log:
        saved = os.dup(2)
        os.dup2(log.fileno(), 2)
        try:
            value, error = fn(), None
        except RuntimeError as e:
            value, error = None, str(e)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        log.seek(0)
        lines = log.read().decode("utf-8", "replace").splitlines()
    return value, error, [line for line in lines if "Parser Error" in line or "Failed" in line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sampling", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    recorded = json.loads(args.sampling.read_text())
    engine = litert_lm.Engine(str(args.model), max_num_tokens=4096)
    result = {"runner": {"path": "experiments/ch6_constrained_extra.py", "sha256": sha256(__file__)},
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
              "model": {"path": str(args.model), "sha256": sha256(args.model)},
              "sampling_json": {"path": str(args.sampling), "sha256": sha256(args.sampling)},
              "nullable_schema": NULLABLE}

    result["instructed_instruction"] = INSTRUCTED
    for part, instruction in (("nullable", base.INSTRUCTION), ("instructed", INSTRUCTED)):
        result[part] = []
        for sentence, expected in base.WEATHER:
            text = constrained(engine, instruction + sentence, interfaces.ResponseFormat.json(NULLABLE))
            obj = json.loads(text)
            result[part].append({"sentence": sentence, "expected": expected, "text": text, "object": obj})
            print(part, sentence[:12], json.dumps(obj, ensure_ascii=False), flush=True)

    row = next(r for r in recorded["constrained"] if r["sentence"].startswith("杭州"))
    off_text = row["off"]["text"]
    prefix = off_text[:off_text.index(CUT) + len(CUT)]
    conversation = engine.create_conversation()
    try:
        prompt = conversation.render_message_to_string(base.INSTRUCTION + row["sentence"])
    finally:
        conversation.close()
    counts = collections.Counter()
    for seed in range(1, args.samples + 1):
        counts[base.generate(engine, prompt + prefix,
                             dict(top_k=1000, top_p=1.0, temperature=1.0, seed=seed), 1)] += 1
    result["position"] = {"sentence": row["sentence"], "prefix": prefix, "samples": args.samples,
                          "counts": counts.most_common(),
                          "pieces_off": pieces(engine, off_text), "pieces_on": pieces(engine, row["on"]["text"])}
    print("position", json.dumps(counts.most_common(10), ensure_ascii=False), flush=True)

    result["space"] = {"json": [], "regex": {"prompt": REGEX_PROMPT, "pattern": REGEX, "max_output_tokens": 80}}
    for sentence in SPACE_SENTENCES:
        text = constrained(engine, base.INSTRUCTION + sentence, interfaces.ResponseFormat.json(base.SCHEMA))
        result["space"]["json"].append({"sentence": sentence, "text": text})
        print("space json", json.dumps(text, ensure_ascii=False), flush=True)
    enum_schema = copy.deepcopy(base.SCHEMA)
    enum_schema["properties"]["city"] = {"enum": ["New York", "San Francisco", "北京"]}
    text, error, log_lines = capturing_stderr(lambda: constrained(
        engine, base.INSTRUCTION + SPACE_SENTENCES[0], interfaces.ResponseFormat.json(enum_schema)))
    result["space"]["enum"] = {"schema_city": enum_schema["properties"]["city"], "sentence": SPACE_SENTENCES[0],
                               "text": text, "error": error, "log": log_lines}
    print("space enum", json.dumps(result["space"]["enum"], ensure_ascii=False), flush=True)
    text = constrained(engine, REGEX_PROMPT, interfaces.ResponseFormat.regex(REGEX), max_tokens=80)
    free = engine.create_conversation(max_output_tokens=80)
    try:
        reply = free.send_message(REGEX_PROMPT)
    finally:
        free.close()
    result["space"]["regex"].update(text=text, unconstrained="".join(c.get("text", "") for c in reply.get("content", [])))
    print("space regex", json.dumps(result["space"]["regex"], ensure_ascii=False), flush=True)

    raw = [{"piece": f[1].decode("utf-8"), "type": f.get(3, 1)} for f in
           ({n: v for n, _, v in e2b_vocab.fields(value)} for number, _, value in
            e2b_vocab.fields(e2b_vocab.tokenizer_bytes(str(args.model))) if number == 1)]
    result["pieces"] = {"texts": [{"text": t, "ids": engine.tokenize(t),
                                   "entries": [raw[i]["piece"] for i in engine.tokenize(t)]} for t in PIECE_TEXTS],
                        "space_byte": [[i, p["piece"], p["type"]] for i, p in enumerate(raw) if p["piece"] == "<0x20>"],
                        "entries": len(raw),
                        "entries_with_ascii_space": sum(" " in p["piece"] for p in raw),
                        "entries_starting_with_u2581": sum(p["piece"].startswith("▁") for p in raw),
                        "entries_starting_with_tab_cr_lf": sum(p["piece"][:1] in ("\t", "\r", "\n") and p["piece"] != ""
                                                               for p in raw)}
    print("pieces", json.dumps(result["pieces"], ensure_ascii=False), flush=True)
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
