#!/usr/bin/env python3
"""Chapter 4 tokenizer measurements with Gemma 4 E2B and the LiteRT-LM v0.17.0 Python API (Mac).

Token counts come from Engine.tokenize, the engine's own tokenizer; nothing is timed, so the
results do not depend on the power source. Parts:
  parallel   Chinese and English texts from experiments/ch4_parallel_zh_en.json: tokens, Han
             characters, English words and UTF-8 bytes of each side.
  template   each text rendered as one user turn by the model's chat template
             (Conversation.render_message_to_string, which returns the text the runtime prefills
             for that turn); the difference from the bare text is the template's cost.
  chars      GB 2312 level-1 and level-2 Han characters, a few rare characters and an emoji, each
             tokenized alone: how many take one token and how many fall back to UTF-8 bytes.
  special    the control and turn-marker pieces the template and the stop list use.
  example    the chapter's running example, the first question, as bare text and as rendered for the
             first turn, with the piece of every token.
  effect     the first chapter-4 question sent through a bare Session (no session template) three
             ways: the question alone, the question plus a newline, and the text the chat template
             renders; the benchmark record gives the prefill and decode token counts.
  turns      a two-turn Chinese conversation on the CPU backend: the text rendered for each turn
             and the conversation's token count after each turn.
Generation uses the default sampler of the Python API and the CPU backend.
Run with the v0.17.0 interpreter from the repository root:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/ch4_tokens.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out data/<date>/mac-e2b-tokens-v0.17.0
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

import litert_lm

HAN = re.compile("[㐀-䶿一-鿿豈-﫿\U00020000-\U0002a6df\U0002a700-\U0002ebef\U00030000-\U0003134f]")
WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+(?:[.,]\d+)*")
RARE = ["龘", "𠮷", "𰻞", "🙂"]
SPECIAL_IDS = [0, 1, 2, 3, 50, 105, 106]
TURN_MESSAGES = ["为什么手机上运行的语言模型，需要的内存比模型文件还大？用两三句话回答。", "那 KV cache 大约占多少？"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gb2312(level):
    rows = range(0xB0, 0xD8) if level == 1 else range(0xD8, 0xF8)
    chars = []
    for b1 in rows:
        for b2 in range(0xA1, 0xFF):
            try:
                chars.append(bytes([b1, b2]).decode("gb2312"))
            except UnicodeDecodeError:
                pass
    return chars


def describe(engine, text):
    ids = engine.tokenize(text)
    return {"text": text, "tokens": len(ids), "ids": ids, "pieces": [engine.detokenize([i]) for i in ids],
            "han_chars": len(HAN.findall(text)), "words": len(WORD.findall(text)), "chars": len(text),
            "utf8_bytes": len(text.encode("utf-8"))}


def rendered(engine, text):
    conversation = engine.create_conversation()
    try:
        return conversation.render_message_to_string(text)
    finally:
        conversation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path(__file__).resolve().parent / "ch4_parallel_zh_en.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    engine = litert_lm.Engine(str(args.model), max_num_tokens=4096, enable_benchmark=True)
    corpus = json.loads(args.corpus.read_text())
    result = {"runner": {"path": "experiments/ch4_tokens.py", "sha256": sha256(__file__)},
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
              "model": {"path": str(args.model), "sha256": sha256(args.model)},
              "corpus": {"path": str(args.corpus), "sha256": sha256(args.corpus)}}

    result["parallel"] = []
    for pair in corpus["pairs"]:
        row = {k: pair[k] for k in ("id", "category", "source")}
        for lang in ("zh", "en"):
            row[lang] = describe(engine, pair[lang])
            text = rendered(engine, pair[lang])
            row[lang]["rendered"] = text
            row[lang]["rendered_tokens"] = len(engine.tokenize(text))
        result["parallel"].append(row)

    result["chars"] = {}
    for name, chars in (("gb2312_level1", gb2312(1)), ("gb2312_level2", gb2312(2)), ("rare", RARE)):
        counts = [len(engine.tokenize(c)) for c in chars]
        result["chars"][name] = {"chars": len(chars), "one_token": sum(n == 1 for n in counts),
                                 "tokens_histogram": {str(n): counts.count(n) for n in sorted(set(counts))}}
        if name == "rare":
            result["chars"][name]["detail"] = [describe(engine, c) for c in chars]
    result["special"] = {str(i): engine.detokenize([i]) for i in SPECIAL_IDS}

    question = TURN_MESSAGES[0]
    result["example"] = {"message": describe(engine, question), "rendered": describe(engine, rendered(engine, question))}
    result["effect"] = []
    for name, text in (("question", question), ("question+newline", question + "\n"),
                       ("rendered", rendered(engine, question))):
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=80)
        session.run_prefill([text])
        output = "".join(r.texts[0] for r in session.run_decode_async())
        info = session.get_benchmark_info()
        result["effect"].append({"case": name, "input": text, "output": output,
                                 "prefill_tokens": info.last_prefill_token_count,
                                 "decode_tokens": info.last_decode_token_count})
        session.close()

    conversation = engine.create_conversation(max_output_tokens=200)
    turns = []
    for message in TURN_MESSAGES:
        text = conversation.render_message_to_string(message)
        reply = conversation.send_message(message)
        reply_text = "".join(c.get("text", "") for c in reply.get("content", []))
        turns.append({"message": message, "rendered": text, "rendered_tokens": len(engine.tokenize(text)),
                      "reply": reply_text, "reply_tokens": len(engine.tokenize(reply_text)),
                      "conversation_token_count": conversation.token_count})
    conversation.close()
    result["turns"] = turns
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "tokens.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

    print(f"{'id':14s} {'zh tok':>6s} {'han':>4s} {'tok/han':>7s} | {'en tok':>6s} {'words':>5s} {'tok/word':>8s} | zh/en | template zh/en")
    for row in result["parallel"]:
        zh, en = row["zh"], row["en"]
        print(f"{row['id']:14s} {zh['tokens']:6d} {zh['han_chars']:4d} {zh['tokens'] / max(zh['han_chars'], 1):7.2f} | "
              f"{en['tokens']:6d} {en['words']:5d} {en['tokens'] / max(en['words'], 1):8.2f} | {zh['tokens'] / en['tokens']:.2f} | "
              f"{zh['rendered_tokens'] - zh['tokens']}/{en['rendered_tokens'] - en['tokens']}")
    for name, c in result["chars"].items():
        print(name, {k: v for k, v in c.items() if k != "detail"})
    print("special", result["special"])
    for e in result["effect"]:
        print("effect", e["case"], e["prefill_tokens"], e["decode_tokens"], json.dumps(e["output"][:40], ensure_ascii=False))
    for t in turns:
        print("turn", t["rendered_tokens"], t["reply_tokens"], t["conversation_token_count"], json.dumps(t["rendered"], ensure_ascii=False))


if __name__ == "__main__":
    main()
