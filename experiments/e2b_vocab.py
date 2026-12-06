#!/usr/bin/env python3
"""Composition of the Gemma 4 E2B vocabulary, read from the SentencePiece section of a .litertlm file.

Static analysis only; no model is run. The script finds the SP_Tokenizer section through the
LiteRT-LM file header (litert_lm_builder, the same reader litertlm_peek uses), parses the
SentencePiece ModelProto with a minimal protobuf wire-format reader, and counts the pieces by type
(normal, byte, control, user-defined, unknown, unused) and by content: pieces that contain Han
characters, pure-Han pieces by length, Latin-letter pieces and digit pieces. Field numbers follow
sentencepiece_model.proto (ModelProto: pieces 1, trainer_spec 2, normalizer_spec 3; SentencePiece:
piece 1, score 2, type 3; TrainerSpec: model_type 3, vocab_size 4, character_coverage 10,
split_digits 25, byte_fallback 35).

Run with the v0.17.0 interpreter:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/e2b_vocab.py tmp/e2b/gemma-4-E2B-it.litertlm OUT.json
"""
import collections
import hashlib
import io
import json
import struct
import sys

from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek

TYPES = {1: "normal", 2: "unknown", 3: "control", 4: "user_defined", 5: "unused", 6: "byte"}
MODEL_TYPES = {1: "unigram", 2: "bpe", 3: "word", 4: "char"}
HAN = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF), (0x2A700, 0x2EBEF),
       (0x2F800, 0x2FA1F), (0x30000, 0x3134F))


def tokenizer_bytes(path):
    metadata = litertlm_peek.read_litertlm_header(path, io.StringIO())
    sections = metadata.SectionMetadata()
    for i in range(sections.ObjectsLength()):
        section = sections.Objects(i)
        if section.DataType() == schema.AnySectionDataType.SP_Tokenizer:
            with litertlm_core.open_file(path, "rb") as stream:
                stream.seek(section.BeginOffset())
                return stream.read(section.EndOffset() - section.BeginOffset())
    raise ValueError("no SP_Tokenizer section")


def varint(buf, i):
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7


def fields(buf):
    i = 0
    while i < len(buf):
        key, i = varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            length, i = varint(buf, i)
            value, i = buf[i:i + length], i + length
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield number, wire, value


def is_han(ch):
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in HAN)


def main():
    path, out = sys.argv[1], sys.argv[2]
    data = tokenizer_bytes(path)
    pieces, trainer = [], {}
    for number, wire, value in fields(data):
        if number == 1:
            piece = {"type": 1}
            for n, w, v in fields(value):
                if n == 1:
                    piece["piece"] = v.decode("utf-8")
                elif n == 2:
                    piece["score"] = struct.unpack("<f", v)[0]
                elif n == 3:
                    piece["type"] = v
            pieces.append(piece)
        elif number == 2:
            for n, w, v in fields(value):
                if n == 3:
                    trainer["model_type"] = MODEL_TYPES.get(v, v)
                elif n == 4:
                    trainer["vocab_size"] = v
                elif n == 10:
                    trainer["character_coverage"] = round(struct.unpack("<f", v)[0], 6)
                elif n == 25:
                    trainer["split_digits"] = bool(v)
                elif n == 35:
                    trainer["byte_fallback"] = bool(v)
    by_type = collections.Counter(TYPES.get(p["type"], p["type"]) for p in pieces)
    content = collections.Counter()
    han_lengths = collections.Counter()
    for p in pieces:
        if p["type"] not in (1, 4):
            continue
        text = p["piece"].replace("▁", "")
        if not text:
            content["whitespace_marker_only"] += 1
            continue
        if any(is_han(c) for c in text):
            content["contains_han"] += 1
            if all(is_han(c) for c in text):
                content["pure_han"] += 1
                han_lengths[min(len(text), 4)] += 1
        elif text.isascii() and text.isalpha():
            content["ascii_letters"] += 1
        elif text.isdigit():
            content["digits"] += 1
    summary = {
        "source": path, "tokenizer_section_bytes": len(data),
        "tokenizer_section_sha256": hashlib.sha256(data).hexdigest(),
        "trainer_spec": trainer, "pieces": len(pieces), "by_type": dict(by_type),
        "content": dict(content), "pure_han_by_length": {("4+" if k == 4 else str(k)): v for k, v in sorted(han_lengths.items())},
        "first_pieces": [p["piece"] for p in pieces[:8]],
        "control_pieces": [p["piece"] for p in pieces if p["type"] == 3][:20],
        "user_defined_examples": [p["piece"] for p in pieces if p["type"] == 4][:40],
    }
    with open(out, "w") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("user_defined_examples",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
