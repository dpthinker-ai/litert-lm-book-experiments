#!/usr/bin/env python3
"""The LlmMetadata section of the Gemma 4 E2B .litertlm file: stop tokens, start token, sampler params.

Static analysis only; no model is run. The script finds the LlmMetadataProto section through the
LiteRT-LM file header (litert_lm_builder, the reader litertlm_peek uses), parses it with the
llm_metadata_pb2 message shipped with litert_lm_builder, and records the field names that are set,
the start and stop tokens, whether sampler_params is present, and the length of the chat template.

Run with the v0.17.0 interpreter:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/e2b_llm_metadata.py tmp/e2b/gemma-4-E2B-it.litertlm OUT.json
"""
import hashlib
import io
import json
import sys

from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek
from litert_lm_builder.runtime.proto import llm_metadata_pb2


def section_bytes(path, data_type):
    metadata = litertlm_peek.read_litertlm_header(path, io.StringIO())
    sections = metadata.SectionMetadata()
    for i in range(sections.ObjectsLength()):
        section = sections.Objects(i)
        if section.DataType() == data_type:
            with litertlm_core.open_file(path, "rb") as stream:
                stream.seek(section.BeginOffset())
                return stream.read(section.EndOffset() - section.BeginOffset())
    raise ValueError(f"no section of type {data_type}")


def token_ids(token_union):
    return list(token_union.token_ids.ids) if token_union.HasField("token_ids") else token_union.token_str


def main():
    path, out = sys.argv[1], sys.argv[2]
    data = section_bytes(path, schema.AnySectionDataType.LlmMetadataProto)
    meta = llm_metadata_pb2.LlmMetadata()
    meta.ParseFromString(data)
    summary = {
        "source": path, "section_bytes": len(data), "section_sha256": hashlib.sha256(data).hexdigest(),
        "fields_set": sorted(f.name for f, _ in meta.ListFields()),
        "start_token": token_ids(meta.start_token),
        "stop_tokens": [token_ids(t) for t in meta.stop_tokens],
        "has_sampler_params": meta.HasField("sampler_params"),
        "jinja_prompt_template_chars": len(meta.jinja_prompt_template),
    }
    with open(out, "w") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
