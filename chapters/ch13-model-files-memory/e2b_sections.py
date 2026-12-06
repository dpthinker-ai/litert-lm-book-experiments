#!/usr/bin/env python3
"""The section directory of the two Gemma 4 E2B .litertlm packages (chapter 12, sections 12.1 and 12.2).

Static analysis only; no model is run. For the generic package (CPU/GPU) and the SM8750 package (NPU) the script
reads the LiteRT-LM file header with litert_lm_builder (the reader litertlm_peek uses) and records, for every
section, its data type, byte range and key-value items (model_type, backend_constraint, prefer_activation_type).
For TFLite sections it adds the signature keys, read with the tflite 2.18.0 bindings.

Run with the v0.17.0 interpreter plus tflite:
  uv run --python tmp/upgrade-v0.17.0-venv/bin/python --with tflite==2.18.0 python experiments/e2b_sections.py \
    tmp/e2b/gemma-4-E2B-it.litertlm tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm OUT.json
"""
import hashlib
import io
import json
import mmap
import sys

from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek
import tflite

NAMES = {v: k for k, v in vars(schema.AnySectionDataType).items() if not k.startswith("_")}


def signatures(mm, begin):
    if mm[begin + 4:begin + 8] != b"TFL3":
        return None
    model = tflite.Model.GetRootAs(mm, begin)
    return sorted(model.SignatureDefs(i).SignatureKey().decode() for i in range(model.SignatureDefsLength()))


def inspect(path):
    with open(path, "rb") as stream:
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        digest = hashlib.sha256(mm).hexdigest()
        header = litertlm_peek.read_litertlm_header(path, io.StringIO())
        sections = header.SectionMetadata()
        rows = []
        for i in range(sections.ObjectsLength()):
            s = sections.Objects(i)
            items = {}
            for j in range(s.ItemsLength()):
                kv = litertlm_peek.kvp_to_dict(s.Items(j))
                items[kv["key"]] = kv["value"]
            begin, end = s.BeginOffset(), s.EndOffset()
            kind = NAMES.get(s.DataType(), str(s.DataType()))
            rows.append({"index": i, "type": kind, "begin": begin, "bytes": end - begin,
                         "items": {k: str(v) for k, v in items.items()},
                         "signatures": signatures(mm, begin) if kind == "TFLiteModel" else None})
        return {"path": path, "sha256": digest, "bytes": len(mm), "sections": rows}


def main():
    *paths, out = sys.argv[1:]
    result = {"packages": [inspect(p) for p in paths]}
    with open(out, "w") as stream:
        json.dump(result, stream, indent=1)
    for package in result["packages"]:
        print(package["path"], package["bytes"])
        for row in package["sections"]:
            print(f"  {row['index']:2d} {row['type']:18s} {row['bytes']:>12,d} {row['items']} {row['signatures']}")


if __name__ == "__main__":
    main()
