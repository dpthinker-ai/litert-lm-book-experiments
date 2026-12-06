#!/usr/bin/env python3
"""The operators of the auxiliary and main models in the Gemma 4 E2B SM8750 NPU package.

The NPU executor runs several small signatures around the precompiled main model: the rope, mask and
KV cache update of each step come from the package's auxiliary TFLite model (section type tf_lite_aux).
A signature whose only operator is the custom DISPATCH_OP runs a precompiled NPU graph; any other
signature consists of ordinary TFLite operators. For every signature of the auxiliary model and of the
main model this script records the operator counts (custom operators by their custom code), and for
the cache-update signatures the names, shapes and storage types of the inputs and outputs. Chapter 7
uses it for how the NPU path writes new K/V into the cache. It does not run the model.

Usage: uv run --with tflite==2.18.0 --with numpy python experiments/e2b_npu_aux_ops.py \
  <gemma-4-E2B-it_qualcomm_sm8750.litertlm> OUT.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import collections
import hashlib
import importlib.metadata
import json
import mmap
import sys
from pathlib import Path

import tflite

from e2b_anatomy import OPS, TYPES

EXPECTED_SHA256 = "41dd675fbe735b6029012b5576a5716bac614fd8156de0128db4c9dff3cebd4e"
SECTIONS = Path(__file__).resolve().parents[2] / "data/static/e2b-sections.json"
KEEP = ("tf_lite_aux", "tf_lite_prefill_decode")


def opname(model, op):
    code = model.OperatorCodes(op.OpcodeIndex())
    if code.CustomCode():
        return "CUSTOM:" + code.CustomCode().decode()
    return OPS.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), "?")


def io(graph, sig, count, get):
    out = []
    for i in range(count):
        entry = get(i)
        t = graph.Tensors(entry.TensorIndex())
        out.append({"name": entry.Name().decode(), "shape": t.ShapeAsNumpy().tolist() if t.ShapeLength() else [],
                    "type": TYPES.get(t.Type(), str(t.Type()))})
    return out


def main():
    path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        sys.exit(f"unexpected package {sha}")
    package = next(p for p in json.loads(SECTIONS.read_text())["packages"] if p["sha256"] == sha)
    result = {"package": path.name, "sha256": sha, "tflite": importlib.metadata.version("tflite"), "sections": []}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for s in package["sections"]:
            kind = s["items"].get("model_type")
            if kind not in KEEP:
                continue
            model = tflite.Model.GetRootAsModel(mm[s["begin"]: s["begin"] + s["bytes"]], 0)
            sigs = []
            for i in range(model.SignatureDefsLength()):
                sd = model.SignatureDefs(i)
                graph = model.Subgraphs(sd.SubgraphIndex())
                ops = collections.Counter(opname(model, graph.Operators(j)) for j in range(graph.OperatorsLength()))
                rec = {"signature": sd.SignatureKey().decode(), "ops": dict(ops.most_common())}
                if "cache_update" in rec["signature"]:
                    rec["inputs"] = io(graph, sd, sd.InputsLength(), sd.Inputs)
                    rec["outputs"] = io(graph, sd, sd.OutputsLength(), sd.Outputs)
                sigs.append(rec)
            result["sections"].append({"index": s["index"], "model_type": kind, "bytes": s["bytes"], "signatures": sigs})
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for sec in result["sections"]:
        for sig in sec["signatures"]:
            print(sec["model_type"], sig["signature"], sig["ops"])


if __name__ == "__main__":
    main()
