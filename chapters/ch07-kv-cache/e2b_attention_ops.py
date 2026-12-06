#!/usr/bin/env python3
"""The attention operators of one local and one global layer of Gemma 4 E2B, read from the file.

For the decode and prefill_128 signatures of the generic package, record for layer 0 (local) and
layer 4 (global): the two odml.runtime_bmm composites (Q x K and scores x V) with the operators of
their decompositions, and the ordinary operators between the two composites (mask and softmax).
Each operator is recorded with the shapes and storage types of its inputs and outputs. Shapes keep
the placeholder 32003 that LiteRT replaces with the reserved width. Chapter 7 counts from this file
which bytes of a step grow with the reserved width.

Usage: uv run --with tflite==2.18.0 --with numpy python experiments/e2b_attention_ops.py \
  <gemma-4-E2B-it.litertlm> OUT.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import hashlib
import importlib.metadata
import json
import mmap
from pathlib import Path

import tflite

from e2b_anatomy import EXPECTED_SHA256, TYPES, composite, opname

LAYERS = (0, 4)


def tensor(graph, index):
    t = graph.Tensors(index)
    return {"shape": t.ShapeAsNumpy().tolist() if t.ShapeLength() else [],
            "type": TYPES.get(t.Type(), str(t.Type()))}


def op_record(model, graph, op):
    return {"op": opname(model, op),
            "inputs": [tensor(graph, op.Inputs(i)) for i in range(op.InputsLength()) if op.Inputs(i) >= 0],
            "outputs": [tensor(graph, op.Outputs(i)) for i in range(op.OutputsLength())]}


def layer_ops(model, key):
    signature = [model.SignatureDefs(s) for s in range(model.SignatureDefsLength())
                 if model.SignatureDefs(s).SignatureKey().decode() == key][0]
    graph = model.Subgraphs(signature.SubgraphIndex())
    bmm = [k for k in range(graph.OperatorsLength())
           if opname(model, graph.Operators(k)) == "STABLEHLO_COMPOSITE"
           and composite(graph.Operators(k)).Name().decode() == "odml.runtime_bmm"]
    result = {}
    for k_op, v_op in zip(bmm[::2], bmm[1::2]):
        name = graph.Tensors(graph.Operators(k_op).Outputs(0)).Name().decode()
        layer = int(name.split("layer_")[1].split("/")[0])
        if layer not in LAYERS:
            continue
        entry = {}
        for role, k in (("qk", k_op), ("sv", v_op)):
            op = graph.Operators(k)
            decomposition = model.Subgraphs(composite(op).DecompositionSubgraphIndex())
            entry[role] = dict(op_record(model, graph, op), decomposition=[
                op_record(model, decomposition, decomposition.Operators(j))
                for j in range(decomposition.OperatorsLength())])
        entry["between"] = [op_record(model, graph, graph.Operators(j)) for j in range(k_op + 1, v_op)]
        result[layer] = entry
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    args = parser.parse_args()
    with open(args.model, "rb") as stream:
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        sha = hashlib.sha256(mm).hexdigest()
        if sha != EXPECTED_SHA256:
            raise ValueError(f"unexpected sha256 {sha}")
        offsets = [o for o in range(0, len(mm) - 8, 16384) if mm[o + 4:o + 8] == b"TFL3"]
        model = next(m for m in (tflite.Model.GetRootAs(mm, o) for o in offsets)
                     if "decode" in [m.SignatureDefs(s).SignatureKey().decode() for s in range(m.SignatureDefsLength())])
        signatures = {key: layer_ops(model, key) for key in ("decode", "prefill_128")}
    result = {"model": {"path": args.model, "sha256": sha, "bytes": len(mm)},
              "tflite_package": importlib.metadata.version("tflite"),
              "layers": {"local": LAYERS[0], "global": LAYERS[1]},
              "signatures": signatures}
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for key, layers in signatures.items():
        for layer, entry in layers.items():
            print(key, "layer", layer, "qk:", [o["op"] for o in entry["qk"]["decomposition"]],
                  "between:", [o["op"] for o in entry["between"]])


if __name__ == "__main__":
    main()
