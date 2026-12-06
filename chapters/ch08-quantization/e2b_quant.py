#!/usr/bin/env python3
"""How the Gemma 4 E2B generic package quantizes its weights and activations, read from the file.

For every FULLY_CONNECTED operator of the decode signature, record: the layer and role (from the output
tensor name), the activation, weight and output storage types, the weight shape, the number of weight
scales and their axis, whether all zero points are 0, and the activation and output scales. For every
weight storage type, count how often each integer level occurs (INT4 and INT2 are unpacked from their
bytes; the count does not depend on the order of the values inside a byte). The two embedding tables
are recorded the same way. Storage types do not establish the precision of the executed kernels.

Usage: uv run --with tflite==2.18.0 --with numpy python experiments/e2b_quant.py <gemma-4-E2B-it.litertlm> OUT.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import collections
import hashlib
import json
import mmap
import re
from pathlib import Path

import numpy as np
import tflite

from e2b_anatomy import EXPECTED_SHA256, ROLES, TYPES, opname, raw_bytes

BITS = {"INT2": 2, "INT4": 4, "INT8": 8}


def levels(data, kind):
    """Counts of each signed integer level in a packed buffer."""
    raw = np.frombuffer(data, dtype=np.uint8)
    if kind == "INT8":
        values = raw.view(np.int8)
    elif kind == "INT4":
        values = np.concatenate([raw & 0x0F, raw >> 4]).astype(np.int8)
        values = np.where(values > 7, values - 16, values)
    elif kind == "INT2":
        values = np.concatenate([(raw >> s) & 0x03 for s in (0, 2, 4, 6)]).astype(np.int8)
        values = np.where(values > 1, values - 4, values)
    else:
        raise ValueError(kind)
    counts = np.bincount(values.astype(np.int16) + 128, minlength=256)
    return {int(i) - 128: int(c) for i, c in enumerate(counts) if c}


def quant(tensor):
    q = tensor.Quantization()
    if q is None or q.ScaleLength() == 0:
        return None
    scales = q.ScaleAsNumpy()
    zeros = q.ZeroPointAsNumpy() if q.ZeroPointLength() else np.zeros(1)
    return {"count": int(q.ScaleLength()), "axis": int(q.QuantizedDimension()),
            "zero_points_all_zero": bool(np.all(zeros == 0)), "details_type": int(q.DetailsType()),
            "scale_min": float(scales.min()), "scale_median": float(np.median(scales)), "scale_max": float(scales.max())}


def role_of(name):
    return next((role for pattern, role in ROLES if pattern in name), "other")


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
        hist = collections.defaultdict(collections.Counter)
        fcs, tables = [], {}
        for offset in offsets:
            model = tflite.Model.GetRootAs(mm, offset)
            keys = [model.SignatureDefs(s).SignatureKey().decode() for s in range(model.SignatureDefsLength())]
            if keys in (["embedder"], ["per_layer_embedder"]):
                graph = model.Subgraphs(0)
                big = [graph.Tensors(i) for i in range(graph.TensorsLength())
                       if len(raw_bytes(mm, offset, model, graph.Tensors(i))) > 1_000_000]
                entries, total = [], collections.Counter()
                for t in big:
                    kind = TYPES.get(t.Type(), str(t.Type()))
                    counts = levels(raw_bytes(mm, offset, model, t), kind)
                    total.update(counts)
                    entries.append({"shape": t.ShapeAsNumpy().tolist(), "type": kind, "quant": quant(t)})
                tables[keys[0]] = {"count": len(entries), "tables": entries, "levels": dict(sorted(total.items()))}
                continue
            if "decode" not in keys:
                continue
            signature = [model.SignatureDefs(s) for s in range(model.SignatureDefsLength())
                         if model.SignatureDefs(s).SignatureKey().decode() == "decode"][0]
            graph = model.Subgraphs(signature.SubgraphIndex())
            for k in range(graph.OperatorsLength()):
                op = graph.Operators(k)
                if opname(model, op) != "FULLY_CONNECTED":
                    continue
                act, weight, out = graph.Tensors(op.Inputs(0)), graph.Tensors(op.Inputs(1)), graph.Tensors(op.Outputs(0))
                name = out.Name().decode()
                layer = re.search(r"layer_(\d+)", name)
                kind = TYPES.get(weight.Type(), str(weight.Type()))
                data = raw_bytes(mm, offset, model, weight)
                counts = levels(data, kind)
                for level, count in counts.items():
                    hist[kind][level] += count
                fcs.append({"layer": int(layer.group(1)) if layer else None, "role": role_of(name),
                            "activation": {"type": TYPES.get(act.Type(), str(act.Type())), "shape": act.ShapeAsNumpy().tolist(),
                                           "quant": quant(act)},
                            "weight": {"type": kind, "shape": weight.ShapeAsNumpy().tolist(), "bytes": len(data), "quant": quant(weight),
                                       "levels": counts},
                            "output": {"type": TYPES.get(out.Type(), str(out.Type())), "quant": quant(out)}})
    result = {"model": {"path": args.model, "sha256": sha, "bytes": len(mm)},
              "decode_fully_connected": fcs, "embedding_tables": tables,
              "weight_levels_by_type": {k: dict(sorted(v.items())) for k, v in hist.items()}}
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    combos = collections.Counter((f["activation"]["type"], f["weight"]["type"], f["output"]["type"]) for f in fcs)
    print("FC combinations:", dict(combos))
    for kind, counts in result["weight_levels_by_type"].items():
        total = sum(counts.values())
        print(kind, {level: round(c / total, 4) for level, c in counts.items()})


if __name__ == "__main__":
    main()
