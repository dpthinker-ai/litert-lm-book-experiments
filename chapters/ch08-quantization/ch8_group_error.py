#!/usr/bin/env python3
"""Quantization error against group size, computed on weights of the Gemma 4 E2B generic package.

A numerical demonstration for chapter 8 (decision D3b), not a device measurement. The reference weights
are the INT8 tensors of the decode signature, restored with their per-channel scales: the per-layer
embedding gates (35 tensors of 256 x 1536) and the model-level per-layer projection (8960 x 1536). Their
own rounding step is about 1/18 of an INT4 step with the same range. Each reference row is quantized
again to INT4 (levels -8..7) and to INT2 (levels -2..1) with symmetric scales, one scale per group of
consecutive weights along the row: the whole row (what E2B does), or 256, 128, 64 and 32 weights. The
scale of a group is its largest absolute value divided by 7 (INT4) or by 2 (INT2). Reported: the relative
error ||W - Q(W)|| / ||W|| over all reference weights, the share of weights rounded to 0, and the storage
per weight when every scale is kept as FP16. The row-level ratio of the largest absolute value to the
root mean square shows how much one outlier widens the step. The row with the median ratio is
saved, in units of its INT4 step, for figure 8-2.

Usage: uv run --with tflite==2.18.0 --with numpy python experiments/ch8_group_error.py <gemma-4-E2B-it.litertlm> OUT.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
import tflite

from e2b_anatomy import EXPECTED_SHA256, TYPES, opname, raw_bytes
from e2b_quant import role_of

GROUPS = ("row", 256, 128, 64, 32)
FORMATS = {"INT4": (-8, 7, 7.0), "INT2": (-2, 1, 2.0)}   # lowest level, highest level, divisor of the group max


def reference_rows(mm, model, offset):
    signature = [model.SignatureDefs(s) for s in range(model.SignatureDefsLength())
                 if model.SignatureDefs(s).SignatureKey().decode() == "decode"][0]
    graph = model.Subgraphs(signature.SubgraphIndex())
    rows, names = [], []
    for k in range(graph.OperatorsLength()):
        op = graph.Operators(k)
        if opname(model, op) != "FULLY_CONNECTED":
            continue
        weight, out = graph.Tensors(op.Inputs(1)), graph.Tensors(op.Outputs(0))
        role = role_of(out.Name().decode())
        if TYPES.get(weight.Type()) != "INT8" or role not in ("ple_gate", "ple_model_proj"):
            continue
        shape = weight.ShapeAsNumpy().tolist()
        q = np.frombuffer(raw_bytes(mm, offset, model, weight), dtype=np.int8).reshape(shape).astype(np.float32)
        scales = weight.Quantization().ScaleAsNumpy().astype(np.float32)
        rows.append(q * scales[:, None])
        names.append((role, shape))
    return np.concatenate(rows), names


def quantize(w, group, fmt):
    lo, hi, div = FORMATS[fmt]
    n = w.shape[1] if group == "row" else group
    blocks = w.reshape(w.shape[0], -1, n)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / div
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(blocks / scale), lo, hi)
    return (q * scale).reshape(w.shape), q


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
        offset = next(o for o in offsets if "decode" in [tflite.Model.GetRootAs(mm, o).SignatureDefs(s).SignatureKey().decode()
                                                           for s in range(tflite.Model.GetRootAs(mm, o).SignatureDefsLength())])
        w, names = reference_rows(mm, tflite.Model.GetRootAs(mm, offset), offset)
    norm = float(np.linalg.norm(w))
    ratio = np.abs(w).max(axis=1) / np.sqrt((w ** 2).mean(axis=1))
    example = int(np.argmin(np.abs(ratio - np.median(ratio))))       # the row with the median max/RMS ratio
    row = w[example]
    step = float(np.abs(row).max() / 7)
    in_steps = row / step
    result_example = {"row_index": example, "max_over_rms": float(ratio[example]), "int4_step": step,
                      "values_in_steps": [round(float(v), 4) for v in in_steps],
                      "zero_share_int4": float((np.rint(in_steps) == 0).mean())}
    result = {"model": {"path": args.model, "sha256": sha}, "example_row": result_example, "reference": {
        "tensors": len(names), "rows": int(w.shape[0]), "row_length": int(w.shape[1]), "weights": int(w.size),
        "row_max_over_rms": {"median": float(np.median(ratio)), "p90": float(np.percentile(ratio, 90)),
                             "max": float(ratio.max())}}, "results": []}
    for fmt in FORMATS:
        bits = 4 if fmt == "INT4" else 2
        for group in GROUPS:
            restored, q = quantize(w, group, fmt)
            err = float(np.linalg.norm(w - restored)) / norm
            n = w.shape[1] if group == "row" else group
            result["results"].append({"format": fmt, "group": group, "relative_error": err,
                                      "zero_share": float((q == 0).mean()),
                                      "bits_per_weight_with_fp16_scales": bits + 16 / n})
            print(f"{fmt} group {group}: relative error {err:.4f}, zero share {(q == 0).mean():.3f}, "
                  f"bits per weight {bits + 16 / n:.3f}")
    print("row max/rms:", result["reference"]["row_max_over_rms"])
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
