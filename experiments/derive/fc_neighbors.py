# -*- coding: utf-8 -*-
"""Neighbors of the FULLY_CONNECTED operators in the decode signature of the Gemma 4 E2B generic package.

Reads the model file without running it. For the TFLite section that holds the decode signature, count the
operator that produces each FULLY_CONNECTED input, the operators that consume each FULLY_CONNECTED output, and
what follows when the consumer is a RESHAPE. The chapter 8 statement that every decode matrix multiplication
takes a QUANTIZE output and hands its result to a DEQUANTIZE, directly or through one RESHAPE, comes from here
(expected: 276 inputs from QUANTIZE; 210 outputs into DEQUANTIZE; 66 through RESHAPE into DEQUANTIZE).

Usage (from the repository root):
  uv run --with tflite==2.18.0 python experiments/derive/fc_neighbors.py [tmp/e2b/gemma-4-E2B-it.litertlm]
The default path is the one recorded in experiments/data/2026-09-28/e2b-anatomy.json, relative to the repository.
"""
import collections
import mmap
import sys
from pathlib import Path

import tflite

REPO = Path(__file__).resolve().parents[2]
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "tmp/e2b/gemma-4-E2B-it.litertlm"
OPS = {getattr(tflite.BuiltinOperator, n): n for n in dir(tflite.BuiltinOperator) if not n.startswith("_")}


def opname(model, op):
    code = model.OperatorCodes(op.OpcodeIndex())
    b = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
    if b == tflite.BuiltinOperator.CUSTOM:
        return "CUSTOM:" + code.CustomCode().decode()
    return OPS.get(b, str(b))


def main():
    fh = MODEL.open("rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    offsets = [o for o in range(0, len(mm) - 8, 16384) if mm[o + 4:o + 8] == b"TFL3"]
    for off in offsets:
        m = tflite.Model.GetRootAs(mm, off)
        sigs = [m.SignatureDefs(s) for s in range(m.SignatureDefsLength())]
        decode = [sd for sd in sigs if sd.SignatureKey().decode() == "decode"]
        if not decode:
            continue
        g = m.Subgraphs(decode[0].SubgraphIndex())
        prod, cons = {}, collections.defaultdict(list)
        for k in range(g.OperatorsLength()):
            op = g.Operators(k)
            for j in range(op.OutputsLength()):
                prod[op.Outputs(j)] = k
            for j in range(op.InputsLength()):
                cons[op.Inputs(j)].append(k)
        allops = collections.Counter(opname(m, g.Operators(k)) for k in range(g.OperatorsLength()))
        fcs = [g.Operators(k) for k in range(g.OperatorsLength()) if opname(m, g.Operators(k)) == "FULLY_CONNECTED"]
        pc, cc, after_reshape = collections.Counter(), collections.Counter(), collections.Counter()
        for op in fcs:
            i0 = op.Inputs(0)
            pc[opname(m, g.Operators(prod[i0])) if i0 in prod else "INPUT"] += 1
            for c in cons[op.Outputs(0)]:
                cc[opname(m, g.Operators(c))] += 1
                if opname(m, g.Operators(c)) == "RESHAPE":
                    for c3 in cons[g.Operators(c).Outputs(0)]:
                        after_reshape[opname(m, g.Operators(c3))] += 1
        print(f"section at offset {off}: {len(fcs)} FULLY_CONNECTED operators in the decode signature")
        print("  producers of the FC input:", dict(pc))
        print("  consumers of the FC output:", dict(cc))
        print("  consumers after RESHAPE:", dict(after_reshape))
        print("  QUANTIZE operators", allops.get("QUANTIZE"), "DEQUANTIZE operators", allops.get("DEQUANTIZE"))


if __name__ == "__main__":
    main()
