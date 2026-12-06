#!/usr/bin/env python3
"""Compare the two Gemma 4 E2B packages used on HONOR without running them.

For each TFLite section of the generic package (CPU/GPU) and the SM8750 package (NPU),
record every signature's input and output names, shapes and tensor types, and the
storage types of the first subgraph's constant tensors with nonempty buffers (the same
scope as m3_model_types.py). Tensor storage types do not establish the quantization
recipe or the precision of the executed kernels.

Usage: uv run --with tflite==2.18.0 --with numpy python experiments/e2b_packages.py \
  --generic <gemma-4-E2B-it.litertlm> --npu <gemma-4-E2B-it_qualcomm_sm8750.litertlm> OUT.json
"""
import argparse
import collections
import hashlib
import importlib.metadata
import json
import mmap

from pathlib import Path

import tflite

EXPECTED_SHA256 = {
    "generic": "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c",
    "npu": "41dd675fbe735b6029012b5576a5716bac614fd8156de0128db4c9dff3cebd4e",
}
# Tensor type enum verified for m3_model_types.py (TFLite schema sha256 0ea6e458...); the
# tflite 2.18.0 bindings have no name for 19 (INT2) or 20 (UINT4).
ENUM_SOURCE = Path(__file__).resolve().parent.parent / "data/static/m3-model-types-verified.json"
TYPES = {int(k): v for k, v in json.loads(ENUM_SOURCE.read_text())["tensor_type_enum"].items()}


def tensor_row(name, tensor):
    shape = tensor.ShapeAsNumpy().tolist() if tensor.ShapeLength() else []
    return {"name": name, "shape": shape, "type": TYPES.get(tensor.Type(), str(tensor.Type()))}


def inspect(path, expected):
    with open(path, "rb") as stream:
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        sha = hashlib.sha256(mm).hexdigest()
        if sha != expected:
            raise ValueError(f"{path}: unexpected sha256 {sha}")
        sections = []
        for offset in range(0, len(mm) - 8, 16384):
            if mm[offset + 4:offset + 8] != b"TFL3":
                continue
            model = tflite.Model.GetRootAs(mm, offset)
            signatures = []
            for s in range(model.SignatureDefsLength()):
                sd = model.SignatureDefs(s)
                graph = model.Subgraphs(sd.SubgraphIndex())
                signatures.append({
                    "key": sd.SignatureKey().decode(),
                    "inputs": [tensor_row(sd.Inputs(i).Name().decode(), graph.Tensors(sd.Inputs(i).TensorIndex()))
                               for i in range(sd.InputsLength())],
                    "outputs": [tensor_row(sd.Outputs(i).Name().decode(), graph.Tensors(sd.Outputs(i).TensorIndex()))
                                for i in range(sd.OutputsLength())],
                })
            graph = model.Subgraphs(0)
            constants = collections.Counter()
            for i in range(graph.TensorsLength()):
                tensor = graph.Tensors(i)
                buffer = model.Buffers(tensor.Buffer())
                if buffer.DataLength() or buffer.Size():
                    constants[TYPES.get(tensor.Type(), str(tensor.Type()))] += 1
            sections.append({"offset": offset, "subgraphs": model.SubgraphsLength(),
                             "signatures": signatures,
                             "first_subgraph_constant_tensor_types": dict(constants)})
        return {"path": str(path), "sha256": sha, "bytes": len(mm), "sections": sections}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generic", required=True)
    parser.add_argument("--npu", required=True)
    parser.add_argument("output")
    args = parser.parse_args()
    result = {"tflite_package": importlib.metadata.version("tflite"),
              "tensor_type_enum_source": str(ENUM_SOURCE.relative_to(Path(__file__).parent.parent)),
              "packages": {"generic": inspect(args.generic, EXPECTED_SHA256["generic"]),
                           "npu": inspect(args.npu, EXPECTED_SHA256["npu"])},
              "limitation": "Tensor storage types do not establish the quantization recipe or executed kernel precision."}
    with open(args.output, "x") as out:
        json.dump(result, out, indent=1)
        out.write("\n")
    for label, package in result["packages"].items():
        print(label, package["bytes"])
        for section in package["sections"]:
            keys = [s["key"] for s in section["signatures"]]
            print("  ", section["offset"], keys[:6], section["first_subgraph_constant_tensor_types"])


if __name__ == "__main__":
    main()
