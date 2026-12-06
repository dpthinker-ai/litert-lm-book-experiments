#!/usr/bin/env python3
"""Per-graph memory sizes of the QNN context binary inside the Gemma 4 E2B SM8750 NPU package.

Step 1 (extract) cuts the main QNN context binary out of the .litertlm file. Its offset and size
come from the DISPATCH_OP custom options of the TFLite section that holds the `decode` and
`prefill_128` signatures. Step 2 runs Qualcomm's qnn-context-binary-utility (QAIRT 2.47.0,
aarch64-android build, on the phone) to dump the binary info as JSON; the commands are in
appendix C, section 17. Step 3 (summarize) reads that JSON and records, for each QNN graph,
the HTP graph blob sizes: constSize (constants owned by the graph), sharedWeightsSize (weights
shared by the graphs of the context), ioTensorSize, opDataSize and spillFillBufferSize. It also
maps each graph to its signature through the dispatch op options.

Usage:
  uv run --with tflite==2.18.0 --with numpy --with flatbuffers python experiments/e2b_npu_context_info.py \
    extract <gemma-4-E2B-it_qualcomm_sm8750.litertlm> <npu-main-context.bin>
  python3 experiments/e2b_npu_context_info.py summarize <context-info.json> <dispatch.json> OUT.json
"""
import hashlib
import json
import mmap
import sys
from pathlib import Path

EXPECTED_SHA256 = "41dd675fbe735b6029012b5576a5716bac614fd8156de0128db4c9dff3cebd4e"


def extract(model_path, out_path):
    import tflite
    from flatbuffers import flexbuffers
    with open(model_path, "rb") as stream:
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if hashlib.sha256(mm).hexdigest() != EXPECTED_SHA256:
            raise ValueError("unexpected model sha256")
        for base in (o for o in range(0, len(mm) - 8, 16384) if mm[o + 4:o + 8] == b"TFL3"):
            model = tflite.Model.GetRootAs(mm, base)
            keys = {model.SignatureDefs(s).SubgraphIndex(): model.SignatureDefs(s).SignatureKey().decode()
                    for s in range(model.SignatureDefsLength())}
            if "decode" not in keys.values():
                continue
            ops = []
            for index, key in sorted(keys.items()):
                graph = model.Subgraphs(index)
                for k in range(graph.OperatorsLength()):
                    op = graph.Operators(k)
                    options = flexbuffers.GetRoot(op.CustomOptionsAsNumpy().tobytes()).AsMap
                    values = {options.Keys[i].AsKey: options.Values[i] for i in range(len(options))}
                    ops.append({"signature": key, "graph": values["name"].AsString,
                                "bytecode_offset": base + values["bytecode_offset"].AsInt,
                                "bytecode_size": values["bytecode_size"].AsInt})
            offset, size = ops[0]["bytecode_offset"], ops[0]["bytecode_size"]
            if any((o["bytecode_offset"], o["bytecode_size"]) != (offset, size) for o in ops):
                raise ValueError("signatures point at different context binaries")
            Path(out_path).write_bytes(mm[offset:offset + size])
            Path(out_path).with_suffix(".dispatch.json").write_text(json.dumps(ops, indent=1))
            print(json.dumps(ops, indent=1))
            return
    raise ValueError("no section with a decode signature")


def summarize(info_path, dispatch_path, out_path):
    info = json.loads(Path(info_path).read_text())["info"]
    signature = {o["graph"]: o["signature"] for o in json.loads(Path(dispatch_path).read_text())}
    graphs = {}
    for graph in info["graphs"]:
        g = graph["info"]
        blob = g["graphBlobInfoV2"]
        graphs[g["graphName"]] = {
            "signature": signature.get(g["graphName"]),
            "inputs": g["numGraphInputs"], "outputs": g["numGraphOutputs"],
            **{k: blob[k] for k in ("constSize", "sharedWeightsSize", "ioTensorSize", "opDataSize")},
            "spillFillBufferSize": g["graphBlobInfo"]["info"]["spillFillBufferSize"],
            "constants_read_per_call": blob["constSize"] + blob["sharedWeightsSize"],
        }
    result = {"context_build": info["buildId"], "context_blob_size": info["contextBlobSize"], "graphs": graphs}
    Path(out_path).write_text(json.dumps(result, indent=1))
    for name, g in graphs.items():
        print(name, g["signature"], "const", g["constSize"], "shared", g["sharedWeightsSize"],
              "read per call", g["constants_read_per_call"])


if __name__ == "__main__":
    {"extract": extract, "summarize": summarize}[sys.argv[1]](*sys.argv[2:])
