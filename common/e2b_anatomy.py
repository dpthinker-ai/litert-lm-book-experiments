#!/usr/bin/env python3
"""Per-layer anatomy of the Gemma 4 E2B generic package, read from the file without running it.

For every TFLite section, record the signatures and the section size. For the main section,
walk the FULLY_CONNECTED operators of each text signature (decode, prefill_128, prefill_1024,
verify) and record each weight tensor: the layer it belongs to (from the output tensor name),
its role, shape, storage type and stored bytes. Weights stored outside the FlatBuffer are sized
by Buffer.Size(). For the two embedding sections, record the constant tensors. Storage types do
not establish the quantization recipe or the precision of the executed kernels.

Also recorded: which KV cache input each layer's attention reads (layers without K/V projections
reuse an earlier layer's cache), the key/value window that each odml.runtime_bmm decomposition
slices (no slice means the whole cache width), and whether the logits weight in the main section is
byte-identical to the embedder table.

Usage: uv run --with tflite==2.18.0 --with numpy python experiments/e2b_anatomy.py \
  <gemma-4-E2B-it.litertlm> OUT.json
"""
import argparse
import collections
import hashlib
import importlib.metadata
import json
import mmap
import re
from pathlib import Path

import tflite

EXPECTED_SHA256 = "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c"
ENUM_SOURCE = Path(__file__).resolve().parent.parent / "data/static/m3-model-types-verified.json"
TYPES = {int(k): v for k, v in json.loads(ENUM_SOURCE.read_text())["tensor_type_enum"].items()}
OPS = {getattr(tflite.BuiltinOperator, n): n for n in dir(tflite.BuiltinOperator) if not n.startswith("_")}
BITS = {"INT2": 2, "INT4": 4, "INT8": 8, "FLOAT16": 16, "FLOAT32": 32, "INT32": 32}
ROLES = [  # (pattern in the output tensor name, role)
    ("q_einsum", "q"), ("k_einsum", "k"), ("v_einsum", "v"), ("attn_vec_einsum", "o"),
    ("gating_einsum1", "gate"), ("gating_einsum2", "up"), ("mlp/linear", "down"),
    ("per_layer_embedding_gate", "ple_gate"), ("per_layer_embedding_projection", "ple_proj"),
    ("per_layer_model_projection", "ple_model_proj"), ("embedder.decode", "logits"),
]


def opname(model, op):
    code = model.OperatorCodes(op.OpcodeIndex())
    builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
    if builtin == tflite.BuiltinOperator.CUSTOM:
        return "CUSTOM:" + code.CustomCode().decode()
    return OPS.get(builtin, str(builtin))


def stored_bytes(buffer):
    return buffer.Size() if buffer.Offset() > 1 else buffer.DataLength()


def raw_bytes(mm, base, model, tensor):
    buffer = model.Buffers(tensor.Buffer())
    if buffer.Offset() > 1:
        return mm[base + buffer.Offset(): base + buffer.Offset() + buffer.Size()]
    return buffer.DataAsNumpy().tobytes() if buffer.DataLength() else b""


def composite(op):
    options = tflite.StableHLOCompositeOptions()
    table = op.BuiltinOptions2()
    options.Init(table.Bytes, table.Pos)
    return options


def attention_of(model, key):
    """For each odml.runtime_bmm: layer, the KV cache input it reads, and the sliced window."""
    signature = [model.SignatureDefs(s) for s in range(model.SignatureDefsLength())
                 if model.SignatureDefs(s).SignatureKey().decode() == key][0]
    graph = model.Subgraphs(signature.SubgraphIndex())
    inputs = {signature.Inputs(i).TensorIndex(): signature.Inputs(i).Name().decode()
              for i in range(signature.InputsLength())}
    producer = {}
    for k in range(graph.OperatorsLength()):
        op = graph.Operators(k)
        for j in range(op.OutputsLength()):
            producer[op.Outputs(j)] = k

    def origin(t):
        while t not in inputs and t in producer:
            op = graph.Operators(producer[t])
            if opname(model, op) != "STABLEHLO_COMPOSITE" or composite(op).Name().decode() != "odml.cache_update":
                return None
            t = op.Inputs(3 + [op.Outputs(j) for j in range(op.OutputsLength())].index(t))
        return inputs.get(t)

    rows = []
    for k in range(graph.OperatorsLength()):
        op = graph.Operators(k)
        if opname(model, op) != "STABLEHLO_COMPOSITE" or composite(op).Name().decode() != "odml.runtime_bmm":
            continue
        layer = re.search(r"layer_(\d+)", graph.Tensors(op.Outputs(0)).Name().decode())
        decomposition = model.Subgraphs(composite(op).DecompositionSubgraphIndex())
        windows = [decomposition.Tensors(decomposition.Operators(j).Outputs(0)).ShapeAsNumpy().tolist()
                   for j in range(decomposition.OperatorsLength())
                   if opname(model, decomposition.Operators(j)) == "SLICE"
                   and decomposition.Tensors(decomposition.Operators(j).Outputs(0)).ShapeLength() == 4]
        rows.append({"layer": int(layer.group(1)) if layer else None, "cache": origin(op.Inputs(1)),
                     "query": graph.Tensors(op.Inputs(0)).ShapeAsNumpy().tolist(),
                     "cache_shape": graph.Tensors(op.Inputs(1)).ShapeAsNumpy().tolist(),
                     "sliced": windows})
    return rows


def weights_of(model, key):
    index = {model.SignatureDefs(s).SignatureKey().decode(): model.SignatureDefs(s).SubgraphIndex()
             for s in range(model.SignatureDefsLength())}[key]
    graph = model.Subgraphs(index)
    rows = []
    for k in range(graph.OperatorsLength()):
        op = graph.Operators(k)
        if opname(model, op) != "FULLY_CONNECTED":
            continue
        tensor = graph.Tensors(op.Inputs(1))
        if not stored_bytes(model.Buffers(tensor.Buffer())):
            raise ValueError(f"{key}: FULLY_CONNECTED weight without a constant buffer")
        out = graph.Tensors(op.Outputs(0)).Name().decode()
        layer = re.search(r"/layer_(\d+)/", out)
        role = next((r for pattern, r in ROLES if pattern in out), "other")
        shape = tensor.ShapeAsNumpy().tolist()
        kind = TYPES.get(tensor.Type(), str(tensor.Type()))
        rows.append({"layer": int(layer.group(1)) if layer else None, "role": role, "shape": shape,
                     "type": kind, "elements": shape[0] * shape[1],
                     "bytes": stored_bytes(model.Buffers(tensor.Buffer())), "buffer": tensor.Buffer()})
    constants = {}
    for t in range(graph.TensorsLength()):
        tensor = graph.Tensors(t)
        size = stored_bytes(model.Buffers(tensor.Buffer()))
        if size:
            constants[tensor.Buffer()] = (size, TYPES.get(tensor.Type(), str(tensor.Type())))
    signature = [model.SignatureDefs(s) for s in range(model.SignatureDefsLength())
                 if model.SignatureDefs(s).SignatureKey().decode() == key][0]
    io = {
        "inputs": [[signature.Inputs(i).Name().decode(),
                    graph.Tensors(signature.Inputs(i).TensorIndex()).ShapeAsNumpy().tolist(),
                    TYPES.get(graph.Tensors(signature.Inputs(i).TensorIndex()).Type())]
                   for i in range(signature.InputsLength())],
        "outputs": [[signature.Outputs(i).Name().decode(),
                     graph.Tensors(signature.Outputs(i).TensorIndex()).ShapeAsNumpy().tolist(),
                     TYPES.get(graph.Tensors(signature.Outputs(i).TensorIndex()).Type())]
                    for i in range(signature.OutputsLength())],
    }
    return {
        "weights": rows,
        "fc_bytes": sum(r["bytes"] for r in rows),
        "fc_elements": sum(r["elements"] for r in rows),
        "fc_bytes_by_type": dict(collections.Counter(
            {kind: sum(r["bytes"] for r in rows if r["type"] == kind) for kind in {r["type"] for r in rows}})),
        "constant_bytes": sum(v[0] for v in constants.values()),
        "constant_bytes_by_type": {kind: sum(v[0] for v in constants.values() if v[1] == kind)
                                   for kind in sorted({v[1] for v in constants.values()})},
        "layers_with_weights": sorted({r["layer"] for r in rows if r["layer"] is not None}),
        "io": io,
    }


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
        sections, main_model, tables = [], None, {}
        for i, offset in enumerate(offsets):
            model = tflite.Model.GetRootAs(mm, offset)
            keys = [model.SignatureDefs(s).SignatureKey().decode() for s in range(model.SignatureDefsLength())]
            end = offsets[i + 1] if i + 1 < len(offsets) else len(mm)
            sections.append({"offset": offset, "bytes": end - offset, "signatures": keys})
            if "decode" in keys:
                main_model = model
            if keys in (["embedder"], ["per_layer_embedder"]):
                graph = model.Subgraphs(0)
                tables[keys[0]] = [
                    {"shape": graph.Tensors(t).ShapeAsNumpy().tolist(),
                     "type": TYPES.get(graph.Tensors(t).Type(), str(graph.Tensors(t).Type())),
                     "bytes": stored_bytes(model.Buffers(graph.Tensors(t).Buffer()))}
                    for t in range(graph.TensorsLength())
                    if stored_bytes(model.Buffers(graph.Tensors(t).Buffer())) > 1_000_000]
        signatures = {key: weights_of(main_model, key) for key in ("decode", "prefill_1024", "prefill_128", "verify")}
        attention = {key: attention_of(main_model, key) for key in ("decode", "prefill_1024", "prefill_128")}
        main_base = next(s["offset"] for s in sections if "decode" in s["signatures"])
        embed_base = next(s["offset"] for s in sections if s["signatures"] == ["embedder"])
        embed_model = tflite.Model.GetRootAs(mm, embed_base)
        graph = main_model.Subgraphs([main_model.SignatureDefs(s).SubgraphIndex()
                                      for s in range(main_model.SignatureDefsLength())
                                      if main_model.SignatureDefs(s).SignatureKey().decode() == "decode"][0])
        logits_weight = next(graph.Tensors(graph.Operators(k).Inputs(1)) for k in range(graph.OperatorsLength())
                             if opname(main_model, graph.Operators(k)) == "FULLY_CONNECTED"
                             and "embedder.decode" in graph.Tensors(graph.Operators(k).Outputs(0)).Name().decode())
        table = max((embed_model.Subgraphs(0).Tensors(t) for t in range(embed_model.Subgraphs(0).TensorsLength())),
                    key=lambda t: len(raw_bytes(mm, embed_base, embed_model, t)))
        a, b = raw_bytes(mm, main_base, main_model, logits_weight), raw_bytes(mm, embed_base, embed_model, table)
        tied = {"logits_weight_sha256": hashlib.sha256(a).hexdigest(), "embedder_table_sha256": hashlib.sha256(b).hexdigest(),
                "bytes": len(a), "identical": a == b}
    result = {
        "model": {"path": args.model, "sha256": sha, "bytes": len(mm)},
        "tflite_package": importlib.metadata.version("tflite"),
        "tensor_type_enum_source": str(ENUM_SOURCE.relative_to(Path(__file__).parent.parent)),
        "sections": sections,
        "embedding_tables": tables,
        "signatures": signatures,
        "attention": attention,
        "tied_logits_and_embedder": tied,
    }
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for key, value in signatures.items():
        print(key, "FC", len(value["weights"]), "bytes", value["fc_bytes"], "elements", value["fc_elements"],
              "layers", value["layers_with_weights"][:3], "...", value["layers_with_weights"][-2:],
              "constants", value["constant_bytes"])
    print("tied logits/embedder identical:", tied["identical"])
    for key, rows in attention.items():
        windows = [(r["layer"], r["cache"], max((w[2] for w in r["sliced"] if w[3] > 1), default="whole")) for r in rows[::2]]
        print(key, "attention (layer, cache, key window)", windows[:6], "...", windows[-2:])


if __name__ == "__main__":
    main()
