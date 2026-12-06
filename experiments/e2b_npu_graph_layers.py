#!/usr/bin/env python3
"""Which decoder layers each graph of the Gemma 4 E2B SM8750 NPU package contains.

The NPU package stores its main graphs as a precompiled QNN context binary, so the TFLite
parser in e2b_anatomy.py cannot see their operators. The binary still carries every operator
name as plain text, prefixed with the graph it belongs to (for example
"LanguageModel.prefill_graph/.../layer_14/..."). This script scans the file for printable
strings, groups the operator names by graph prefix, and records the layer indices and whether
the output projection ("embedder.decode") appears in each graph. It does not run the model and
reads nothing about weight sizes or storage types.

Usage: python3 experiments/e2b_npu_graph_layers.py <gemma-4-E2B-it_qualcomm_sm8750.litertlm> OUT.json
"""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

EXPECTED_SHA256 = "41dd675fbe735b6029012b5576a5716bac614fd8156de0128db4c9dff3cebd4e"
NAME = re.compile(rb"LanguageModel\.([a-z_0-9]+)/[\x20-\x7e]{4,}")


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    digest = hashlib.sha256()
    graphs = collections.defaultdict(lambda: {"names": 0, "layers": set(), "output_projection": 0})
    tail = b""
    with model.open("rb") as stream:
        while chunk := stream.read(64 << 20):
            digest.update(chunk)
            data = tail + chunk
            for match in NAME.finditer(data):
                text = match.group(0)
                graph = graphs[match.group(1).decode()]
                graph["names"] += 1
                graph["layers"].update(int(n) for n in re.findall(rb"/layer_(\d+)/", text))
                if b"embedder.decode" in text:
                    graph["output_projection"] += 1
            tail = data[-4096:]
    sha = digest.hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f"unexpected sha256 {sha}")
    result = {
        "model": {"path": str(model), "sha256": sha},
        "note": "operator-name strings may be counted twice where the scan overlaps chunk boundaries; "
                "only the layer sets and the presence of the output projection are used",
        "graphs": {name: {"operator_names": g["names"], "layers": sorted(g["layers"]),
                          "output_projection_names": g["output_projection"]}
                   for name, g in sorted(graphs.items())},
    }
    out.write_text(json.dumps(result, indent=1))
    for name, g in result["graphs"].items():
        layers = g["layers"]
        span = f"{layers[0]}-{layers[-1]} ({len(layers)} layers)" if layers else "none"
        print(name, "names", g["operator_names"], "layers", span, "output projection", g["output_projection_names"])


if __name__ == "__main__":
    main()
