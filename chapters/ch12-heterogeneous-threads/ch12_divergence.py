#!/usr/bin/env python3
"""Where the outputs of two backends (or MTP on and off) part ways, counted in tokens (chapter 11, section 11.7).

Reads the second-request texts of mac_ch9_mtp.py (Mac CPU and GPU, MTP off and on) and, when present, the phone
texts of android_ch9_mtp.py and android_ch11_threads.py (second request, extracted with android_text.py), tokenizes each text with the engine's own tokenizer
(Engine.tokenize of the Gemma 4 E2B generic package, v0.17.0 Python API, Mac CPU; nothing is timed) and reports,
for each pair, the index of the first differing token and the few tokens around it.
Usage: tmp/upgrade-v0.17.0-venv/bin/python experiments/ch11_divergence.py --model tmp/bench-v0.17.0-e2b/model.litertlm OUT.json
"""

import sys as _sys
from pathlib import Path as _Path
_COMMON_DIR = str(_Path(__file__).resolve().parents[2] / "common")
if _COMMON_DIR not in _sys.path:
    _sys.path.insert(0, _COMMON_DIR)

import argparse
import json
from pathlib import Path

import android_text

DATA = Path(__file__).resolve().parent / "data/static"


def mac_texts():
    m = json.loads((DATA / "mac-e2b-ch9-mtp-v0.17.0/manifest.json").read_text())
    out = {}
    for r in m["runs"]:
        if r["warmup"] or r["errors"] or not r["requests"] or "text" not in r["requests"][1]:
            continue
        _, group, prompt, backend, mtp, _ = r["name"].split("-")
        out.setdefault(("Mac", backend, prompt, mtp), r["requests"][1]["text"])
    return out


def phone_texts():
    out = {}
    for name in ("android-e2b-ch9-mtp-v0.17.0", "android-e2b-ch11-threads-v0.17.0"):
        raw = DATA / name / "raw"
        if not raw.exists():
            continue
        for f in sorted(raw.glob("r1-conversation-*.stdout.txt")):
            parts = f.name.replace(".stdout.txt", "").split("-")
            # android_ch9_mtp.py names runs r1-conversation-<prompt>-<backend>-<mtp>,
            # android_ch11_threads.py names them r1-conversation-<backend>-<prompt>.
            if parts[2] in ("cpu", "gpu", "npu"):
                backend, prompt = parts[2], parts[3]
            else:
                prompt, backend = parts[2], parts[3]
            mtp = parts[4] if len(parts) > 4 else "mtp0"
            prompt = {"creative": "story"}.get(prompt, prompt)
            text = android_text.response_texts(f.read_text(errors="replace"))[-1]
            out.setdefault(("手机", backend, prompt, mtp), text)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("out")
    args = parser.parse_args()
    import litert_lm
    from litert_lm.interfaces import CPU
    engine = litert_lm.Engine(model_path=str(Path(args.model).resolve()), backend=CPU(thread_count=4), max_num_tokens=4096)
    texts = {**mac_texts(), **phone_texts()}
    ids = {k: engine.tokenize(v) for k, v in texts.items()}
    pairs = []
    keys = sorted(texts)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[2] != b[2]:
                continue
            x, y = ids[a], ids[b]
            k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None)
            pairs.append({"a": list(a), "b": list(b), "tokens": [len(x), len(y)], "first_diff": k,
                          "a_next": engine.detokenize(x[k:k + 3]) if k is not None else None,
                          "b_next": engine.detokenize(y[k:k + 3]) if k is not None else None,
                          "prefix": engine.detokenize(x[max(0, (k or 0) - 8):k]) if k else None})
    Path(args.out).write_text(json.dumps({"texts": {"|".join(k): v for k, v in texts.items()}, "pairs": pairs},
                                         ensure_ascii=False, indent=1))
    for p in pairs:
        print(p["a"], p["b"], p["tokens"], p["first_diff"], repr(p["prefix"]), repr(p["a_next"]), repr(p["b_next"]))


if __name__ == "__main__":
    main()
