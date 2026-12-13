# -*- coding: utf-8 -*-
"""Data sources shared by the chapter number scripts (LiteRT-LM v0.20.0 baseline).

- Phone (SM8750, Gemma 4 E2B): data/v0.20.0/android-e2b-ch3-iterations-v0.20.0, second request, medians of 3 processes.
- Mac: data/v0.20.0/mac-e2b-steady-v0.20.0 (mac_e2b_steady.py, AC power), second request, medians of 3 processes.
- Static model analyses: data/static/.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/v0.20.0"
STATIC = REPO / "data/static"


def phone_steady():
    """{(backend, prefill): {prefill_tps, decode_tps, ttft_s}} for prefill 256/1024/3072, decode 128."""
    rows = json.loads((DATA / "android-e2b-ch3-iterations-v0.20.0/summary.json").read_text())
    return {(r["backend"], int(r["prefill"])): {"prefill_tps": r["it2_prefill_tps_median"],
                                                 "decode_tps": r["it2_decode_tps_median"],
                                                 "ttft_s": r["it2_ttft_s_median"]} for r in rows}


def mac_steady():
    """{(group, backend, prefill, capacity): {prefill_tps, decode_tps, ttft_s, init_s}} from the Mac steady batch
    (mac_e2b_steady.py, AC power): the second request on one engine, medians of 3 processes."""
    rows = json.loads((DATA / "mac-e2b-steady-v0.20.0/summary.json").read_text())
    return {(r["group"], r["backend"], int(r["prefill"]), int(r["capacity"])):
            {"prefill_tps": r["it2_prefill_tps_median"], "decode_tps": r["it2_decode_tps_median"],
             "ttft_s": r["it2_ttft_s_median"], "init_s": r["it2_init_s_median"]} for r in rows}


def anatomy():
    return json.loads((STATIC / "e2b-anatomy.json").read_text())
