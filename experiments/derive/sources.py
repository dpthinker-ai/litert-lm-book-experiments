# -*- coding: utf-8 -*-
"""Data sources shared by the chapter number scripts.

Decision D11 (ROADMAP, 2026-09-28): throughput and TTFT are the second of two requests on one engine.
- Phone (SM8750, Gemma 4 E2B): android-e2b-ch3-iterations-v0.17.0, second request, medians of 3 processes.
- Mac: mac-e2b-steady-v0.17.0 (mac_e2b_steady.py, AC power), second request, medians of 3 processes.
  The earlier benchmark-e2b-ch5-v0.17.0 batch (one request per process) stays readable through mac_single().
"""
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "experiments/data/2026-09-28"


def phone_steady():
    """{(backend, prefill): {prefill_tps, decode_tps, ttft_s}} for prefill 256/1024/3072, decode 128."""
    rows = json.loads((DATA / "android-e2b-ch3-iterations-v0.17.0/summary.json").read_text())
    return {(r["backend"], int(r["prefill"])): {"prefill_tps": r["it2_prefill_tps_median"],
                                                 "decode_tps": r["it2_decode_tps_median"],
                                                 "ttft_s": r["it2_ttft_s_median"]} for r in rows}


def phone_single():
    """The earlier phone batch (android_bench.py group e2b-main): one request per process."""
    rows = csv.DictReader((DATA / "android-e2b-ch5-v0.17.0/summary-recomputed.csv").open())
    return {(r["backend"], int(r["prefill"])): {"prefill_tps": float(r["prefill_tps_median"]),
                                                 "decode_tps": float(r["decode_tps_median"]),
                                                 "ttft_s": float(r["ttft_s_median"])}
            for r in rows if r["group"] == "e2b-main"}


def mac_single():
    """{(group, backend, prefill, capacity): row} from the Mac batch with one request per process."""
    rows = csv.DictReader((DATA / "benchmark-e2b-ch5-v0.17.0/summary.csv").open())
    return {(r["group"], r["backend"], int(r["prefill"]), int(r["capacity"])): r for r in rows}


def mac_steady():
    """{(group, backend, prefill, capacity): {prefill_tps, decode_tps, ttft_s, init_s}} from the Mac steady batch
    (mac_e2b_steady.py, AC power): the second request on one engine, medians of 3 processes."""
    rows = json.loads((DATA / "mac-e2b-steady-v0.17.0/summary.json").read_text())
    return {(r["group"], r["backend"], int(r["prefill"]), int(r["capacity"])):
            {"prefill_tps": r["it2_prefill_tps_median"], "decode_tps": r["it2_decode_tps_median"],
             "ttft_s": r["it2_ttft_s_median"], "init_s": r["it2_init_s_median"]} for r in rows}


def anatomy():
    return json.loads((DATA / "e2b-anatomy.json").read_text())
