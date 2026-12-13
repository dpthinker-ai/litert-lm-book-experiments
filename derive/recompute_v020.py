#!/usr/bin/env python3
"""Recompute key LiteRT-LM v0.20.0 book tables directly from archived data/v0.20.0/ and data/static/.

Runs from a clean checkout with Python 3 standard library only (no model downloads or devices needed).
Usage:
    python3 derive/recompute_v020.py
"""
from __future__ import annotations

import glob
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v0.20.0"
STATIC = ROOT / "data/static"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_ch01_02_05() -> None:
    section("Ch 1 / 2 / 5: Steady-state E2B throughput (req 2, 3-proc medians)")
    ph = json.loads((DATA / "android-e2b-ch3-iterations-v0.20.0/summary.json").read_text())
    for r in ph:
        if int(r["prefill"]) in (256, 1024, 3072):
            print(
                f"  SM8750 {r['backend']:3s} p={r['prefill']:4d}: "
                f"prefill={r['it2_prefill_tps_median']:.2f} tok/s  "
                f"decode={r['it2_decode_tps_median']:.2f} tok/s  "
                f"ttft={r['it2_ttft_s_median']:.3f} s"
            )
    mac = json.loads((DATA / "mac-e2b-steady-v0.20.0/summary.json").read_text())
    for r in mac:
        if r["group"] == "e2b-main" and int(r["prefill"]) in (256, 1024):
            print(
                f"  Mac    {r['backend']:3s} p={r['prefill']:4d}: "
                f"prefill={r['it2_prefill_tps_median']:.2f} tok/s  "
                f"decode={r['it2_decode_tps_median']:.2f} tok/s  "
                f"ttft={r['it2_ttft_s_median']:.3f} s"
            )


def check_ch03_client_ttft() -> None:
    section("Ch 3.4.2: SM8750 GPU client TTFT (C API probe)")
    d = json.loads((DATA / "android-e2b-ch3-gpu-first-v0.20.0/summary.json").read_text())
    g = d["gpu-gpusampler-new"]
    print(
        f"  first_request: load={g['first_request']['load_ms']:.1f} ms  "
        f"first_text={g['first_request']['first_text_ms']:.1f} ms  "
        f"decode_to_first_text={g['first_request']['decode_to_first_text_ms']:.1f} ms  "
        f"process_to_first_text={g['first_request']['process_to_first_text_ms']:.1f} ms"
    )
    print(
        f"  later_requests: first_text={g['later_requests']['first_text_ms']:.1f} ms  "
        f"decode_to_first_text={g['later_requests']['decode_to_first_text_ms']:.1f} ms  "
        f"formula_ttft={g['later_requests']['formula_ttft_ms']:.1f} ms"
    )


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required v0.20.0 archive file: {path}")
    return path


def _parse_ch6_raw_log(log_path: Path) -> dict:
    txt = require_file(log_path).read_text(errors="replace")
    can_vals = [m.group(1) == "true" for m in re.finditer(r"can_handle_input=(true|false)", txt)]
    if not can_vals:
        raise ValueError(f"No can_handle_input marker found in {log_path}")
    blocks = re.split(r"(?m)^.*?(?<!Aggregated )BenchmarkInfo:\s*$", txt)[1:]
    req_blocks = [re.split(r"(?m)^.*Aggregated BenchmarkInfo.*$", b)[0] for b in blocks[:2]]
    if len(req_blocks) < 2:
        raise ValueError(f"Expected 2 BenchmarkInfo blocks in {log_path}, found {len(req_blocks)}")
    def _ms(pattern: str, blk: str) -> float:
        m = re.search(pattern, blk)
        if not m:
            raise ValueError(f"Pattern {pattern!r} not found in {log_path}")
        return float(m.group(1)) * (1000.0 if m.group(2) == "s" else 1.0)
    init_ms = _ms(r"Init Total:\s*([0-9.]+)\s*(ms|s)\b", req_blocks[0])
    d1_ms = _ms(r"Decode Turn 1: Processed \d+ tokens in ([0-9.]+)(ms|s) duration\.", req_blocks[0])
    m2 = re.search(r"Decode Turn 1: Processed (\d+) tokens in ([0-9.]+)(ms|s) duration\.", req_blocks[1])
    m_tps = re.search(r"Decode Speed:\s*([0-9.]+)\s*tokens/sec", req_blocks[1])
    if not m2 or not m_tps:
        raise ValueError(f"Decode Turn 1 / Speed not found in {log_path}")
    d2_ms = float(m2.group(2)) * (1000.0 if m2.group(3) == "s" else 1.0)
    return {
        "can_handle_input": can_vals[0],
        "init_ms": init_ms,
        "req1_extra_ms": d1_ms - d2_ms,
        "req2_step_ms": d2_ms / int(m2.group(1)),
        "req2_tps": float(m_tps.group(1)),
    }


def check_ch06_sampler() -> None:
    raw_dir = DATA / "android-e2b-ch6-sampler-backend-v0.20.0/raw"
    section("Ch 6.1 (Table 6-1): SM8750 GPU explicit --sampler_backend=gpu vs cpu (from raw logs)")
    for k in ("gpu_sampler", "cpu_sampler"):
        runs = [_parse_ch6_raw_log(raw_dir / f"{k}-r{i}.log") for i in (1, 2, 3)]
        can_all = [r["can_handle_input"] for r in runs]
        print(
            f"  {k:11s} (can_handle_input={can_all}): "
            f"init={statistics.median(r['init_ms'] for r in runs):.1f} ms  "
            f"req1_extra={statistics.median(r['req1_extra_ms'] for r in runs):+.2f} ms  "
            f"req2_step={statistics.median(r['req2_step_ms'] for r in runs):.2f} ms/tok  "
            f"req2_tps={statistics.median(r['req2_tps'] for r in runs):.2f} tok/s"
        )


def check_ch10_moe() -> None:
    section("Ch 10: MoE v0.20.0 verification (layer / export / gpu / scale / 26B-A4B)")
    layer_p = require_file(DATA / "moe-layer-v0.20.0-recheck/report.json")
    r = json.loads(layer_p.read_text())
    statuses = {}
    for c in r["cases"]:
        statuses[c["status"]] = statuses.get(c["status"], 0) + 1
    print(f"  02a moe-layer (26 cases): {statuses}")
    exp_p = require_file(DATA / "moe-export-v0.20.0-recheck/report.json")
    r = json.loads(exp_p.read_text())
    for c in r["cases"]:
        if c["name"] in ("fp32-t2", "fp32-t2-diagnostic-tanh", "int8-t2", "int8-t2-diagnostic-tanh"):
            print(f"  02a moe-export {c['name']:24s}: cpu_vs_torch={c['cpu_vs_torch']['matches']} max_abs={c['cpu_vs_torch']['max_abs_error']:.2e}")
    gpu_p = require_file(DATA / "moe-gpu-v0.20.0-recheck/report.json")
    r = json.loads(gpu_p.read_text())
    print(f"  02a moe-gpu (13 cases): counts={r['counts']}")
    scale_p = require_file(DATA / "moe-scale-v0.20.0-recheck/report.json")
    r = json.loads(scale_p.read_text())
    by = {}
    for c in r["cases"]:
        by.setdefault((c["fixture"], c["backend"]), []).append(c["median_ms"])
    for fx in ("e8-k2-t16-d512-concentrated", "e8-k2-t16-d512-distributed"):
        for bk in ("cpu", "webgpu"):
            vals = by[(fx, bk)]
            print(f"  02b Table 10-4 {fx:28s} {bk:6s}: median={statistics.median(vals):.3f} ms (runs={[round(x,3) for x in vals]})")
    m26 = json.loads(require_file(DATA / "moe-26b-v0.20.0/summary.json").read_text())
    s128 = m26["cases"]["short_ctx128_out32"]
    for idx in range(3):
        vals = [p["data"]["requests"][idx]["decode_tps"] for p in s128]
        toks = [p["data"]["requests"][idx]["decode_tokens"] for p in s128]
        print(f"  04  short_ctx128_out32 req{idx+1}: tokens={toks} median={statistics.median(vals):.2f} max={max(vals):.2f} tok/s")
    mem_runs = [require_file(DATA / f"moe-memory-v0.20.0-recheck/run{i}/report.json") for i in (1, 2, 3)]
    print(f"  02c moe-memory runs found: {len(mem_runs)}")
    stages: dict[str, list[dict]] = {}
    deltas: list[int] = []
    for rp in mem_runs:
        r = json.loads(rp.read_text())
        ms = {x["stage"]: x for x in r.get("worker_result", {}).get("memory_stages", [])}
        for sname in ("engine_created", "short_generation_finished", "long_generation_finished"):
            if sname in ms:
                stages.setdefault(sname, []).append(ms[sname])
        if "short_generation_finished" in ms and "long_generation_finished" in ms:
            deltas.append(ms["long_generation_finished"]["pageins"] - ms["short_generation_finished"]["pageins"])
    for sname in ("engine_created", "short_generation_finished", "long_generation_finished"):
        plist = stages.get(sname, [])
        if plist:
            rss = [p["resident_size"] / (1024**3) for p in plist]
            fp = [p["phys_footprint"] / (1024**3) for p in plist]
            pg = [p["pageins"] for p in plist]
            print(f"      stage={sname:26s}: RSS={statistics.median(rss):.3f} GiB  footprint={statistics.median(fp):.3f} GiB  pageins={int(statistics.median(pg))}")
    if deltas:
        print(f"      long-short pageins delta        : {deltas} (median={int(statistics.median(deltas))})")


def check_ch14_npu() -> None:
    section("Ch 14.3.2: SM8750 NPU multimodal encoder times (req 2, 3-proc medians)")
    raw_dir = DATA / "android-e2b-ch13-npu-v0.20.0/raw"
    groups: dict[str, list[dict[str, float]]] = {}
    for p in sorted(raw_dir.glob("r[123]-*.stderr.txt")):
        case = re.sub(r"^r[123]-", "", p.name).replace(".stderr.txt", "")
        txt = p.read_text(errors="replace")
        blocks = re.split(r"(?m)^.*?(?<!Aggregated )BenchmarkInfo:\s*$", txt)[1:]
        blk = re.split(r"(?m)^.*Aggregated BenchmarkInfo.*$", blocks[1])[0] if len(blocks) > 1 else ""
        marks = {k: float(v) * (1000.0 if u == "s" else 1.0)
                 for k, v, u in re.findall(r"- (\w+_executor): ([0-9.]+)(ms|s)\b", blk)}
        groups.setdefault(case, []).append(marks)
    for case, lst in sorted(groups.items()):
        keys = sorted(set().union(*[x.keys() for x in lst]))
        if keys:
            med = {k: round(statistics.median([x[k] for x in lst if k in x]), 2) for k in keys}
            print(f"  {case:10s}: {med}")


def check_ch15_rag() -> None:
    p = require_file(DATA / "mac-emb2-ch15-v0.20.0/rag_recall_anonymized.json")
    section("Ch 15.4.2 (Table 15-5): Anonymized RAG recall recomputation")
    d = json.loads(p.read_text())
    by: dict[tuple[str, int], list[dict]] = {}
    for r in d["records"]:
        by.setdefault((r["mode"], int(r["dim"])), []).append(r)
    for mode in ("with_prefix", "no_prefix"):
        for dim in (768, 512, 256, 128):
            recs = by[(mode, dim)]
            n = len(recs)
            r1 = sum(1 for r in recs if r["gold_rank"] == 1)
            r3 = sum(1 for r in recs if r["gold_rank"] <= 3)
            mg = statistics.mean(r["margin"] for r in recs)
            print(f"  {mode:11s} dim={dim:3d}: R@1={r1}/{n} ({r1/n*100:5.1f}%)  R@3={r3}/{n} ({r3/n*100:5.1f}%)  avg_margin={mg:.4f}")


def main() -> int:
    check_ch01_02_05()
    check_ch03_client_ttft()
    check_ch06_sampler()
    check_ch10_moe()
    check_ch14_npu()
    check_ch15_rag()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
