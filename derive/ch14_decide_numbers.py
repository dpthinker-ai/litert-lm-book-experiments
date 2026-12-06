# -*- coding: utf-8 -*-
"""Print every number chapter 14 (decision tasks) quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch14_decide_numbers.py
Sources (2026-09-29): mac-e2b-scoring-e1-v0.17.0 (scoring_e1.py), mac-e2b-decide-e1b-v0.17.0 (decide_e1b.py),
mac-e2b-decide-v0.17.0 (decide_mac.py: e2, e3, e4), android-e2b-decide-v0.17.0 (android_decide.py: e2, e3, demo).
E4 probabilities are the first-token frequencies inside the candidate set (N samples each); calibration uses the
top candidate's frequency as the confidence, ten equal-width bins, and a temperature fitted by grid search on one
half of the questions (odd or even notification ids) and evaluated on the other half.
"""
import json
import math
import re
import statistics
import sys

import sources

sys.path.insert(0, str(sources.REPO / "experiments"))
import decide_common as dc  # noqa: E402

D29 = sources.DATA.parent / "2026-09-29"


def load(path):
    p = D29 / path
    return json.loads(p.read_text()) if p.exists() else None


def parse_json_answer(text):
    t = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        return None
    return {k: str(obj.get(k)) for k in dc.KINDS} if isinstance(obj, dict) else None


def answers_of(method, answers):
    return parse_json_answer(answers["json"]) if method.startswith("json") else {k: answers.get(k) for k in dc.KINDS}


def correct(item_id, got):
    it = dc.item(item_id)
    return {k: (got is not None and got.get(k) == str(it[k])) for k in dc.KINDS}


print("== E1 scoring versus sampling (Mac CPU)")
e1 = load("mac-e2b-scoring-e1-v0.17.0/scoring.json")
if e1:
    n = e1["sample"]["samples"]
    counts = dict(e1["sample"]["counts"])
    for c in e1["candidates"][:5]:
        print(f"  {c}: sampled {counts.get(c, 0) / n:.3f}  scoring CPU {e1['raw_cpu'][c]['p']:.3f}  GPU {e1['raw_gpu'][c]['p']:.3f}")

print("== E1b one-step decisions (Mac CPU)")
e1b = load("mac-e2b-decide-e1b-v0.17.0/e1b.json")
if e1b:
    for it in e1b["items"]:
        print(f"  n{it['notification']} {it['kind']:6s} free {it['free']!r:6s} decide {it['decide']} "
              f"sampled {it['sampled']['conditional']} constrained {it['constrained']['counts']}")
    if "clone" in e1b:
        rows = e1b["clone"]["rows"]
        print(f"  clone answers equal to a fresh conversation: {sum(r['same'] for r in rows)}/{len(rows)}; "
              f"token counts equal: {sum(r['clone_tokens'] == r['fresh_tokens'] for r in rows)}/{len(rows)}")

mac = load("mac-e2b-decide-v0.17.0/manifest.json")
phone = load("android-e2b-decide-v0.17.0/manifest.json")

print("== E2 per notification, three answers (median seconds; answers correct / total)")
if mac:
    for backend in ("cpu", "gpu"):
        runs = [r for r in mac["runs"] if r["part"] == "e2" and r["backend"] == backend and not r["warmup"] and not r["errors"]]
        for method in ("json_free", "json_constrained", "steps_free", "steps_shared", "steps_multiturn"):
            rows = [x for r in runs for x in r["rows"] if x["method"] == method]
            if not rows:
                continue
            ok = [correct(x["id"], answers_of(method, x["answers"])) for x in rows]
            parsed = sum(answers_of(method, x["answers"]) is not None for x in rows)
            print(f"  Mac {backend} {method:16s} n {len(rows):3d} median {statistics.median(x['seconds'] for x in rows):.3f} s  "
                  f"parsed {parsed}/{len(rows)}  alert {sum(o['alert'] for o in ok)} category {sum(o['category'] for o in ok)} "
                  f"urgency {sum(o['urgency'] for o in ok)}")
if phone:
    for backend in ("cpu", "gpu", "npu"):
        runs = [r for r in phone["runs"] if r["part"] == "e2" and r["backend"] == backend and not r["warmup"] and not r["errors"]]
        for method in ("json_free", "json_constrained", "steps_free", "steps_shared", "steps_multiturn"):
            ms = [v for r in runs for k, v in r["sections"].items() if k.startswith("e2|") and k.endswith("|" + method)]
            if ms:
                print(f"  phone {backend} {method:16s} n {len(ms):3d} median {statistics.median(ms) / 1000:.3f} s")

print("== E3 digest of K notifications, q questions (median seconds)")
if mac:
    for backend in ("cpu", "gpu"):
        runs = [r for r in mac["runs"] if r["part"] == "e3" and r["backend"] == backend and not r["warmup"] and not r["errors"]]
        for k in dc.E3_SIZES:
            for q in dc.E3_QUESTIONS:
                row = {}
                for method in ("separate", "shared"):
                    xs = [x["seconds"] for r in runs for x in r["rows"] if x["k"] == k and x["q"] == q and x["method"] == method]
                    row[method] = statistics.median(xs) if xs else None
                if row["separate"] and row["shared"]:
                    print(f"  Mac {backend} K {k:2d} q {q:2d}: separate {row['separate']:.3f} s shared {row['shared']:.3f} s "
                          f"ratio {row['separate'] / row['shared']:.2f}")
if phone:
    for backend in ("cpu", "gpu", "npu"):
        runs = [r for r in phone["runs"] if r["part"] == "e3" and r["backend"] == backend and not r["warmup"] and not r["errors"]]
        for k in dc.E3_SIZES:
            for q in dc.E3_QUESTIONS:
                row = {}
                for method in ("separate", "shared"):
                    xs = [r["sections"].get(f"e3|{k}|{q}|{method}") for r in runs]
                    xs = [x for x in xs if x is not None]
                    row[method] = statistics.median(xs) / 1000 if xs else None
                text = "  ".join(f"{m} {v:.3f} s" for m, v in row.items() if v is not None)
                ratio = f" ratio {row['separate'] / row['shared']:.2f}" if row.get("separate") and row.get("shared") else ""
                if text:
                    print(f"  phone {backend} K {k:2d} q {q:2d}: {text}{ratio}")

print("== E4 accuracy and calibration (Mac CPU, all 105 questions)")
if mac and mac.get("e4"):
    rows = mac["e4"]
    for kind in dc.KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        acc = sum(r["decision"] == r["label"] for r in rs)
        free_ok = sum(r["free"] in dc.QUESTIONS[kind]["labels"] for r in rs)
        line = f"  {kind:8s} n {len(rs)} decision correct {acc} ({acc / len(rs):.2f}); free first token is a label {free_ok}"
        if kind == "urgency":
            near = sum(abs(int(r["decision"]) - int(r["label"])) <= 1 for r in rs if r["decision"].isdigit())
            line += f"; within one grade {near}"
        print(line)
        confusion = {}
        for r in rs:
            confusion[(r["label"], r["decision"])] = confusion.get((r["label"], r["decision"]), 0) + 1
        print("    label -> decision:", dict(sorted(confusion.items())))

    def probs(r):
        labels = dc.QUESTIONS[r["kind"]]["labels"]
        c = dict(r["counts"])
        inside = sum(c.get(l, 0) for l in labels)
        return labels, [c.get(l, 0) for l in labels], inside

    inside_all = [probs(r)[2] / r["samples"] for r in rows]
    print(f"  samples inside the candidate set: median {statistics.median(inside_all):.3f}, min {min(inside_all):.3f}")

    def calib(rs, temperature=1.0):
        pts = []
        for r in rs:
            labels, cs, inside = probs(r)
            if inside == 0:
                continue
            k = len(labels)
            z = [math.log((c + 0.5) / (inside + 0.5 * k)) / temperature for c in cs]
            m = max(z)
            e = [math.exp(v - m) for v in z]
            p = [v / sum(e) for v in e]
            top = max(range(k), key=lambda i: p[i])
            pts.append((p[top], labels[top] == r["label"], p[labels.index(r["label"])]))
        return pts

    def ece(pts, bins=10):
        total = 0.0
        table = []
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            sel = [x for x in pts if (lo <= x[0] < hi) or (b == bins - 1 and x[0] == 1.0)]
            if sel:
                conf = sum(x[0] for x in sel) / len(sel)
                acc = sum(x[1] for x in sel) / len(sel)
                total += len(sel) / len(pts) * abs(acc - conf)
                table.append((f"{lo:.1f}-{hi:.1f}", len(sel), round(conf, 3), round(acc, 3)))
        return total, table

    def nll(pts):
        return -sum(math.log(max(x[2], 1e-9)) for x in pts) / len(pts)

    for name, sel in (("alert+category", ("alert", "category")), ("urgency", ("urgency",)), ("all", dc.KINDS)):
        rs = [r for r in rows if r["kind"] in sel]
        e, table = ece(calib(rs))
        print(f"  {name}: ECE {e:.3f}; bins (range, n, confidence, accuracy): {table}")
        halves = ([r for r in rs if r["id"] % 2 == 1], [r for r in rs if r["id"] % 2 == 0])
        for fit, test in ((0, 1), (1, 0)):
            grid = [0.5 + 0.1 * i for i in range(46)]
            best = min(grid, key=lambda t: nll(calib(halves[fit], t)))
            before, _ = ece(calib(halves[test]))
            after, _ = ece(calib(halves[test], best))
            print(f"    fit on {'odd' if fit == 0 else 'even'} ids: T {best:.1f}; ECE on the other half {before:.3f} -> {after:.3f}")

print("== Numbers quoted in chapter 14 (E2B side)")
if mac:
    for backend in ("cpu", "gpu"):
        runs = [r for r in mac["runs"] if r["part"] == "e2" and r["backend"] == backend and not r["warmup"] and not r["errors"]]
        xs = [x["seconds"] for r in runs for x in r["rows"] if x["method"] == "steps_free"]
        print(f"  Mac {backend}: one question (steps_free median / 3) {statistics.median(xs) / 3 * 1000:.0f} ms")
if phone:
    for backend in ("cpu", "gpu", "npu"):
        runs = [r for r in phone["runs"] if r["part"] == "e2" and r["backend"] == backend and not r["warmup"] and not r["errors"]]
        ms = [v for r in runs for k, v in r["sections"].items() if k.startswith("e2|") and k.endswith("|steps_free")]
        print(f"  phone {backend}: one question (steps_free median / 3) {statistics.median(ms) / 3:.0f} ms")
    runs = [r for r in phone["runs"] if r["part"] == "e3" and r["backend"] == "gpu" and not r["warmup"] and not r["errors"]]
    med = lambda key: statistics.median(r["sections"][key] for r in runs if key in r["sections"]) / 1000  # noqa: E731
    extra = (med("e3|35|12|shared") - med("e3|35|1|shared")) / 11
    print(f"  phone gpu K 35: each question after the first, shared {extra:.2f} s; separate per question "
          f"{med('e3|35|12|separate') / 12:.3f} s; shared / separate at q 12 {med('e3|35|12|shared') / med('e3|35|12|separate'):.1f}")
