# -*- coding: utf-8 -*-
"""Print every Laya number chapter 14 (decision models) quotes, recomputed from the recorded data.

Run from anywhere: python3 experiments/derive/ch14_laya_numbers.py
Sources (2026-09-29): mac-laya-ml-v0.17.0 (laya_mac.py), android-laya-ml-v0.17.0 (android_laya.py),
laya-graph-inventory.json (laya_inspect.cc on the three graphs). Accuracy and calibration use the Mac CPU at window
256, first repeat; the other configurations are compared with it. Calibration: the confidence is the probability of
the top option, ten equal-width bins; `shipped` applies laya_ml_calibration.json; `fitted` is one temperature per
question kind, chosen by grid search on the negative log-likelihood of one half of the notifications (odd or even
ids) and evaluated on the other half.
"""
import json
import math
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
import laya_common as lc  # noqa: E402

D29 = REPO / "experiments/data/2026-09-29"
MAC = D29 / "mac-laya-ml-v0.17.0"
PHONE = D29 / "android-laya-ml-v0.17.0"


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def runs(root):
    m = json.loads((root / "manifest.json").read_text())
    out = []
    for r in m["runs"]:
        p = root / f"{r['name']}.jsonl"
        if p.exists() and r.get("returncode", 0) == 0 and not r.get("warmup") and not r.get("errors"):
            out.append((r, events(p)))
    return m, out


def questions(evs):
    return [e for e in evs if e.get("event") == "question"]


def by_qid(evs):
    return {e["qid"]: e for e in questions(evs)}


def mib(x):
    return x / 2**20


print("== Graph inventory (laya_inspect.cc)")
inv = D29 / "laya-graph-inventory.json"
if inv.exists():
    for g in json.loads(inv.read_text()):
        macs = g["fc_macs"] + g["bmm_macs"]
        print(f"  {Path(g['file']).name}: ops {g['ops']}, FC {g['fully_connected']} ({g['fc_macs'] / 1e9:.2f} G MAC), "
              f"BMM {g['batch_matmul']} ({g['bmm_macs'] / 1e9:.2f} G MAC), total {2 * macs / 1e9:.1f} GFLOP, "
              f"constants {json.dumps(g['const_bytes_by_element_type'])}")

index = {w: {x["qid"]: x for x in json.loads((MAC / f"index-s{w}.json").read_text())} for w in (256, 512)}
toks = [x["tokens"] for q, x in index[256].items() if q != "card"]
print(f"== Question lengths: {len(toks)} questions, tokens min {min(toks)} median {statistics.median(toks)} "
      f"max {max(toks)}; share of window 256 that is padding: median {1 - statistics.median(toks) / 256:.3f}")
for variant in lc.VARIANTS:
    ts = [x["tokens"] for x in index[256].values() if x.get("variant") == variant]
    print(f"  {variant}: median {statistics.median(ts)} tokens")


def latency_table(label, root):
    if not (root / "manifest.json").exists():
        print(f"  ({label}: no data)")
        return None
    m, rs = runs(root)
    groups = {}
    for r, evs in rs:
        groups.setdefault((r["backend"], r["window"], r["threads"]), []).append((r, evs))
    for key, items in sorted(groups.items()):
        qs = [e for _, evs in items for e in questions(evs) if e["qid"] != "card"]
        loaded = [e for _, evs in items for e in evs if e["event"] == "loaded"]
        end = [e for _, evs in items for e in evs if e["event"] == "end"]
        warm = [e for _, evs in items for e in evs if e["event"] == "warmup"]
        med = lambda k: statistics.median(e[k] for e in qs)  # noqa: E731
        print(f"  {label} {key[0]} N={key[1]} t={key[2]}: processes {len(items)}, questions {len(qs)}; "
              f"median total {med('total_ms'):.2f} ms (gather {med('gather_ms'):.3f}, write {med('write_ms'):.3f}, "
              f"main {med('main_ms'):.2f}, read {med('read_ms'):.2f}, act {med('act_ms'):.3f}); "
              f"p90 {statistics.quantiles([e['total_ms'] for e in qs], n=10)[-1]:.2f} ms; "
              f"first call {statistics.median(e['total_ms'] for e in warm):.1f} ms; "
              f"compile main {statistics.median(e['main_compile_ms'] for e in loaded):.0f} ms act "
              f"{statistics.median(e['act_compile_ms'] for e in loaded):.0f} ms; "
              f"fully accelerated {all(e['main_fully_accelerated'] for e in loaded)}")
        for k in sorted(loaded[0]["memory"]):
            print(f"      memory {k}: after load {mib(statistics.median(e['memory'][k] for e in loaded)):.1f} MiB, "
                  f"end {mib(statistics.median(e['memory'][k] for e in end)):.1f} MiB")
    return groups


print("== Latency per question (Mac)")
mac_groups = latency_table("Mac", MAC)
print("== Latency per question (phone)")
phone_groups = latency_table("phone", PHONE)

base = by_qid(next(evs for r, evs in runs(MAC)[1] if r["backend"] == "cpu" and r["window"] == 256
                   and r["threads"] == 4 and r["repeat"] == 0))

print("== Card example (README: refund 0.9954, confidence 0.958, act 1.0, 37 tokens)")
cal = lc.load_calibration()
for root, groups in ((MAC, mac_groups), (PHONE, phone_groups)):
    if not groups:
        continue
    for key, items in sorted(groups.items()):
        card = [e for _, evs in items for e in questions(evs) if e["qid"] == "card"][0]
        d = lc.decode(card["raw"], card["act"], "choice", cal)
        print(f"  {root.name} {key}: raw {card['raw']}, refund {d['p'][0]:.4f}, confidence {d['confidence']:.3f}, "
              f"act {d['act_probability']:.4f}, tokens {card['tokens']}")

def extra_runs():
    """The phone's single run over every variant (manifest key `all`)."""
    if not (PHONE / "manifest.json").exists():
        return []
    m = json.loads((PHONE / "manifest.json").read_text())
    r = m.get("all")
    p = PHONE / f"{r['name']}.jsonl" if r else None
    return [(r, events(p))] if p and p.exists() and r["returncode"] == 0 else []


print("== Agreement with Mac CPU N=256 t=4 r0 (max |raw logit difference|, argmax agreement)")
for root, groups in ((MAC, mac_groups), (PHONE, phone_groups), (PHONE, {("all",): extra_runs()})):
    if not groups:
        continue
    for key, items in sorted(groups.items()):
        for r, evs in items:
            other = by_qid(evs)
            diffs, same = [], 0
            for qid, e in base.items():
                o = other.get(qid)
                if o is None:
                    continue
                diffs.append(max(abs(a - b) for a, b in zip(e["raw"], o["raw"])))
                same += max(range(len(e["raw"])), key=lambda i: e["raw"][i]) == max(range(len(o["raw"])),
                                                                                  key=lambda i: o["raw"][i])
            print(f"  {root.name} {r['name']}: max diff {max(diffs):.2e}, argmax same {same}/{len(diffs)}")


def answers(evs_by_qid, variant, temperature_by_kind=None, shipped=False):
    rows = []
    schema = lc.VARIANTS[variant][0]
    for qid, x in index[256].items():
        if x.get("variant") != variant:
            continue
        e = evs_by_qid[qid]
        qtype = lc.SCHEMAS[schema][x["kind"]]["type"]
        if shipped:
            t = lc.temperature(cal, qtype, len(e["raw"]))[0]
        else:
            t = (temperature_by_kind or {}).get(x["kind"], 1.0)
        p = lc.softmax([v / t for v in e["raw"]])
        got = lc.label_of(x["kind"], schema, {"p": p})
        labels = lc.display_labels(schema, x["kind"])
        rows.append({"id": x["id"], "kind": x["kind"], "label": x["label"], "got": got, "p": p,
                     "p_label": p[labels.index(x["label"])], "act": lc.softmax(e["act"])[0]})
    return rows


def ece(rows, bins=10):
    total, table = 0.0, []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [r for r in rows if lo <= max(r["p"]) < hi or (b == bins - 1 and max(r["p"]) >= 1.0)]
        if sel:
            conf = sum(max(r["p"]) for r in sel) / len(sel)
            acc = sum(r["got"] == r["label"] for r in sel) / len(sel)
            total += len(sel) / len(rows) * abs(acc - conf)
            table.append((f"{lo:.1f}", len(sel), round(conf, 3), round(acc, 3)))
    return total, table


def nll(rows):
    return -sum(math.log(max(r["p_label"], 1e-12)) for r in rows) / len(rows)


print("== Accuracy and calibration (Mac CPU N=256 r0)")
for schema in lc.VARIANTS:
    rows = answers(base, schema)
    print(f"  [{schema}]")
    for kind in lc.KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        acc = sum(r["got"] == r["label"] for r in rs)
        conf = {}
        for r in rs:
            conf[(r["label"], r["got"])] = conf.get((r["label"], r["got"]), 0) + 1
        extra = ""
        if kind == "urgency":
            extra = f"; within one grade {sum(abs(int(r['got']) - int(r['label'])) <= 1 for r in rs)}"
        print(f"    {kind:8s} correct {acc}/{len(rs)} ({acc / len(rs):.2f}){extra}; act>0.5 in "
              f"{sum(r['act'] > 0.5 for r in rs)}/{len(rs)}")
        print(f"      label -> answer: {dict(sorted(conf.items()))}")
    for name, rs in (("T=1", rows), ("shipped", answers(base, schema, shipped=True))):
        e, table = ece(rs)
        print(f"    ECE {name}: {e:.3f}; NLL {nll(rs):.3f}; bins (from, n, confidence, accuracy) {table}")
    for fit, test in ((1, 0), (0, 1)):
        fit_ids = {r["id"] for r in rows if r["id"] % 2 == fit}
        temps = {}
        for kind in lc.KINDS:
            grid = [round(10 ** (i / 40), 4) for i in range(-40, 81)]  # 0.1 to 100, log-spaced
            temps[kind] = min(grid, key=lambda t: nll([r for r in answers(base, schema, {kind: t})
                                                       if r["kind"] == kind and r["id"] in fit_ids]))
        test_rows = lambda rs: [r for r in rs if r["id"] % 2 == test]  # noqa: E731
        before = ece(test_rows(rows))[0]
        after = ece(test_rows(answers(base, schema, temps)))[0]
        shipped = ece(test_rows(answers(base, schema, shipped=True)))[0]
        print(f"    fit on {'odd' if fit else 'even'} ids: T {temps}; ECE on the other half: T=1 {before:.3f}, "
              f"shipped {shipped:.3f}, fitted {after:.3f}")

print("== Window 512 versus 256 (Mac CPU r0): answers that change")
s512 = [evs for r, evs in runs(MAC)[1] if r["backend"] == "cpu" and r["window"] == 512 and r["repeat"] == 0]
if s512:
    o = by_qid(s512[0])
    changed = [q for q, e in base.items() if q != "card" and
               max(range(len(e["raw"])), key=lambda i: e["raw"][i]) != max(range(len(o[q]["raw"])),
                                                                          key=lambda i: o[q]["raw"][i])]
    diffs = [max(abs(a - b) for a, b in zip(e["raw"], o[q]["raw"])) for q, e in base.items()]
    print(f"  changed {len(changed)}/{len(base)}: {changed[:10]}; max raw difference {max(diffs):.2e}")

print("== Window 512 versus 256 on every device and backend (first measured process), and CPU versus GPU")
for root, rep in ((MAC, 0), (PHONE, 1)):
    if not (root / "manifest.json").exists():
        continue
    got = {(r["backend"], r["window"]): by_qid(evs) for r, evs in runs(root)[1] if r["repeat"] == rep and r["threads"] == 4}
    for backend in ("cpu", "gpu"):
        a, b = got.get((backend, 256)), got.get((backend, 512))
        if a and b:
            d = max(max(abs(x - y) for x, y in zip(a[q]["raw"], b[q]["raw"])) for q in a)
            print(f"  {root.name} {backend}: max |score difference| between windows {d:.2e}")
    a, b = got.get(("cpu", 256)), got.get(("gpu", 256))
    if a and b:
        d = max(max(abs(x - y) for x, y in zip(a[q]["raw"], b[q]["raw"])) for q in a)
        print(f"  {root.name}: CPU versus GPU at window 256 {d:.2e}")

print("== Estimate from table 2-4 (equivalent TFLOP/s of E2B prefill) versus measured, window 256")
EQUIVALENT = {("mac", "cpu"): 0.95, ("mac", "gpu"): 4.38, ("phone", "cpu"): 0.17, ("phone", "gpu"): 3.07}
if inv.exists():
    g = next(x for x in json.loads(inv.read_text()) if "s256" in x["file"])
    gflop = 2 * (g["fc_macs"] + g["bmm_macs"]) / 1e9
    for label, groups in (("mac", mac_groups), ("phone", phone_groups)):
        for backend in ("cpu", "gpu"):
            items = (groups or {}).get((backend, 256, 4))
            if not items:
                continue
            measured = statistics.median(e["total_ms"] for _, evs in items for e in questions(evs) if e["qid"] != "card")
            est = gflop / EQUIVALENT[(label, backend)]
            print(f"  {label} {backend}: estimate {est:.1f} ms, measured {measured:.1f} ms, measured / estimate {measured / est:.2f}, "
                  f"achieved {gflop / measured:.2f} TFLOP/s")

print("== Gate rows of the model package (laya_gate.py): builder parity and runner agreement")
gate_summary = D29 / "laya-gate-v0.17.0/summary.json"
if gate_summary.exists():
    g = json.loads(gate_summary.read_text())
    b = g["builder"]
    print(f"  builder: ids equal {b['ids_equal']}/{b['rows']}, markers equal {b['markers_equal']}/{b['rows']}; "
          f"languages {g['languages']}")
    for name, r in g["runs"].items():
        print(f"  {name}: max score diff {r['max_score_diff']:.4f}, max T=1 probability diff {r['max_prob_diff']:.4f}, "
              f"argmax same on choice and score rows {r['argmax_same']}/{r['argmax_rows']}, act diff {r['max_act_diff']}")
