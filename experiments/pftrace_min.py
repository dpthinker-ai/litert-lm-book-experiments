#!/usr/bin/env python3
"""Minimal reader for the perfetto trace fields that chapter 7 uses, without the perfetto tools.

Decodes the protobuf wire format directly. Reads:
- TracePacket.clock_snapshot (field 6): Clock (field 1) with clock_id (1) and timestamp (2); the
  builtin ids used here are REALTIME = 1 and BOOTTIME = 6. Ftrace timestamps are in BOOTTIME.
- TracePacket.ftrace_events (field 1): FtraceEventBundle.event (field 2), FtraceEvent.timestamp (1).
  The event payload is the one remaining length-delimited field. Known payloads:
  332 gpu_frequency (gpu_id 1, state 2 in kHz) and 341 thermal_temperature (id 1, temp 2 in m°C,
  temp_prev 3, thermal_zone 4). Other payloads are kept as (field number, subfields).
The field numbers were read from a trace recorded by perfetto v49 on the SM8750 phone
(experiments/data/2026-09-29/android-e2b-ch7-gpufreq-v0.17.0), where the payload contents identify them.
"""
import sys


def _varint(b, i):
    shift = result = 0
    while True:
        c = b[i]
        i += 1
        result |= (c & 0x7F) << shift
        if not c & 0x80:
            return result, i
        shift += 7


def fields(b):
    """Yield (field number, wire type, value) for one protobuf message."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(b, i)
        elif wire == 1:
            value, i = b[i:i + 8], i + 8
        elif wire == 2:
            length, i = _varint(b, i)
            value, i = b[i:i + length], i + length
        elif wire == 5:
            value, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"wire type {wire} at byte {i}")
        yield number, wire, value


def _message(b):
    out = {}
    for number, wire, value in fields(b):
        if wire == 2:
            try:
                value = value.decode("utf-8")
            except UnicodeDecodeError:
                pass
        out.setdefault(number, value)
    return out


def read(path):
    """Return {'clock': (boottime_ns, realtime_ns) or None, 'gpu_freq': [(boot_ns, khz)],
    'temps': [(boot_ns, zone, milli_c)], 'other': [(boot_ns, field, subfields)]}."""
    data = open(path, "rb").read()
    result = {"clock": None, "gpu_freq": [], "temps": [], "other": []}
    for number, _, packet in fields(data):
        if number != 1:
            continue
        for pf, _, pv in fields(packet):
            if pf == 6 and result["clock"] is None:
                clocks = {}
                for cf, _, cv in fields(pv):
                    if cf == 1:
                        c = _message(cv)
                        clocks[c.get(1)] = c.get(2)
                if 6 in clocks and 1 in clocks:
                    result["clock"] = (clocks[6], clocks[1])
            elif pf == 1:
                for bf, _, bv in fields(pv):
                    if bf != 2:
                        continue
                    ts, payload = None, None
                    for ef, ew, ev in fields(bv):
                        if ef == 1:
                            ts = ev
                        elif ew == 2:
                            payload = (ef, ev)
                    if ts is None or payload is None:
                        continue
                    ef, ev = payload
                    sub = _message(ev)
                    if ef == 332:
                        result["gpu_freq"].append((ts, sub.get(2, 0)))
                    elif ef == 341:
                        result["temps"].append((ts, sub.get(4), sub.get(2)))
                    else:
                        result["other"].append((ts, ef, sub))
    for key in ("gpu_freq", "temps", "other"):
        result[key].sort(key=lambda x: x[0])
    return result


def to_wall(trace, boot_ns):
    """Boot-time nanoseconds to wall-clock seconds, from the first clock snapshot."""
    boot0, real0 = trace["clock"]
    return (real0 + boot_ns - boot0) / 1e9


def freq_in(trace, start, end):
    """Time-weighted mean, minimum and maximum GPU frequency (MHz) over [start, end] in wall-clock
    seconds, from the step function of gpu_frequency events. None if no event precedes the window end."""
    steps = [(to_wall(trace, t), khz / 1000) for t, khz in trace["gpu_freq"]]
    before = [f for t, f in steps if t <= start]
    current = before[-1] if before else None
    t, area, seen = start, 0.0, [] if current is None else [current]
    covered = 0.0
    for ts, f in steps:
        if ts <= start:
            continue
        if ts >= end:
            break
        if current is not None:
            area += current * (ts - t)
            covered += ts - t
        t, current = ts, f
        seen.append(f)
    if current is not None:
        area += current * (end - t)
        covered += end - t
    if not seen or covered <= 0:
        return None
    return {"mean_mhz": area / covered, "min_mhz": min(seen), "max_mhz": max(seen), "covered_s": covered}


if __name__ == "__main__":
    trace = read(sys.argv[1])
    print("clock", trace["clock"], "gpu_freq events", len(trace["gpu_freq"]), "temps", len(trace["temps"]),
          "other", sorted({o[1] for o in trace["other"]}))
    for t, khz in trace["gpu_freq"][:20]:
        print(f"  {to_wall(trace, t):.3f} {khz / 1000:.0f} MHz")
