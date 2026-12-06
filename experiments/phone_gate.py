#!/usr/bin/env python3
"""Stricter start gate for SM8750 phone measurements (chapter 3 follow-up, 2026-09-28).

android_bench.cool_down waits for thermal status 0 and a battery temperature of at most 36 C.
The chapter 3 probes showed that this is not enough: at a battery temperature of about 35-36 C
the system already lowers the frequency cap of CPU cores 6-7 from 1958.4 MHz to 1017.6 MHz while
the thermal status still reads 0, and GPU decode slows down at the same time. This gate also
requires the CPU frequency caps that the phone shows when cool (policy0 2400 MHz for cores 0-5,
policy6 1958.4 MHz for cores 6-7) and a lower battery limit. The GPU clock is not readable on this
user build, so the CPU caps and temperatures stand in for it.
"""

import time

import android_bench as ab

CAP_FILES = {
    "policy0_max": "/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq",
    "policy6_max": "/sys/devices/system/cpu/cpufreq/policy6/scaling_max_freq",
}
COOL_CAPS = {"policy0_max": 2400000, "policy6_max": 1958400}


def cpu_caps(serial):
    out = ab.shell(serial, "cat " + " ".join(CAP_FILES.values())).stdout.split()
    try:
        return {k: int(v) for k, v in zip(CAP_FILES, out)}
    except ValueError:
        return {k: None for k in CAP_FILES}


def screen_state(serial):
    out = ab.shell(serial, "dumpsys power | grep -m1 mWakefulness=").stdout.strip()
    return out.split("=", 1)[-1] if "=" in out else None


def cool_down_strict(serial, cool_c=33.0, max_wait_s=1800, min_rest_s=30):
    """Rest min_rest_s, then wait for thermal status 0, battery <= cool_c and the cool CPU caps."""
    start = time.monotonic()
    time.sleep(min_rest_s)

    def read():
        state = ab.device_state(serial)
        state["cpu_caps"] = cpu_caps(serial)
        return state

    def ready(s):
        return (s["thermal_status"] == "0" and s["battery_temp_c"] is not None
                and s["battery_temp_c"] <= cool_c and s["cpu_caps"] == COOL_CAPS)

    state = read()
    while not ready(state) and time.monotonic() - start < max_wait_s:
        time.sleep(15)
        state = read()
    state["waited_s"] = round(time.monotonic() - start, 1)
    state["gate_met"] = ready(state)
    state["screen"] = screen_state(serial)
    state["gate"] = {"cool_c": cool_c, "cpu_caps": COOL_CAPS, "thermal_status": "0"}
    return state
