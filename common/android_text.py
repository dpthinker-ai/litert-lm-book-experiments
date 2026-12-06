#!/usr/bin/env python3
"""The response text printed by litert_lm_advanced_main on the phone.

Over `adb shell` without a terminal the program prints its answer as plain text on stdout, without colour codes,
mixed with log lines such as "INFO: Loaded OpenCL library with dlopen.". With --num_iterations=N the N answers are
printed back to back. response_texts() drops the log lines and colour codes and, for two iterations, splits the
text where it repeats; when the two answers differ it returns the whole text as one item.
"""
import re

LOG_LINE = re.compile(r"^(INFO|WARNING|VERBOSE|ERROR|[IWEF]\d{4}) ?[:\[ ]")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain_text(stdout):
    lines = [line for line in stdout.split("\n") if not LOG_LINE.match(line)]
    return ANSI.sub("", "\n".join(lines))


def response_texts(stdout, iterations=2):
    text = plain_text(stdout)
    if iterations == 2:
        n = len(text)
        for cut in range(n // 2 - 3, n // 2 + 4):
            if 0 < cut < n and text[:cut].strip() == text[cut:].strip():
                return [text[:cut].strip(), text[cut:].strip()]
    return [text.strip()]
