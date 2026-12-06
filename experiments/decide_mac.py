#!/usr/bin/env python3
"""Decision chapter experiments E2-E4 on the Mac (ROADMAP appendix 5), LiteRT-LM v0.17.0 Python interface.

Gemma 4 E2B generic package, --max_num_tokens 4096, CPU 8 threads or GPU. Dataset and message formats:
decide_common.py. Parts:
  e2  per notification (20 of the 35, four per category), five ways to get the three answers, each timed with the
      wall clock around the Python calls (conversation creation and closing included):
        json_free         one message asking for a JSON object with the three keys, greedy, natural stop, <= 64 tokens
        json_constrained  the same message with an llguidance JSON schema (labels as enums), <= 64 tokens
        steps_free        three fresh conversations, one question each, greedy, 1 output token, no constraint
        steps_shared      one conversation holds the notification (1 output token, the reply is 好); each question
                          goes to a clone of it (C function litert_lm_conversation_clone), 1 output token, no constraint
        steps_multiturn   one conversation with the llguidance regex: the notification with the first question, then
                          the two other questions as follow-up turns, 1 output token each
      (Creating or cloning a conversation with llguidance costs about 1.3 s on the Mac CPU, while a constrained
      message in an existing conversation costs about the same as an unconstrained one; see the smoke test in
      ROADMAP appendix 5. Hence one constrained conversation, not one per question.)
  e3  a digest of the first K notifications (K = 12, 24, 35) and q alert questions (q = 1, 4, 12) about its first
      q items: `separate` sends digest + question in a fresh conversation per question; `shared` prefills the digest
      once (reply 好) and asks every question in a clone; 1 output token, no constraint; both timed end to end
  e4  all 105 questions on the CPU, not timed: the greedy answer with and without the regex, and the answer
      distribution estimated by sampling the first token N times (bare Session on the same rendered text,
      temperature 1.0, top-k 1000, prefill once, save a checkpoint, rewind before every sample)
e2 and e3 run 4 fresh processes per backend (the first is a warmup); inside a process one full pass over a small
case runs untimed before the measured pass (decision D11: report the steady state). The Mac must be on AC power.
  tmp/upgrade-v0.17.0-venv/bin/python experiments/decide_mac.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-decide-v0.17.0
OUT must not exist.
"""
import argparse
import collections
import ctypes
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import decide_common as dc

SAMPLER = dict(top_k=1000, top_p=1.0, temperature=1.0)
REPEATS = 4


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def power():
    return subprocess.run(["pmset", "-g", "batt"], text=True, capture_output=True).stdout


class Runner:
    def __init__(self, model, backend):
        import litert_lm
        from litert_lm import conversation as conv_mod
        from litert_lm import interfaces
        self.lm, self.conv_mod, self.interfaces = litert_lm, conv_mod, interfaces
        be = interfaces.CPU(thread_count=8) if backend == "cpu" else interfaces.GPU()
        self.engine = litert_lm.Engine(str(model), backend=be, max_num_tokens=4096)
        self.lib = self.engine._lib
        self.lib.litert_lm_conversation_clone.restype = ctypes.c_void_p
        self.lib.litert_lm_conversation_clone.argtypes = [ctypes.c_void_p]
        for name in ("litert_lm_session_save_checkpoint", "litert_lm_session_rewind_to_checkpoint"):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            getattr(self.lib, name).restype = ctypes.c_int

    def conversation(self, constrained):
        kw = {}
        if constrained:
            kw["constrained_decoding_config"] = self.lm.ConstrainedDecodingConfig(
                enable=True, provider=self.lm.LiteRtLmConstraintProviderType.LL_GUIDANCE)
        return self.engine.create_conversation(**kw)

    def send(self, conv, message, max_tokens, regex=None, schema=None):
        args = {"max_output_tokens": max_tokens}
        if regex is not None:
            args["response_format"] = self.interfaces.ResponseFormat.regex(regex)
        if schema is not None:
            args["response_format"] = self.interfaces.ResponseFormat.json(schema)
        reply = conv.send_message(message, **args)
        return "".join(c.get("text", "") for c in reply.get("content", []))

    def clone(self, conv):
        ptr = self.lib.litert_lm_conversation_clone(conv._ptr)
        if not ptr:
            raise RuntimeError("litert_lm_conversation_clone returned NULL")
        # The Python wrapper checks its own copy of the constraint config before it passes a response format on;
        # the clone inherits the C-side config, so the wrapper is given the parent's.
        return self.conv_mod.Conversation(self.lib, ptr, engine=self.engine,
                                          constrained_decoding_config=conv.constrained_decoding_config)

    # e2 methods: each returns the answers and the number of conversations it opened.
    def json_free(self, text):
        conv = self.conversation(False)
        try:
            return {"json": self.send(conv, dc.json_message(text), 64)}
        finally:
            conv.close()

    def json_constrained(self, text):
        conv = self.conversation(True)
        try:
            return {"json": self.send(conv, dc.json_message(text), 64, schema=dc.JSON_SCHEMA)}
        finally:
            conv.close()

    def steps(self, text, constrained):
        out = {}
        for kind in dc.KINDS:
            conv = self.conversation(constrained)
            try:
                out[kind] = self.send(conv, dc.question_message(text, kind), 1,
                                      regex=dc.regex(kind) if constrained else None)
            finally:
                conv.close()
        return out

    def steps_shared(self, text):
        base = self.conversation(False)
        out = {}
        try:
            out["ack"] = self.send(base, dc.state_message(text), 1)
            for kind in dc.KINDS:
                conv = self.clone(base)
                try:
                    out[kind] = self.send(conv, dc.followup_message(kind), 1)
                finally:
                    conv.close()
        finally:
            base.close()
        return out

    def steps_multiturn(self, text):
        conv = self.conversation(True)
        out = {}
        try:
            for n, kind in enumerate(dc.KINDS):
                message = dc.question_message(text, kind) if n == 0 else dc.followup_message(kind)
                out[kind] = self.send(conv, message, 1, regex=dc.regex(kind))
        finally:
            conv.close()
        return out

    def e3_separate(self, k, q):
        out = []
        for n in range(1, q + 1):
            conv = self.conversation(False)
            try:
                out.append(self.send(conv, dc.digest_separate_message(k, n), 1))
            finally:
                conv.close()
        return out

    def e3_shared(self, k, q):
        base = self.conversation(False)
        out = []
        try:
            self.send(base, dc.digest_message(k), 1)
            for n in range(1, q + 1):
                conv = self.clone(base)
                try:
                    out.append(self.send(conv, dc.digest_question(n), 1))
                finally:
                    conv.close()
        finally:
            base.close()
        return out


E2_METHODS = ("json_free", "json_constrained", "steps_free", "steps_shared", "steps_multiturn")


def timed(fn, *a):
    t0 = time.perf_counter()
    out = fn(*a)
    return round(time.perf_counter() - t0, 5), out


def e2_call(r, method, text):
    if method == "json_free":
        return r.json_free(text)
    if method == "json_constrained":
        return r.json_constrained(text)
    if method == "steps_free":
        return r.steps(text, False)
    if method == "steps_shared":
        return r.steps_shared(text)
    return r.steps_multiturn(text)


def worker(model, backend, part):
    r = Runner(model, backend)
    rows = []
    if part == "e2":
        for warm in (True, False):
            for iid in ([dc.E2_IDS[0]] if warm else dc.E2_IDS):
                text = dc.item(iid)["text"]
                for method in E2_METHODS:
                    s, out = timed(e2_call, r, method, text)
                    if not warm:
                        rows.append({"id": iid, "method": method, "seconds": s, "answers": out})
    else:
        for warm in (True, False):
            cases = [(12, 1)] if warm else [(k, q) for k in dc.E3_SIZES for q in dc.E3_QUESTIONS]
            for k, q in cases:
                for method in ("separate", "shared"):
                    fn = r.e3_separate if method == "separate" else r.e3_shared
                    s, out = timed(fn, k, q)
                    if not warm:
                        rows.append({"k": k, "q": q, "method": method, "seconds": s, "answers": out})
    print("RESULT " + json.dumps(rows, ensure_ascii=False), flush=True)


def e4(model, n):
    r = Runner(model, "cpu")
    rows = []
    for it in dc.ITEMS:
        for kind in dc.KINDS:
            message = dc.question_message(it["text"], kind)
            conv = r.conversation(True)
            try:
                decision = r.send(conv, message, 1, regex=dc.regex(kind))
            finally:
                conv.close()
            conv = r.conversation(False)
            try:
                free = r.send(conv, message, 1)
            finally:
                conv.close()
            plain = r.engine.create_conversation()
            try:
                rendered = plain.render_message_to_string(message)
            finally:
                plain.close()
            session = r.engine.create_session(apply_prompt_template=False, max_output_tokens=1,
                                              sampler_config=r.lm.SamplerConfig(**SAMPLER, seed=it["id"]))
            counts = collections.Counter()
            try:
                session.run_prefill([rendered])
                r.lib.litert_lm_session_save_checkpoint(session._ptr, b"q")
                for _ in range(n):
                    r.lib.litert_lm_session_rewind_to_checkpoint(session._ptr, b"q")
                    counts["".join(x.texts[0] for x in session.run_decode_async())] += 1
            finally:
                session.close()
            label = str(it[kind])
            rows.append({"id": it["id"], "kind": kind, "label": label, "decision": decision, "free": free,
                         "samples": n, "counts": counts.most_common()})
            print(it["id"], kind, label, decision, counts.most_common(3), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parts", default="e2,e3,e4")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        backend, part = args.worker.split(":")
        worker(args.model, backend, part)
        return
    if "AC Power" not in power().splitlines()[0]:
        sys.exit("The Mac is not on AC power; the chapter protocol requires it.")
    args.out.mkdir(parents=True)
    model = args.model.resolve(strict=True)
    manifest = {"runner": {"path": "experiments/decide_mac.py", "sha256": sha256(__file__),
                           "common_sha256": sha256(dc.__file__), "dataset_sha256": sha256(dc.ROOT / "fixtures/decide/notifications.json")},
                "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
                "model": {"path": str(model), "sha256": sha256(model)}, "power_start": power(),
                "protocol": {"repeats": REPEATS, "warmup_processes": 1, "e2_ids": dc.E2_IDS, "e3_sizes": dc.E3_SIZES,
                             "e3_questions": dc.E3_QUESTIONS, "sampler": SAMPLER, "samples": args.samples},
                "runs": []}
    parts = args.parts.split(",")
    for part in (p for p in parts if p in ("e2", "e3")):
        for backend in ("cpu", "gpu"):
            for repeat in range(REPEATS):
                name = f"{part}-{backend}-r{repeat}"
                res = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", str(model),
                                      "--worker", f"{backend}:{part}"], text=True, capture_output=True, timeout=7200)
                (args.out / f"{name}.stderr.log").write_text(res.stderr)
                lines = [l for l in res.stdout.splitlines() if l.startswith("RESULT ")]
                rows = json.loads(lines[0][len("RESULT "):]) if len(lines) == 1 else None
                errors = [] if res.returncode == 0 and rows is not None else [f"exit {res.returncode}"]
                manifest["runs"].append({"name": name, "part": part, "backend": backend, "repeat": repeat,
                                         "warmup": repeat == 0, "rows": rows, "errors": errors,
                                         "power": power().splitlines()[0]})
                (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
                print(name, "rows", len(rows or []), errors, flush=True)
    if "e4" in parts:
        manifest["e4"] = e4(model, args.samples)
    manifest["power_end"] = power()
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
