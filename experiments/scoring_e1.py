#!/usr/bin/env python3
"""E1 of the planned decision chapter (ROADMAP appendix 5): what run_text_scoring returns in LiteRT-LM v0.17.0.

Mac, Python interface, nothing is timed. The prompt is chapter 6's: the chat template renders the question as the
first turn and the model's own first words "手机上运行的语言模型" follow. The candidates are the first tokens chapter 6
sampled most often at temperature 1.0. Parts:
  tokens    each candidate tokenized alone and appended to the prompt (does it stay one and the same token?)
  raw       bare Session (session template off) prefilled with the rendered prompt; each candidate scored in a
            fresh session; exp(score) is compared with the sampled frequencies
  sample    the next token sampled once per fresh bare Session, temperature 1.0, top-k 1000, top-p 1.0, seeds
            1..N (chapter 6 used seeds 1..200 with the same settings, so its counts should reappear)
  template  the session template on (the Python default): (a) prefill the question alone and score the model's
            first words plus a candidate; (b) prefill the rendered prompt again and score a candidate. Compared
            with the same targets scored in bare sessions
  rewind    C API checkpoint and rewind on one bare session: prefill, save, then score each candidate and rewind;
            two passes, plus one repeat without rewinding
  greedy    greedy first token and first six tokens (top-k 1)
  dup       the next token sampled after the prompt plus a second copy of its last token "模型" (is scoring
            the prompt with the last token fed twice?)
  second    the greedy two-token continuation scored as one target, and the token after the first one sampled
  shifted   scoring with the last prompt token moved into the target: prefill the prompt without "模型", score
            "模型" + candidate, keep the candidate's token score
  genshift  the generation path with the same shift: prefill without "模型", sample two tokens, keep the second
            token whenever the first is "模型" ("模型" is then fed by decode, as in scoring)
  genscore  scores returned by the generation path (run_decode, one token) next to the sampled text
  gpu       the raw and shifted parts on the GPU backend
Run with the v0.17.0 interpreter from the repository root:
  tmp/upgrade-v0.17.0-venv/bin/python experiments/scoring_e1.py \
    --model tmp/bench-v0.17.0-e2b/model.litertlm --out experiments/data/<date>/mac-e2b-scoring-e1-v0.17.0
"""
import argparse
import collections
import ctypes
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import litert_lm
from litert_lm import interfaces

QUESTION = "为什么手机上运行的语言模型，需要的内存比模型文件还大？用两三句话回答。"
PREFIX = "手机上运行的语言模型"
CANDIDATES = ["需要的", "需要", "（", "，", "比", "所需", "不仅", "通常"]
SAMPLER = dict(top_k=1000, top_p=1.0, temperature=1.0)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rendered(engine, text):
    conversation = engine.create_conversation()
    try:
        return conversation.render_message_to_string(text)
    finally:
        conversation.close()


def responses_row(r):
    row = {"score": r.scores[0], "p": math.exp(r.scores[0])}
    if r.token_scores:
        row["token_scores"] = list(r.token_scores[0])
        row["token_scores_sum"] = sum(r.token_scores[0])
    if r.token_lengths:
        row["token_lengths"] = list(r.token_lengths)
    return row


def score_fresh(engine, text, target, template=False):
    session = engine.create_session(apply_prompt_template=template)
    try:
        session.run_prefill([text])
        return responses_row(session.run_text_scoring([target], store_token_lengths=True))
    finally:
        session.close()


def sample_one(engine, text, seed):
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=1,
                                    sampler_config=litert_lm.SamplerConfig(**SAMPLER, seed=seed))
    try:
        session.run_prefill([text])
        return "".join(r.texts[0] for r in session.run_decode_async())
    finally:
        session.close()


def sample_counts(engine, text, n):
    counts = collections.Counter()
    for seed in range(1, n + 1):
        counts[sample_one(engine, text, seed)] += 1
    return counts


def greedy(engine, text, n):
    session = engine.create_session(apply_prompt_template=False, max_output_tokens=n,
                                    sampler_config=litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=1.0, seed=1))
    try:
        session.run_prefill([text])
        return "".join(r.texts[0] for r in session.run_decode_async())
    finally:
        session.close()


def shifted_part(engine, prompt, last):
    shorter = prompt[:-len(last)]
    assert engine.tokenize(shorter) == engine.tokenize(prompt)[:-1]
    rows = {}
    for c in CANDIDATES:
        row = score_fresh(engine, shorter, last + c)
        row["tokenizes_as_last_plus_candidate"] = engine.tokenize(last + c) == engine.tokenize(last) + engine.tokenize(c)
        row["p_last"] = math.exp(row["token_scores"][0])
        row["p_candidate"] = math.exp(sum(row["token_scores"][1:]))
        rows[c] = row
    return rows


def genshift_part(engine, prompt, last, n):
    shorter = prompt[:-len(last)]
    second, other = collections.Counter(), collections.Counter()
    for seed in range(1, n + 1):
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=2,
                                        sampler_config=litert_lm.SamplerConfig(**SAMPLER, seed=seed))
        try:
            session.run_prefill([shorter])
            out = "".join(r.texts[0] for r in session.run_decode_async())
        finally:
            session.close()
        if out.startswith(last):
            second[out[len(last):]] += 1
        else:
            other[out] += 1
    return {"samples": n, "second_token": second.most_common(), "first_not_last": other.most_common()}


def genscore_part(engine, prompt, n):
    rows = []
    for seed in range(1, n + 1):
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=1,
                                        sampler_config=litert_lm.SamplerConfig(**SAMPLER, seed=seed))
        try:
            session.run_prefill([prompt])
            r = session.run_decode()
            rows.append({"seed": seed, "text": r.texts[0] if r.texts else None,
                         "scores": list(r.scores), "token_scores": [list(x) for x in r.token_scores]})
        finally:
            session.close()
    return rows


def tokens_part(engine, prompt):
    base = engine.tokenize(prompt)
    rows = {}
    for c in CANDIDATES:
        alone = engine.tokenize(c)
        joined = engine.tokenize(prompt + c)
        in_context = joined[len(base):] if joined[:len(base)] == base else None
        rows[c] = {"alone": alone, "alone_pieces": [engine.detokenize([i]) for i in alone],
                   "in_context": in_context, "same": alone == in_context}
    return {"prompt_tokens": len(base), "candidates": rows}


def raw_part(engine, prompt):
    return {c: score_fresh(engine, prompt, c) for c in CANDIDATES}


def template_part(engine, question_rendered, prompt):
    a = {}
    for c in CANDIDATES:
        a[c] = {"template_on": score_fresh(engine, QUESTION, PREFIX + c, template=True),
                "bare": score_fresh(engine, question_rendered, PREFIX + c)}
    b = {c: score_fresh(engine, prompt, c, template=True) for c in CANDIDATES}
    return {"a_question_then_prefix_plus_candidate": a, "b_rendered_prompt_prefilled_with_template_on": b}


def rewind_part(engine, prompt):
    lib = engine._lib
    for name in ("litert_lm_session_save_checkpoint", "litert_lm_session_rewind_to_checkpoint"):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        getattr(lib, name).restype = ctypes.c_int
    session = engine.create_session(apply_prompt_template=False)
    result = {"passes": [], "no_rewind": None}
    try:
        session.run_prefill([prompt])
        result["save_rc"] = lib.litert_lm_session_save_checkpoint(session._ptr, b"state")
        for _ in range(2):
            rows = {}
            for c in CANDIDATES:
                row = responses_row(session.run_text_scoring([c], store_token_lengths=True))
                row["rewind_rc"] = lib.litert_lm_session_rewind_to_checkpoint(session._ptr, b"state")
                rows[c] = row
            result["passes"].append(rows)
        c = CANDIDATES[0]
        first = responses_row(session.run_text_scoring([c], store_token_lengths=True))
        second = responses_row(session.run_text_scoring([c], store_token_lengths=True))
        result["no_rewind"] = {"candidate": c, "first": first, "second": second,
                               "rewind_rc": lib.litert_lm_session_rewind_to_checkpoint(session._ptr, b"state")}
    finally:
        session.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"runner": {"path": "experiments/scoring_e1.py", "sha256": sha256(__file__)},
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version,
              "litert_lm": getattr(litert_lm, "__version__", None),
              "model": {"path": str(args.model), "sha256": sha256(args.model)},
              "question": QUESTION, "prefix": PREFIX, "candidates": CANDIDATES, "sampler": SAMPLER}

    engine = litert_lm.Engine(str(args.model), backend=interfaces.CPU(thread_count=8), max_num_tokens=4096)
    question_rendered = rendered(engine, QUESTION)
    prompt = question_rendered + PREFIX
    result["prompt"] = prompt
    result["tokens"] = tokens_part(engine, prompt)
    print("tokens", json.dumps({c: r["same"] for c, r in result["tokens"]["candidates"].items()}, ensure_ascii=False),
          flush=True)
    result["raw_cpu"] = raw_part(engine, prompt)
    print("raw_cpu", json.dumps({c: round(r["p"], 4) for c, r in result["raw_cpu"].items()}, ensure_ascii=False),
          flush=True)
    result["template"] = template_part(engine, question_rendered, prompt)
    print("template done", flush=True)
    result["rewind"] = rewind_part(engine, prompt)
    print("rewind done", flush=True)
    counts = collections.Counter()
    first200 = None
    for seed in range(1, args.samples + 1):
        counts[sample_one(engine, prompt, seed)] += 1
        if seed == 200:
            first200 = counts.most_common()
    result["sample"] = {"samples": args.samples, "counts": counts.most_common(), "counts_first_200": first200}
    print("sample", json.dumps(counts.most_common(10), ensure_ascii=False), flush=True)
    result["greedy"] = {"one": greedy(engine, prompt, 1), "six": greedy(engine, prompt, 6)}
    last = engine.detokenize([engine.tokenize(prompt)[-1]])
    result["dup"] = {"last_token": last, "samples": 300,
                     "counts": sample_counts(engine, prompt + last, 300).most_common()}
    two = greedy(engine, prompt, 2)
    one = result["greedy"]["one"]
    result["second"] = {"target": two, "score": score_fresh(engine, prompt, two), "after": one, "samples": 300,
                        "counts_after_first": sample_counts(engine, prompt + one, 300).most_common()}
    result["shifted_cpu"] = shifted_part(engine, prompt, last)
    result["genshift"] = genshift_part(engine, prompt, last, 400)
    result["genscore"] = genscore_part(engine, prompt, 50)
    print("greedy", result["greedy"], "genshift", json.dumps(result["genshift"]["second_token"][:6], ensure_ascii=False),
          flush=True)
    del engine

    engine = litert_lm.Engine(str(args.model), backend=interfaces.GPU(), max_num_tokens=4096)
    result["raw_gpu"] = raw_part(engine, prompt)
    result["shifted_gpu"] = shifted_part(engine, prompt, last)
    print("raw_gpu", json.dumps({c: round(r["p"], 4) for c, r in result["raw_gpu"].items()}, ensure_ascii=False),
          flush=True)
    del engine
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (args.out / "scoring.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
