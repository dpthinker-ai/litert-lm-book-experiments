#!/usr/bin/env bash
# Chapter 3 CLI records on the Mac with the LiteRT-LM v0.20.0 PyPI CLI and Gemma 4 E2B.
# 1. `litert-lm run` in the README form, temperature 0 and seed 42: CPU twice, then GPU twice.
# 2. `litert-lm benchmark` once (its own warmup + 1 run), CPU 8 threads, prefill 256, decode 128,
#    reserved width 4096, MTP off: the literal output that section 3.3 reads.
# The model must already sit in the CLI's Hugging Face cache (it is not downloaded here).
# Usage: experiments/mac_cli_ch3.sh <out-dir>   (out-dir must not exist)
set -uo pipefail
cd "$(dirname "$0")/.."
LITERT_LM=${LITERT_LM:-tmp/v0.20.0-venv/bin/litert-lm}
REPO=litert-community/gemma-4-E2B-it-litert-lm
FILE=gemma-4-E2B-it.litertlm
MODEL=$HOME/.litert-lm/cache/huggingface/$REPO/$FILE
EXPECTED=181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c
PROMPT="Write one sentence about the ocean."
OUT=${1:?out dir}
[[ ! -e $OUT ]] || { echo "$OUT exists" >&2; exit 2; }
sha=$(shasum -a 256 "$MODEL" | cut -d' ' -f1)
[[ $sha == "$EXPECTED" ]] || { echo "model sha256 $sha != $EXPECTED" >&2; exit 2; }
mkdir -p "$OUT"
{
  echo "date_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "cli=$LITERT_LM"
  "$LITERT_LM" --version 2>&1 | head -1 | sed 's/^/cli_version=/'
  echo "model=$MODEL"
  echo "model_sha256=$sha"
  echo "prompt=$PROMPT"
  pmset -g batt | head -1 | sed 's/^/power=/'
} > "$OUT/meta.txt"

record() { # label, then CLI arguments
  local label="$1"; shift
  local start end
  start=$(python3 -c 'import time; print(time.time())')
  "$LITERT_LM" "$@" </dev/null >"$OUT/$label.stdout.txt" 2>"$OUT/$label.stderr.txt"
  local rc=$?
  end=$(python3 -c 'import time; print(time.time())')
  printf '%s rc=%s wall_s=%.2f :: %s\n' "$label" "$rc" "$(python3 -c "print($end-$start)")" \
    "$(tr '\n' ' ' < "$OUT/$label.stdout.txt" | sed 's/  */ /g')" | tee -a "$OUT/results.txt"
}

for backend in cpu gpu; do
  for i in 1 2; do
    record "run-$backend-t0-seed42-$i" run --from-huggingface-repo="$REPO" "$FILE" \
      --backend "$backend" --temperature 0 --seed 42 --prompt "$PROMPT"
  done
done
record benchmark-cpu8-p256-d128-k4096 benchmark --from-huggingface-repo="$REPO" "$FILE" \
  --backend cpu --cpu-thread-count 8 -p 256 -d 128 --max-num-tokens 4096 \
  --speculative-decoding off
