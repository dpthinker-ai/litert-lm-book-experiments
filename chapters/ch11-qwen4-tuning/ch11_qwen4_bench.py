"""Chapter 11: Qwen4-35B-A3B Metal GPU residency & benchmark runner.

Tested with litert-lm-nightly 0.21.0.dev20261203 and litert-community/Qwen4-35B-A3B
on 24 GB Apple M5 Pro. For 24 GB unified memory, raise the Metal wired limit first:
    sudo sysctl iogpu.wired_limit_mb=19456

Upstream optimization PRs referenced in Chapter 11:
  - LiteRT-LM#4958 / #4959 (MTLResidencySet wiring)
  - ml-drift#39 / #40      (unretained Metal command buffers & 64-op batching)
  - ml-drift#41 / #42      (zero-copy kBuffer Reshape aliasing)
"""

import argparse
import inspect
import os
import sys
import time
import litert_lm


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen4-35B-A3B Metal GPU benchmark.")
    parser.add_argument(
        "--model",
        default=os.path.expanduser("~/.litert-lm/models/qwen4-35b-a3b/model.litertlm"),
        help="Path to Qwen4-35B-A3B .litertlm model file.",
    )
    parser.add_argument(
        "--prompt",
        default="用两句话解释什么是 MoE（Mixture of Experts）架构，以及为什么它适合端侧部署。",
        help="Input prompt.",
    )
    parser.add_argument("--max-num-tokens", type=int, default=4096)
    parser.add_argument(
        "--no-residency-set",
        action="store_true",
        help="Disable Metal residency set (reproduces baseline SSD paging on 24 GB Mac).",
    )
    args = parser.parse_args()

    engine_params = inspect.signature(litert_lm.Engine.__init__).parameters
    if "gpu_enable_metal_residency_set" not in engine_params:
        raise SystemExit(
            "Error: installed litert_lm.Engine does not expose 'gpu_enable_metal_residency_set'.\n"
            "Chapter 11 Optimization 1 requires a build containing LiteRT-LM#4959 (or the local patch "
            "described in chapters/ch11-qwen4-tuning/README.md). Vanilla litert-lm-nightly 0.21.0.dev20261203 "
            "does not expose this argument."
        )

    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)

    t0 = time.perf_counter()
    with litert_lm.Engine(
        args.model,
        backend=litert_lm.Backend.GPU(),
        max_num_tokens=args.max_num_tokens,
        gpu_enable_metal_residency_set=not args.no_residency_set,
        enable_benchmark=True,
    ) as engine:
        t_load = time.perf_counter() - t0
        print(f"[Engine loaded in {t_load:.2f}s]")

        with engine.create_conversation(
            thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
        ) as conversation:
            print(f"\n>>> {args.prompt}\n")
            t_gen0 = time.perf_counter()
            t_first = None
            chunks = 0
            for chunk in conversation.send_message_async(args.prompt):
                if t_first is None:
                    t_first = time.perf_counter() - t_gen0
                for item in chunk.get("content", []):
                    if item.get("type") == "text":
                        print(item.get("text", ""), end="", flush=True)
                        chunks += 1
            t_gen = time.perf_counter() - t_gen0
            print(f"\n\n[TTFT: {t_first:.2f}s | Total gen: {t_gen:.2f}s | Text chunks: {chunks}]")

            if hasattr(conversation, "get_benchmark_info"):
                try:
                    print("\n[Benchmark Info]")
                    print(conversation.get_benchmark_info())
                except Exception as e:
                    print(f"[Benchmark Info unavailable: {e}]")


if __name__ == "__main__":
    main()
