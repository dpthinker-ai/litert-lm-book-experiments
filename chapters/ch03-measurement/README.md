# 第 3 章：测量口径、缓存分组与客户端首字时延

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 3 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。正文引用的第 3 章关键客户端首字时延可由 `python3 derive/recompute_v020.py` 从下列原始记录离线复算（早期单章推导脚本已归档至 `derive/legacy/ch03_numbers.py`；缓存分组与 CLI 详表直接读取本节原始 JSON/日志）（历史制图脚本已归档至 `derive/legacy/`）。

### 命令行记录

Mac 上的两条命令行记录由 `mac_cli_ch3.sh` 采集。`run` 在温度 0、种子 42 下对 CPU 与 GPU 各运行两次。`benchmark` 用 CPU 8 线程运行一次：prefill 256、decode 128、最大上下文长度 4096、关闭投机解码。脚本向 CLI 传入模型简称（而非本地路径），因此模型须预先位于 CLI 的 Hugging Face 缓存目录中。本书的记录没有经 CLI 重新下载，而是把第一节下载的同一文件硬链接到该目录：

```bash
d=~/.litert-lm/cache/huggingface/litert-community/gemma-4-E2B-it-litert-lm
mkdir -p "$d" && ln tmp/e2b/gemma-4-E2B-it.litertlm "$d/gemma-4-E2B-it.litertlm"
chapters/ch03-measurement/mac_cli_ch3.sh data/v0.20.0/mac-cli-ch3-ac-v0.20.0
```

第 3 章引用 `data/v0.20.0/mac-cli-ch3-ac-v0.20.0`（接交流电录制，命令行参数已按 LiteRT-LM v0.20.0 使用 `--speculative-decoding off`）。

### 缓存分组

```bash
python3 chapters/ch03-measurement/android_ch3.py --serial "$SERIAL" \
  --out data/v0.20.0/android-e2b-ch3-v0.20.0
python3 chapters/ch03-measurement/android_ch3_summarize.py data/v0.20.0/android-e2b-ch3-v0.20.0
```

`android_ch3.py` 的 `cache` 组用第二节的 `litert_lm_advanced_main`，条件同第四节的 prefill 256 一档，只改缓存状态（3.5 节将三组简记为 P、W、N）：P 组（首次生成缓存）每次运行用 `--cache_dir` 指向 `/data/local/tmp/litertlm-v020/ch3-cache/` 下一个新的空目录；W 组（复用已有缓存）指向最后一个 P 目录；N 组（关闭缓存）加 `--disable_cache=true`。P 先运行 1 次预热、3 次计时；随后 N 与 W 交替，第一对为预热。每次 P、W 运行后列出缓存目录，记录文件大小与修改时间。命中按日志判断，CPU 为 `XNNPack weight cache loaded from`，GPU 为 `Initialized InferenceContext from serialized data`。每个进程只执行一次请求，表 3-6 的读数都是新引擎的第一次请求。每次运行前等待至少 30 s，并等到系统热状态为 0、电池温度不高于 36 °C。

本书 LiteRT-LM v0.20.0 缓存分组记录保存在 `data/v0.20.0/android-e2b-ch3-v0.20.0`。

### 测试客户端与开始条件

`common/ch3_probe.cc` 是第 3 章补测用的 C API 客户端（仓库已跟踪版本面向早期 C API，在 LiteRT-LM v0.20.0 上构建须按第二节说明改写为 C API 1.0/1.1 的 `LiteRtLmStatusCode` 与 `out_*` 输出参数签名）。它加载一次引擎，然后依次发出若干请求，每个请求新建 Session 或沿用同一个 Session。各环节的时刻写成 JSON 行：加载起止，每个请求的开始、模板渲染完成、Session 就绪、prefill 起止、decode 开始，以及每次回调与第一段文字。加载后与每个请求后，它还读取一次 `/proc/self/smaps_rollup`。客户端开启 benchmark 记录，每个请求的 prefill 与 decode 各一轮也写入事件文件。提示词为 `experiments/m3_prompt.txt`。构建与调用格式如下：

```bash
"$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android31-clang++ \
  -std=c++17 -O2 -static-libstdc++ -I<v0.20.0 源码目录> common/ch3_probe.cc \
  -L<liblitert-lm.so 所在目录> -llitert-lm '-Wl,-rpath,$ORIGIN' -o ch3_probe
ch3_probe <模型> <cpu|gpu> <缓存目录|:nocache|:memory> <提示词文件> <事件文件> \
  <请求数> <new|same> <加载后暂停 ms> <请求间暂停 ms> [输出上限]
```

输出上限省略时为 512 个 token。客户端与 C API 动态库放在手机的 `/data/local/tmp/litertlm-v020/ch3-capi/`。`ch3-capi-cpusampler/` 放同一套文件，只去掉 `libLiteRtTopKOpenClSampler.so` 与 `libLiteRtTopKWebGpuSampler.so`。运行时找不到 GPU 采样库，就记下 `GPU sampler unavailable. Falling back to CPU sampling` 并改在 CPU 上采样。GPU 的缓存目录用第二节所列的 `m3-cache/`。

除 `probe` 批次与缓存分组外，本节各批在每个进程开始前调用 `experiments/phone_gate.py` 的 `cool_down_strict`。它先静置 30 s，再每 15 s 查询一次，直到系统热状态为 0、电池温度不高于 33 °C，且两组 CPU 核的 `scaling_max_freq` 分别回到 2400000 与 1958400 kHz。最长等待 30 分钟，超时的运行标记为 `gate_met=false`，汇总时排除。客户端批次运行期间，采集脚本约每秒读一次 CPU 频率与各温度传感器，写入 `raw/*.resources.jsonl`。

### 各批次

客户端批次都是 1 轮预热、3 轮计时，每轮依次运行各条件，每个条件一个新进程。`iterations` 批次按条件逐个运行，每个条件先运行 1 个预热进程，再运行 3 个计时进程。客户端批次用 `android_ch3_probe_summarize.py` 汇总，`steps` 批次用 `android_ch3_steps_summarize.py`，两者都写出 `requests.csv` 与 `summary.json`。`iterations` 批次的运行器自己写出 `summary.json`。

| 记录目录（`data/v0.20.0/`） | 运行器 | 条件 | 正文用途 |
|---|---|---|---|
| `android-e2b-ch3-v0.20.0` | `android_ch3.py` | 缓存分组（P、W、N），CPU 与 GPU，prefill 256，decode 128 | 3.5.2 节表 3-6 |
| `android-e2b-ch3-gpu-first-v0.20.0` | `android_ch3_gpu_first.py` | GPU，GPU 或 CPU 采样，新建或沿用 Session；每个进程 3 个请求，输出上限 64 | 3.4 节的各段时间与图 3-2 |
| `android-e2b-ch3-iterations-v0.20.0` | `android_ch3_iterations.py` | `litert_lm_advanced_main --num_iterations=2`；CPU、GPU、NPU，prefill 256、1024、3072，decode 128；CPU 与 GPU 最大上下文长度 4096 | 表 3-5；其他各章手机读数的第二次请求 |
| `mac-e2b-steady-v0.20.0` | `mac_e2b_steady.py` | Mac 接交流电，每进程同一 Engine 连续两次请求；CPU（8 线程）与 GPU 共 16 个条件（命令见第四节） | 表 3-5；第 1、2、5 章 Mac 正式读数 |

提示词让模型在第 215 个 token 处自然停止。`iterations` 批次在命令上加 `--num_iterations=2`，让同一个 Engine 依次执行两次请求，每次新建会话并打印一段 `BenchmarkInfo`；运行器解析这两段，summary 中 `it1` 为第一次、`it2` 为第二次。
