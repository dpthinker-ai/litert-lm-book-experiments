# 第 12 章：异构线程扫描与跨后端数值分叉

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 12 章，模型为 Gemma 4 E2B 通用包与 SM8750 专用包（来源与哈希见第一节）。线程扫描报告同一 Engine 上的第二次请求（理由见 3.5 节），每个条件 1 次预热、3 次新进程取中位数。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch12-heterogeneous-threads/mac_threads.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-ch11-threads-v0.20.0
python3 chapters/ch12-heterogeneous-threads/android_threads.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch11-threads-v0.20.0
tmp/v0.20.0-venv/bin/python chapters/ch12-heterogeneous-threads/ch12_divergence.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm data/v0.20.0/e2b-ch11-divergence.json
# 线程对照原始汇总见 data/v0.20.0/{mac,android}-e2b-ch11-threads-v0.20.0/summary.json（早期制图脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

线程扫描用 benchmark 模式，prefill 1024 个、decode 128 个 token，最大上下文长度 4096，MTP 关闭。Mac 取 1、2、4、6、8、10、12、15 个线程，接交流电运行；核心分组来自 `sysctl hw.perflevel*`，为 5 个 Super 核与 10 个 Performance 核。手机取 1、2、4、6、8 个线程（`--num_cpu_threads`），每次开始运行前按热状态门控。门控同时记录两组核心的常态频率上限：0–5 号核心 2400 MHz，6 与 7 号核心 1958.4 MHz。

手机这一批还在 NPU 包上经 Conversation 路径运行第 9 章的故事题与代码题，NPU 执行器只做贪心。运行时的旧脚本仍按交互终端的 ANSI 颜色码提取回答文字，而经 `adb` 管道输出不带颜色码，清单中两道题的文字哈希因此都是空串的哈希。该脚本原样存为 `runner-as-run.py`，哈希与清单一致。28 次运行都满足开始条件、没有出错。

`ch12_divergence.py` 读取两台设备第 9 章批次与本批次第 1 轮的回答，手机的文字由 `android_text.py` 从原始输出重新提取第二次请求的部分。每段回答用 E2B 的 tokenizer 切成 token，报告每对路径第一个不同 token 的位置，表 12-3 取其中 MTP 关闭的各对与开关 MTP 的两对。图 12-4 取第 7 章 GPU 频率复测（第八节）持续组的第 1 轮，正文的读数为 3 次运行的中位数。

本书 LiteRT-LM v0.20.0 记录为 `data/v0.20.0/` 中的 `mac-e2b-ch11-threads-v0.20.0` 与 `android-e2b-ch11-threads-v0.20.0`，结果写在第 12 章。
