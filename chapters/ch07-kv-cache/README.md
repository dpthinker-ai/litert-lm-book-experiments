# 第 7 章：KV Cache 容量、上下文长度与热降频轨迹

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 7 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。Mac 上的实验只读内存、不计时，所以与供电状态无关。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch07-kv-cache/ch7_kv_memory.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-kv-memory-v0.20.0
python3 chapters/ch07-kv-cache/android_ch7_width.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch7-width-v0.20.0
python3 chapters/ch07-kv-cache/android_ch7_gpufreq.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch7-gpufreq-v0.20.0
uv run --with tflite==2.18.0 --with numpy python chapters/ch07-kv-cache/e2b_attention_ops.py \
  tmp/e2b/gemma-4-E2B-it.litertlm data/v0.20.0/e2b-attention-ops.json
cd experiments && uv run --with tflite==2.18.0 --with numpy python e2b_npu_aux_ops.py \
  ../tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm data/<日期>/e2b-npu-aux-ops.json && cd ..
# v0.20.0 KV 内存、宽度与 GPU 频率原始记录见 data/v0.20.0/{mac-e2b-kv-memory-v0.20.0,android-e2b-ch7-width-v0.20.0,android-e2b-ch7-gpufreq-v0.20.0}（早期单章与制图脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

`ch7_kv_memory.py` 每个条件新开一个进程，读数取 macOS `footprint -p` 报告的进程内存及其分类。它包含 GPU 分配，已映射而未改写的模型文件页不计入。仓库已跟踪的 `ch7_kv_memory.py` 克隆子项直接经 ctypes 调用预 1.0 版 `litert_lm_conversation_clone`；在 LiteRT-LM v0.20.0 上可直接改用 Python SDK 原生 `Conversation.clone()`，或按第二节说明适配 C API 1.0/1.1 签名。脚本分三部分：

- 宽度：CPU 与 GPU，最大上下文长度 1024、4096、8192、16384、32000。依次记录创建引擎后、Session prefill 256 个 token 后、再 decode 16 步后的内存。
- 分配来源：CPU，最大上下文长度 1024、2048、4096、8192，进程以 `MallocStackLogging=1` 运行。prefill 与一次 decode 之后读 `malloc_history -allEvents`，核查调用栈含 XNNPACK `reshape_convert_operator` 的分配；在 LiteRT-LM v0.20.0 中该项已降至 0 MiB，CPU 内存随 `max_num_tokens` 线性增长。
- 克隆：CPU，最大上下文长度 4096 与 8192。会话 A 回答第 4 章的例子问题后，克隆出 B；B 续写一轮，A 改写一轮，此后 B、A、B 各发一条消息，每步后记录内存。每条回答的输出上限为 48 个 token。

`android_ch7_width.py` 用第二节的 `litert_lm_advanced_main`，`--num_iterations=2`，报告同一 Engine 上第二次请求的读数（理由见 3.5 节），并打印峰值内存。这个峰值是进程 RSS 加 swap 的峰值（口径见第二节），含已读入的模型文件页。GPU 驱动的分配不一定计入，所以第 7 章只用 CPU 的峰值。宽度组的提示词为 256 个 token，decode 128 个；CPU（默认 4 线程）测 1024、2048、4096、8192，GPU 另加 16384 与 32000。上下文组只测 GPU，最大上下文长度 32000，提示词 1024、8192、16384、30000 个 token。各条件交错为 4 轮，第 1 轮为预热；每次运行前按 `phone_gate.cool_down_strict` 等待，运行后热状态达到 4 就停止整批。本书记录的这一批 56 次运行都满足开始条件、没有出错，运行后的热状态最高为 1，出现在长上下文组。

`android_ch7_gpufreq.py` 重测长上下文组，并记录 GPU 频率。上下文组与宽度批次相同：GPU，最大上下文长度 32000，提示词 1024、8192、16384、30000 个 token，`--num_iterations=2`，decode 128 个。持续组把上下文固定在 8192 个位置，`--num_iterations=6`，让后面的请求在 GPU 已连续运行更久时开始 decode。每次运行在进程启动前用 `perfetto --background-wait` 开始记录，进程退出后用 `kill -TERM` 结束；记录的 ftrace 事件为 `power/gpu_frequency`、`thermal/thermal_temperature` 与 `thermal/cdev_update`。量产版系统上 perfetto 不接受 kgsl 的限频事件，只能看实际频率。`experiments/pftrace_min.py` 直接按 protobuf 的编码读出频率与温度事件，用记录中的时钟快照把启动时间换算为墙钟时间。请求的起止时间取日志中每个请求开始的墙钟时间、TTFT 与 decode 耗时。开始条件与停止条件同宽度批次；本书记录的这一批 20 次运行都满足开始条件、没有出错。

`e2b_attention_ops.py` 从模型文件中读出第 0 层（局部）与第 4 层（全局）的注意力算子，记下各输入输出的形状与存储类型。读出的是两个 `odml.runtime_bmm` 复合算子及其展开子图，以及两者之间的普通算子。`ch07_numbers.py` 据此计算每步随最大上下文长度增长的字节。只计形状中含占位值 32003 的张量，每个算子读一次输入、写一次输出，`SLICE` 只读切出的部分。CPU 执行展开子图，计入展开子图与中间算子；GPU 的复合算子只算到已写入的末尾，只计中间算子。脚本还读取两项其他章的数据：第 2 章的手机上下文扫描给出表 7-2 的外推斜率；第 3 章（第五节 `steps` 批次）测得手机 GPU 第一次请求因惰性创建采样器多出约 0.61 s，用于从第一次请求读数中扣除。

NPU 一侧不另外运行模型。KV 输入的形状与存储类型取自第四节的 QNN 二进制记录（`e2b-npu-context-binary-info.json`），写入一步的耗时取自第四节 NPU 分环节计时的第二次请求。`e2b_npu_aux_ops.py` 从 NPU 专用包的辅助模型与主模型中读出每个 signature 的算子。只含一个 `DISPATCH_OP` 的 signature 执行预编译的 NPU 图，其余由普通 TFLite 算子组成。cache update signature 另记下输入输出的名称、形状与存储类型。本书记录为 `data/static/e2b-npu-aux-ops.json`。

本书 LiteRT-LM v0.20.0 记录为 `data/v0.20.0/mac-e2b-kv-memory-v0.20.0` 中的 `memory.json` 与手机的 `android-e2b-ch7-width-v0.20.0`、`android-e2b-ch7-gpufreq-v0.20.0`，结果写在第 7 章。
