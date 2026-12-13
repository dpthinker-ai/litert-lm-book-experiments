# 第 13 章：模型文件段目录、内存驻留与派生缓存

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 13 章，模型为 Gemma 4 E2B 通用包与 SM8750 专用包（来源与哈希见第一节）。

```bash
uv run --python tmp/v0.20.0-venv/bin/python --with tflite==2.18.0 python chapters/ch13-model-files-memory/e2b_sections.py \
  tmp/e2b/gemma-4-E2B-it.litertlm tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  data/v0.20.0/e2b-sections.json
tmp/v0.20.0-venv/bin/python chapters/ch13-model-files-memory/mac_memory.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-ch12-memory-v0.20.0
python3 chapters/ch13-model-files-memory/android_memory.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch12-memory-v0.20.0
# v0.20.0 内存与段目录原始记录见 data/v0.20.0/mac-e2b-ch12-memory-v0.20.0/manifest.json、data/v0.20.0/android-e2b-ch12-memory-v0.20.0/summary.json 与 data/static/e2b-sections.json（早期单章与制图脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

段目录只做静态解析，不运行模型：用 `litert_lm_builder` 读文件头，记录每一段的类型、字节范围与键值项，TFLite 段另用 tflite 2.18.0 读出 signature。Mac 的内存读数由 `chapters/ch13-model-files-memory/mac_memory.py` 采集：在创建 Engine、prefill、decode 之后与释放 Engine 之后，记录 `footprint`、`ps` 的 RSS、`vmmap` 的映射与整机 `vm_stat`。缓存文件列表由 `chapters/ch13-model-files-memory/e2b_cache_files.py` 列出两台设备上模型旁的缓存文件。

手机的内存读数用 benchmark 模式，prefill 1024 个、decode 256 个 token，最大上下文长度 4096，同一进程发两次请求。CPU 与 GPU 用通用包，NPU 用 SM8750 专用包，CPU 为默认的 4 线程。进程在手机上后台启动，另一个循环每 0.2 s 读一次 `/proc/<pid>/smaps_rollup`、`/proc/<pid>/status` 与整机的 `/proc/meminfo`，每 10 次取一次 `dumpsys meminfo <pid>` 与按映射分组的 smaps。整机读数以开始运行前的一次 `/proc/meminfo` 为基准。这些读取占用 CPU 时间，这一批的 decode 吞吐不作为性能数据。

`ch12_numbers.py` 在整机已用内存最多的时刻计算“驱动等内核分配”：空闲内存（MemFree）的减少量减去匿名页（AnonPages）与 page cache（Cached）的增加量。第一次 prefill 结束的时刻由日志中请求开始的时间加 prefill 耗时得出。每种后端 1 次预热、3 次新进程，12 次运行都满足开始条件、没有出错。

本书 LiteRT-LM v0.20.0 记录为 `data/v0.20.0/` 中的 `mac-e2b-ch12-memory-v0.20.0` 与 `android-e2b-ch12-memory-v0.20.0`（静态段目录记录见 `data/static/e2b-sections.json`），结果写在第 13 章。
