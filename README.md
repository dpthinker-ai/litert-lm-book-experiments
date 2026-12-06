# litert-lm-book-experiments

《端侧大模型推理：原理与 LiteRT-LM 实践》（主书仓库：[dpthinker-ai/litert-lm-book](https://github.com/dpthinker-ai/litert-lm-book)）的配套实验代码、测试用例、原始测量数据与逐章复现指南。

## 快速开始

- **软件基线**：LiteRT-LM `v0.20.0`（`95df4c2a`）、LiteRT `LITERT_REF = bf49eb62`、ML Drift `ML_DRIFT_COMMIT = e9229fa8`（第 11 章 Qwen4-35B-A3B 调优另沿用 `litert-lm-nightly 0.21.0.dev20261203`）。
- **环境与构建**：Mac Python 环境、模型文件 SHA-256 校验、Android `v0.20.0` 交叉编译与手机推送步骤见 **[docs/setup-and-build.md](docs/setup-and-build.md)**。
- **Perfetto 轨迹大附件**：第 7 章 20 组 `.pftrace` 二进制轨迹（约 96 MB）单独归档于主仓 [`v0.9.0` Release 附件](https://github.com/dpthinker-ai/litert-lm-book/releases/tag/v0.9.0)，下载解压至 `data/v0.20.0/android-e2b-ch7-gpufreq-v0.20.0/raw/` 即可配套复现。

## 目录结构

```text
.
├── docs/setup-and-build.md   # Mac 环境、模型校验与 Android 交叉编译指南
├── chapters/                 # 按书稿章节组织的 14 个独立实验目录（每章含 README.md + 脚本）
├── common/                   # 跨章共享的 Android/Mac 采集工具与 C++ 探针源码
├── fixtures/                 # 多模态（图像/音频）测试素材
├── derive/                   # 数据汇总与制图辅助脚本
└── data/
    ├── v0.20.0/              # 全书 LiteRT-LM v0.20.0 双端原始日志与 summary.json
    ├── static/               # 不依赖运行时版本的模型静态解析 JSON
    └── moe-synthetic/        # 第 10 章 MoE 合成算子导出与单层对照归档
```

## 逐章实验导航（第 1–16 章）

| 章节 | 主题 | 复现指南 | 核心脚本 | 对应数据目录 |
|---|---|---|---|---|
| 1、2、5 | 基础基准、持续运行与 Prefill 分块 | [ch01_02_05](chapters/ch01_02_05-basics-and-prefill/README.md) | `mac_e2b_steady.py`、`android_sustained.py`、`android_npu_stages_iter.py` | `data/v0.20.0/mac-e2b-steady-v0.20.0` 等、`data/static/e2b-anatomy.json` |
| 3 | 测量口径、缓存分组与客户端首字时延 | [ch03](chapters/ch03-measurement/README.md) | `android_ch3.py`、`android_ch3_gpu_first.py`、`mac_cli_ch3.sh` | `data/v0.20.0/android-e2b-ch3*-v0.20.0`、`mac-cli-ch3-ac-v0.20.0` |
| 4 | 分词、聊天模板与中英对照词表 | [ch04](chapters/ch04-tokenization/README.md) | `ch4_tokens.py`、`e2b_llm_metadata.py`、`ch4_parallel_zh_en.json` | `data/v0.20.0/mac-e2b-tokens-v0.20.0`、`data/static/e2b-llm-metadata.json` |
| 6 | 采样分布、约束解码与空格对齐 | [ch06](chapters/ch06-sampling-constraints/README.md) | `ch6_sampling.py`、`ch6_constrained_extra.py` | `data/v0.20.0/mac-e2b-sampling-v0.20.0` |
| 7 | KV Cache 容量、上下文长度与热降频 | [ch07](chapters/ch07-kv-cache/README.md) | `ch7_kv_memory.py`、`android_ch7_width.py`、`android_ch7_gpufreq.py` | `data/v0.20.0/mac-e2b-kv-memory-v0.20.0`、`android-e2b-ch7-*-v0.20.0` |
| 8 | 量化参数解析与分组误差演示 | [ch08](chapters/ch08-quantization/README.md) | `e2b_quant.py`、`ch8_group_error.py` | `data/static/e2b-quant.json`、`ch8-group-error.json` |
| 9 | 投机解码（MTP）开关对照与开销拆解 | [ch09](chapters/ch09-speculative-mtp/README.md) | `mac_ch9_mtp.py`、`android_ch9_mtp.py`、`mac_ch9_profile.py` | `data/v0.20.0/mac-e2b-ch9-mtp-v0.20.0`、`android-e2b-ch9-mtp-v0.20.0` |
| 10 | MoE 单算子、导出、路由分布与 26B-A4B | [ch10](chapters/ch10-moe/README.md) | `moe_layer_check.py`、`moe_generation_check.py` 等 13 个脚本 | `data/v0.20.0/moe-*-v0.20.0`、`data/moe-synthetic/` |
| 11 | Qwen4-35B-A3B 在 24 GB Mac 上的三层调优 | [ch11](chapters/ch11-qwen4-tuning/README.md) | `ch11_qwen4_bench.py`、`litert-lm run` | `litert-lm-nightly 0.21.0.dev20261203` + 上游 3 笔 PR |
| 12 | 异构线程扫描与跨后端数值分叉 | [ch12](chapters/ch12-heterogeneous-threads/README.md) | `mac_threads.py`、`android_threads.py`、`ch12_divergence.py` | `data/v0.20.0/*-ch11-threads-v0.20.0`、`data/static/e2b-ch11-divergence.json` |
| 13 | 模型文件段目录、内存驻留与派生缓存 | [ch13](chapters/ch13-model-files-memory/README.md) | `e2b_sections.py`、`mac_memory.py`、`android_memory.py`、`e2b_cache_files.py` | `data/v0.20.0/*-ch12-memory-v0.20.0`、`data/static/e2b-sections.json` |
| 14 | 图像与音频多模态输入 | [ch14](chapters/ch14-multimodal/README.md) | `mac_multimodal.py`、`android_multimodal.py`、`android_npu.py` | `data/v0.20.0/*-ch13-multimodal-v0.20.0`、`android-e2b-ch13-npu-v0.20.0` |
| 15 | EmbeddingGemma 2 与端侧 RAG | [ch15](chapters/ch15-embedding-rag/README.md) | `litert-lm-peek`、`EmbeddingEngine`（Python API） | `litert-community/embeddinggemma-2-740m-litert-lm`（修订 `66011bd4`） |
| 16 | 并发取消、回调线程与 QoS | [ch16](chapters/ch16-concurrency-callbacks/README.md) | `mac_threads.py`、`mac_callback_threads.py`、`mac_callback_qos.py` | `data/v0.20.0/mac-e2b-ch14-threads-v0.20.0`、`mac-e2b-callback-*-v0.20.0` |
