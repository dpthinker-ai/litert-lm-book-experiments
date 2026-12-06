# litert-lm-book-experiments

《端侧大模型推理：原理与 LiteRT-LM 实践》（主书仓库：[dpthinker-ai/litert-lm-book](https://github.com/dpthinker-ai/litert-lm-book)）的配套实验脚本、原始测量数据与完整复现手册。

## 目录结构

- `REPRODUCE.md`：全书 16 节完整复现指令、环境配置、模型 SHA-256 校验与逐章命令记录（原书附录 C 详版）。
- `experiments/`：Mac M5 Pro（PyPI `litert-lm==0.20.0`）与高通 SM8750 手机（Android `v0.20.0` C++ / C API 1.0/1.1）的基准测试脚本、C++ 探针源码与结果汇总脚本。
- `experiments/data/2026-12-06-v0.20.0/`：全书 `LiteRT-LM v0.20.0` 双端实测原始日志与 `summary.json`（第 7 章 20 组 Perfetto `.pftrace` 轨迹包因体积较大，单独归档于主仓 [`v0.9.0` Release 附件](https://github.com/dpthinker-ai/litert-lm-book/releases/tag/v0.9.0)）。
- `experiments/data/2026-09-*/`：仅保留不依赖运行时版本的模型静态解析 JSON（`e2b-anatomy.json`、`e2b-quant.json`、`e2b-sections.json`、`e2b-npu-aux-ops.json` 等）以及第 10 章 MoE 合成算子导出与单层对照归档。

## 软件基线

- LiteRT-LM：`v0.20.0`（`95df4c2a`）
- LiteRT：`LITERT_REF = bf49eb62`
- ML Drift：`ML_DRIFT_COMMIT = e9229fa8`
