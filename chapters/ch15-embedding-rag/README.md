# 第 15 章：EmbeddingGemma 2 与端侧 RAG

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

第 15 章的容器拆解与 M5 Pro 实测统一锚定 LiteRT-LM `v0.20.0`（PyPI `litert-lm==0.20.0`），模型包为 `litert-community/embeddinggemma-2-740m-litert-lm`（修订 `66011bd4`）：

- 段目录与模块体积拆解（表 15-2）：通过 `litert-lm-peek` 与 `litert-lm describe` 读取 `embeddinggemma-2-740m.litertlm` 的 16 个数据段及配置元数据。
- Matryoshka 截断维度、静态长度阶梯、超长处理、批量调用与中文 30 条笔记召回实测（表 15-3 至表 15-5）：经 Python `EmbeddingEngine` 直接调用 `output_size` 四档维度并在 M5 Pro 上统计多次中位数与 10 万条点积扫描耗时。
