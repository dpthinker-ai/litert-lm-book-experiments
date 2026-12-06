# 第 8 章：量化参数解析与分组误差演示

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 8 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。两个脚本只读模型文件，不运行模型，与设备和供电无关。

```bash
uv run --with tflite==2.18.0 --with numpy python chapters/ch08-quantization/e2b_quant.py \
  tmp/e2b/gemma-4-E2B-it.litertlm data/v0.20.0/e2b-quant.json
uv run --with tflite==2.18.0 --with numpy python chapters/ch08-quantization/ch8_group_error.py \
  tmp/e2b/gemma-4-E2B-it.litertlm data/v0.20.0/ch8-group-error.json
python3 derive/ch08_numbers.py
python3 derive/fig_8_1.py && python3 derive/fig_8_2.py
```

`e2b_quant.py` 遍历 decode signature 的全部全连接层，记下激活、权重与输出的存储类型，以及激活与输出的 scale。权重另记形状、scale 的个数与所在的维度，以及零点是否全为 0。它还统计每种位宽的权重用到各个整数等级的次数：INT4 与 INT2 从字节中拆出，拆分顺序不影响计数。两张查找表所在的段按同样的方法记录。存储类型不说明后端实际执行的精度。

`ch8_group_error.py` 是数值演示，不是设备测量。参照权重取 decode 中以 INT8 存储、每行 1536 个权重的 36 个矩阵：35 个逐层 embedding 的门控矩阵与 1 个模型级的逐层投影矩阵，共 17920 行。按各自的 scale 反量化为实数后，每行重新量化为 INT4（等级 −8 到 7）与 INT2（等级 −2 到 1）。每组的 scale 为组内最大绝对值除以 7 或 2，组的大小取一整行与 256、128、64、32 个权重。脚本报告误差的范数与权重范数之比、舍入为 0 的比例，以及以 FP16 保存 scale 时每个权重的比特数，并选出“最大绝对值与均方根之比”处于中位数的那一行，将其各权重除以步长后保存，用于绘制图 8-2。

本书记录为 `data/static/` 中的 `e2b-quant.json` 与 `ch8-group-error.json`，结果写在第 8 章。第 8 章另引用第 3 章的 weight cache 大小（第五节）、表 5-1 的 decode 吞吐与表 7-3 的峰值内存。
