# 第 1、2、5 章：基础基准、持续运行与 Prefill 分块

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 1、2、5 章，模型为 Gemma 4 E2B。通用包与 NPU 包的来源与哈希见第一节，推送方法见第二节。全书的吞吐与 TTFT 统一取同一 Engine 上的第二次请求（理由见 3.5 节），复现正文正式数据时直接运行下方第一组命令（手机端主基准批次 `android_ch3_iterations.py` 见第五节）：

```bash
tmp/v0.20.0-venv/bin/python chapters/ch01_02_05-basics-and-prefill/mac_e2b_steady.py --model tmp/bench-v0.20.0-e2b/model.litertlm \
  --out data/v0.20.0/mac-e2b-steady-v0.20.0
python3 chapters/ch01_02_05-basics-and-prefill/android_sustained.py --serial "$SERIAL" --backends gpu,npu,cpu \
  --seconds 900 --out data/v0.20.0/android-e2b-sustained-v0.20.0
python3 chapters/ch01_02_05-basics-and-prefill/android_npu_stages_iter.py --serial "$SERIAL" \
  --out data/v0.20.0/android-e2b-npu-stages-iter-v0.20.0
python3 chapters/ch01_02_05-basics-and-prefill/e2b_npu_stages_iter_summary.py data/v0.20.0/android-e2b-npu-stages-iter-v0.20.0 \
  data/v0.20.0/e2b-npu-stages-iter-summary-v0.20.0.json
uv run --with tflite==2.18.0 --with numpy python common/e2b_anatomy.py \
  tmp/e2b/gemma-4-E2B-it.litertlm data/v0.20.0/e2b-anatomy.json
python3 chapters/ch01_02_05-basics-and-prefill/e2b_npu_graph_layers.py tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  data/v0.20.0/e2b-npu-graph-layers.json
uv run --with tflite==2.18.0 --with numpy --with flatbuffers python chapters/ch01_02_05-basics-and-prefill/e2b_npu_context_info.py \
  extract tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm tmp/e2b/npu-main-context.bin
Q="$(cd <LiteRT-LM 源码目录> && bazel info output_base)/external/qairt"
adb -s "$SERIAL" shell mkdir -p /data/local/tmp/qnn-inspect
adb -s "$SERIAL" push "$Q/bin/aarch64-android/qnn-context-binary-utility" \
  "$Q/lib/aarch64-android/libQnnSystem.so" tmp/e2b/npu-main-context.bin /data/local/tmp/qnn-inspect/
adb -s "$SERIAL" shell "cd /data/local/tmp/qnn-inspect && LD_LIBRARY_PATH=. \
  ./qnn-context-binary-utility --context_binary=npu-main-context.bin \
  --json_file=/data/local/tmp/qnn-inspect/info.json"
adb -s "$SERIAL" pull /data/local/tmp/qnn-inspect/info.json \
  data/v0.20.0/e2b-npu-context-binary-info.json
python3 chapters/ch01_02_05-basics-and-prefill/e2b_npu_context_info.py summarize \
  data/v0.20.0/e2b-npu-context-binary-info.json \
  tmp/e2b/npu-main-context.dispatch.json data/v0.20.0/e2b-npu-context-summary.json
for s in ch02_numbers ch05_numbers fig_2_4 fig_5_2 fig_5_3; do python3 "derive/$s.py"; done
```

`mac_e2b_steady.py` 在第一行检查供电（非交流电即退出），共测 16 个条件，每个条件先预热 1 个进程、再测 3 个进程，每进程在同一 Engine 上连续发两次请求并取第二次：主测试批次为 CPU（8 线程）与 GPU 各取 prefill 256、1024、3072，最大上下文长度 4096，decode 128；CPU 另做 prefill 长度扫描（100、250、500、1000、2000、3000、3900 个 token，decode 32）与最大上下文长度扫描（1024、2048、8192，prefill 256）。手机的吞吐与 TTFT 取自第五节 `iterations` 批次（`android-e2b-ch3-iterations-v0.20.0`）的第二次请求。`android_sustained.py` 采集第 1 章的持续运行：每种后端先等热状态为 0、电池不高于 36 °C，再无间隔连续运行 900 s（每次 prefill 128、decode 1024 个 token），记录每次运行后的吞吐、系统热状态与温度传感器读数，未记录功率；CPU 段另设热状态达到 4 即停机的保护，实际未触发。`android_npu_stages_iter.py` 在 NPU 的 prefill 256、1024、3072 条件下开启 `--enable_npu_debug_logging=true` 与 `--num_iterations=2`，按第五节的新门控条件运行；NPU 执行器在每次会话重置时打印并清零分环节累计耗时，汇总脚本将第二次请求的分段记录折算为每次 `prefill_128` 调用与每个 decode token 的耗时。

仓库中还保留了早先按“每进程单次请求”采集的历史归档记录（`2026-09-28/` 下 `e2b-ch5`、`e2b-main` 与 `e2b-npu-stages`），正文第 2、5 章不引用其吞吐与分环节耗时。

`e2b_anatomy.py` 不运行模型，只静态解析通用包的 TFLite 段：除各段大小与 signature 外，逐层提取 `decode`、`prefill_128`、`prefill_1024` 与 `verify` 中全连接算子的权重形状、存储类型与字节数（存储类型不代表 kernel 实际运算精度），记录每层注意力读取的 KV 输入与截取窗口，并比对主干输出投影权重与 embedder 段查找表是否逐字节一致。

NPU 专用包的主干图是预编译的 QNN 二进制，由两支脚本配合检查。`e2b_npu_graph_layers.py` 扫描其中明文保留的算子名，按图名前缀整理各图包含的层号及是否含输出投影（不读取权重字节与存储类型）；`e2b_npu_context_info.py` 则按分派算子选项中的偏移与长度提取主 QNN 二进制，经手机端 QAIRT 2.47.0 的 `qnn-context-binary-utility` 导出元数据后，汇总各图的自有常量与共享权重字节数并对应回各 signature。

第 8 章所说的 decode 图中全连接层两侧的算子，由 `derive/fc_neighbors.py` 统计。它同样只解析通用包，不运行模型。脚本找到含 `decode` signature 的 TFLite 段，对每个全连接层记下产生其输入的算子与消费其输出的算子；输出接 `RESHAPE` 时，再往后看一层。本书的通用包中，277 个全连接层有 276 个的输入来自 `QUANTIZE`；这 276 个的输出有 210 个直接接 `DEQUANTIZE`，66 个经 `RESHAPE` 后接 `DEQUANTIZE`。

```bash
uv run --with tflite==2.18.0 python derive/fc_neighbors.py tmp/e2b/gemma-4-E2B-it.litertlm
```

本书 LiteRT-LM v0.20.0 实测记录位于 `data/v0.20.0/` 下的 `mac-e2b-steady-v0.20.0`、`android-e2b-ch3-iterations-v0.20.0`、`android-e2b-sustained-v0.20.0`、`android-e2b-npu-stages-iter-v0.20.0` 与 `e2b-npu-stages-iter-summary-v0.20.0.json`；模型静态解析记录为 `data/static/` 下的 `e2b-anatomy.json`、`e2b-npu-graph-layers.json`、`e2b-npu-context-binary-info.json` 与 `e2b-npu-context-summary.json`，结果写在第 1、2、5 章。
