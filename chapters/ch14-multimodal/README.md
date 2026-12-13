# 第 14 章：图像与音频多模态输入

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 14 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。两台设备都报告同一 Engine 上的第二次请求（理由见 3.5 节），每个条件 1 次预热、3 次新进程取中位数。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch14-multimodal/mac_multimodal.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-ch13-multimodal-v0.20.0
python3 chapters/ch14-multimodal/android_multimodal.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch13-multimodal-v0.20.0
# 离线复算表 14-3 NPU 多模态编码耗时（表 14-1/14-2 原始记录见对应目录 manifest.json / summary.json；早期制图脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

输入有两份：`fixtures/vision/shapes.png`（640 × 480，从左到右为红色正方形、蓝色圆形与绿色三角形），以及 `fixtures/multimodal/speech.wav`。后者由 macOS 的 `say` 合成、`afconvert` 转为 16 kHz 单声道，时长 5.109 s，原文与命令记录在同目录的 `fixture.json`。五个条件为：不带图的同一提示词、预算 70、140、280 的图像请求，以及要求转写的语音请求。主干与视觉编码器用 GPU，音频编码器用 CPU，最大上下文长度 4096，生成到模型的停止 token。

Mac 用 LiteRT-LM v0.20.0 Python 接口；Python `Engine` 现已直接提供 `max_vision_tokens_per_image` 参数（按消息覆盖仍可经 C 接口设置）。手机端则运行自编译 `litert_lm_advanced_main` 的 benchmark 模式，提示词为真实文本（prefill 与 decode 的 token 数都设为 0），因此仍经过 Conversation 路径与聊天模板。该命令行在每次请求后打印 `vision_executor`、`audio_executor` 的执行耗时，表 14-2 的编码器耗时即取自这里；全部 20 次运行均满足开始条件、没有出错。

本书 LiteRT-LM v0.20.0 记录为 `data/v0.20.0/` 中的 `mac-e2b-ch13-multimodal-v0.20.0` 与 `android-e2b-ch13-multimodal-v0.20.0`，结果写在第 14 章。

主干用 NPU 的一批用 SM8750 专用包，视觉编码器用 GPU，音频编码器用 CPU，其余设置同手机的 GPU 批：

```bash
python3 chapters/ch14-multimodal/android_npu.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch13-npu-v0.20.0
```

每个条件共 4 轮，第 0 轮为预热，第 1 到 3 轮取中位数，每次运行前按开始条件等待。命令行在耗时超过 1 s 时以 s 为单位打印执行器耗时，汇总时由 `ch13_numbers.py` 从原始输出重新读取。日志显示专用包的视觉编码器在 GPU 上委托了 2245 个算子，通用包每个 signature 为 1477 个。本书记录为 `data/v0.20.0/android-e2b-ch13-npu-v0.20.0`，结果写在第 14 章。
