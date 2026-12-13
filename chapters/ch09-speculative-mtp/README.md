# 第 9 章：投机解码（MTP）开关对照与开销拆解

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 9 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。两台设备都报告同一 Engine 上的第二次请求（理由见 3.5 节），每个条件 1 次预热、3 次新进程取中位数。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch09-speculative-mtp/mac_ch9_mtp.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-ch9-mtp-v0.20.0
python3 chapters/ch09-speculative-mtp/android_ch9_mtp.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-ch9-mtp-v0.20.0
tmp/v0.20.0-venv/bin/python chapters/ch09-speculative-mtp/mac_ch9_profile.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-ch9-profile-v0.20.0
# v0.20.0 MTP 双端原始汇总见 data/v0.20.0/{mac,android}-e2b-ch9-mtp-v0.20.0/summary.json（早期单章与制图脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

合成负载用 benchmark 模式：提示词的 id 补 0 到 1024 个，decode 固定 128 步。故事与代码两条提示词经 Conversation 路径输入，套用聊天模板，采样用引擎默认的贪心，生成到模型的停止 token。最大上下文长度都是 4096，Mac CPU 为 8 线程，手机 CPU 用默认的 4 线程。NPU 包没有 verify signature 与 drafter，不测。在 LiteRT-LM v0.20.0 中，任务层已改为只回退停止符之后的 token（9.5.2 节），Mac GPU 合成负载开启 MTP 时可正常完成（不再像早期版本那样陷入死循环）。

drafter 在引擎销毁时以 INFO 级别打印 `MTP Drafter - Success rate`，即被接受的草稿数除以草稿总数。一个进程里的两次请求输出相同，这个比例覆盖两次请求。每轮的草稿数与接受数只在 VLOG(1) 输出，逐轮的记录由编译期常量关闭，本书都没有采集。回答的文字另存，用于比较开关 MTP 的输出。

`mac_ch9_profile.py` 拆分一轮 MTP 的耗时，不改动运行时。每个进程先建引擎，打印一行标记后发出一次请求。主进程等 prefill 结束，用 macOS 的 `sample <pid> <秒数> 1` 每 1 ms 记录一次调用栈，再统计执行线程处于 `LlmLiteRtMtpDrafter::Draft` 及其子函数中的采样数。

手机 GPU 的代码题回答约 1480 个 token，关闭 MTP 时一次请求的 decode 耗时较长，第二次请求落在 GPU 降频之后（第 7 章）。表 9-1 这一行取第一次请求并扣除首次使用采样器时的一次性开销。

本书 LiteRT-LM v0.20.0 记录位于 `data/v0.20.0/` 下的 `mac-e2b-ch9-mtp-v0.20.0` 与 `android-e2b-ch9-mtp-v0.20.0`（早期死循环诊断归档仍保存在 `data/static/` 与 `2026-09-30/`），结果写在第 9 章。
