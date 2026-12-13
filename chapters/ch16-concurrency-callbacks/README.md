# 第 16 章：并发取消、回调线程与 QoS

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 16 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。脚本在 Mac 上计时，要接交流电，并且不同时运行其他重负载。`mac_threads.py` 与 `mac_callback_threads.py` 均已按 LiteRT-LM v0.20.0 的 C API 1.0/1.1 签名（`LiteRtLmStatusCode` 与输出参数）直接调用异步 C 接口。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch16-concurrency-callbacks/mac_threads.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-ch14-threads-v0.20.0
# v0.20.0 取消与慢回调原始记录见 mac-e2b-ch14-threads-v0.20.0/summary.json、mac-e2b-callback-threads-v0.20.0/summary.json 与 mac-e2b-callback-qos-v0.20.0/result.json（早期单章脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

`mac_threads.py` 用 LiteRT-LM v0.20.0 的 Python 与 C 接口，CPU 8 线程，最大上下文长度 4096。每个进程建一个 Engine，先做一次预热请求，再测一项；三项各测 3 个进程。

- prefill 取消：Session 在工作线程上 prefill 3072 个 token，主线程在 prefill 开始 0.31 s 后调用 `cancel_process`，记录阻塞调用何时返回、是否抛出异常。此前先在新的 Session 上完整 prefill 一次同样的输入作为对照。
- decode 取消：短提示词 prefill 之后，用 C 接口 `litert_lm_session_run_decode_async` 注册只记录时间的回调；decode 开始 1.0 s 后取消，记录最后一次回调的时间与错误。
- 回调等待：同样经 C 接口注册回调，每段文本分别等待 0、5、20 ms，输出上限 128 个 token。decode 吞吐按第一段与最后一段文本之间的间隔计算。表 16-5 取自下面的拆分批次，这一项的读数正文不引用。

第 16 章另引用第 13 章的内存读数与缓存文件列表，采集方法见第十三节。

本书 LiteRT-LM v0.20.0 记录为 `data/v0.20.0/mac-e2b-ch14-threads-v0.20.0`，结果写在第 16 章。

慢回调的拆分另用两个脚本：

```bash
tmp/v0.20.0-venv/bin/python chapters/ch16-concurrency-callbacks/mac_callback_threads.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-callback-threads-v0.20.0
tmp/v0.20.0-venv/bin/python chapters/ch16-concurrency-callbacks/mac_callback_qos.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-callback-qos-v0.20.0
```

`mac_callback_threads.py` 的预热、提示词与输出上限同上，在每段文本的回调进入与返回时各记一次时间，原始时刻按行存入清单。相邻两段文本的间隔等于本次回调耗时加上两次回调之间执行线程推进一步生成的耗时，每个进程内取平均，两部分可以直接相加。回调中的等待分两种：Python 的 `time.sleep`，与同样时长的忙等，各取 5 ms 与 20 ms。CPU 取 1 与 8 个线程，各 3 个进程，表 16-5 取 8 个线程。

`mac_callback_qos.py` 读取三种线程的 QoS 等级（`qos_class_self`）：Python 主线程、Python 创建的线程与执行线程。它在这三处各测 `time.sleep` 的实际时长，另用 `taskpolicy -l 0 -t 0` 与 `taskpolicy -l 5` 启动子进程，重测主线程。三处 sleep 5 ms 的中位数都约 7.5 ms。sleep 20 ms 在两个 Python 线程上为 26 到 27 ms（10% 到 90% 分位约 23.6 到 30.0 ms），在执行线程上为 30.0 ms；两种 taskpolicy 设置下结果相同。执行线程的 QoS 等级为 DEFAULT，主线程为 USER_INTERACTIVE。

本书 LiteRT-LM v0.20.0 记录为 `data/v0.20.0/` 中的 `mac-e2b-callback-threads-v0.20.0` 与 `mac-e2b-callback-qos-v0.20.0`，原始记录分别见 `mac-e2b-callback-threads-v0.20.0/summary.json` 与 `mac-e2b-callback-qos-v0.20.0/result.json`（早期单章脚本已归档至 `derive/legacy/ch15_numbers.py`）。
