# 第 6 章：采样分布、约束解码与空格对齐

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 6 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。实验只在 Mac 上用 PyPI 发布的 `litert-lm==0.20.0` 运行，不计时，所以与供电状态无关。第 6 章用到的手机数据取自第四节（NPU 分环节计时）与第五节（GPU 与 CPU 采样器、输出上限与文字回调）。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch06-sampling-constraints/ch6_sampling.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out data/v0.20.0/mac-e2b-sampling-v0.20.0
tmp/v0.20.0-venv/bin/python chapters/ch06-sampling-constraints/ch6_constrained_extra.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm \
  --sampling data/v0.20.0/mac-e2b-sampling-v0.20.0/sampling.json \
  --out data/v0.20.0/mac-e2b-sampling-v0.20.0/constrained-extra.json
# 离线复算第 6 章表 6-1 真机采样对照（Mac 采样与约束解码原始记录位于 data/v0.20.0/mac-e2b-sampling-v0.20.0/{sampling.json,constrained-extra.json}；早期制图脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

`ch6_sampling.py` 分四部分。第一部分统计下一个 token 的分布。把第 4 章的例子问题按模板渲染，接上默认输出的开头“手机上运行的语言模型”，送入不带会话模板的 Session。每次新建 Session、只生成 1 个 token，随机种子取 1 到 200。采样设置有五组：温度 1.0、0.5、2.0（top-k 1000、top-p 1.0），以及温度 1.0 下的 top-k 2 与 top-p 0.9；另运行一次默认配置。

第二部分对同一问题生成 40 个 token。比较的设置有默认配置、温度 0、只设温度 1.0，以及 top-k 40、top-p 0.95 在温度 0.3、1.0、1.5 下的输出，后三组用随机种子 1 到 10。温度 1.0 时种子 1 再运行一次，核对能否复现。

第三部分是 JSON 提取。12 句天气描述各用 Conversation 发送两次，约束关闭与打开（llguidance，`ResponseFormat.json`）各一次，输出上限 160 个 token，采样为默认配置。检查函数依次判断：能否直接按 JSON 解析，去掉 Markdown 代码块标记后能否解析，是否符合 schema，各取值是否与原句一致。第四部分逐个解码“𠮷”的 4 个字节 token 的前缀。

`ch6_constrained_extra.py` 为 6.3 节补充五项，采样均为默认配置：

- schema 允许日期与是否下雨取 null，12 句重新运行一次。
- 指令再加一句“句中没有给出的值填 null”，12 句再运行一次。
- 杭州一句不加约束的回答写到 `"rain":` 时，下一个 token 的 200 次抽样（温度 1.0，随机种子 1 到 200）。
- 约束下的空格。另拟两句城市名含英文空格的测试句（New York 与 San Francisco）各运行一次，其中一句再把城市限定为含空格的枚举值。另用正则要求两个小写单词、中间一个空格，输出上限 80 个 token。LiteRT-LM v0.20.0 在向 llguidance 注册词表前已还原 `▁` 与 `<0xXX>` 字节，上述含空格枚举与正则测试均正常通过。
- 词表条目的原文与计数，用 `e2b_vocab.py` 的读取函数从模型文件取出。

天气描述与期望取值如下，顺序为城市、日期、当天最高气温、是否下雨；“未给出”的取值不参与正误统计：

| 编号 | 句子 | 期望取值 |
|---:|---|---|
| 1 | 北京 2026 年 9 月 28 日，最高气温 23 度，傍晚有小雨。 | 北京、2026-09-28、23、是 |
| 2 | 上海 2026 年 10 月 3 日晴，最高 27 摄氏度。 | 上海、2026-10-03、27、否 |
| 3 | 2026 年 12 月 1 日哈尔滨最高气温零下 8 度，有小雪，没有下雨。 | 哈尔滨、2026-12-01、-8、否 |
| 4 | 广州，2026/07/15，最高温 34°C，午后雷阵雨。 | 广州、2026-07-15、34、是 |
| 5 | 成都 2026 年 11 月 20 日阴，气温 12 到 17 度。 | 成都、2026-11-20、17、否 |
| 6 | 深圳明天最高 30 度，可能有阵雨。 | 深圳、（未给出）、30、（未给出） |
| 7 | 杭州 2026 年 3 月 8 日，最高气温 15 度，全天小雨转中雨。 | 杭州、2026-03-08、15、是 |
| 8 | 西安 2026 年 5 月 1 日，最高气温 26 度，天气晴朗，无降水。 | 西安、2026-05-01、26、否 |
| 9 | 2026 年 8 月 9 日，重庆最高气温 39 度，夜间有雷阵雨。 | 重庆、2026-08-09、39、是 |
| 10 | 南京 2026 年 4 月 5 日，最高气温 20 度，当天下了雨。 | 南京、2026-04-05、20、是 |
| 12 | 天津 2026 年 1 月 10 日最低气温零下 6 度，最高 2 度，晴。 | 天津、2026-01-10、2、否 |
| 13 | 武汉 2026 年 9 月 1 日，气温 32 度，无雨；次日有雨。 | 武汉、2026-09-01、32、否 |

本书记录为 `data/v0.20.0/mac-e2b-sampling-v0.20.0` 中的 `sampling.json` 与 `constrained-extra.json`，结果写在第 6 章。

SM8750 手机上的对照用测试客户端 `decide_probe`，只经 C 接口调用未改动的运行时：

```bash
python3 chapters/ch07-kv-cache/android_npu_checks.py --serial <设备序列号> \
  --out data/v0.20.0/android-e2b-npu-checks-v0.20.0
python3 chapters/ch07-kv-cache/android_npu_checks.py --serial <设备序列号> --parts draw \
  --out data/v0.20.0/android-e2b-npu-checks-draw-v0.20.0
```

采样部分用三条提示词：前两条（“从 1 到 20 中随机选一个整数”“随便说一种水果”）要求只输出答案，第三条沿用第 4 章的示例问题（要求用两三句话回答）。温度 1.0、top-k 1000、top-p 1.0，只取第一个 token，各取 100 次。`sample` 在一个会话里 prefill 一次，存检查点，每次回滚后 decode 一个 token。它在 NPU 上第一次回滚就返回参数错误（7.5 节），所以另加 `draw`：每次新建会话，种子依次取 1 到 100。CPU 与 GPU 上两种做法的分布相近，例如水果题的“苹果”在 CPU 上都是 52 次。JSON 部分用上面 12 句与同一个 schema，每句新建一个 Conversation，开关约束各一次，输出上限 160 个 token；GPU 用通用包，NPU 用专用包。每次运行前按第二节的开始条件等待，运行后热状态都为 0。

本书记录为 `data/v0.20.0/android-e2b-npu-checks-v0.20.0`，汇总见 `ch06_numbers.py`。
