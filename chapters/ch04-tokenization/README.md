# 第 4 章：分词、聊天模板与词表

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 4 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。实验只在 Mac 上用 PyPI 发布的 `litert-lm==0.20.0` 分词、渲染模板，另做少量生成，不计时，所以与供电状态无关。

```bash
tmp/v0.20.0-venv/bin/python chapters/ch04-tokenization/ch4_tokens.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out /tmp/ch4-tokens-recheck
tmp/v0.20.0-venv/bin/python common/e2b_vocab.py tmp/e2b/gemma-4-E2B-it.litertlm \
  data/v0.20.0/mac-e2b-tokens-v0.20.0/vocab.json
tmp/v0.20.0-venv/bin/python chapters/ch04-tokenization/e2b_llm_metadata.py tmp/e2b/gemma-4-E2B-it.litertlm \
  data/v0.20.0/e2b-llm-metadata.json
# 离线核对：表 4-1/4-2/4-3 原始记录位于 data/v0.20.0/mac-e2b-tokens-v0.20.0/tokens.json（早期单章脚本已归档至 derive/legacy/）
python3 derive/recompute_v020.py
```

`ch4_tokens.py` 用 `Engine.tokenize` 数 token，即引擎自带的 tokenizer。它先逐条切分对照文本，再把每条文本按第一轮渲染模板，数渲染后的 token。GB 2312 一、二级汉字与几个罕见字符逐个切分，并对第 4 章开头的示例句（“为什么手机上运行的语言模型……”）逐个记下切分出的 token。随后把同一示例句经不带模板的 Session 送入三次，prefill 与 decode 的 token 数从 benchmark 记录读出。最后在 CPU 上做一次两轮对话，记下每轮渲染出的增量文本与会话的 token 数。模板渲染调用 `Conversation.render_message_to_string`，它返回运行时这一轮实际 prefill 的文本。生成用 Python 接口的默认采样配置，两次运行的输出相同。

`e2b_vocab.py` 不运行模型。它按 `.litertlm` 的文件头找到 SP_Tokenizer 分段，按 SentencePiece 的 protobuf 格式解析每个条目的类型与文字。然后统计字节、控制、用户定义等类型，以及含汉字、纯汉字、纯 ASCII 字母的条目数。训练配置中的算法（BPE）、字节回退与数字逐位切分也从这一分段读出。

`e2b_llm_metadata.py` 同样不运行模型。它按文件头找到 LlmMetadataProto 分段，用 litert_lm_builder 自带的 `llm_metadata_pb2` 解析，记下已设置的字段、起始与停止 token、有无采样参数，以及聊天模板的字符数。

对照文本共 12 组，由本书自拟，存于 `chapters/ch04-tokenization/ch4_parallel_zh_en.json`。第 10 组以英文为先写版本，其余以中文为先写版本；第 11、12 组取自本书第 5 章与第 2 章，去掉了交叉引用。下表末列为纯正文的 token 数（不含模板标记与 BOS）：

| 编号 | 类别 | 源语种 | 中文 | 英文 | token（中 / 英） |
|---:|---|---|---|---|---:|
| 1 | 日常请求 | 中文 | 帮我把这句话改得更礼貌一些：明天的会我去不了，改到下周吧。 | Help me make this sentence more polite: I can't make it to tomorrow's meeting, let's move it to next week. | 23 / 29 |
| 2 | 日常请求 | 中文 | 今天北京会下雨吗？我下午要出门，需要带伞吗？ | Will it rain in Beijing today? I'm going out this afternoon. Do I need to bring an umbrella? | 17 / 23 |
| 3 | 日常请求 | 中文 | 我的手机最近耗电特别快，充满电也撑不到晚上。可能是什么原因？请给出几个排查步骤。 | My phone's battery has been draining very fast lately; even a full charge doesn't last until evening. What could be the cause? Please give a few troubleshooting steps. | 26 / 36 |
| 4 | 日常请求 | 中文 | 我下个月要去杭州玩三天，预算两千元左右。请帮我安排一个行程，包括住宿、交通和必去的景点。 | I'm going to Hangzhou for three days next month with a budget of about 2,000 yuan. Please plan an itinerary for me, including accommodation, transportation, and must-see sights. | 30 / 42 |
| 5 | 办公写作 | 中文 | 用三句话总结下面这封邮件的要点，并列出需要我回复的问题。 | Summarize the main points of the email below in three sentences, and list the questions I need to reply to. | 20 / 23 |
| 6 | 办公写作 | 中文 | 请帮我写一封简短的回信：感谢对方寄来的样品，我们下周二之前会完成测试，并把结果发给他们。 | Please write a short reply for me: thank them for the samples they sent; we will finish testing before next Tuesday and send them the results. | 33 / 29 |
| 7 | 编程 | 中文 | 写一个 Python 函数，统计一段文本中每个单词出现的次数，并按次数从高到低排序。 | Write a Python function that counts how many times each word appears in a piece of text and sorts the words by count from high to low. | 23 / 28 |
| 8 | 数字与日期 | 中文 | 2026 年 9 月 28 日下午 3 点 45 分，气温 23.5 °C，相对湿度 68%，东北风 3 级。 | At 3:45 p.m. on September 28, 2026, the temperature was 23.5 °C, the relative humidity was 68%, and there was a force-3 northeast wind. | 44 / 51 |
| 9 | 新闻 | 中文 | 地铁 19 号线将于明年年底开通，全长约 22 公里，设 16 座车站。开通后，从城东到机场的通勤时间预计缩短 20 分钟。 | Metro Line 19 is scheduled to open at the end of next year. It will be about 22 kilometers long with 16 stations. Once it opens, the commute from the east side of the city to the airport is expected to be 20 minutes shorter. | 49 / 57 |
| 10 | 本书 3.4 节的请求 | 英文 | 解释为什么在手机上运行的语言模型需要比模型文件更多的内存。讨论模型权重、键值缓存、临时张量，以及加载模型与生成文本的区别。用浅显的中文写三个短段落，总共约 300 字。不要使用列表或表格。 | Explain why a language model running on a phone needs more memory than the model file size. Discuss model weights, the key-value cache, temporary tensors, and the difference between loading a model and generating text. Use plain English in three short paragraphs, approximately 150 words in total. Do not use a list or a table. | 62 / 68 |
| 12 | 技术段落（中英混排） | 中文 | 这段等待的大部分时间花在 prefill 上。prefill 指模型开始生成之前处理提示词的阶段：为提示词中的 token 算出 K/V，写入 KV cache。在 LiteRT-LM 里，prefill 不生成输出 token。提示词的最后一个 token 留给第一个 decode step 处理，第一个输出 token 由这一步生成。 | Most of this wait is spent in prefill. Prefill is the stage in which the model processes the prompt before it starts generating: it computes K/V for the tokens in the prompt and writes them into the KV cache. In LiteRT-LM, prefill does not generate output tokens. The last token of the prompt is left for the first decode step, which generates the first output token. | 74 / 81 |
| 13 | 技术段落（中英混排） | 中文 | 模型文件里有两类查找表。token embedding 表把 token id 换成 1536 维的向量，以 INT2 存储，占 100.7 MB。逐层 embedding 表每层一张，共 35 张，以 INT4 存储，合计 1174 MB。每个 token 从每张表各读一行，共读不到 5 KB。 | The model file holds two kinds of lookup tables. The token embedding table maps a token id to a 1536-dimensional vector; it is stored in INT2 and takes 100.7 MB. The per-layer embedding tables, one per layer and 35 in total, are stored in INT4 and take 1174 MB together. Each token reads one row from each table, less than 5 KB in all. | 88 / 94 |

本书记录为 `data/v0.20.0/mac-e2b-tokens-v0.20.0` 中的 `tokens.json` 与 `vocab.json`（与模型静态元数据 `data/static/e2b-llm-metadata.json`），结果写在第 4 章。
