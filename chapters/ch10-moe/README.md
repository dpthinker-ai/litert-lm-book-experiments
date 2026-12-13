# 第 10 章：MoE 单算子、导出、路由分布与 26B-A4B 实测

> 运行前请先完成 [环境配置与模型准备](../../docs/setup-and-build.md)。以下命令默认在仓库根目录执行。

本节对应第 10 章。前四小节用小型合成模型或导出产物检验专家算子，后五小节运行完整的 Gemma 4 26B-A4B GPU 产物。LiteRT-LM v0.20.0（锁定 `LITERT_REF = bf49eb62`、`ML_DRIFT_COMMIT = e9229fa8`）的全量复测记录保存在 `data/v0.20.0/` 下的 `moe-layer-v0.20.0-recheck/`、`moe-export-v0.20.0-recheck/`、`moe-gpu-v0.20.0-recheck/`、`moe-scale-v0.20.0-recheck/`、`moe-memory-v0.20.0-recheck/` 与 `moe-26b-v0.20.0/`；早期历史归档保留在 `data/moe-synthetic/`（不覆盖）。离线复算总入口：`python3 derive/recompute_v020.py`。

### 独立 C ABI 与 Metal 动态库构建（v0.20.0 GPU 路径前置）

LiteRT-LM v0.20.0 的 PyPI 动态库 `liblitert-lm.dylib` 仅导出 `litert_lm_*` 符号而隐藏内部 `LiteRt*` 符号。复现 `moe_layer_check.py`、`moe_export_check.py`、`moe_gpu_check.py`、`moe_scale_check.py` 需在锁定提交 `95df4c2a`（依赖 `LITERT_REF = bf49eb62406d15948261a840c9dcd8e4f13b478c`、`ML_DRIFT_COMMIT = e9229fa80c4a99f1855721aec8282f7f4ce86fe4`）的 `LiteRT-LM` 源码树中构建以下目标：

```bash
bazel build -c opt \
  @litert//litert/c:litert_runtime_c_api_shared_lib \
  @litert//litert/c/options:litert_gpu_options \
  @litert//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator_dylib
```

产出路径分别为：
- `bazel-bin/external/litert/litert/c/libLiteRt.dylib`
- `bazel-bin/external/litert/litert/runtime/accelerators/gpu/libLiteRtMetalAccelerator.dylib`
- `bazel-bin/external/litert/litert/c/options/liblitert_gpu_options.a`

在 Apple Silicon Mac 上切回配套实验仓根目录。把 `--bin` 改为上一步的 Bazel 输出目录，`A` 须指向尚不存在的目录。

```bash
A="$PWD/tmp/litert-v020-mac-capi"
python3 chapters/ch10-moe/build_metal_capi.py \
  --bin ../LiteRT-LM-v0.20.0/bazel-bin --out "$A"
```

脚本将运行库和 Metal 加速库复制到 `$A`，用 `-reexport_library` 重新导出运行库符号，用 `-force_load` 加载 GPU 选项静态库，并链接 LiteRT 选项编码器、TOML 解析器和 Abseil 依赖。随后脚本检查包装库的关键符号并打印三个动态库的 SHA-256。下列哈希标识归档时使用的文件。重新链接的包装库哈希可能不同，复验时请同时核对 13 项测试的分类和数值误差。

纯 CPU 脚本可传 `$A/libLiteRt.dylib`。GPU 与路由脚本须设置 `export DYLD_LIBRARY_PATH="$A"` 并传入 `--library "$A/libLiteRtWithGpuOptions.dylib"`。

> **归档元数据勘误与构建映射**：本仓 `data/v0.20.0/moe-layer-v0.20.0-recheck/report.json` 与 `data/v0.20.0/moe-gpu-v0.20.0-recheck/report.json` 保留原始运行记录（不覆盖历史产物），其中的静态字符串字段仍遗留早期脚本字面量 `9fe5be45...`，实际执行库均由 `v0.20.0` 锁定依赖 `bf49eb62` 构建，可按 `library_sha256` 独立核验：
> - `libLiteRt.dylib`：`fdca048ba1c56313d4bbeb637c012ae4106f68e8f9aac81443ff0435a635f83f`
> - `libLiteRtWithGpuOptions.dylib`：`7654fc2f876d10f07e62819bc6f45bb0eb6d5e302e7f341d5592e69e3cb86664`
> - `libLiteRtMetalAccelerator.dylib`：`e77a99bd826132b20788c22c105f9265cce442b98543c0adc846c6bd7a671691`
> - 独立导出器 `litert-torch` 源码提交：`d592a2f09da4839ea34daaef92e53e638b57090a`（仅用于生成导出测试图，与运行时内核锚点 `bf49eb62` 区分）。
> 当前仓库脚本已同步更新为 `bf49eb62406d15948261a840c9dcd8e4f13b478c`。

### CPU 单算子验证

第 10 章的最小实验直接构造专家算子，使用公共 LiteRT C ABI 执行。它绕过完整模型导出，只验证 CPU 小张量的数值与拒绝行为。以下命令使用上一步准备的 `$A/libLiteRt.dylib`。

```bash
uv venv tmp/moe-venv --python 3.12
uv pip install --python tmp/moe-venv/bin/python \
  numpy==2.4.3 flatbuffers==25.12.19 tflite==2.18.0
tmp/moe-venv/bin/python chapters/ch10-moe/moe_layer_check.py \
  --library "$A/libLiteRt.dylib" \
  --output tmp/moe-layer-recheck
```

脚本为每个案例启动新进程，保存序列化模型、输入、期望输出、实际输出和原生日志。预期数值案例须完成 `LiteRtRunCompiledModel` 并满足容差；预期被拒绝的案例须得到可定位的 API 错误，进程崩溃或采集异常单独记为失败。`--quick` 只运行第一个案例，不能替代完整 26 例验证。

要检验完整模型导出，应另行固定转换器、原始模型和导出配置，并执行真实产物。将 CPU 单算子的通过结果推广到 GPU 或完整 `.litertlm` 模型之前，还要核对 10.6 节的布局、量化元数据、激活函数与后端覆盖范围。

### 真实导出与容器核查

本小节复现 10.7 节的小型专家模块导出实验，适用于 macOS arm64。导出器从冻结源码安装，CPU 执行复用上一小节的环境和公共 C ABI 脚本。先准备干净的源码目录和独立依赖环境：

```bash
git clone https://github.com/google-ai-edge/litert-torch.git tmp/litert-torch-moe
git -C tmp/litert-torch-moe checkout --detach d592a2f09da4839ea34daaef92e53e638b57090a
uv venv --python 3.12.13 tmp/moe-export-recheck-venv
uv pip install --python tmp/moe-export-recheck-venv/bin/python \
  -r data/moe-synthetic/moe-export/requirements-macos.txt
uv pip install --python tmp/moe-export-recheck-venv/bin/python \
  --no-deps tmp/litert-torch-moe
tmp/moe-export-recheck-venv/bin/python chapters/ch10-moe/moe_export_check.py \
  --source tmp/litert-torch-moe --worker-python tmp/moe-venv/bin/python \
  --library "$A/libLiteRt.dylib" \
  --output tmp/moe-export-recheck
```

输出目录必须尚不存在。脚本导出 FP32 / INT8、1 / 2 token 的四份原始产物，再分别建立只改变激活属性的诊断副本。所有 CPU 调用在独立进程执行，结果分别与 PyTorch、精确 GELU、tanh-GELU 比较。脚本退出码为 0 只表示八次调用均完成；数值是否一致须核对 `report.json` 中各项 `matches`。

依赖清单固定了本次安装的 nightly 包；版本号与环境完整保存在报告中。本次 `uv pip check` 对 backports-strenum 的 Python 版本声明报错，报错原文保存在报告中。若对应发行文件已不可取得，或安装工具拒绝该组合，应记录新的依赖组合并重新核查。该脚本不导出完整语言模型，也不运行 GPU 或性能测试。

容器核查复用导出环境锁定的 `litert-lm-builder==0.17.0`。该版本对应读取模型头的工具，完整模型推理使用独立环境中的 `litert-lm==0.20.0`。

```bash
tmp/moe-export-recheck-venv/bin/python chapters/ch10-moe/moe_model_header.py \
  --output tmp/moe-model-header-recheck
```

脚本固定模型仓库提交，只读取两份产物各自的前 32768 字节，并检查 HTTP Range 响应。报告区分本地头部哈希与发布方提供的完整文件哈希。读取元数据不创建推理引擎，也不验证完整权重、输出或运行内存。原始记录在 `data/moe-synthetic/` 下的 `moe-export/` 与 `moe-model-header/`。

### GPU 覆盖与精度对照

本小节使用前两小节准备的两套 Python 环境，复用本书记录中的四份原始导出产物和一份激活诊断副本。采集器校验来源文件哈希后复制到新目录；每次调用均由第一小节的执行环境加载包装库 `$A/libLiteRtWithGpuOptions.dylib`。

```bash
export DYLD_LIBRARY_PATH="$A"
tmp/moe-export-recheck-venv/bin/python chapters/ch10-moe/moe_gpu_check.py \
  --exports data/v0.20.0/moe-export-v0.20.0-recheck \
  --worker-python tmp/moe-venv/bin/python \
  --library "$A/libLiteRtWithGpuOptions.dylib" \
  --output tmp/moe-gpu-recheck
```

输出目录必须尚不存在。13 项测试包含 CPU 对照、WebGPU 默认与显式精度、自动 GPU、预期不受支持的产物，以及普通 ADD 对照。报告同时保存实际调用记录、非 CPU 加速覆盖接口和 Metal 设备日志；仅完成环境注册或模型解析不计为 GPU 执行成功。

`MATCH` 表示按指定容差通过比较；`NUMERICAL_MISMATCH` 表示执行完成但数值超出容差；`API_REJECTED` 表示原生 API 返回非零状态。进程崩溃、超时或缺少调用记录均单独记为采集失败，不混入 API 拒绝。退出码为 0 仅表示未发生采集异常或未确认的 GPU 覆盖，仍须逐项查看结果。

在 `v0.20.0` 锁定内核（`LITERT_REF = bf49eb62`）下，`moe_experts_parser.cc`（267–277 行）同时接受 `gelu` 与 `gelu_tanh` 两种写法（GPU 侧均按 tanh 近似执行）。本次 13 项实测（脚本请求参数为 `webgpu`，运行日志确认由原生 Metal 加速）中：`MATCH` 有 **4 项**（`fp32-t1`、`fp32-t2`、`fp32-t2-diagnostic-tanh` 的显式 FP32 运行，最大绝对误差 `9.54e-7` / `4.77e-7` / `4.77e-7`，以及 `add-control` 对照）；`API_REJECTED` 有 **2 项**（仅两份 `litert-torch` 导出的 INT8 产物返回 504，日志明确指出门控权重缺少对称量化元数据）；其余 **7 项** 为 `NUMERICAL_MISMATCH`（2 组受精确 `gelu` 语义错位影响的 CPU 对照，以及 5 组默认 FP16 模式的 Metal 运行，误差约 `4.96e-3`）。原始记录在 `data/v0.20.0/moe-gpu-v0.20.0-recheck/`，结果写在 10.7 节。

### 单层规模与路由对照

沿用第一小节的执行环境，设置 `DYLD_LIBRARY_PATH="$A"` 并传入包装库 `libLiteRtWithGpuOptions.dylib`。运行：

```bash
export DYLD_LIBRARY_PATH="$A"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  tmp/moe-venv/bin/python chapters/ch10-moe/moe_scale_check.py \
  --library "$A/libLiteRtWithGpuOptions.dylib" \
  --output tmp/moe-scale-recheck
```

输出目录必须尚不存在。脚本固定随机种子，重建 16 组 FP32 合成模型，再以随机排列的顺序运行 CPU、GPU 各 3 个进程。每个进程预热 3 次、计时 12 次，每次回读都检查数值。`--pilot` 只运行两个形状用于核对环境，不可替代完整测试批次。模型文件未加入版本库，重建后应与本书记录的 `fixture.json` 中的 SHA-256 对照。当前采集入口实时读取硬件信息；实际原始采集脚本另存为 `collector-at-run.py`，其硬件字段与本机一致。

报告中的 `valid` 同时要求调用完成、数值通过、无后端验证错误，GPU 还要求 Metal 日志和加速覆盖接口确认（脚本请求参数 `webgpu`，`v0.20.0` 实测由原生 Metal 加速）。计时口径为每进程预热 3 次、测量 12 次，取 3 个新进程各自中位数的中位数，包含等待完成与输出读回（对应第 10 章表 10-4），原始记录在 `data/v0.20.0/moe-scale-v0.20.0-recheck/`。该目录下 16 组合成模型 `.tflite` 合计约 377 MB，已在 `.gitignore` 中排除；运行上述 `moe_scale_check.py` 命令可按固定种子确定性重建并核对各子目录 `fixture.json` 中的 SHA-256。进程 RSS 不是 GPU 内存；选中专家并集的权重字节也不是实测访存量。

### 完整模型的重复生成与流式计数

完整 GPU 产物取自 `litert-community/gemma-4-26B-A4B-it-litert-lm` 的提交 `7228819fa9580751b57b41a93ee54d5c08c4e001`（先按第一节完成 Hugging Face 登录，文件大小 15786524672 字节，约 14.70 GiB），并在独立 `litert-lm==0.20.0` Python 环境中运行（`generation`、`context`、`multiturn`、`memory` 均已适配 v0.20.0 C API 1.0/1.1 回调；历史 `data/moe-synthetic/moe-full-model/requirements-macos.txt` 仅保留作早期 `0.17.0` 归档，不用于当前 v0.20.0 主线）：

```bash
mkdir -p tmp/moe
curl -L -o tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  "https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/resolve/7228819fa9580751b57b41a93ee54d5c08c4e001/gemma-4-26B-A4B-it-gpu.litertlm"
shasum -a 256 tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm
uv venv --python 3.12 tmp/moe-v020-venv
uv pip install --python tmp/moe-v020-venv/bin/python 'litert-lm==0.20.0'
```

`moe_generation_check.py` 显式开启 benchmark，直接记录 C API 流事件并读取会话运行时计数。英文配置为：

```bash
tmp/moe-v020-venv/bin/python chapters/ch10-moe/moe_generation_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-stream-english-r1 --cache tmp/moe-stream-english-cache-r1 \
  --context 128 --output-tokens 32 --repeats 3 --timeout 180 \
  --prompt 'In one short sentence, explain what RAM stores.'
```

同一命令使用不同输出和缓存目录运行三次，得到三个独立进程、每进程三个新会话。中文组只运行一个进程，把最大上下文长度改为 256、输出上限改为 96，提示词改为“请用两句话解释 RAM 和 SSD 的区别。”。每次都使用新目录；不并行启动完整模型，以免模型之间争用内存。

保护条件为 critical 内存压力立即停止、进程 RSS 上限 18 GiB、总时限 180 秒。采集器保存初始化前的内存状态，以及生成期间的逐次流事件；事件时间戳在进入消费队列之前记录。只有无错误的终态事件、非空文本、运行时 decode 计数至少为 2、会话及引擎关闭、进程正常退出共同满足，才计为完整多 token 生成；后端验证错误另行归类。

采集完成后，用只读汇总器从 `report.json`、`worker.json`、流事件和日志复算，不以已有 `summary.json` 为输入。它只依赖 Python 标准库；传入三个单次运行目录即可合并同条件结果：

```bash
python3 chapters/ch10-moe/moe_generation_report.py \
  tmp/moe-stream-english-r1 tmp/moe-stream-english-r2 \
  tmp/moe-stream-english-r3 --output tmp/moe-stream-summary.json
```

输出文件必须尚不存在，且位于输入目录之外。v0.20.0 的完整模型时延与吞吐见 `data/v0.20.0/moe-26b-v0.20.0/summary.json`，分阶段内存见 `data/v0.20.0/moe-memory-v0.20.0-recheck/`。以下命令仅汇总早期归档的七个实验目录。

```bash
python3 chapters/ch10-moe/moe_generation_report.py \
  data/moe-synthetic/moe-full-model-retry \
  data/moe-synthetic/moe-context \
  data/moe-synthetic/moe-context-2048 \
  data/moe-synthetic/moe-context-4096 \
  data/moe-synthetic/moe-long-output \
  data/moe-synthetic/moe-multiturn \
  data/moe-synthetic/moe-memory \
  --output tmp/moe-archive-recomputed.json
```

汇总按模型与库哈希、设备、运行配置、提示词以及首次 / 后续请求分组。进程数与请求数分别列出，同一进程的多次请求不计为独立进程重复；内存采集单列为 `memory_groups`，不混入性能统计，吞吐沿用运行时 benchmark 记录，不从文本回调数推算。记录目录中有清单时，先核验其中的文件哈希；新采集目录没有清单时标为 `not_present`，仍须通过运行记录中的文件哈希检查。缺失、损坏或未完成的运行列入 `errors` 并排除，命令以状态码 2 退出。查看结果时，将每个引擎的首次请求与后两个会话分别统计：`first_text_callback_seconds` 是客户端可见文本到达时间，benchmark 中的 TTFT 与初始化字段有不同定义（见第 3 章）；每次回调不保证对应一个 token，GPU 独占内存也不能从完整模型文件大小或进程 RSS 推算。

### 完整模型的最大上下文长度与实际输入

沿用上一小节的环境与完整 GPU 文件。第一组先用 `moe_generation_check.py` 保持英文短提示词和输出上限 32，将最大上下文长度分别设为 512、1024、2048、4096；每项仍运行三个新会话，并分别指定新的输出和缓存目录，这一步只改变最大上下文长度，实际输入长度读取运行时 prefill 计数。第二组改用 `moe_context_check.py` 构造接近最大上下文长度的长材料输入：脚本把识别码放在开头，用带编号的说明逐条填充原始 token 预算，最后添加问题；原文和分词 ID 分别保存为 `prompt.txt`、`prompt-tokenization.json`，构造与分词均不计入生成耗时。预算不含对话格式，脚本要求原始预算、输出上限与为对话格式留出的 32 个 token 之和不超过最大上下文长度（这 32 个 token 只是预留余量，运行后仍须核对实际 prefill 与最大上下文长度）。本次四组原始计数为 384、896、1920、3968，运行时 prefill 位置数分别为 397、909、1933、3981。长材料输入的采集命令如下（原始预算 384、输出上限 64）：

```bash
tmp/moe-v020-venv/bin/python chapters/ch10-moe/moe_context_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-context-notes-512 --cache tmp/moe-context-notes-cache-512 \
  --context 512 --input-tokens 384 --output-tokens 64 --repeats 3 --timeout 180
```

其余材料测试按 `--context / --input-tokens` 配置为 1024/896、2048/1920、4096/3968，每项均使用新目录，输出上限保持 64。按最大上下文长度 512、1024、2048、4096 的顺序，每档先测短输入、再测材料，八项串行执行，保护阈值与上一小节相同。生成完成条件沿用上一小节；识别码检查是独立字段，不决定 `GENERATION_COMPLETED`。查看 `answer_contains_marker` 后，还要核对完整回答是否与材料相符；这个固定材料任务不代替系统性质量测试，早期记录在 `data/moe-synthetic/` 下以 `moe-context` 开头的目录。

### 完整模型的较长输出

复用“重复生成与流式计数”小节的环境、完整 GPU 文件与 `moe_generation_check.py`。固定最大上下文长度 4096，提示词明确要求较长教程：

```bash
tmp/moe-v020-venv/bin/python chapters/ch10-moe/moe_generation_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-long-128 --cache tmp/moe-long-cache-128 \
  --context 4096 --output-tokens 128 --repeats 3 --timeout 180 \
  --prompt 'Write a technical tutorial of at least 600 words explaining how RAM and SSD differ. Discuss volatility, capacity, access latency, bandwidth, virtual memory, and why both are needed. Use complete paragraphs and concrete examples.'
```

第二组只将输出上限改为 256，另用新的输出和缓存目录，两组串行执行。先核对每次实际 decode 计数是否达到目标，再检查完整原文是否自然结束。本次均达到上限并截在句中；无错误的终态事件不能作为文章自然收尾的判据。首次请求和后两个新会话分别统计，v0.20.0 的结果见上述 `summary.json` 中的 `long_ctx4096_out128` 和 `long_ctx4096_out256`，早期记录在 `data/moe-synthetic/moe-long-output/`。

### 完整模型的多轮状态更新

沿用相同环境与模型，使用 `moe_multiturn_check.py`。脚本固定三个独立会话、每个会话六轮，同一会话的六轮之间保留会话对象。每轮发送前检查当前会话计数、该轮原始 token 数、输出预算及为对话格式留出的 32 个 token 之和是否超过最大上下文长度；运行后核对前后计数与增量指标，不能把这 32 个 token 当作实际格式开销。各轮要求模型更新的状态字段写在脚本中，`state_matches` 是完整 JSON 字典比较，与生成及清理完成状态分开记录。保护条件沿用“重复生成与流式计数”小节，输出和缓存目录必须为新目录；逐轮首文本时间读取 `first_text_callback_seconds`，运行时 TTFT 字段对应会话首轮，后续轮次不能直接使用它。核对下一轮是否接续上一轮的会话计数，并在三个会话之间确认计数重新从 0 开始。采集命令如下：

```bash
tmp/moe-v020-venv/bin/python chapters/ch10-moe/moe_multiturn_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-multiturn --cache tmp/moe-multiturn-cache \
  --context 4096 --output-tokens 64 --repeats 3 --timeout 180
```

### 完整模型的分阶段进程内存

沿用“重复生成与流式计数”小节的 Python 环境、完整 GPU 文件和保护条件，使用 macOS 自带的 libproc 与 vmmap。脚本固定最大上下文长度 4096、材料原始预算 3968、输出上限 64，以及两个新会话：先短输入，再材料输入。阶段表的字节数通过 `proc_pid_rusage` 读取，结构定义对应本机 macOS SDK 的 `sys/resource.h` 中 `rusage_info_v0`，调用声明在 `libproc.h`。

```bash
tmp/moe-v020-venv/bin/python chapters/ch10-moe/moe_memory_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-memory-r1 --cache tmp/moe-memory-cache-r1
```

使用新目录串行执行三次，最大上下文长度与输入不变。核对 `memory_stages` 的九个阶段、实际计数、完整响应和清理状态，四份 vmmap 记录的返回码各须为 0，采集错误单独归类。RSS 与 footprint 分别取三个进程同阶段的中位数；libproc 先于 vmmap，二者采集时刻不同且口径重叠。生成阶段包含 prefill 与 decode，由于内存采集会扰动执行，时延不纳入性能对照（v0.20.0 的记录在 `data/v0.20.0/moe-memory-v0.20.0-recheck/`，早期记录在 `data/moe-synthetic/moe-memory/`，结果写在 10.7 节）。三次新采集结果也可交给“重复生成与流式计数”小节的汇总器：

```bash
python3 chapters/ch10-moe/moe_generation_report.py \
  tmp/moe-memory-r1 tmp/moe-memory-r2 tmp/moe-memory-r3 \
  --output tmp/moe-memory-recomputed.json
```
