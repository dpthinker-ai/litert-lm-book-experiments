# 附录 C · 实验记录与复现

> 本附录汇总全书实验的环境、脚本与原始数据的位置。各章的实验条件与结果写在正文里，这里给出复现所需的命令、原始记录的目录，以及正文数字由哪个脚本算出。全书实测统一锚定 LiteRT-LM v0.20.0（第 11 章 Qwen4 调优沿用 nightly 版本，见该章说明），设备为一台 Mac（Apple M5 Pro）与一台 Qualcomm SM8750 手机；复现时须对齐设备、模型、后端与运行参数。

## 一、Mac 的环境与模型文件

Mac 上的实验使用 PyPI 发布的 `litert-lm==0.20.0`，装在书稿仓库内的独立虚拟环境 `tmp/v0.20.0-venv` 中；同版本的 `litert-lm-api` 与 `litert-lm-builder` 作为依赖一并装入。`PATH` 上的 `litert-lm` 可能来自另一次安装，版本未必相同。因此本附录中用到 LiteRT-LM Python 包的 Mac 命令，除另行注明外，都显式调用这个环境里的解释器或命令行程序。以下命令在书稿仓库根目录运行：

```bash
uv venv --python 3.12 tmp/v0.20.0-venv
uv pip install --python tmp/v0.20.0-venv/bin/python 'litert-lm==0.20.0'
tmp/v0.20.0-venv/bin/litert-lm --version
```

`--version` 应输出 `litert-lm, version 0.20.0`。全书的主模型是 litert-community 为 LiteRT-LM 转换的 Gemma 4 E2B，取自模型仓库 `litert-community/gemma-4-E2B-it-litert-lm` 的提交 b3ca0d2。CPU 与 GPU 用通用包，NPU 用为 SM8750 编译的专用包。对应的 Google Gemma 基础模型页面要求先接受许可；下载受限仓库前，还需通过 Hugging Face CLI 完成登录（运行 `hf auth login`）。两个包合计约 5.2 GiB，下载前需确认磁盘空间充足。

```bash
repo=https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm
rev=b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1
mkdir -p tmp/e2b tmp/bench-v0.20.0-e2b
curl -L -o tmp/e2b/gemma-4-E2B-it.litertlm "$repo/resolve/$rev/gemma-4-E2B-it.litertlm"
curl -L -o tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  "$repo/resolve/$rev/gemma-4-E2B-it_qualcomm_sm8750.litertlm"
shasum -a 256 tmp/e2b/gemma-4-E2B-it.litertlm tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm
ln tmp/e2b/gemma-4-E2B-it.litertlm tmp/bench-v0.20.0-e2b/model.litertlm
```

通用包大小为 2588147712 字节，SHA-256 为 `181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`。专用包大小为 3016294400 字节，SHA-256 为 `41dd675fbe735b6029012b5576a5716bac614fd8156de0128db4c9dff3cebd4e`。编译缓存默认写入模型文件所在目录；Mac 上的脚本读取硬链接 `tmp/bench-v0.20.0-e2b/model.litertlm`，使编译缓存落在单独的目录里。第 10 章的 26B-A4B 与第 15 章的向量/决策模型另有模型文件，分别见第十一节与第十五节。

`run` 与 `benchmark` 还接受 `--cache` 与 `--speculative-decoding`（选项定义见 `python/litert_lm_cli/common.py:191-211`）。`--cache` 决定后端编译产物的缓存方式：`disk` 把编译产物持久化到模型旁的缓存文件（CPU 为 `.xnnpack_cache`，GPU 由 ML Drift 分离输出 `_mldrift_program_cache.bin` 与 `_mldrift_weight_cache.bin`）；`memory` 只在内存中缓存，帮助文本注明该方式仅限 CPU 后端；`no` 关闭缓存，每次运行重新编译。不传该参数时沿用模型配置中的取值，配置也未设置时等同 `disk`。`--speculative-decoding` 在 LiteRT-LM v0.20.0 中改为接受 `on` / `off`（早期 `true` / `false` 写法已弃用）。切换缓存取值会改变初始化路径，比较 Init 时间时须固定该取值；第 3 章在手机上比较了文件缓存与关闭缓存（第五节缓存分组），并在客户端补测中加入了内存缓存。

## 二、从源码编译与手机端

需要 Bazel（经 Bazelisk 自动获取 7.6.1），各平台的前置条件与构建参数见源码仓库 `docs/getting-started/build-and-run.md`。取得源码并编译 CLI 演示程序：

```bash
git clone https://github.com/google-ai-edge/LiteRT-LM.git
cd LiteRT-LM
git checkout --detach v0.20.0
git lfs pull
bazel build //runtime/engine:litert_lm_main
bazel-bin/runtime/engine/litert_lm_main --backend=cpu --model_path=<你的模型>.litertlm
```

检出后 `git rev-parse HEAD` 应输出 `95df4c2a932b4917ace66fcfef6c154e8d2a6699`（依赖锁 `LITERT_REF = bf49eb62406d15948261a840c9dcd8e4f13b478c`，`ML_DRIFT_COMMIT = e9229fa80c4a99f1855721aec8282f7f4ce86fe4`），下文的“源码目录”即指这份检出。用 GPU 后端运行时，构建命令加 `--define=litert_runtime_link_mode=dynamic`，并把 `prebuilt/<平台>/` 下的动态库放到二进制同目录；macOS 默认构建使用 `ml_drift_webgpu_accelerator`（经 Dawn 转译到 Metal），如需尝试原生 Metal 后端，构建时加 `--//runtime/executor:gpu_accelerator=metal`。嵌入式或无 Bazel 的环境改用 CMake 超级构建，见 `docs/getting-started/cmake.md`。

### Android 构建与设备目录

SM8750 手机上的实验用同一份源码交叉编译两个目标。advanced CLI `litert_lm_advanced_main` 提供 benchmark、线程数、峰值内存与 NPU 参数；C API 动态库 `liblitert-lm.so` 供本节后面的测试客户端链接。宿主为 macOS 26.5，Android NDK 为 r28c（28.2.13676358），`adb` 须在 `PATH` 中。在源码目录执行：

```bash
export ANDROID_HOME="$HOME/Library/Android/sdk"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
git lfs pull --include="prebuilt/android_arm64/*"
bazel build --config=android_arm64 \
  --macos_sdk_version="$(xcrun --show-sdk-version)" \
  --define=litert_runtime_link_mode=dynamic \
  //c:litert-lm //runtime/engine:litert_lm_advanced_main
```

`--macos_sdk_version` 让 protoc 等宿主工具使用本机安装的 macOS SDK，本书构建时为 26.5。动态链接模式下，`litert_lm_advanced_main` 与 `liblitert-lm.so` 的启动依赖都包括 `libLiteRt.so` 与 `libGemmaModelConstraintProvider.so`（`llvm-readelf -d` 列出的 NEEDED 项）；GPU 运行时，进程还会加载 accelerator、sampler 与 `libwebgpu_dawn.so`。advanced CLI 的设备目录是 `/data/local/tmp/litertlm-v020/`，放入 10 个文件：advanced CLI（`bazel-bin/runtime/engine/litert_lm_advanced_main`）、`bazel-bin/external/litert/litert/c/libLiteRt.so`、`prebuilt/android_arm64/` 下的 7 个预编译库，以及 E2B 通用包 `model-e2b.litertlm`。7 个预编译库是 `libGemmaModelConstraintProvider.so`、`libLiteRtGpuAccelerator.so`、`libLiteRtOpenClAccelerator.so`、`libLiteRtWebGpuAccelerator.so`、`libLiteRtTopKOpenClSampler.so`、`libLiteRtTopKWebGpuSampler.so` 与 `libwebgpu_dawn.so`。推送并设置模型文件的修改时间：

```bash
export SERIAL=<设备序列号>
adb -s "$SERIAL" shell mkdir -p /data/local/tmp/litertlm-v020
adb -s "$SERIAL" push bazel-bin/runtime/engine/litert_lm_advanced_main \
  bazel-bin/external/litert/litert/c/libLiteRt.so prebuilt/android_arm64/*.so \
  /data/local/tmp/litertlm-v020/
adb -s "$SERIAL" push tmp/e2b/gemma-4-E2B-it.litertlm \
  /data/local/tmp/litertlm-v020/model-e2b.litertlm
adb -s "$SERIAL" shell touch -m -d 2026-08-31T13:48:36.500 \
  /data/local/tmp/litertlm-v020/model-e2b.litertlm
adb -s "$SERIAL" shell stat -c %y /data/local/tmp/litertlm-v020/model-e2b.litertlm
```

设备序列号可用 `adb devices -l` 查询，本附录后续命令里的 `$SERIAL` 都指这台手机。最后两条命令把模型文件的修改时间改成非整秒并核对。运行时用“修改时间的秒数_文件字节数”给编译缓存命名，例如 `model-e2b.litertlm_<秒数>_2588147712.xnnpack_cache`、`model-e2b.litertlm_<秒数>_2588147712_mldrift_program_cache.bin` 与 `model-e2b.litertlm_<秒数>_2588147712_mldrift_weight_cache.bin`。按路径生成标识时，代码将文件修改时间换算为系统时间再向零截断到秒（`runtime/util/file_util.cc:146-167`）。

推送后手机上的修改时间恰为整秒（`.000`）时，两次读取时钟之间的微秒级间隔偶发使换算结果略早于整秒边界，截断后落到前一秒。本书记录的一组运行中，缓存名里的秒数因此在相邻两个值之间交替，部分运行触发 XNNPACK 权重缓存或 GPU 程序缓存重建，拉长了 Init 时间。将修改时间设为半秒（`.500`）后远离截断边界，秒数便稳定在同一值。汇总器 `android_bench_summarize.py` 仍按日志逐次标记缓存状态，只用缓存命中的运行计算 Init 的中位数。

设备上的目录分工如下：

| 设备路径 | 内容 | 使用者 |
|---|---|---|
| `/data/local/tmp/litertlm-v020/` | advanced CLI、`libLiteRt.so`、7 个预编译库、E2B 通用包 `model-e2b.litertlm` | `android_bench.py` 等基于 advanced CLI 的采集器 |
| `/data/local/tmp/litertlm-v020/ch3-capi/`、`ch3-capi-cpusampler/` | C 接口库、同批的预编译库与测试客户端；后者去掉两个 GPU 采样库 | 第五节起的客户端，第十五节的 `decide_probe` 与 `laya_run` |
| `/data/local/tmp/litertlm-v020/ch3-cache/`、`m3-cache/` | 缓存分组用的缓存目录；客户端在 GPU 上的编译缓存 | 第五节 |
| `/data/local/tmp/litertlm-v020/npu/` | Qualcomm dispatch 库、QAIRT 运行库与平台验证工具 | 各批次的 NPU 运行 |
| `/data/local/tmp/litertlm/model-e2b-npu.litertlm` | Gemma 4 E2B 的 SM8750 专用包 | 各批次的 NPU 运行，路径写在 `android_bench.py` 中 |
| `/data/local/tmp/decide/`、`/data/local/tmp/laya/` | 第 15 章 E2B 对照的计划与缓存；Laya 的模型文件与请求 | 第十五节 |

### C 接口库与测试客户端

手机上的测试客户端链接 LiteRT-LM v0.20.0 的 C 接口库（C API 1.0/1.1 契约）。`experiments/build_m3_android.sh` 先核对源码提交并检查工作区是否干净，再以上面的 Bazel 参数编译 C API 动态库 `//c:litert-lm`，最后用 NDK 的 clang 编译测试客户端。输出目录 `tmp/v020-android/capi-bundle/` 包含 `liblitert-lm.so`、`libLiteRt.so`、7 个预编译库和客户端。

仓库 `experiments/` 中面向全书正文复现的核心 Python 脚本（`mac_e2b_steady.py`、`mac_ch11_threads.py`、`mac_ch9_mtp.py`、`ch7_kv_memory.py`、`ch14_mac_threads.py`、`mac_callback_threads.py`、`mac_callback_qos.py`）与 C++ 客户端源码（`ch3_probe.cc`、`decide_probe.cc`）均已按 LiteRT-LM v0.20.0 的 C API 1.0/1.1 契约更新，可直接运行或通过 NDK 交叉编译。此外，LiteRT-LM v0.20.0 的 `liblitert-lm.dylib` 仅导出 `litert_lm_*` 符号而隐藏内部 `LiteRt*` 符号，直接调用 `LiteRt*` C ABI 的底层验证脚本（第十一节 `moe_layer_check.py` 等）需改链由 `LITERT_REF = bf49eb62` 独立构建的 `libLiteRt.dylib`。

```bash
export LITERT_LM_SOURCE=/你的路径/LiteRT-LM-v0.20.0
export ANDROID_HOME="$HOME/Library/Android/sdk"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
bash experiments/build_m3_android.sh
```

启动命令只设 `LD_LIBRARY_PATH`。预编译的 GPU sampler 与 accelerator 不导入 `LiteRt*` 符号（`llvm-readelf --dyn-syms` 的输出中没有未定义的 `LiteRt*` 符号），不需要用 `LD_PRELOAD` 预加载 `libLiteRt.so`。实际采样仍可能回退到 CPU，须检查原始记录：首个请求后的进程映射应包含 `libLiteRtTopKOpenClSampler.so`，stderr 中不应出现 `GPU sampler unavailable`。客户端的提示词文件为 `experiments/m3_prompt.txt`，GPU 的编译缓存放在 `m3-cache/`。

### NPU 的 dispatch 库、QAIRT 与专用包

NPU 运行 litert-community 为 SM8750 预编译的 Gemma 4 E2B 专用包（第一节）。该包内的 QNN context binary 由 QAIRT 2.44.0 生成；运行日志会警告它旧于运行时的 SDK 2.47.0，但仍可执行。设备上需要三类文件：Qualcomm dispatch 库（从 LiteRT-LM v0.20.0 锁定的 LiteRT 提交 `bf49eb62` 编译）、QAIRT 2.47.0 的运行库，以及模型文件。dispatch 库在源码目录中编译，参数与上面相同：

```bash
bazel build --config=android_arm64 \
  --macos_sdk_version="$(xcrun --show-sdk-version)" \
  --define=litert_runtime_link_mode=dynamic \
  @litert//litert/vendors/qualcomm/dispatch:dispatch_api_so
```

产物为 `bazel-bin/external/litert/litert/vendors/qualcomm/dispatch/libLiteRtDispatch_Qualcomm.so`。构建这个目标时，Bazel 按 LiteRT `third_party/qairt/workspace.bzl` 中的 `qairt()` 规则下载 QAIRT 并解压为外部仓库 `qairt`。把环境变量 `LITERT_QAIRT_SDK` 设为本地解压目录的绝对路径，可以跳过下载。`qairt` 仓库根目录的 `sdk.yaml` 记录版本号，本书使用的是 2.47.0（build 260601114230）。接着在源码目录把 dispatch 库、QAIRT 的 Android 端与 Hexagon V79 端库以及平台验证工具推送到设备：

```bash
Q="$(bazel info output_base)/external/qairt"
grep -E '^(version|build_id):' "$Q/sdk.yaml"
N=/data/local/tmp/litertlm-v020/npu
adb -s "$SERIAL" shell mkdir -p "$N"
adb -s "$SERIAL" push \
  bazel-bin/external/litert/litert/vendors/qualcomm/dispatch/libLiteRtDispatch_Qualcomm.so \
  "$Q"/lib/aarch64-android/{libQnnHtp,libQnnSystem,libQnnHtpPrepare,libQnnHtpV79Stub,libQnnHtpV79CalculatorStub}.so \
  "$Q"/lib/hexagon-v79/unsigned/{libQnnHtpV79Skel,libQnnHtpV79,libCalculator_skel}.so \
  "$Q"/bin/aarch64-android/qnn-platform-validator "$N"/
adb -s "$SERIAL" shell "cd $N && LD_LIBRARY_PATH=$N \
  ADSP_LIBRARY_PATH='$N;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/odm/lib/rfsa/adsp;/system/lib/rfsa/adsp' \
  ./qnn-platform-validator --backend dsp --testBackend"
```

`ADSP_LIBRARY_PATH` 把推送目录排在系统目录之前，`android_bench.py` 的 NPU 命令使用同一取值。平台验证工具查询 DSP 的核心版本，并运行 calculator 单元测试。本书记录的输出保存为 `experiments/data/2026-12-06-v0.20.0/npu-probe-v0.20.0/validator-dsp.txt`，同目录另存 NPU 文件的 SHA-256 与 QAIRT 2.51.1 版本记录。

专用包推送到设备的固定路径，采集器从这里读取：

```bash
adb -s "$SERIAL" shell mkdir -p /data/local/tmp/litertlm
adb -s "$SERIAL" push tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  /data/local/tmp/litertlm/model-e2b-npu.litertlm
```

NPU 的命令另加 `--litert_dispatch_lib_dir` 指向 NPU 目录，并把该目录加入 `LD_LIBRARY_PATH` 与 `ADSP_LIBRARY_PATH`。核对日志中有 dispatch 库的加载记录与 `Creating new QNN context`。

### 手机上的采集器与开始条件

采集器 `experiments/android_bench.py` 通过 `adb` 串行运行 `litert_lm_advanced_main` 的 benchmark 模式，每个条件先预热 1 次，再测 3 次，每次都是新进程。它的默认开始条件是：至少静置 30 s，再等到系统热状态为 0、电池温度不高于 36 °C（最多等 900 s；可用 `--min-rest-s`、`--cool-c`、`--max-wait-s` 调整）。第四节早先的几批用这组条件。此后的批次改用 `experiments/phone_gate.py` 的 `cool_down_strict`（第五节），并在一次运行后热状态达到 4 时停止整批。采集器还在每次运行前后记录电量、供电、电池温度与系统热状态。输出目录必须尚不存在；`raw/` 保存每次运行的完整日志，`manifest.json` 保存设备属性、设备文件的 SHA-256 与逐次记录。

汇总器 `experiments/android_bench_summarize.py` 不连接手机，从 `raw/*.log` 重算全部指标，写出 `summary-recomputed.csv` 与 `runs-recomputed.csv`。它按日志判断每次运行的缓存状态：CPU 看 XNNPACK 权重缓存是读入还是写出，GPU 看推理上下文是否从序列化数据初始化。只有运行开始时热状态为 0 的运行计入统计。日志中的 `Peak private footprint` 标作 MB，按 1024² 换算，实为峰值 RSS 与 swap 之和的 MiB 数。

## 三、各章实验索引

下表列出各章实验的采集脚本、原始数据与汇总脚本。脚本在 `experiments/` 下，数据在 `experiments/data/` 下，汇总与作图脚本在 `experiments/derive/` 下；正文的数字与图都由汇总脚本从原始数据算出。第 16 章的采集脚本与数据目录沿用改章号前的编号（`ch14`）。

| 章 | 实验 | 采集脚本 | 原始数据 | 汇总与作图 | 本附录 |
|---|---|---|---|---|---|
| 1、2、5 | 基准、长度与线程扫描、持续运行、NPU 分环节、模型文件解析 | `mac_e2b_steady.py`、`android_bench.py`、`android_sustained.py`、`android_npu_stages_iter.py`、`e2b_anatomy.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-steady-v0.20.0`、`android-e2b-ch3-iterations-v0.20.0`、`android-e2b-sustained-v0.20.0`、`android-e2b-npu-stages-iter-v0.20.0` 等（模型静态解析 JSON 见 `2026-09-28/`） | `ch02_numbers.py`、`ch05_numbers.py`、`fig_2_4.py`、`fig_5_2.py`、`fig_5_3.py` | 第四节 |
| 3 | 命令行记录、缓存分组、首字时延、两次请求 | `mac_cli_ch3.sh`、`mac_e2b_steady.py`、`android_ch3.py` 与 `android_ch3_*.py`、`ch3_probe.cc` | `2026-12-06-v0.20.0/` 下 `mac-cli-ch3-ac-v0.20.0`、`mac-e2b-steady-v0.20.0`、`android-e2b-ch3-v0.20.0`、`android-e2b-ch3-gpu-first-v0.20.0`、`android-e2b-ch3-iterations-v0.20.0` | `ch03_numbers.py`、`fig_3_2.py` | 第五节 |
| 4 | 分词、聊天模板与词表 | `ch4_tokens.py`、`e2b_vocab.py`、`e2b_llm_metadata.py` | `2026-12-06-v0.20.0/mac-e2b-tokens-v0.20.0`（静态元数据见 `2026-09-28/e2b-llm-metadata.json`） | `ch04_numbers.py`、`fig_4_*.py` | 第六节 |
| 6 | 采样、约束解码与空格 | `ch6_sampling.py`、`ch6_constrained_extra.py`、`android_npu_checks.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-sampling-v0.20.0`、`android-e2b-npu-checks-v0.20.0` | `ch06_numbers.py`、`fig_6_*.py` | 第七节 |
| 7 | KV cache 内存、最大上下文长度、会话克隆、GPU 频率 | `ch7_kv_memory.py`、`android_ch7_width.py`、`android_ch7_gpufreq.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-kv-memory-v0.20.0`、`android-e2b-ch7-width-v0.20.0`、`android-e2b-ch7-gpufreq-v0.20.0` | `ch07_numbers.py`、`fig_7_*.py` | 第八节 |
| 8 | 量化参数与分组演示 | `e2b_quant.py`、`ch8_group_error.py` | `2026-09-29/` 下 `e2b-quant.json`、`ch8-group-error.json`（模型静态解析，不依赖运行时版本） | `ch08_numbers.py`、`fig_8_*.py` | 第九节 |
| 9 | MTP 开关对照 | `mac_ch9_mtp.py`、`mac_ch9_profile.py`、`android_ch9_mtp.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-ch9-mtp-v0.20.0`、`android-e2b-ch9-mtp-v0.20.0` | `ch09_numbers.py`、`fig_9_*.py` | 第十节 |
| 10 | MoE 单算子、导出、GPU 对照、单层规模、完整模型 | `moe_*.py` | `2026-12-06-v0.20.0/` 下 `moe-26b-v0.20.0`、`moe-layer-v0.20.0`（历史导出与单算子归档见 `2026-09-13/moe-*`） | 无 | 第十一节 |
| 11 | Qwen4-35B-A3B Metal 常驻与三层系统调优 | `ch11_qwen4_bench.py`、`litert-lm run` | 基于 `litert-lm-nightly 0.21.0.dev20261203`、`Qwen4-35B-A3B` 与上游 PR（`LiteRT-LM#4958/#4959`、`ml-drift#39/#40`、`#41/#42`） | 无 | 见脚本注释与正文 11.2–11.4 节 |
| 12 | 线程扫描与输出分叉 | `mac_ch11_threads.py`、`android_ch11_threads.py`、`ch11_divergence.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-ch11-threads-v0.20.0`、`android-e2b-ch11-threads-v0.20.0` | `fig_11_1.py`、`fig_11_4.py` | 第十二节 |
| 13 | 段目录、内存读数与派生缓存 | `e2b_sections.py`、`ch12_mac_memory.py`、`android_ch12_memory.py`、`e2b_cache_files.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-ch12-memory-v0.20.0`、`android-e2b-ch12-memory-v0.20.0`（段目录静态解析见 `2026-09-29/e2b-sections.json`） | `ch12_numbers.py`、`fig_12_*.py` | 第十三节 |
| 14 | 图像与音频输入 | `ch13_mac_multimodal.py`、`android_ch13_multimodal.py`、`android_ch13_npu.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-ch13-multimodal-v0.20.0`、`android-e2b-ch13-multimodal-v0.20.0`、`android-e2b-ch13-npu-v0.20.0` | `ch13_numbers.py`、`fig_13_2.py` | 第十四节 |
| 15 | 向量模型拆解、截断维度与端侧 RAG 召回 | `litert-lm-peek`、`litert-lm describe`、`EmbeddingEngine`（Python API） | 基于 `litert-community/embeddinggemma-2-740m-litert-lm`（修订 `66011bd4`）与 `litert-lm==0.20.0` 实测 | 无 | 第十五节 |
| 16 | 取消与回调 | `ch14_mac_threads.py`、`mac_callback_threads.py`、`mac_callback_qos.py` | `2026-12-06-v0.20.0/` 下 `mac-e2b-ch14-threads-v0.20.0`、`mac-e2b-callback-threads-v0.20.0` | `ch15_numbers.py` | 第十六节 |

## 四、第 1、2、5 章的同批测量与模型文件解析

本节对应第 1、2、5 章，模型为 Gemma 4 E2B。通用包与 NPU 包的来源与哈希见第一节，推送方法见第二节。全书的吞吐与 TTFT 统一取同一 Engine 上的第二次请求（理由见 3.5 节），复现正文正式数据时直接运行下方第一组命令（手机端主基准批次 `android_ch3_iterations.py` 见第五节）：

```bash
tmp/v0.20.0-venv/bin/python experiments/mac_e2b_steady.py --model tmp/bench-v0.20.0-e2b/model.litertlm \
  --out experiments/data/<日期>/mac-e2b-steady-v0.20.0
python3 experiments/android_sustained.py --serial "$SERIAL" --backends gpu,npu,cpu \
  --seconds 900 --out experiments/data/<日期>/android-e2b-sustained-v0.20.0
python3 experiments/android_npu_stages_iter.py --serial "$SERIAL" \
  --out experiments/data/<日期>/android-e2b-npu-stages-iter-v0.20.0
python3 experiments/e2b_npu_stages_iter_summary.py experiments/data/<日期>/android-e2b-npu-stages-iter-v0.20.0 \
  experiments/data/<日期>/e2b-npu-stages-iter-summary-v0.20.0.json
uv run --with tflite==2.18.0 --with numpy python experiments/e2b_anatomy.py \
  tmp/e2b/gemma-4-E2B-it.litertlm experiments/data/<日期>/e2b-anatomy.json
python3 experiments/e2b_npu_graph_layers.py tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  experiments/data/<日期>/e2b-npu-graph-layers.json
uv run --with tflite==2.18.0 --with numpy --with flatbuffers python experiments/e2b_npu_context_info.py \
  extract tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm tmp/e2b/npu-main-context.bin
Q="$(cd <LiteRT-LM 源码目录> && bazel info output_base)/external/qairt"
adb -s "$SERIAL" shell mkdir -p /data/local/tmp/qnn-inspect
adb -s "$SERIAL" push "$Q/bin/aarch64-android/qnn-context-binary-utility" \
  "$Q/lib/aarch64-android/libQnnSystem.so" tmp/e2b/npu-main-context.bin /data/local/tmp/qnn-inspect/
adb -s "$SERIAL" shell "cd /data/local/tmp/qnn-inspect && LD_LIBRARY_PATH=. \
  ./qnn-context-binary-utility --context_binary=npu-main-context.bin \
  --json_file=/data/local/tmp/qnn-inspect/info.json"
adb -s "$SERIAL" pull /data/local/tmp/qnn-inspect/info.json \
  experiments/data/<日期>/e2b-npu-context-binary-info.json
python3 experiments/e2b_npu_context_info.py summarize \
  experiments/data/<日期>/e2b-npu-context-binary-info.json \
  tmp/e2b/npu-main-context.dispatch.json experiments/data/<日期>/e2b-npu-context-summary.json
for s in ch02_numbers ch05_numbers fig_2_4 fig_5_2 fig_5_3; do python3 "experiments/derive/$s.py"; done
```

`mac_e2b_steady.py` 在第一行检查供电（非交流电即退出），共测 16 个条件，每个条件先预热 1 个进程、再测 3 个进程，每进程在同一 Engine 上连续发两次请求并取第二次：主测试批次为 CPU（8 线程）与 GPU 各取 prefill 256、1024、3072，最大上下文长度 4096，decode 128；CPU 另做 prefill 长度扫描（100、250、500、1000、2000、3000、3900 个 token，decode 32）与最大上下文长度扫描（1024、2048、8192，prefill 256）。手机的吞吐与 TTFT 取自第五节 `iterations` 批次（`android-e2b-ch3-iterations-v0.20.0`）的第二次请求。`android_sustained.py` 采集第 1 章的持续运行：每种后端先等热状态为 0、电池不高于 36 °C，再无间隔连续运行 900 s（每次 prefill 128、decode 1024 个 token），记录每次运行后的吞吐、系统热状态与温度传感器读数，未记录功率；CPU 段另设热状态达到 4 即停机的保护，实际未触发。`android_npu_stages_iter.py` 在 NPU 的 prefill 256、1024、3072 条件下开启 `--enable_npu_debug_logging=true` 与 `--num_iterations=2`，按第五节的新门控条件运行；NPU 执行器在每次会话重置时打印并清零分环节累计耗时，汇总脚本将第二次请求的分段记录折算为每次 `prefill_128` 调用与每个 decode token 的耗时。

仓库中还保留了早先按“每进程单次请求”采集的历史归档记录（`2026-09-28/` 下 `e2b-ch5`、`e2b-main` 与 `e2b-npu-stages`），正文第 2、5 章不引用其吞吐与分环节耗时。

`e2b_anatomy.py` 不运行模型，只静态解析通用包的 TFLite 段：除各段大小与 signature 外，逐层提取 `decode`、`prefill_128`、`prefill_1024` 与 `verify` 中全连接算子的权重形状、存储类型与字节数（存储类型不代表 kernel 实际运算精度），记录每层注意力读取的 KV 输入与截取窗口，并比对主干输出投影权重与 embedder 段查找表是否逐字节一致。

NPU 专用包的主干图是预编译的 QNN 二进制，由两支脚本配合检查。`e2b_npu_graph_layers.py` 扫描其中明文保留的算子名，按图名前缀整理各图包含的层号及是否含输出投影（不读取权重字节与存储类型）；`e2b_npu_context_info.py` 则按分派算子选项中的偏移与长度提取主 QNN 二进制，经手机端 QAIRT 2.47.0 的 `qnn-context-binary-utility` 导出元数据后，汇总各图的自有常量与共享权重字节数并对应回各 signature。

第 8 章所说的 decode 图中全连接层两侧的算子，由 `experiments/derive/fc_neighbors.py` 统计。它同样只解析通用包，不运行模型。脚本找到含 `decode` signature 的 TFLite 段，对每个全连接层记下产生其输入的算子与消费其输出的算子；输出接 `RESHAPE` 时，再往后看一层。本书的通用包中，277 个全连接层有 276 个的输入来自 `QUANTIZE`；这 276 个的输出有 210 个直接接 `DEQUANTIZE`，66 个经 `RESHAPE` 后接 `DEQUANTIZE`。

```bash
uv run --with tflite==2.18.0 python experiments/derive/fc_neighbors.py tmp/e2b/gemma-4-E2B-it.litertlm
```

本书 LiteRT-LM v0.20.0 实测记录位于 `experiments/data/2026-12-06-v0.20.0/` 下的 `mac-e2b-steady-v0.20.0`、`android-e2b-ch3-iterations-v0.20.0`、`android-e2b-sustained-v0.20.0`、`android-e2b-npu-stages-iter-v0.20.0` 与 `e2b-npu-stages-iter-summary-v0.20.0.json`；模型静态解析记录为 `experiments/data/2026-09-28/` 下的 `e2b-anatomy.json`、`e2b-npu-graph-layers.json`、`e2b-npu-context-binary-info.json` 与 `e2b-npu-context-summary.json`，结果写在第 1、2、5 章。

## 五、第 3 章的命令行记录、缓存分组、首字时延与两次请求

本节对应第 3 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。正文引用的数字都可以用 `experiments/derive/ch03_numbers.py` 从下列原始记录重算，图 3-2 由 `experiments/derive/fig_3_2.py` 生成。

### 命令行记录

Mac 上的两条命令行记录由 `mac_cli_ch3.sh` 采集。`run` 在温度 0、种子 42 下对 CPU 与 GPU 各运行两次。`benchmark` 用 CPU 8 线程运行一次：prefill 256、decode 128、最大上下文长度 4096、关闭投机解码。脚本向 CLI 传入模型简称（而非本地路径），因此模型须预先位于 CLI 的 Hugging Face 缓存目录中。本书的记录没有经 CLI 重新下载，而是把第一节下载的同一文件硬链接到该目录：

```bash
d=~/.litert-lm/cache/huggingface/litert-community/gemma-4-E2B-it-litert-lm
mkdir -p "$d" && ln tmp/e2b/gemma-4-E2B-it.litertlm "$d/gemma-4-E2B-it.litertlm"
experiments/mac_cli_ch3.sh experiments/data/<日期>/mac-cli-ch3-ac-v0.20.0
```

第 3 章引用 `experiments/data/2026-12-06-v0.20.0/mac-cli-ch3-ac-v0.20.0`（接交流电录制，命令行参数已按 LiteRT-LM v0.20.0 使用 `--speculative-decoding off`）。

### 缓存分组

```bash
python3 experiments/android_ch3.py --serial "$SERIAL" \
  --out experiments/data/<日期>/android-e2b-ch3-v0.20.0
python3 experiments/android_ch3_summarize.py experiments/data/<日期>/android-e2b-ch3-v0.20.0
```

`android_ch3.py` 的 `cache` 组用第二节的 `litert_lm_advanced_main`，条件同第四节的 prefill 256 一档，只改缓存状态（3.5 节将三组简记为 P、W、N）：P 组（首次生成缓存）每次运行用 `--cache_dir` 指向 `/data/local/tmp/litertlm-v020/ch3-cache/` 下一个新的空目录；W 组（复用已有缓存）指向最后一个 P 目录；N 组（关闭缓存）加 `--disable_cache=true`。P 先运行 1 次预热、3 次计时；随后 N 与 W 交替，第一对为预热。每次 P、W 运行后列出缓存目录，记录文件大小与修改时间。命中按日志判断，CPU 为 `XNNPack weight cache loaded from`，GPU 为 `Initialized InferenceContext from serialized data`。每个进程只执行一次请求，表 3-6 的读数都是新引擎的第一次请求。每次运行前等待至少 30 s，并等到系统热状态为 0、电池温度不高于 36 °C。

本书 LiteRT-LM v0.20.0 缓存分组记录保存在 `experiments/data/2026-12-06-v0.20.0/android-e2b-ch3-v0.20.0`。

### 测试客户端与开始条件

`experiments/ch3_probe.cc` 是第 3 章补测用的 C API 客户端（仓库已跟踪版本面向早期 C API，在 LiteRT-LM v0.20.0 上构建须按第二节说明改写为 C API 1.0/1.1 的 `LiteRtLmStatusCode` 与 `out_*` 输出参数签名）。它加载一次引擎，然后依次发出若干请求，每个请求新建 Session 或沿用同一个 Session。各环节的时刻写成 JSON 行：加载起止，每个请求的开始、模板渲染完成、Session 就绪、prefill 起止、decode 开始，以及每次回调与第一段文字。加载后与每个请求后，它还读取一次 `/proc/self/smaps_rollup`。客户端开启 benchmark 记录，每个请求的 prefill 与 decode 各一轮也写入事件文件。提示词为 `experiments/m3_prompt.txt`。构建与调用格式如下：

```bash
"$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android31-clang++ \
  -std=c++17 -O2 -static-libstdc++ -I<v0.20.0 源码目录> experiments/ch3_probe.cc \
  -L<liblitert-lm.so 所在目录> -llitert-lm '-Wl,-rpath,$ORIGIN' -o ch3_probe
ch3_probe <模型> <cpu|gpu> <缓存目录|:nocache|:memory> <提示词文件> <事件文件> \
  <请求数> <new|same> <加载后暂停 ms> <请求间暂停 ms> [输出上限]
```

输出上限省略时为 512 个 token。客户端与 C API 动态库放在手机的 `/data/local/tmp/litertlm-v020/ch3-capi/`。`ch3-capi-cpusampler/` 放同一套文件，只去掉 `libLiteRtTopKOpenClSampler.so` 与 `libLiteRtTopKWebGpuSampler.so`。运行时找不到 GPU 采样库，就记下 `GPU sampler unavailable. Falling back to CPU sampling` 并改在 CPU 上采样。GPU 的缓存目录用第二节所列的 `m3-cache/`。

除 `probe` 批次与缓存分组外，本节各批在每个进程开始前调用 `experiments/phone_gate.py` 的 `cool_down_strict`。它先静置 30 s，再每 15 s 查询一次，直到系统热状态为 0、电池温度不高于 33 °C，且两组 CPU 核的 `scaling_max_freq` 分别回到 2400000 与 1958400 kHz。最长等待 30 分钟，超时的运行标记为 `gate_met=false`，汇总时排除。客户端批次运行期间，采集脚本约每秒读一次 CPU 频率与各温度传感器，写入 `raw/*.resources.jsonl`。

### 各批次

客户端批次都是 1 轮预热、3 轮计时，每轮依次运行各条件，每个条件一个新进程。`iterations` 批次按条件逐个运行，每个条件先运行 1 个预热进程，再运行 3 个计时进程。客户端批次用 `android_ch3_probe_summarize.py` 汇总，`steps` 批次用 `android_ch3_steps_summarize.py`，两者都写出 `requests.csv` 与 `summary.json`。`iterations` 批次的运行器自己写出 `summary.json`。

| 记录目录（`experiments/data/2026-12-06-v0.20.0/`） | 运行器 | 条件 | 正文用途 |
|---|---|---|---|
| `android-e2b-ch3-v0.20.0` | `android_ch3.py` | 缓存分组（P、W、N），CPU 与 GPU，prefill 256，decode 128 | 3.5.2 节表 3-6 |
| `android-e2b-ch3-gpu-first-v0.20.0` | `android_ch3_gpu_first.py` | GPU，GPU 或 CPU 采样，新建或沿用 Session；每个进程 3 个请求，输出上限 64 | 3.4 节的各段时间与图 3-2 |
| `android-e2b-ch3-iterations-v0.20.0` | `android_ch3_iterations.py` | `litert_lm_advanced_main --num_iterations=2`；CPU、GPU、NPU，prefill 256、1024、3072，decode 128；CPU 与 GPU 最大上下文长度 4096 | 表 3-5；其他各章手机读数的第二次请求 |
| `mac-e2b-steady-v0.20.0` | `mac_e2b_steady.py` | Mac 接交流电，每进程同一 Engine 连续两次请求；CPU（8 线程）与 GPU 共 16 个条件（命令见第四节） | 表 3-5；第 1、2、5 章 Mac 正式读数 |

提示词让模型在第 215 个 token 处自然停止。`iterations` 批次在命令上加 `--num_iterations=2`，让同一个 Engine 依次执行两次请求，每次新建会话并打印一段 `BenchmarkInfo`；运行器解析这两段，summary 中 `it1` 为第一次、`it2` 为第二次。

## 六、第 4 章的分词、聊天模板与词表

本节对应第 4 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。实验只在 Mac 上用 PyPI 发布的 `litert-lm==0.20.0` 分词、渲染模板，另做少量生成，不计时，所以与供电状态无关。

```bash
tmp/v0.20.0-venv/bin/python experiments/ch4_tokens.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-tokens-v0.20.0
tmp/v0.20.0-venv/bin/python experiments/e2b_vocab.py tmp/e2b/gemma-4-E2B-it.litertlm \
  experiments/data/<日期>/mac-e2b-tokens-v0.20.0/vocab.json
tmp/v0.20.0-venv/bin/python experiments/e2b_llm_metadata.py tmp/e2b/gemma-4-E2B-it.litertlm \
  experiments/data/<日期>/e2b-llm-metadata.json
python3 experiments/derive/ch04_numbers.py
```

`ch4_tokens.py` 用 `Engine.tokenize` 数 token，即引擎自带的 tokenizer。它先逐条切分对照文本，再把每条文本按第一轮渲染模板，数渲染后的 token。GB 2312 一、二级汉字与几个罕见字符逐个切分，并对第 4 章开头的示例句（“为什么手机上运行的语言模型……”）逐个记下切分出的 token。随后把同一示例句经不带模板的 Session 送入三次，prefill 与 decode 的 token 数从 benchmark 记录读出。最后在 CPU 上做一次两轮对话，记下每轮渲染出的增量文本与会话的 token 数。模板渲染调用 `Conversation.render_message_to_string`，它返回运行时这一轮实际 prefill 的文本。生成用 Python 接口的默认采样配置，两次运行的输出相同。

`e2b_vocab.py` 不运行模型。它按 `.litertlm` 的文件头找到 SP_Tokenizer 分段，按 SentencePiece 的 protobuf 格式解析每个条目的类型与文字。然后统计字节、控制、用户定义等类型，以及含汉字、纯汉字、纯 ASCII 字母的条目数。训练配置中的算法（BPE）、字节回退与数字逐位切分也从这一分段读出。

`e2b_llm_metadata.py` 同样不运行模型。它按文件头找到 LlmMetadataProto 分段，用 litert_lm_builder 自带的 `llm_metadata_pb2` 解析，记下已设置的字段、起始与停止 token、有无采样参数，以及聊天模板的字符数。

对照文本共 12 组，由本书自拟，存于 `experiments/ch4_parallel_zh_en.json`。第 10 组以英文为先写版本，其余以中文为先写版本；第 11、12 组取自本书第 5 章与第 2 章，去掉了交叉引用。下表末列为纯正文的 token 数（不含模板标记与 BOS）：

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

本书记录为 `experiments/data/2026-12-06-v0.20.0/mac-e2b-tokens-v0.20.0` 中的 `tokens.json` 与 `vocab.json`（与模型静态元数据 `experiments/data/2026-09-28/e2b-llm-metadata.json`），结果写在第 4 章。

## 七、第 6 章的采样、约束解码与空格

本节对应第 6 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。实验只在 Mac 上用 PyPI 发布的 `litert-lm==0.20.0` 运行，不计时，所以与供电状态无关。第 6 章用到的手机数据取自第四节（NPU 分环节计时）与第五节（GPU 与 CPU 采样器、输出上限与文字回调）。

```bash
tmp/v0.20.0-venv/bin/python experiments/ch6_sampling.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-sampling-v0.20.0
tmp/v0.20.0-venv/bin/python experiments/ch6_constrained_extra.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm \
  --sampling experiments/data/<日期>/mac-e2b-sampling-v0.20.0/sampling.json \
  --out experiments/data/<日期>/mac-e2b-sampling-v0.20.0/constrained-extra.json
python3 experiments/derive/ch06_numbers.py
python3 experiments/derive/fig_6_1.py && python3 experiments/derive/fig_6_2.py && python3 experiments/derive/fig_6_3.py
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

本书记录为 `experiments/data/2026-12-06-v0.20.0/mac-e2b-sampling-v0.20.0` 中的 `sampling.json` 与 `constrained-extra.json`，结果写在第 6 章。

SM8750 手机上的对照用测试客户端 `decide_probe`，只经 C 接口调用未改动的运行时：

```bash
python3 experiments/android_npu_checks.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-npu-checks-v0.20.0
python3 experiments/android_npu_checks.py --serial <设备序列号> --parts draw \
  --out experiments/data/<日期>/android-e2b-npu-checks-draw-v0.20.0
```

采样部分用三条提示词：前两条（“从 1 到 20 中随机选一个整数”“随便说一种水果”）要求只输出答案，第三条沿用第 4 章的示例问题（要求用两三句话回答）。温度 1.0、top-k 1000、top-p 1.0，只取第一个 token，各取 100 次。`sample` 在一个会话里 prefill 一次，存检查点，每次回滚后 decode 一个 token。它在 NPU 上第一次回滚就返回参数错误（7.5 节），所以另加 `draw`：每次新建会话，种子依次取 1 到 100。CPU 与 GPU 上两种做法的分布相近，例如水果题的“苹果”在 CPU 上都是 52 次。JSON 部分用上面 12 句与同一个 schema，每句新建一个 Conversation，开关约束各一次，输出上限 160 个 token；GPU 用通用包，NPU 用专用包。每次运行前按第二节的开始条件等待，运行后热状态都为 0。

本书记录为 `experiments/data/2026-12-06-v0.20.0/android-e2b-npu-checks-v0.20.0`，汇总见 `ch06_numbers.py`。

## 八、第 7 章的 KV cache 内存、最大上下文长度与会话克隆

本节对应第 7 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。Mac 上的实验只读内存、不计时，所以与供电状态无关。

```bash
tmp/v0.20.0-venv/bin/python experiments/ch7_kv_memory.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-kv-memory-v0.20.0
python3 experiments/android_ch7_width.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch7-width-v0.20.0
python3 experiments/android_ch7_gpufreq.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch7-gpufreq-v0.20.0
uv run --with tflite==2.18.0 --with numpy python experiments/e2b_attention_ops.py \
  tmp/e2b/gemma-4-E2B-it.litertlm experiments/data/<日期>/e2b-attention-ops.json
cd experiments && uv run --with tflite==2.18.0 --with numpy python e2b_npu_aux_ops.py \
  ../tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm data/<日期>/e2b-npu-aux-ops.json && cd ..
python3 experiments/derive/ch07_numbers.py
python3 experiments/derive/fig_7_1.py && python3 experiments/derive/fig_7_2.py && python3 experiments/derive/fig_7_3.py
```

`ch7_kv_memory.py` 每个条件新开一个进程，读数取 macOS `footprint -p` 报告的进程内存及其分类。它包含 GPU 分配，已映射而未改写的模型文件页不计入。仓库已跟踪的 `ch7_kv_memory.py` 克隆子项直接经 ctypes 调用预 1.0 版 `litert_lm_conversation_clone`；在 LiteRT-LM v0.20.0 上可直接改用 Python SDK 原生 `Conversation.clone()`，或按第二节说明适配 C API 1.0/1.1 签名。脚本分三部分：

- 宽度：CPU 与 GPU，最大上下文长度 1024、4096、8192、16384、32000。依次记录创建引擎后、Session prefill 256 个 token 后、再 decode 16 步后的内存。
- 分配来源：CPU，最大上下文长度 1024、2048、4096、8192，进程以 `MallocStackLogging=1` 运行。prefill 与一次 decode 之后读 `malloc_history -allEvents`，核查调用栈含 XNNPACK `reshape_convert_operator` 的分配；在 LiteRT-LM v0.20.0 中该项已降至 0 MiB，CPU 内存随 `max_num_tokens` 线性增长。
- 克隆：CPU，最大上下文长度 4096 与 8192。会话 A 回答第 4 章的例子问题后，克隆出 B；B 续写一轮，A 改写一轮，此后 B、A、B 各发一条消息，每步后记录内存。每条回答的输出上限为 48 个 token。

`android_ch7_width.py` 用第二节的 `litert_lm_advanced_main`，`--num_iterations=2`，报告同一 Engine 上第二次请求的读数（理由见 3.5 节），并打印峰值内存。这个峰值是进程 RSS 加 swap 的峰值（口径见第二节），含已读入的模型文件页。GPU 驱动的分配不一定计入，所以第 7 章只用 CPU 的峰值。宽度组的提示词为 256 个 token，decode 128 个；CPU（默认 4 线程）测 1024、2048、4096、8192，GPU 另加 16384 与 32000。上下文组只测 GPU，最大上下文长度 32000，提示词 1024、8192、16384、30000 个 token。各条件交错为 4 轮，第 1 轮为预热；每次运行前按 `phone_gate.cool_down_strict` 等待，运行后热状态达到 4 就停止整批。本书记录的这一批 56 次运行都满足开始条件、没有出错，运行后的热状态最高为 1，出现在长上下文组。

`android_ch7_gpufreq.py` 重测长上下文组，并记录 GPU 频率。上下文组与宽度批次相同：GPU，最大上下文长度 32000，提示词 1024、8192、16384、30000 个 token，`--num_iterations=2`，decode 128 个。持续组把上下文固定在 8192 个位置，`--num_iterations=6`，让后面的请求在 GPU 已连续运行更久时开始 decode。每次运行在进程启动前用 `perfetto --background-wait` 开始记录，进程退出后用 `kill -TERM` 结束；记录的 ftrace 事件为 `power/gpu_frequency`、`thermal/thermal_temperature` 与 `thermal/cdev_update`。量产版系统上 perfetto 不接受 kgsl 的限频事件，只能看实际频率。`experiments/pftrace_min.py` 直接按 protobuf 的编码读出频率与温度事件，用记录中的时钟快照把启动时间换算为墙钟时间。请求的起止时间取日志中每个请求开始的墙钟时间、TTFT 与 decode 耗时。开始条件与停止条件同宽度批次；本书记录的这一批 20 次运行都满足开始条件、没有出错。

`e2b_attention_ops.py` 从模型文件中读出第 0 层（局部）与第 4 层（全局）的注意力算子，记下各输入输出的形状与存储类型。读出的是两个 `odml.runtime_bmm` 复合算子及其展开子图，以及两者之间的普通算子。`ch07_numbers.py` 据此计算每步随最大上下文长度增长的字节。只计形状中含占位值 32003 的张量，每个算子读一次输入、写一次输出，`SLICE` 只读切出的部分。CPU 执行展开子图，计入展开子图与中间算子；GPU 的复合算子只算到已写入的末尾，只计中间算子。脚本还读取两项其他章的数据：第 2 章的手机上下文扫描给出表 7-2 的外推斜率；第 3 章（第五节 `steps` 批次）测得手机 GPU 第一次请求因惰性创建采样器多出约 0.61 s，用于从第一次请求读数中扣除。

NPU 一侧不另外运行模型。KV 输入的形状与存储类型取自第四节的 QNN 二进制记录（`e2b-npu-context-binary-info.json`），写入一步的耗时取自第四节 NPU 分环节计时的第二次请求。`e2b_npu_aux_ops.py` 从 NPU 专用包的辅助模型与主模型中读出每个 signature 的算子。只含一个 `DISPATCH_OP` 的 signature 执行预编译的 NPU 图，其余由普通 TFLite 算子组成。cache update signature 另记下输入输出的名称、形状与存储类型。本书记录为 `experiments/data/2026-09-30/e2b-npu-aux-ops.json`。

本书 LiteRT-LM v0.20.0 记录为 `experiments/data/2026-12-06-v0.20.0/mac-e2b-kv-memory-v0.20.0` 中的 `memory.json` 与手机的 `android-e2b-ch7-width-v0.20.0`、`android-e2b-ch7-gpufreq-v0.20.0`，结果写在第 7 章。

## 九、第 8 章的量化参数与分组演示

本节对应第 8 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。两个脚本只读模型文件，不运行模型，与设备和供电无关。

```bash
uv run --with tflite==2.18.0 --with numpy python experiments/e2b_quant.py \
  tmp/e2b/gemma-4-E2B-it.litertlm experiments/data/<日期>/e2b-quant.json
uv run --with tflite==2.18.0 --with numpy python experiments/ch8_group_error.py \
  tmp/e2b/gemma-4-E2B-it.litertlm experiments/data/<日期>/ch8-group-error.json
python3 experiments/derive/ch08_numbers.py
python3 experiments/derive/fig_8_1.py && python3 experiments/derive/fig_8_2.py
```

`e2b_quant.py` 遍历 decode signature 的全部全连接层，记下激活、权重与输出的存储类型，以及激活与输出的 scale。权重另记形状、scale 的个数与所在的维度，以及零点是否全为 0。它还统计每种位宽的权重用到各个整数等级的次数：INT4 与 INT2 从字节中拆出，拆分顺序不影响计数。两张查找表所在的段按同样的方法记录。存储类型不说明后端实际执行的精度。

`ch8_group_error.py` 是数值演示，不是设备测量。参照权重取 decode 中以 INT8 存储、每行 1536 个权重的 36 个矩阵：35 个逐层 embedding 的门控矩阵与 1 个模型级的逐层投影矩阵，共 17920 行。按各自的 scale 反量化为实数后，每行重新量化为 INT4（等级 −8 到 7）与 INT2（等级 −2 到 1）。每组的 scale 为组内最大绝对值除以 7 或 2，组的大小取一整行与 256、128、64、32 个权重。脚本报告误差的范数与权重范数之比、舍入为 0 的比例，以及以 FP16 保存 scale 时每个权重的比特数，并选出“最大绝对值与均方根之比”处于中位数的那一行，将其各权重除以步长后保存，用于绘制图 8-2。

本书记录为 `experiments/data/2026-09-29/` 中的 `e2b-quant.json` 与 `ch8-group-error.json`，结果写在第 8 章。第 8 章另引用第 3 章的 weight cache 大小（第五节）、表 5-1 的 decode 吞吐与表 7-3 的峰值内存。

## 十、第 9 章的 MTP 开关对照

本节对应第 9 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。两台设备都报告同一 Engine 上的第二次请求（理由见 3.5 节），每个条件 1 次预热、3 次新进程取中位数。

```bash
tmp/v0.20.0-venv/bin/python experiments/mac_ch9_mtp.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-ch9-mtp-v0.20.0
python3 experiments/android_ch9_mtp.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch9-mtp-v0.20.0
tmp/v0.20.0-venv/bin/python experiments/mac_ch9_profile.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-ch9-profile-v0.20.0
python3 experiments/derive/ch09_numbers.py
python3 experiments/derive/fig_9_1.py && python3 experiments/derive/fig_9_2.py
```

合成负载用 benchmark 模式：提示词的 id 补 0 到 1024 个，decode 固定 128 步。故事与代码两条提示词经 Conversation 路径输入，套用聊天模板，采样用引擎默认的贪心，生成到模型的停止 token。最大上下文长度都是 4096，Mac CPU 为 8 线程，手机 CPU 用默认的 4 线程。NPU 包没有 verify signature 与 drafter，不测。在 LiteRT-LM v0.20.0 中，任务层已改为只回退停止符之后的 token（9.5.2 节），Mac GPU 合成负载开启 MTP 时可正常完成（不再像早期版本那样陷入死循环）。

drafter 在引擎销毁时以 INFO 级别打印 `MTP Drafter - Success rate`，即被接受的草稿数除以草稿总数。一个进程里的两次请求输出相同，这个比例覆盖两次请求。每轮的草稿数与接受数只在 VLOG(1) 输出，逐轮的记录由编译期常量关闭，本书都没有采集。回答的文字另存，用于比较开关 MTP 的输出。

`mac_ch9_profile.py` 拆分一轮 MTP 的耗时，不改动运行时。每个进程先建引擎，打印一行标记后发出一次请求。主进程等 prefill 结束，用 macOS 的 `sample <pid> <秒数> 1` 每 1 ms 记录一次调用栈，再统计执行线程处于 `LlmLiteRtMtpDrafter::Draft` 及其子函数中的采样数。

手机 GPU 的代码题回答约 1480 个 token，关闭 MTP 时一次请求的 decode 耗时较长，第二次请求落在 GPU 降频之后（第 7 章）。表 9-1 这一行取第一次请求并扣除首次使用采样器时的一次性开销。

本书 LiteRT-LM v0.20.0 记录位于 `experiments/data/2026-12-06-v0.20.0/` 下的 `mac-e2b-ch9-mtp-v0.20.0` 与 `android-e2b-ch9-mtp-v0.20.0`（早期死循环诊断归档仍保存在 `experiments/data/2026-09-29/` 与 `2026-09-30/`），结果写在第 9 章。

## 十一、第 10 章的 MoE：单算子、导出、GPU 对照与完整模型

本节对应第 10 章。前四小节用小型合成模型或导出产物检验专家算子，后五小节运行完整的 Gemma 4 26B-A4B GPU 产物。LiteRT-LM v0.20.0 的完整模型与单算子复测记录在 `experiments/data/2026-12-06-v0.20.0/` 下的 `moe-26b-v0.20.0/` 与 `moe-layer-v0.20.0/`；早期单算子、导出与 GPU 对照原始归档在 `experiments/data/2026-09-13/` 下以 `moe-` 开头的目录。

### CPU 单算子验证

第 10 章的最小实验直接构造专家算子，使用公共 LiteRT C ABI 执行。它绕过完整模型导出，只验证 CPU 小张量的数值与拒绝行为。需要注意：LiteRT-LM v0.20.0 的 PyPI 动态库 `liblitert-lm.dylib` 已隐藏内部 `LiteRt*` 符号，在 v0.20.0 上运行 `moe_layer_check.py`、`moe_gpu_check.py`、`moe_scale_check.py` 需传入由 `LITERT_REF = bf49eb62` 独立构建的 `libLiteRt.dylib`（下述命令中以 `<libLiteRt.dylib 路径>` 表示）：

```bash
uv venv tmp/moe-venv --python 3.12
uv pip install --python tmp/moe-venv/bin/python \
  numpy==2.4.3 flatbuffers==25.12.19 tflite==2.18.0
tmp/moe-venv/bin/python experiments/moe_layer_check.py \
  --library <libLiteRt.dylib 路径> \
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
  -r experiments/data/2026-09-13/moe-export/requirements-macos.txt
uv pip install --python tmp/moe-export-recheck-venv/bin/python \
  --no-deps tmp/litert-torch-moe
tmp/moe-export-recheck-venv/bin/python experiments/moe_export_check.py \
  --source tmp/litert-torch-moe --worker-python tmp/moe-venv/bin/python \
  --library <libLiteRt.dylib 路径> \
  --output tmp/moe-export-recheck
```

输出目录必须尚不存在。脚本导出 FP32 / INT8、1 / 2 token 的四份原始产物，再分别建立只改变激活属性的诊断副本。所有 CPU 调用在独立进程执行，结果分别与 PyTorch、精确 GELU、tanh-GELU 比较。脚本退出码为 0 只表示八次调用均完成；数值是否一致须核对 `report.json` 中各项 `matches`。

依赖清单固定了本次安装的 nightly 包；版本号与环境完整保存在报告中。本次 `uv pip check` 对 backports-strenum 的 Python 版本声明报错，报错原文保存在报告中。若对应发行文件已不可取得，或安装工具拒绝该组合，应记录新的依赖组合并重新核查。该脚本不导出完整语言模型，也不运行 GPU 或性能测试。

容器核查复用导出环境中的 `litert-lm-builder==0.20.0`：

```bash
tmp/moe-export-recheck-venv/bin/python experiments/moe_model_header.py \
  --output tmp/moe-model-header-recheck
```

脚本固定模型仓库提交，只读取两份产物各自的前 32768 字节，并检查 HTTP Range 响应。报告区分本地头部哈希与发布方提供的完整文件哈希。读取元数据不创建推理引擎，也不验证完整权重、输出或运行内存。原始记录在 `experiments/data/2026-09-13/` 下的 `moe-export/` 与 `moe-model-header/`。

### GPU 覆盖与精度对照

本小节使用前两小节准备的两套 Python 环境，复用本书记录中的四份原始导出产物和一份激活诊断副本。采集器校验来源文件哈希后复制到新目录；每次调用均由第一小节的执行环境加载独立构建的 `libLiteRt.dylib`。

```bash
tmp/moe-export-recheck-venv/bin/python experiments/moe_gpu_check.py \
  --exports experiments/data/2026-09-13/moe-export \
  --worker-python tmp/moe-venv/bin/python \
  --library <libLiteRt.dylib 路径> \
  --output tmp/moe-gpu-recheck
```

输出目录必须尚不存在。13 项测试包含 CPU 对照、WebGPU 默认与显式精度、自动 GPU、预期不受支持的产物，以及普通 ADD 对照。报告同时保存实际调用记录、非 CPU 加速覆盖接口和 Metal 设备日志；仅完成环境注册或模型解析不计为 GPU 执行成功。

`MATCH` 表示按指定容差通过比较；`NUMERICAL_MISMATCH` 表示执行完成但数值超出容差；`API_REJECTED` 表示原生 API 返回非零状态。进程崩溃、超时或缺少调用记录均单独记为采集失败，不混入 API 拒绝。退出码为 0 仅表示未发生采集异常或未确认的 GPU 覆盖，仍须逐项查看结果。本书记录的 13 项中，`MATCH` 有 3 项，即两份 FP32 产物在 WebGPU 显式 FP32 下的运行与 ADD 对照；`API_REJECTED` 有 3 项，即两份 INT8 产物与激活诊断副本（`LiteRtCreateCompiledModel` 返回 504，未执行）；其余 7 项为 `NUMERICAL_MISMATCH`，包括 WebGPU 默认与 FP16 配置、自动 GPU，以及受 10.6 节所述 GELU 近似属性导出偏差影响的 CPU 默认对照。GPU 上只有两份 FP32 产物通过比较。原始记录在 `experiments/data/2026-09-13/moe-gpu/`，结果写在 10.7 节。

### 单层规模与路由对照

沿用第一小节的执行环境，脚本需传入独立构建的 `libLiteRt.dylib`。运行：

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  tmp/moe-venv/bin/python experiments/moe_scale_check.py \
  --output tmp/moe-scale-recheck
```

输出目录必须尚不存在。脚本固定随机种子，重建 16 组 FP32 合成模型，再以随机排列的顺序运行 CPU、GPU 各 3 个进程。每个进程预热 3 次、计时 12 次，每次回读都检查数值。`--pilot` 只运行两个形状用于核对环境，不可替代完整测试批次。模型文件未加入版本库，重建后应与本书记录的 `fixture.json` 中的 SHA-256 对照。当前采集入口实时读取硬件信息；实际原始采集脚本另存为 `collector-at-run.py`，其硬件字段与本机一致。

报告中的 `valid` 同时要求调用完成、数值通过、无后端验证错误，GPU 还要求 Metal 日志和加速覆盖接口确认。计时口径为每进程预热 3 次、测量 12 次，取 3 个新进程各自中位数的中位数，包含等待完成与输出读回（对应第 10 章表 10-4），原始记录在 `experiments/data/2026-09-13/moe-scale/`。进程 RSS 不是 GPU 内存；选中专家并集的权重字节也不是实测访存量。

### 完整模型的重复生成与流式计数

完整 GPU 产物取自 `litert-community/gemma-4-26B-A4B-it-litert-lm` 的提交 `7228819fa9580751b57b41a93ee54d5c08c4e001`（先按第一节完成 Hugging Face 登录，文件大小 15786524672 字节，约 14.70 GiB），并在独立 Python 3.12.13 环境安装依赖：

```bash
mkdir -p tmp/moe
curl -L -o tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  "https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/resolve/7228819fa9580751b57b41a93ee54d5c08c4e001/gemma-4-26B-A4B-it-gpu.litertlm"
shasum -a 256 tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm
uv venv --python 3.12.13 tmp/moe-full-recheck-venv
uv pip install --python tmp/moe-full-recheck-venv/bin/python \
  -r experiments/data/2026-09-13/moe-full-model/requirements-macos.txt
```

`moe_generation_check.py` 显式开启 benchmark，直接记录冻结 C API 的流事件，再读取会话的运行时计数。英文配置为：

```bash
tmp/moe-full-recheck-venv/bin/python experiments/moe_generation_check.py \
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
python3 experiments/moe_generation_report.py \
  tmp/moe-stream-english-r1 tmp/moe-stream-english-r2 \
  tmp/moe-stream-english-r3 --output tmp/moe-stream-summary.json
```

输出文件必须尚不存在，且位于输入目录之外。复算本书记录时，将上述输入换为下列七个实验目录：

```bash
python3 experiments/moe_generation_report.py \
  experiments/data/2026-09-13/moe-full-model-retry \
  experiments/data/2026-09-13/moe-context \
  experiments/data/2026-09-13/moe-context-2048 \
  experiments/data/2026-09-13/moe-context-4096 \
  experiments/data/2026-09-13/moe-long-output \
  experiments/data/2026-09-13/moe-multiturn \
  experiments/data/2026-09-13/moe-memory \
  --output tmp/moe-archive-recomputed.json
```

汇总按模型与库哈希、设备、运行配置、提示词以及首次 / 后续请求分组。进程数与请求数分别列出，同一进程的多次请求不计为独立进程重复；内存采集单列为 `memory_groups`，不混入性能统计，吞吐沿用运行时 benchmark 记录，不从文本回调数推算。记录目录中有清单时，先核验其中的文件哈希；新采集目录没有清单时标为 `not_present`，仍须通过运行记录中的文件哈希检查。缺失、损坏或未完成的运行列入 `errors` 并排除，命令以状态码 2 退出。查看结果时，将每个引擎的首次请求与后两个会话分别统计：`first_text_callback_seconds` 是客户端可见文本到达时间，benchmark 中的 TTFT 与初始化字段有不同定义（见第 3 章）；每次回调不保证对应一个 token，GPU 独占内存也不能从完整模型文件大小或进程 RSS 推算。

### 完整模型的最大上下文长度与实际输入

沿用上一小节的环境与完整 GPU 文件。第一组先用 `moe_generation_check.py` 保持英文短提示词和输出上限 32，将最大上下文长度分别设为 512、1024、2048、4096；每项仍运行三个新会话，并分别指定新的输出和缓存目录，这一步只改变最大上下文长度，实际输入长度读取运行时 prefill 计数。第二组改用 `moe_context_check.py` 构造接近最大上下文长度的长材料输入：脚本把识别码放在开头，用带编号的说明逐条填充原始 token 预算，最后添加问题；原文和分词 ID 分别保存为 `prompt.txt`、`prompt-tokenization.json`，构造与分词均不计入生成耗时。预算不含对话格式，脚本要求原始预算、输出上限与为对话格式留出的 32 个 token 之和不超过最大上下文长度（这 32 个 token 只是预留余量，运行后仍须核对实际 prefill 与最大上下文长度）。本次四组原始计数为 384、896、1920、3968，运行时 prefill 位置数分别为 397、909、1933、3981。长材料输入的采集命令如下（原始预算 384、输出上限 64）：

```bash
tmp/moe-full-recheck-venv/bin/python experiments/moe_context_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-context-notes-512 --cache tmp/moe-context-notes-cache-512 \
  --context 512 --input-tokens 384 --output-tokens 64 --repeats 3 --timeout 180
```

其余材料测试按 `--context / --input-tokens` 配置为 1024/896、2048/1920、4096/3968，每项均使用新目录，输出上限保持 64。按最大上下文长度 512、1024、2048、4096 的顺序，每档先测短输入、再测材料，八项串行执行，保护阈值与上一小节相同。生成完成条件沿用上一小节；识别码检查是独立字段，不决定 `GENERATION_COMPLETED`。查看 `answer_contains_marker` 后，还要核对完整回答是否与材料相符；这个固定材料任务不代替系统性质量测试，原始记录在 `experiments/data/2026-09-13/` 下以 `moe-context` 开头的目录。

### 完整模型的较长输出

复用“重复生成与流式计数”小节的环境、完整 GPU 文件与 `moe_generation_check.py`。固定最大上下文长度 4096，提示词明确要求较长教程：

```bash
tmp/moe-full-recheck-venv/bin/python experiments/moe_generation_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-long-128 --cache tmp/moe-long-cache-128 \
  --context 4096 --output-tokens 128 --repeats 3 --timeout 180 \
  --prompt 'Write a technical tutorial of at least 600 words explaining how RAM and SSD differ. Discuss volatility, capacity, access latency, bandwidth, virtual memory, and why both are needed. Use complete paragraphs and concrete examples.'
```

第二组只将输出上限改为 256，另用新的输出和缓存目录，两组串行执行。先核对每次实际 decode 计数是否达到目标，再检查完整原文是否自然结束。本次均达到上限并截在句中；无错误的终态事件不能作为文章自然收尾的判据。首次请求和后两个新会话分别统计，原始记录在 `experiments/data/2026-09-13/moe-long-output/`。

### 完整模型的多轮状态更新

沿用相同环境与模型，使用 `moe_multiturn_check.py`。脚本固定三个独立会话、每个会话六轮，同一会话的六轮之间保留会话对象。每轮发送前检查当前会话计数、该轮原始 token 数、输出预算及为对话格式留出的 32 个 token 之和是否超过最大上下文长度；运行后核对前后计数与增量指标，不能把这 32 个 token 当作实际格式开销。各轮要求模型更新的状态字段写在脚本中，`state_matches` 是完整 JSON 字典比较，与生成及清理完成状态分开记录。保护条件沿用“重复生成与流式计数”小节，输出和缓存目录必须为新目录；逐轮首文本时间读取 `first_text_callback_seconds`，运行时 TTFT 字段对应会话首轮，后续轮次不能直接使用它。核对下一轮是否接续上一轮的会话计数，并在三个会话之间确认计数重新从 0 开始。采集命令如下：

```bash
tmp/moe-full-recheck-venv/bin/python experiments/moe_multiturn_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-multiturn --cache tmp/moe-multiturn-cache \
  --context 4096 --output-tokens 64 --repeats 3 --timeout 180
```

### 完整模型的分阶段进程内存

沿用“重复生成与流式计数”小节的 Python 环境、完整 GPU 文件和保护条件，使用 macOS 自带的 libproc 与 vmmap。脚本固定最大上下文长度 4096、材料原始预算 3968、输出上限 64，以及两个新会话：先短输入，再材料输入。阶段表的字节数通过 `proc_pid_rusage` 读取，结构定义对应本机 macOS SDK 的 `sys/resource.h` 中 `rusage_info_v0`，调用声明在 `libproc.h`。

```bash
tmp/moe-full-recheck-venv/bin/python experiments/moe_memory_check.py \
  --model tmp/moe/gemma-4-26B-A4B-it-gpu.litertlm \
  --sha256 94bbde2453dd9b67c61c16017af331e5841cbbd9edf83bd2f84bc73e2a7cbdb1 \
  --output tmp/moe-memory-r1 --cache tmp/moe-memory-cache-r1
```

使用新目录串行执行三次，最大上下文长度与输入不变。核对 `memory_stages` 的九个阶段、实际计数、完整响应和清理状态，四份 vmmap 记录的返回码各须为 0，采集错误单独归类。RSS 与 footprint 分别取三个进程同阶段的中位数；libproc 先于 vmmap，二者采集时刻不同且口径重叠。生成阶段包含 prefill 与 decode，由于内存采集会扰动执行，时延不纳入性能对照（原始记录在 `experiments/data/2026-09-13/moe-memory/`，结果写在 10.7 节）。三次新采集结果也可交给“重复生成与流式计数”小节的汇总器：

```bash
python3 experiments/moe_generation_report.py \
  tmp/moe-memory-r1 tmp/moe-memory-r2 tmp/moe-memory-r3 \
  --output tmp/moe-memory-recomputed.json
```

## 十二、第 12 章的线程扫描与输出分叉

本节对应第 12 章，模型为 Gemma 4 E2B 通用包与 SM8750 专用包（来源与哈希见第一节）。线程扫描报告同一 Engine 上的第二次请求（理由见 3.5 节），每个条件 1 次预热、3 次新进程取中位数。

```bash
tmp/v0.20.0-venv/bin/python experiments/mac_ch11_threads.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-ch11-threads-v0.20.0
python3 experiments/android_ch11_threads.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch11-threads-v0.20.0
tmp/v0.20.0-venv/bin/python experiments/ch11_divergence.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm experiments/data/<日期>/e2b-ch11-divergence.json
python3 experiments/derive/fig_11_1.py && python3 experiments/derive/fig_11_4.py
```

线程扫描用 benchmark 模式，prefill 1024 个、decode 128 个 token，最大上下文长度 4096，MTP 关闭。Mac 取 1、2、4、6、8、10、12、15 个线程，接交流电运行；核心分组来自 `sysctl hw.perflevel*`，为 5 个 Super 核与 10 个 Performance 核。手机取 1、2、4、6、8 个线程（`--num_cpu_threads`），每次开始运行前按热状态门控。门控同时记录两组核心的常态频率上限：0–5 号核心 2400 MHz，6 与 7 号核心 1958.4 MHz。

手机这一批还在 NPU 包上经 Conversation 路径运行第 9 章的故事题与代码题，NPU 执行器只做贪心。运行时的旧脚本仍按交互终端的 ANSI 颜色码提取回答文字，而经 `adb` 管道输出不带颜色码，清单中两道题的文字哈希因此都是空串的哈希。该脚本原样存为 `runner-as-run.py`，哈希与清单一致。28 次运行都满足开始条件、没有出错。

`ch11_divergence.py` 读取两台设备第 9 章批次与本批次第 1 轮的回答，手机的文字由 `android_text.py` 从原始输出重新提取第二次请求的部分。每段回答用 E2B 的 tokenizer 切成 token，报告每对路径第一个不同 token 的位置，表 12-3 取其中 MTP 关闭的各对与开关 MTP 的两对。图 12-4 取第 7 章 GPU 频率复测（第八节）持续组的第 1 轮，正文的读数为 3 次运行的中位数。

本书 LiteRT-LM v0.20.0 记录为 `experiments/data/2026-12-06-v0.20.0/` 中的 `mac-e2b-ch11-threads-v0.20.0` 与 `android-e2b-ch11-threads-v0.20.0`，结果写在第 12 章。

## 十三、第 13 章的段目录与内存读数

本节对应第 13 章，模型为 Gemma 4 E2B 通用包与 SM8750 专用包（来源与哈希见第一节）。

```bash
uv run --python tmp/v0.20.0-venv/bin/python --with tflite==2.18.0 python experiments/e2b_sections.py \
  tmp/e2b/gemma-4-E2B-it.litertlm tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  experiments/data/<日期>/e2b-sections.json
tmp/v0.20.0-venv/bin/python experiments/ch12_mac_memory.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-ch12-memory-v0.20.0
python3 experiments/android_ch12_memory.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch12-memory-v0.20.0
python3 experiments/derive/ch12_numbers.py
python3 experiments/derive/fig_12_1.py && python3 experiments/derive/fig_12_2.py
```

段目录只做静态解析，不运行模型：用 `litert_lm_builder` 读文件头，记录每一段的类型、字节范围与键值项，TFLite 段另用 tflite 2.18.0 读出 signature。Mac 的内存读数由 `experiments/ch12_mac_memory.py` 采集：在创建 Engine、prefill、decode 之后与释放 Engine 之后，记录 `footprint`、`ps` 的 RSS、`vmmap` 的映射与整机 `vm_stat`。缓存文件列表由 `experiments/e2b_cache_files.py` 列出两台设备上模型旁的缓存文件。

手机的内存读数用 benchmark 模式，prefill 1024 个、decode 256 个 token，最大上下文长度 4096，同一进程发两次请求。CPU 与 GPU 用通用包，NPU 用 SM8750 专用包，CPU 为默认的 4 线程。进程在手机上后台启动，另一个循环每 0.2 s 读一次 `/proc/<pid>/smaps_rollup`、`/proc/<pid>/status` 与整机的 `/proc/meminfo`，每 10 次取一次 `dumpsys meminfo <pid>` 与按映射分组的 smaps。整机读数以开始运行前的一次 `/proc/meminfo` 为基准。这些读取占用 CPU 时间，这一批的 decode 吞吐不作为性能数据。

`ch12_numbers.py` 在整机已用内存最多的时刻计算“驱动等内核分配”：空闲内存（MemFree）的减少量减去匿名页（AnonPages）与 page cache（Cached）的增加量。第一次 prefill 结束的时刻由日志中请求开始的时间加 prefill 耗时得出。每种后端 1 次预热、3 次新进程，12 次运行都满足开始条件、没有出错。

本书 LiteRT-LM v0.20.0 记录为 `experiments/data/2026-12-06-v0.20.0/` 中的 `mac-e2b-ch12-memory-v0.20.0` 与 `android-e2b-ch12-memory-v0.20.0`（静态段目录记录见 `experiments/data/2026-09-29/e2b-sections.json`），结果写在第 13 章。

## 十四、第 14 章的图像与音频输入

本节对应第 14 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。两台设备都报告同一 Engine 上的第二次请求（理由见 3.5 节），每个条件 1 次预热、3 次新进程取中位数。

```bash
tmp/v0.20.0-venv/bin/python experiments/ch13_mac_multimodal.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-ch13-multimodal-v0.20.0
python3 experiments/android_ch13_multimodal.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch13-multimodal-v0.20.0
python3 experiments/derive/ch13_numbers.py
python3 experiments/derive/fig_13_2.py
```

输入有两份：`experiments/fixtures/m4/shapes.png`（640 × 480，从左到右为红色正方形、蓝色圆形与绿色三角形），以及 `experiments/fixtures/ch13/speech.wav`。后者由 macOS 的 `say` 合成、`afconvert` 转为 16 kHz 单声道，时长 5.109 s，原文与命令记录在同目录的 `fixture.json`。五个条件为：不带图的同一提示词、预算 70、140、280 的图像请求，以及要求转写的语音请求。主干与视觉编码器用 GPU，音频编码器用 CPU，最大上下文长度 4096，生成到模型的停止 token。

Mac 用 LiteRT-LM v0.20.0 Python 接口；Python `Engine` 现已直接提供 `max_vision_tokens_per_image` 参数（按消息覆盖仍可经 C 接口设置）。手机端则运行自编译 `litert_lm_advanced_main` 的 benchmark 模式，提示词为真实文本（prefill 与 decode 的 token 数都设为 0），因此仍经过 Conversation 路径与聊天模板。该命令行在每次请求后打印 `vision_executor`、`audio_executor` 的执行耗时，表 14-2 的编码器耗时即取自这里；全部 20 次运行均满足开始条件、没有出错。

本书 LiteRT-LM v0.20.0 记录为 `experiments/data/2026-12-06-v0.20.0/` 中的 `mac-e2b-ch13-multimodal-v0.20.0` 与 `android-e2b-ch13-multimodal-v0.20.0`，结果写在第 14 章。

主干用 NPU 的一批用 SM8750 专用包，视觉编码器用 GPU，音频编码器用 CPU，其余设置同手机的 GPU 批：

```bash
python3 experiments/android_ch13_npu.py --serial <设备序列号> \
  --out experiments/data/<日期>/android-e2b-ch13-npu-v0.20.0
```

每个条件共 4 轮，第 0 轮为预热，第 1 到 3 轮取中位数，每次运行前按开始条件等待。命令行在耗时超过 1 s 时以 s 为单位打印执行器耗时，汇总时由 `ch13_numbers.py` 从原始输出重新读取。日志显示专用包的视觉编码器在 GPU 上委托了 2245 个算子，通用包每个 signature 为 1477 个。本书记录为 `experiments/data/2026-12-06-v0.20.0/android-e2b-ch13-npu-v0.20.0`，结果写在第 14 章。

## 十五、第 15 章的向量模型与端侧 RAG

第 15 章的容器拆解与 M5 Pro 实测统一锚定 LiteRT-LM `v0.20.0`（PyPI `litert-lm==0.20.0`），模型包为 `litert-community/embeddinggemma-2-740m-litert-lm`（修订 `66011bd4`）：

- 段目录与模块体积拆解（表 15-2）：通过 `litert-lm-peek` 与 `litert-lm describe` 读取 `embeddinggemma-2-740m.litertlm` 的 16 个数据段及配置元数据。
- Matryoshka 截断维度、静态长度阶梯、超长处理、批量调用与中文 30 条笔记召回实测（表 15-3 至表 15-5）：经 Python `EmbeddingEngine` 直接调用 `output_size` 四档维度并在 M5 Pro 上统计多次中位数与 10 万条点积扫描耗时。

## 十六、第 16 章的取消与回调

本节对应第 16 章，模型为 Gemma 4 E2B 通用包（来源与哈希见第一节）。脚本在 Mac 上计时，要接交流电，并且不同时运行其他重负载。`ch14_mac_threads.py` 与 `mac_callback_threads.py` 均已按 LiteRT-LM v0.20.0 的 C API 1.0/1.1 签名（`LiteRtLmStatusCode` 与输出参数）直接调用异步 C 接口。

```bash
tmp/v0.20.0-venv/bin/python experiments/ch14_mac_threads.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-ch14-threads-v0.20.0
python3 experiments/derive/ch15_numbers.py
```

`ch14_mac_threads.py` 用 LiteRT-LM v0.20.0 的 Python 与 C 接口，CPU 8 线程，最大上下文长度 4096。每个进程建一个 Engine，先做一次预热请求，再测一项；三项各测 3 个进程。

- prefill 取消：Session 在工作线程上 prefill 3072 个 token，主线程在 prefill 开始 0.31 s 后调用 `cancel_process`，记录阻塞调用何时返回、是否抛出异常。此前先在新的 Session 上完整 prefill 一次同样的输入作为对照。
- decode 取消：短提示词 prefill 之后，用 C 接口 `litert_lm_session_run_decode_async` 注册只记录时间的回调；decode 开始 1.0 s 后取消，记录最后一次回调的时间与错误。
- 回调等待：同样经 C 接口注册回调，每段文本分别等待 0、5、20 ms，输出上限 128 个 token。decode 吞吐按第一段与最后一段文本之间的间隔计算。表 16-5 取自下面的拆分批次，这一项的读数正文不引用。

第 16 章另引用第 13 章的内存读数与缓存文件列表，采集方法见第十三节。

本书 LiteRT-LM v0.20.0 记录为 `experiments/data/2026-12-06-v0.20.0/mac-e2b-ch14-threads-v0.20.0`，结果写在第 16 章。

慢回调的拆分另用两个脚本：

```bash
tmp/v0.20.0-venv/bin/python experiments/mac_callback_threads.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-callback-threads-v0.20.0
tmp/v0.20.0-venv/bin/python experiments/mac_callback_qos.py \
  --model tmp/bench-v0.20.0-e2b/model.litertlm --out experiments/data/<日期>/mac-e2b-callback-qos-v0.20.0
```

`mac_callback_threads.py` 的预热、提示词与输出上限同上，在每段文本的回调进入与返回时各记一次时间，原始时刻按行存入清单。相邻两段文本的间隔等于本次回调耗时加上两次回调之间执行线程推进一步生成的耗时，每个进程内取平均，两部分可以直接相加。回调中的等待分两种：Python 的 `time.sleep`，与同样时长的忙等，各取 5 ms 与 20 ms。CPU 取 1 与 8 个线程，各 3 个进程，表 16-5 取 8 个线程。

`mac_callback_qos.py` 读取三种线程的 QoS 等级（`qos_class_self`）：Python 主线程、Python 创建的线程与执行线程。它在这三处各测 `time.sleep` 的实际时长，另用 `taskpolicy -l 0 -t 0` 与 `taskpolicy -l 5` 启动子进程，重测主线程。三处 sleep 5 ms 的中位数都约 7.5 ms。sleep 20 ms 在两个 Python 线程上为 26 到 27 ms（10% 到 90% 分位约 23.6 到 30.0 ms），在执行线程上为 30.0 ms；两种 taskpolicy 设置下结果相同。执行线程的 QoS 等级为 DEFAULT，主线程为 USER_INTERACTIVE。

本书 LiteRT-LM v0.20.0 记录为 `experiments/data/2026-12-06-v0.20.0/` 中的 `mac-e2b-callback-threads-v0.20.0` 与 `mac-e2b-callback-qos-v0.20.0`，汇总见 `ch15_numbers.py`。
