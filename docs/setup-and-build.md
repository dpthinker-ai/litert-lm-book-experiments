# 环境配置、模型文件与 Android 交叉编译

> 所有命令默认在仓库根目录运行。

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
| `/data/local/tmp/litertlm-v020/ch3-capi/`、`ch3-capi-cpusampler/` | C 接口库、同批的预编译库与测试客户端；后者去掉两个 GPU 采样库 | 第五节起的客户端与第 6 章的 `decide_probe` |
| `/data/local/tmp/litertlm-v020/ch3-cache/`、`m3-cache/` | 缓存分组用的缓存目录；客户端在 GPU 上的编译缓存 | 第五节 |
| `/data/local/tmp/litertlm-v020/npu/` | Qualcomm dispatch 库、QAIRT 运行库与平台验证工具 | 各批次的 NPU 运行 |
| `/data/local/tmp/litertlm/model-e2b-npu.litertlm` | Gemma 4 E2B 的 SM8750 专用包 | 各批次的 NPU 运行，路径写在 `android_bench.py` 中 |

### C 接口库与测试客户端

手机上的测试客户端链接 LiteRT-LM v0.20.0 的 C 接口库（C API 1.0/1.1 契约）。`common/build_m3_android.sh` 先核对源码提交并检查工作区是否干净，再以上面的 Bazel 参数编译 C API 动态库 `//c:litert-lm`，最后用 NDK 的 clang 编译测试客户端。输出目录 `tmp/v020-android/capi-bundle/` 包含 `liblitert-lm.so`、`libLiteRt.so`、7 个预编译库和客户端。

仓库 `experiments/` 中面向全书正文复现的核心 Python 脚本（`mac_e2b_steady.py`、`mac_threads.py`、`mac_ch9_mtp.py`、`ch7_kv_memory.py`、`mac_threads.py`、`mac_callback_threads.py`、`mac_callback_qos.py`）与 C++ 客户端源码（`ch3_probe.cc`、`decide_probe.cc`）均已按 LiteRT-LM v0.20.0 的 C API 1.0/1.1 契约更新，可直接运行或通过 NDK 交叉编译。此外，LiteRT-LM v0.20.0 的 `liblitert-lm.dylib` 仅导出 `litert_lm_*` 符号而隐藏内部 `LiteRt*` 符号，直接调用 `LiteRt*` C ABI 的底层验证脚本（第十一节 `moe_layer_check.py` 等）需改链由 `LITERT_REF = bf49eb62` 独立构建的 `libLiteRt.dylib`。

```bash
export LITERT_LM_SOURCE=/你的路径/LiteRT-LM-v0.20.0
export ANDROID_HOME="$HOME/Library/Android/sdk"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
bash common/build_m3_android.sh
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

`ADSP_LIBRARY_PATH` 把推送目录排在系统目录之前，`android_bench.py` 的 NPU 命令使用同一取值。平台验证工具查询 DSP 的核心版本，并运行 calculator 单元测试。本书记录的输出保存为 `data/v0.20.0/npu-probe-v0.20.0/validator-dsp.txt`，同目录另存 NPU 文件的 SHA-256 与 QAIRT 2.51.1 版本记录。

专用包推送到设备的固定路径，采集器从这里读取：

```bash
adb -s "$SERIAL" shell mkdir -p /data/local/tmp/litertlm
adb -s "$SERIAL" push tmp/e2b/gemma-4-E2B-it_qualcomm_sm8750.litertlm \
  /data/local/tmp/litertlm/model-e2b-npu.litertlm
```

NPU 的命令另加 `--litert_dispatch_lib_dir` 指向 NPU 目录，并把该目录加入 `LD_LIBRARY_PATH` 与 `ADSP_LIBRARY_PATH`。核对日志中有 dispatch 库的加载记录与 `Creating new QNN context`。

### 手机上的采集器与开始条件

采集器 `common/android_bench.py` 通过 `adb` 串行运行 `litert_lm_advanced_main` 的 benchmark 模式，每个条件先预热 1 次，再测 3 次，每次都是新进程。它的默认开始条件是：至少静置 30 s，再等到系统热状态为 0、电池温度不高于 36 °C（最多等 900 s；可用 `--min-rest-s`、`--cool-c`、`--max-wait-s` 调整）。第四节早先的几批用这组条件。此后的批次改用 `experiments/phone_gate.py` 的 `cool_down_strict`（第五节），并在一次运行后热状态达到 4 时停止整批。采集器还在每次运行前后记录电量、供电、电池温度与系统热状态。输出目录必须尚不存在；`raw/` 保存每次运行的完整日志，`manifest.json` 保存设备属性、设备文件的 SHA-256 与逐次记录。

汇总器 `common/android_bench_summarize.py` 不连接手机，从 `raw/*.log` 重算全部指标，写出 `summary-recomputed.csv` 与 `runs-recomputed.csv`。它按日志判断每次运行的缓存状态：CPU 看 XNNPACK 权重缓存是读入还是写出，GPU 看推理上下文是否从序列化数据初始化。只有运行开始时热状态为 0 的运行计入统计。日志中的 `Peak private footprint` 标作 MB，按 1024² 换算，实为峰值 RSS 与 swap 之和的 MiB 数。
