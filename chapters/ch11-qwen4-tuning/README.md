# 第 11 章：Qwen4-35B-A3B 在 24 GB Mac 上的三层系统调优

> 本章独立沿用 `litert-lm-nightly 0.21.0.dev20261203` 与 `litert-community/Qwen4-35B-A3B`（27.38 GiB），在 24 GB Apple M5 Pro 上实测。

## 1. 环境准备与补丁边界

1. **原版基线**：安装 `litert-lm-nightly==0.21.0.dev20261203` 仅可用于复现 24 GB Mac 上的默认换页基线（`0.285 tokens/s`），**原版 nightly 的 Python API 与 CLI 尚未透出 Metal 常驻集合参数，也不识别本地环境变量 `LITERT_LM_METAL_RESIDENCY_SET=1`**。
2. **三层优化补丁**：复现优化 1–3 须从包含对应 PR 的源码构建：
   - 优化 1（Metal 常驻集合透出）：`LiteRT-LM#4958` / `#4959`（上游 PR 使用 `--gpu-enable-metal-residency-set` CLI 参数与 `Engine(..., gpu_enable_metal_residency_set=...)` Python 参数；正文 11.2 节本地实验环境使用 `LITERT_LM_METAL_RESIDENCY_SET=1` 触发）
   - 优化 2（免引用计数命令缓冲区与 64 算子合批）：`ml-drift#39` / `#40`
   - 优化 3（图编译期零拷贝 `kBuffer` Reshape 别名）：`ml-drift#41` / `#42`
3. 提高 macOS Metal GPU 常驻内存上限至 19 GB（重启后恢复默认）：

```bash
sudo sysctl iogpu.wired_limit_mb=19456
```

## 2. 复现命令

在合入 `LiteRT-LM#4959` 的构建中，通过 CLI 参数启用常驻集合（本地补丁环境改用 `LITERT_LM_METAL_RESIDENCY_SET=1`）：

```bash
litert-lm run litert-community/Qwen4-35B-A3B --backend=gpu --gpu-enable-metal-residency-set
```

通过本章 Python 基准脚本采集加载时间、TTFT 与 `BenchmarkInfo`（若未安装包含 `#4959` 的 `litert_lm`，脚本会提前报错提示）：

```bash
# 开启 Metal 常驻集合（优化 1）
python3 chapters/ch11-qwen4-tuning/ch11_qwen4_bench.py

# 关闭常驻集合（复现 24 GB Mac 上的 SSD 反复换页基线）
python3 chapters/ch11-qwen4-tuning/ch11_qwen4_bench.py --no-residency-set
```

## 3. 对称消融口径

验证优化 3（约 1% 量级收益）时，须在同一二进制内通过运行时开关按 **ABBA-BAAB**（关、开、开、关、开、关、关、开）顺序连续跑 8 轮静默基准，以抵消温升与缓存漂移（详见正文 11.4.2 节）。
