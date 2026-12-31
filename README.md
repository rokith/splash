# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**围绕模型打造的 Apple 芯片本地推理引擎。**

Splash 在一台 Mac 上运行编码代理以及兼容 OpenAI 或 Anthropic 的应用。它结合
[DFlash2](https://inco.ai/blog/dflash2/) 投机解码、专用 Metal 内核、连续批处理和自动内存管理。

Splash 在请求与会话之间复用已缓存的前缀，即使内存紧张也能复用。

> **本 fork** — [rokith/splash](https://github.com/rokith/splash)，`main` 分支（与 `feat/ds41-1.9.3` 同步）—
> 基于上游 **1.9.3**，合入了 [HNRow/splash `feat/ds41-1.7.7`](https://github.com/HNRow/splash/tree/feat/ds41-1.7.7)
> 的 DeepSeek-V4.1-Flash 引擎：原生 MXFP4 safetensors 权重（510 GB）、mHC/Engram、稀疏潜在注意力、
> DSpark 块草稿模型和视觉塔，全部在一台 Mac 上运行。在 Mac Studio M5 Ultra 512 GB 上的部署说明见
> [docs/deploy-m5-ultra.md](docs/deploy-m5-ultra.md)；原分支的实测数据和优化记录见
> [docs/ds41-perf.md](docs/ds41-perf.md)；逐提交的改动以及每项改动如何落到 1.9.3 见
> [docs/ds41-port-notes.md](docs/ds41-port-notes.md)。

## 快速开始

[下载 Splash 桌面应用](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
（适用于 Apple M3 或更新芯片、macOS 26.4 或更新系统）：打开磁盘映像，把 Splash 拖进“应用程序”。

用 [Homebrew](https://brew.sh) 安装 CLI 并启动模型：

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

内存为 [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs) 或 [24 GB](docs/performance.md#smaller-ggufs-on-24-gb-macs)
的 Mac 推荐模型见性能文档。

首次运行会下载模型和配套的草稿模型，之后启动会复用两者。参见
[存储需求](docs/server.md#model-storage)。

出现 `Ready` 后保持终端打开，在浏览器打开 <http://127.0.0.1:8000>，或者在另一个终端里运行
已安装的编码代理：

```bash
splash opencode    # 或: splash claude / splash codex / splash hermes / splash pi
```

如果服务用别的 `--port` 启动，给代理传同样的 `--port`。

在服务终端按 Ctrl+C 停止 Splash。LM Studio Bionic 用户可参考
[Splash 设置指南](https://lmstudio.ai/blog/splash-engine)。

## 使用 API

支持 OpenAI Chat Completions、Responses 和 Completions，以及 Anthropic Messages，
包括流式输出、工具调用、JSON Schema 输出和 base64 图片/PDF：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

推理默认跟随模型自身设置。在 Chat 接口中，对带思考开关的模型可以用 `"reasoning_effort": "none"`
关闭思考。Flint 自行决定，Inkling-2-Mini 可能仍会短暂思考，Muse Glimmer 和 Mistral 5 Nano 总是思考。
Anthropic Messages 接口用 `thinking`。

[推理设置](docs/server.md#default-reasoning-effort) ·
[工具调用](docs/api.md#tool-calls) ·
[API 细节](docs/api.md)

## 模型

Splash 会为下面每个模型自动选择匹配的 DFlash2 草稿模型。

| 模型 | GGUF 示例 | MLX 示例 |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Mistral-5-Nano | [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main) | [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |
| DeepSeek-V4.1-Flash（本 fork） | 原生 MXFP4：`Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored:main` | — |

[更多模型](docs/models.md#more-models)：Qwen3.8-27B、Qwen3.6-35B-A3B、Qwen3.5-122B-A10B 和 Flint。

用 `--model OWNER/REPO:VARIANT` 选择 GGUF 变体。`splash list` 显示已安装的模型，
`splash remove MODEL` 删除模型。内存小于 48 GB 的 Mac 运行 Mistral 5 Nano 见
[更小的文件](docs/models.md#mistral-5-nano)。

- **权重** · Splash 也支持兼容的 [AWQ、GPTQ、AutoRound 和 compressed-tensors](docs/models.md#integer-targets)
  检查点、[块缩放 FP8](docs/models.md#fine-grained-fp8-targets)、MXFP4、MXFP8、NVFP4 和 [BF16/F16](docs/models.md#16-bit-weights)。
  Qwen4-35B-A3B 还可加载 [oQh v2](docs/models.md#oqh-v2) 检查点。
- **[LoRA](docs/models.md#lora-adapters)** · 加 `--lora DIR` 应用 PEFT 适配器，无需改动基础权重。
- **[Mac 应用](docs/package.md#desktop-app)** · 点模型旁的 **…** 选择聊天模板，或从磁盘 / Hugging Face 加载 LoRA 适配器或 DFlash2 草稿。

[全部支持的格式](docs/models.md#upstream-model-loading) ·
在 [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs) 和 [24 GB Mac](docs/performance.md#smaller-ggufs-on-24-gb-macs) 上测试的模型

离线提供本地文件：把 Splash 指向 GGUF 文件或模型目录：

```bash
splash serve --model local/qwen4 \
  --model-dir /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M \
  --draft-model /models/Qwen4-35B-A3B-DFlash2
```

这样不会访问 Hub；`--model` 是 API 上报的名字。省略 `--draft-model` 会使用该系列的草稿或 Hub 缓存，
或者加 `--mmproj /models/mmproj-BF16.gguf` 提供 GGUF 的视觉模型。
详见[本地模型文件](docs/models.md#local-model-files)。

**DeepSeek-V4.1-Flash**（本 fork）直接加载原生 MXFP4 safetensors 仓库而不是 GGUF：
`splash serve --model Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored:main
--activations auto --ple-memory 32G --cache-history-spacing 64K --max-concurrent-requests 8
--persistent-cache`。Splash 从 SSD 流式读取 189 GiB 的 Engram 表，并保留 32 GB 行缓存。
详见[在 M5 Ultra 上部署](docs/deploy-m5-ultra.md)。

## 设置

Splash 会自动确定内存和上下文。Qwen4、Muse Glimmer 和 Mistral 5 Nano 在内存允许时支持最多
1,048,576 token。要覆盖某个设置，把参数传给 `splash serve`。

| 选项 | 用途 |
| --- | --- |
| `--max-memory 28G` | 限制 Metal 内存用量。 |
| `--idle-release off` | 空闲时保持模型加载（默认超时：10m）。 |
| `--max-context 100K` | 设置上下文上限。 |
| `--max-concurrent-requests 16` | 同时处理最多 16 个请求。默认 4，最大 64。 |
| `--language-only` | 跳过视觉，只服务文本。 |
| `--kv-format` | INT8（默认）、BF16 或 [4-bit](docs/server.md#kv-cache-precision)。 |
| `--state-format bf16` | 使用 BF16 递归状态，大小为原来一半。默认 FP32。 |
| `--cached-states exact` | 不量化地缓存递归状态。默认 INT8。 |
| `--activations bf16` | 使用 BF16 激活。 |
| `--disable-ane` | 只用 GPU 做预填充。 |
| `--max-cache-disk 16G` | 限制 SSD 缓存（自动：最多 32 GiB）。`0` 表示禁用。 |
| `--persistent-cache` | 重启后保留 SSD 缓存，加密存储。默认关闭。 |

在 M5 及更新芯片的 Mac 上，权重允许时 Splash 用 [INT8 激活](docs/server.md#activation-precision) 读取提示
（Inkling-2-Mini 除外）。符合条件的模型在更快时用神经引擎做预填充。

服务默认监听 localhost 且无鉴权。局域网访问、鉴权、其他来源的浏览器应用等选项见
[服务配置](docs/server.md#server-configuration) 或 `splash serve --help`。
[并发请求](docs/server.md#many-requests-at-once) ·
[KV 精度](docs/server.md#kv-cache-precision) ·
[SSD 缓存](docs/server.md#ssd-cache) ·
[高级内存设置](docs/server.md#memory-and-context)

## 性能

在 M5 Pro 上通过 HTTP 运行的部分 SPEED-Bench 编码提示：

- **Splash 1.0** 在 16 核 GPU、48 GB 内存上测了 35B 和 27B。倍率相对发布基准中最快的其他引擎。
- **Splash 1.4.0** 在 20 核 GPU、64 GB 上测了 Flash-Next Q2_0。倍率相对用同一 GGUF 的 Strata。

| 指标 | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| 解码 · 短提示 | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| 预填充 · 32K 提示 | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| 缓存后首 token · 32K 重放 | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| 聚合解码 · 4 个并发短提示 | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[发布基准](https://inco.ai/blog/splash/) ·
[Flash-Next 基准](https://github.com/incoai/splash/releases/tag/1.4.0) ·
[本地运行基准](docs/validate.md#local-benchmarks) ·
[在你的 Mac 上对比引擎](docs/validate.md#speed-against-other-engines)

### GGUF 对比 llama.cpp

同样用 Unsloth UD-Q4_K_M 权重跑在 Metal 上，解码速度（tok/s）：

| 模型 | 引擎 | M5 Pro，20 核 GPU | M3 Max，40 核 GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | 带 MTP 的 llama.cpp | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

也就是在 35B 上快 **2.5–3.2×**，在 27B 上快 **4.5–5.3×**（对比 MTP 是 **2.7–4.6×**）。

**与 llama.cpp 的预测高度接近。**

| 下一 token 一致率 ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp：CPU 对比 GPU | 97.8% | 96.5–96.9% |
| llama.cpp：单 token 对比批处理 | 99.65–99.75% | 97.95% |
| **Splash 对比 llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

下一 token 对比使用 BF16 KV 和 `--disable-ane`。
[基准细节](docs/performance.md#gguf-against-llamacpp)

## 设计

每个受支持的模型都配有一个训练好的 DFlash2 草稿模型和针对其形状的 Metal 内核。运行时、调度器、
缓存和 API 是共用的。权重加载时转换成内核布局，磁盘上不留副本；内核预编译发布，不需要 Xcode
或本地调优。[Splash 的工作原理](https://inco.ai/blog/splash/)

## 更多

- [Splash 1.9.3 更新内容](docs/release-notes/1.9.3.md)
- [文档](docs/README.md)：配置、API、内部实现、构建和测试。
- [问题与反馈](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE)。GGUF 内核包含来自 llama.cpp 的 MIT 许可代码；见
  [第三方声明](THIRD_PARTY_NOTICES)。模型权重遵循各自的许可。
