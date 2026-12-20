# Mini-Infer

**A lightweight LLM inference engine for memory-constrained consumer GPUs.**
面向低显存消费级 GPU（**8 GB VRAM + 7.4 GiB WSL2 RAM**）的轻量级大模型推理引擎，基于纯 PyTorch 实现流式量化加载、INT4 片上融合计算、长上下文 KV Cache 优化与自适应投机采样——将原本无法加载的 14.2 GiB `Qwen2.5-7B` 跑出 **148.9 tok/s** 峰值并稳定支持 **16K 上下文**，开箱即可本地多轮流式对话。

[![CI](https://github.com/zty-byte/mini-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/zty-byte/mini-infer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg)](pyproject.toml)
[![Release](https://img.shields.io/badge/Release-v0.3.0-0F9D8A.svg)](https://github.com/zty-byte/mini-infer/tags)

[快速开始](#快速开始) · [本地开聊](#4-交互式多轮聊天) · [系统架构](#系统架构) · [实验总报告](reports/benchmark_results.md) · [原始 JSON 数据](reports/) · [核心代码](mini_infer/)

| 0.5B Decode | 7B Decode (Peak) | 7B Long Context | Hardware Budget |
| :---: | :---: | :---: | :---: |
| **350.0 tok/s** | **148.9 tok/s** | **16K Tokens** | **8 GB VRAM** |
| `10.0×` vs BF16 · `491 MiB` | 从 14.2 GiB OOM → `5.03 GiB` | `5.25 GiB` · KV `-49.2%` | RTX 5060 Laptop + 7.4 GiB RAM |

<p align="center">
  <img src="assets/hero_benchmarks.png" alt="Mini-Infer 3-Panel Benchmark Results" width="100%">
</p>

> **图表说明**：由 [`scripts/plot_benchmarks.py`](scripts/plot_benchmarks.py) 直接读取 [`reports/*.json`](reports/) 真实实测数据自动生成（同时提供矢量版 [`assets/hero_benchmarks.svg`](assets/hero_benchmarks.svg)）。左图投机采样展示三类任务峰值（完整峰值 / 算术均值 / 调和均值 / 最低值见下表与[实验总报告](reports/benchmark_results.md)）；中图同时标出 8 GB 物理显存与 95% 实测硬上限（~7.56 GiB）；右图如实保留固定大 `K=7` 在低接受率任务上的负加速（`0.89×`）。

---

## 核心实测汇总（RTX 5060 Laptop 8 GB）

| 模型规模 | 朴素基线（BF16 Eager） | Mini-Infer 方案 | 峰值显存 | Decode 吞吐（峰值 / 算术均值 / 最低） |
|---|---|---|---:|---:|
| **Qwen2.5-0.5B** | 998 MiB · 35.0 tok/s | INT4 TinyGEMM + Static + Compile | **491 MiB** (-51%) | **350.0 tok/s**（单流 **10.0×**） |
| **Qwen2.5-3B (BF16)** | 6,046 MiB · 28.6 tok/s | BF16 + Compile + `0.5B-INT4` 投机 | 6,546 MiB | **130.2 / 102.0 / 70.7 tok/s** |
| **Qwen2.5-3B (INT4)** | 6,046 MiB · 28.6 tok/s | INT4 + Compile + `0.5B-INT4` 投机 (K=3) | **2,517 MiB** (-58%) | **148.3 / 132.1 / 108.4 tok/s** |
| **Qwen2.5-7B (BF16 head)** | **14.2 GiB OOM** | 流式加载 + INT4 (BF16 head) + 投机 (K=5) | **5,927 MiB** | **137.0 / 109.8 / 70.8 tok/s** |
| **Qwen2.5-7B (全 INT4)** | **14.2 GiB OOM** | 流式加载 + 全 INT4 + Adaptive (1,2,3,5) | **5,151 MiB** | **148.9 / 116.8 / 77.1 tok/s**（调和均值 108.2） |
| **Qwen2.5-7B (16K)** | **8K / 16K OOM** | Chunked Prefill (`512`) + INT8 KV | **5,380 MiB** | 16K 稳定通过（KV 显存 **-49.2%**） |

---

## 系统架构

```mermaid
flowchart LR
    subgraph Load["1. Zero-OOM Streaming Loader"]
        W["Qwen2.5 Safetensors"] --> M["Meta Device Skeleton"]
        M --> Q["On-the-fly INT4 TinyGEMM / INT8"]
        Q --> TM["Target Model (3B / 7B)"]
        Q --> DM["Draft Model (0.5B)"]
    end

    subgraph Engine["2. Single-Stream Engine & Long Context"]
        TM --> IE["InferenceEngine"]
        IE --> CP["Chunked Prefill (chunk=512)"]
        IE --> SC["StaticCache + torch.compile"]
        IE --> I8["StaticInt8KVCache (O(1) Rollback)"]
    end

    subgraph Spec["3. Speculative Decoding Loop"]
        TM --> SD["SpeculativeDecoder"]
        DM --> SD
        SD --> VA["Cross-Vocab Padding Mask"]
        SD --> AG["Adaptive Gamma (1, 2, 3, 5)"]
        SD --> RS["Vectorized Rejection Sampling"]
        SD --> RB["Exact KV Cache Rollback"]
    end
```

### 关键技术特性
- **零 OOM 流式 `meta`-device 量化加载**（`mini_infer/loader.py`）：7 秒内将 14.2 GiB `Qwen2.5-7B` 流式压缩至 4.57 GiB，严格保护 `tie_word_embeddings` 配置一致性。
- **Group-wise INT4 双后端**（`mini_infer/quant/int4.py`）：PyTorch 2-in-1 位打包参考后端 + 原生 CUDA TinyGEMM（`_weight_int4pack_mm`）片上解包融合，单层 M=1 GEMV 实测 **4.56×**。
- **长上下文显存管理**（`mini_infer/engine.py`, `mini_infer/kv_cache.py`）：引擎内置 Chunked Prefill 与预分配 `StaticInt8KVCache`（跨 Transformers 5.x 嵌套 `kwargs` 全链位置校验 + 防跨请求脏读 + $O(1)$ 回滚）。
- **自适应投机采样**（`mini_infer/speculative/decoder.py`）：跨词表 padding 对齐（`0.5B 151,936 → 7B 152,064`）、向量化无损 Rejection Sampling（60k 样本 TV 距离 `0.00378` + 21 组多步确定性拒绝分支验证）、双端定长编译验证图。

---

## 项目结构

```text
mini-infer/
├── .github/workflows/ci.yml        # GitHub Actions 纯 CPU 自动化 CI（语法 + 6 组核心单测）
├── LICENSE                         # MIT 开源协议
├── pyproject.toml                  # 包声明与运行时/绘图可选依赖 (v0.3.0)
├── assets/                         # README 主图（300 DPI PNG + 矢量 SVG）
├── mini_infer/
│   ├── quant/
│   │   ├── int8.py                 # Per-Channel 对称 INT8 权重量化
│   │   └── int4.py                 # Group-wise 非对称 INT4（PyTorch 位打包 + CUDA TinyGEMM）
│   ├── loader.py                   # 零 OOM 流式 meta-device 分片量化加载器
│   ├── engine.py                   # 统一单流引擎（Dynamic/Static/StaticInt8 KV + Chunked Prefill + Compile）
│   ├── kv_cache.py                 # Int8KVCache 与防脏读预分配 StaticInt8KVCache
│   ├── chat_utils.py               # 增量 UTF-8/BPE 防乱码流式解码器与整轮历史裁剪
│   └── speculative/
│       └── decoder.py              # 投机采样（跨词表对齐 + 向量化 Rejection Sampling + Adaptive + 双端编译）
├── bench/                          # Roofline / 量化 / 四域 PPL+KL / 长上下文 / 投机采样 / 3B 分叉诊断基准
├── scripts/
│   ├── chat.py                     # 交互式多轮终端聊天 CLI（一次预热复用 + 流式输出 + 自动裁剪历史）
│   ├── demo.py                     # 单次推理命令行演示（支持 --adaptive 与 --prefill-chunk-size）
│   ├── plot_benchmarks.py          # 直接读取 reports/*.json 复现三联主图（PNG + SVG）
│   ├── run_all_tests.py            # 一键 GPU 全套 5 组自动化验收测试
│   ├── download_models.py          # Qwen2.5 模型自动镜像下载
│   └── inspect_weights.py          # safetensors 权重结构核验
├── tests/                          # 纯 CPU CI 单测 (test_cpu_unit.py) + 5 套 GPU 端到端验收测试
└── reports/                        # 完整实验报告与 15 份原始 JSON 实测数据
```

---

## 快速开始

> **开箱即用与环境要求**
> - **GPU 完整体验（推荐）**：Linux / WSL2 Ubuntu + **NVIDIA RTX 30 / 40 / 50 系显卡（Ampere `sm_80+`，≥ 8 GB 显存）**，原生支持 BF16、CUDA TinyGEMM INT4 与 `torch.compile`。按本机 `nvidia-smi` 的 CUDA 版本将下方 `cu128` 替换为 `cu124 / cu126 / cu128` 即可。
> - **无 GPU / 原生 Windows**：纯 CPU 可直接运行 `python tests/test_cpu_unit.py` 验收核心逻辑；原生 Windows 若遇 Triton 兼容限制可在 `chat.py` 中附加 `--no-compile`（推荐 WSL2 以获得完整编译加速）。

### 1. 创建全新虚拟环境并安装依赖
```bash
python3 -m venv .venv
source .venv/bin/activate

# 按本地 CUDA 驱动选择 cu124 / cu126 / cu128（参考已验证环境：torch==2.11.0+cu128, transformers==5.27.1）
pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.5.0"

# 安装本项目及全部运行时依赖（如需重绘图表请改用 pip install -e ".[plot]"）
pip install -e .
```

### 最短体验路径（已装依赖，1 分钟 1 GB 权重开聊）
```bash
python scripts/download_models.py Qwen/Qwen2.5-0.5B-Instruct
python scripts/chat.py --model models/Qwen2.5-0.5B-Instruct --no-compile
```

### 2. 无 GPU 快速验收（CI 同款纯 CPU 单测）与图表复现
```bash
python tests/test_cpu_unit.py        # ~2 秒，无需 GPU 与权重，6 组单测覆盖量化/缓存防脏读/60k TV/多步拒绝/流式裁剪
python scripts/plot_benchmarks.py    # 直接从 reports/*.json 重新生成 assets/hero_benchmarks.{png,svg}
```

### 3. 下载 Qwen2.5 权重并运行完整 GPU 验收测试（5/5）
```bash
python scripts/download_models.py Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct

python scripts/run_all_tests.py           # 完整测试（含 60k 分布 TV 检验与 0.5B->7B 双端编译随机回归）
python scripts/run_all_tests.py --fast    # 快速回归（仅需 0.5B）
```

### 4. 交互式多轮聊天
```bash
# 7B 全 INT4 + 0.5B 自适应投机采样多轮流式对话（模型与编译仅预热一次，支持 /clear 与 /exit）
python scripts/chat.py \
    --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --draft models/Qwen2.5-0.5B-Instruct --draft-quant int4 \
    --adaptive --temperature 0.7 --top-p 0.9

# 单模型模式（如 3B INT4 + Static + Compile）
python scripts/chat.py --model models/Qwen2.5-3B-Instruct --quant int4 --temperature 0.7
```
> 注：Benchmark 报告纯引擎吞吐（`on_token=None` 不引入额外同步与打印开销）；`chat.py` 展示含终端流式输出的端到端体感速度。

### 5. 单次推理演示（`scripts/demo.py`）
```bash
# 7B 全 INT4 + 0.5B 自适应投机采样（峰值 5.03 GiB）
python scripts/demo.py --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --draft models/Qwen2.5-0.5B-Instruct --draft-quant int4 --adaptive --temperature 0.0

# 7B 跨词表随机采样（T=0.8, top_p=0.9）
python scripts/demo.py --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --draft models/Qwen2.5-0.5B-Instruct --draft-quant int4 --adaptive --temperature 0.8 --top-p 0.9

# 7B 长提示词 Chunked Prefill + StaticInt8KVCache
python scripts/demo.py --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --cache-mode static_int8 --prefill-chunk-size 512
```

---

## License

本项目基于 [MIT License](LICENSE) 开源。
