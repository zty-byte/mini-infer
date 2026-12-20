# Mini-Infer v0.2.2 (`v0.2.2-dense-stable`) · 8 GB 消费级显卡 LLM 推理系统优化引擎

在单张 **8 GB 显存（RTX 5060 Laptop）+ 7.4 GiB WSL2 内存** 的受限笔记本上，纯用 PyTorch 构建面向开源标准架构（**Qwen2.5 0.5B / 3B / 7B**）的端到端 LLM 推理优化引擎：

- **零 OOM 流式 `meta`-device 分片量化加载**：在 7.4 GiB 内存 + 8 GB 显存下，7 秒内将原版 14.2 GiB 的 **Qwen2.5-7B** 压缩至 **4.57 GiB**（加载峰值内存 < 500 MiB），且对共享词表模型严格校验配置一致性；
- **Group-wise INT4 双后端（PyTorch 位打包参考 + 原生 CUDA TinyGEMM `4.56×` 融合加速）** 与 Per-Channel INT8；
- **StaticCache + `torch.compile`（CUDA Graph）** 砸碎调度墙，叠加引擎内置 **Chunked Prefill** 与严格防脏读的 **`StaticInt8KVCache`** 化解 16K 长上下文 OOM；
- **Adaptive Speculative Decoding（自适应投机采样）**：支持跨词表 padding 对齐（`0.5B 151,936 → 7B 152,064`）、Greedy 与向量化无损 Rejection Sampling、双端定长编译验证图与精确 KV 回滚。

完整实验数据、调和/算术双口径对比、四域 PPL/KL 回归与 3B 分叉隔离诊断见 [reports/benchmark_results.md](reports/benchmark_results.md)。

---

## 核心实测汇总（RTX 5060 Laptop 8 GB）

| 模型规模 | 朴素基线（BF16 Eager） | Mini-Infer 方案 | 峰值显存 | Decode 吞吐（峰值 / 均值 / 最低） |
|---|---|---|---:|---:|
| **Qwen2.5-0.5B** | 998 MiB · 35.0 tok/s | INT4 TinyGEMM + Static + Compile | **491 MiB** (-51%) | **350.0 tok/s**（单流 **10.0×**） |
| **Qwen2.5-3B (BF16)** | 6,046 MiB · 28.6 tok/s | BF16 + Compile + `0.5B-INT4` 投机 | 6,546 MiB | **130.2 / 102.0 / 70.7 tok/s** |
| **Qwen2.5-3B (INT4)** | 6,046 MiB · 28.6 tok/s | INT4 + Compile + `0.5B-INT4` 投机 (K=3) | **2,517 MiB** (-58%) | **148.3 / 132.1 / 108.4 tok/s** |
| **Qwen2.5-7B (BF16 head)** | **14.2 GiB OOM** | 流式加载 + INT4 (BF16 head) + 投机 (K=5) | **5,927 MiB** | **137.0 / 109.8 / 70.8 tok/s** |
| **Qwen2.5-7B (全 INT4)** | **14.2 GiB OOM** | 流式加载 + 全 INT4 + Adaptive (1,2,3,5) | **5,151 MiB** | **148.9 / 116.8 / 77.1 tok/s**（调和均值 108.2） |
| **Qwen2.5-7B (16K)** | **8K / 16K OOM** | Chunked Prefill (`512`) + INT8 KV | **5,380 MiB** | 16K 稳定通过（KV 显存 **-49.2%**） |

---

## 项目结构

```text
mini-infer/
├── LICENSE                         # MIT 开源协议
├── pyproject.toml                  # 包声明与运行时依赖 (v0.2.2)
├── .gitignore                      # 严格排除 .venv/ 与 models/
├── mini_infer/
│   ├── quant/
│   │   ├── int8.py                 # Per-Channel 对称 INT8 权重量化
│   │   └── int4.py                 # Group-wise 非对称 INT4（PyTorch 位打包 + CUDA TinyGEMM）
│   ├── loader.py                   # 零 OOM 流式 meta-device 分片量化加载器（含共享词表诚实校验）
│   ├── engine.py                   # 统一单流引擎（Dynamic/Static/StaticInt8 KV + Chunked Prefill + Compile）
│   ├── kv_cache.py                 # Int8KVCache 与防脏读预分配 StaticInt8KVCache
│   └── speculative/
│       └── decoder.py              # 投机采样（跨词表对齐 + 向量化 Rejection Sampling + Adaptive + 双端编译）
├── bench/
│   ├── baseline_bench.py           # 显卡真实带宽上限 + TTFT / TPOT / MBU 基线体检
│   ├── quant_bench.py              # BF16 / INT8 / INT4 / Compile 吞吐与严谨双口径 MBU
│   ├── quality_bench.py            # 四域快速回归（严格 token 加权 Corpus PPL + KL 散度）
│   ├── long_context_bench.py       # 512~16K 长上下文 OOM 临界点对照
│   ├── spec_bench.py               # 多任务 × 多 K 投机采样对照（vs Eager & vs Compile）
│   ├── stage4_bench.py             # StaticInt8KVCache 与 Adaptive 投机采样对照
│   └── divergence_debug.py         # 3B-INT4 Eager vs Compile 分叉隔离诊断脚本
├── scripts/
│   ├── demo.py                     # 统一 CLI 推理演示（支持 --adaptive 与 --prefill-chunk-size）
│   ├── run_all_tests.py            # 一键全套 5 组自动化验收测试
│   ├── download_models.py          # Qwen2.5 模型自动镜像下载
│   └── inspect_weights.py          # safetensors 权重结构核验
├── tests/                          # 5 套全覆盖测试（含边界校验、60k TV 检验、0.5B->7B 双编译随机回归）
└── reports/                        # 完整实验报告与 15 份原始 JSON 实测数据
```

---

## 从零复现指南

### 1. 创建全新虚拟环境并安装依赖（推荐 WSL2 Ubuntu + NVIDIA CUDA）
```bash
python3 -m venv .venv
source .venv/bin/activate

# 先按本地 CUDA 驱动安装对应 PyTorch（参考已验证环境：torch==2.11.0+cu128, transformers==5.27.1）
pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.5.0"

# 安装本项目及全部运行时依赖（transformers, safetensors, huggingface-hub）
pip install -e .
```

### 2. 下载 Qwen2.5 权重
```bash
python scripts/download_models.py Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct
```

### 3. 运行全套自动化验收测试（5/5）
```bash
python scripts/run_all_tests.py           # 完整测试（含 60k 分布 TV 检验与 0.5B->7B 双端编译随机回归）
python scripts/run_all_tests.py --fast    # 快速回归（仅需 0.5B）
```

### 4. 一键命令行体验（`scripts/demo.py`）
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
