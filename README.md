# Mini-Infer · 8 GB 消费级显卡 LLM 推理系统优化引擎

在单张 **8 GB 显存（RTX 5060 Laptop）+ 7.4 GiB WSL2 内存** 的受限笔记本上，纯用 PyTorch 构建面向开源标准架构（**Qwen2.5 0.5B / 3B / 7B**）的端到端 LLM 推理优化引擎：

- **零 OOM 流式 `meta`-device 分片量化加载**：在 7.4 GiB 内存 + 8 GB 显存下，7 秒内将原版 14.2 GiB 的 **Qwen2.5-7B** 压缩至 **4.57 GiB**（加载峰值内存 < 500 MiB）；
- **Group-wise INT4 双后端（PyTorch 位打包参考 + 原生 CUDA TinyGEMM `4.56×` 融合加速）** 与 Per-Channel INT8；
- **StaticCache + `torch.compile`（CUDA Graph）** 砸碎调度墙，叠加 **Chunked Prefill** 与预分配原地写入 **`StaticInt8KVCache`** 化解 16K 长上下文 OOM；
- **Adaptive Speculative Decoding（自适应投机采样）**：支持跨词表 padding 对齐（`0.5B 151,936 → 7B 152,064`）、Greedy 与无损 Rejection Sampling、双端定长编译验证图与精确 KV 回滚。

完整实验数据、四域 PPL/KL 精度评测与工程复盘见 [reports/benchmark_results.md](reports/benchmark_results.md)。

---

## 核心实测汇总（RTX 5060 Laptop 8 GB）

| 模型规模 | 朴素基线（BF16 Eager） | Mini-Infer 最终方案 | 峰值显存 | Decode 吞吐（峰值 / 均值 / 最低） |
|---|---|---|---:|---:|
| **Qwen2.5-0.5B** | 998 MiB · 35.0 tok/s | INT4 TinyGEMM + Static + Compile | **491 MiB** (-51%) | **350.0 tok/s** (**10.0×**) |
| **Qwen2.5-3B (BF16)** | 6,046 MiB · 28.6 tok/s | BF16 + Compile + `0.5B-INT4` 投机 | 6,546 MiB | **130.2 / 102.0 / 70.7 tok/s** |
| **Qwen2.5-3B (INT4)** | 6,046 MiB · 28.6 tok/s | INT4 + Compile + `0.5B-INT4` 投机 | **2,517 MiB** (-58%) | **148.3 / 132.1 / 108.4 tok/s** |
| **Qwen2.5-7B (高精头)** | **14.2 GiB OOM** | 流式加载 + INT4 (BF16 head) + 投机 | **5,927 MiB** | **137.0 / 109.8 / 70.8 tok/s**（均值 PPL 12.60） |
| **Qwen2.5-7B (全 INT4)** | **14.2 GiB OOM** | 流式加载 + 全 INT4 + **Adaptive (1,2,3,5)** | **5,151 MiB** | **148.9 / 116.8 / 77.1 tok/s**（均值 **1.77×** vs Compile） |
| **Qwen2.5-7B (16K)** | **8K / 16K OOM** | Chunked Prefill (`512`) + INT8 KV | **5,380 MiB** | 16K 稳定通过（KV 显存 **-49.2%**，首词一致） |

---

## 项目结构

```text
mini-infer/
├── pyproject.toml                  # 包声明与运行时依赖
├── .gitignore                      # 严格排除 .venv/ 与 models/
├── mini_infer/
│   ├── quant/
│   │   ├── int8.py                 # Per-Channel 对称 INT8 权重量化
│   │   └── int4.py                 # Group-wise 非对称 INT4（PyTorch 位打包 + CUDA TinyGEMM）
│   ├── loader.py                   # 零 OOM 流式 meta-device 分片量化加载器
│   ├── engine.py                   # 统一引擎（Dynamic/Static/StaticInt8 KV + Chunked Prefill + Compile）
│   ├── kv_cache.py                 # Int8KVCache 与预分配原地写入 StaticInt8KVCache
│   └── speculative/
│       └── decoder.py              # 投机采样（跨词表对齐 + Rejection Sampling + Adaptive gamma + 双端编译）
├── bench/
│   ├── baseline_bench.py           # 显卡真实带宽上限 + TTFT / TPOT / MBU 基线体检
│   ├── quant_bench.py              # BF16 / INT8 / INT4 / Compile 吞吐与严谨双口径 MBU
│   ├── quality_bench.py            # 四域（英/中/代码/数学）PPL + KL 散度 + Top-1/Top-5 评测
│   ├── long_context_bench.py       # 512~16K 长上下文 OOM 临界点对照
│   ├── spec_bench.py               # 多任务 × 多 K 投机采样对照（vs Eager & vs Compile）
│   └── stage4_bench.py             # StaticInt8KVCache 与 Adaptive 投机采样专项基准
├── scripts/
│   ├── demo.py                     # 统一 CLI 推理演示（支持 --adaptive 与 --prefill-chunk-size）
│   ├── run_all_tests.py            # 一键全套自动化验收测试
│   ├── download_models.py          # Qwen2.5 模型自动镜像下载
│   └── inspect_weights.py          # safetensors 权重结构核验
├── tests/                          # 5 套覆盖量化/加载/KV回滚/TV分布检验/7B跨词表回归测试
└── reports/                        # 完整实验报告与 14 份原始 JSON 实测数据
```

---

## 快速开始与复现

### 1. 安装依赖与一键验收测试
```bash
source .venv/bin/activate
pip install -e . --no-build-isolation --no-deps
python scripts/run_all_tests.py           # 全部 5 套测试（含 60,000 次分布 TV 检验与 0.5B->7B P0 回归）
python scripts/run_all_tests.py --fast    # 快速模式（仅需 0.5B）
```

### 2. 一键命令行体验（`scripts/demo.py`）
```bash
# 7B 全 INT4 + 0.5B 自适应投机采样（峰值 5.03 GiB，支持随机采样 T=0.8！）
python scripts/demo.py --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --draft models/Qwen2.5-0.5B-Instruct --draft-quant int4 --adaptive --temperature 0.0

# 7B 随机采样（验证 P0 跨词表修复）
python scripts/demo.py --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --draft models/Qwen2.5-0.5B-Instruct --draft-quant int4 --adaptive --temperature 0.8 --top-p 0.9

# 7B 长提示词 Chunked Prefill + StaticInt8KVCache
python scripts/demo.py --model models/Qwen2.5-7B-Instruct --quant int4 --quant-lm-head int4 \
    --cache-mode static_int8 --prefill-chunk-size 512
```
