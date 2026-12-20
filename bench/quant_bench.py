"""Stage 2 综合评测脚本：对比 BF16 / INT8 / INT4(PyTorch) / INT4(TinyGEMM) / Static+Compile
的加载显存、峰值显存、TTFT、TPOT、有效带宽 (MBU) 与困惑度 (PPL)。

结果同时打印 Markdown 表格并保存 JSON 到 reports/ 目录。
"""
import argparse
import gc
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from mini_infer.engine import InferenceEngine
from mini_infer.loader import load_model, model_tensor_bytes

EVAL_PASSAGE = (
    "Modern large language model inference consists of two distinct phases: prefill and decode. "
    "During the prefill phase, all prompt tokens are processed in parallel through matrix-matrix "
    "multiplications, making the workload primarily compute-bound on modern GPUs. "
    "In contrast, autoregressive decoding generates one token at a time, requiring matrix-vector "
    "multiplications that read the entire set of model weights and the accumulated key-value cache "
    "from high-bandwidth memory for every single output token. On consumer GPUs with limited VRAM "
    "capacity and memory bandwidth, weight-only quantization compresses weights from 16-bit floating "
    "point down to 4-bit integers grouped into blocks of 128 elements, simultaneously reducing memory "
    "footprint by nearly 4x and lifting the memory-bandwidth ceiling for single-stream generation. "
    "When paired with fused on-chip dequantization kernels and CUDA Graphs via torch.compile, both "
    "kernel launch overhead and memory transfer bottlenecks can be dramatically reduced."
)


@dataclass
class BenchRow:
    config_name: str
    quant: str
    backend: str
    cache_mode: str
    compiled: bool
    load_s: float
    weight_mib: float
    peak_vram_mib: float
    ttft_ms: float
    tpot_ms: float
    decode_tps: float
    eff_bw_gbps: float
    mbu_pct: float
    ppl: float


@torch.inference_mode()
def measure_gpu_bw_gbps(size_mb: int = 256, iters: int = 80) -> float:
    numel = (size_mb * 1024 * 1024) // 4
    src = torch.empty(numel, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        dst.copy_(src)
    e.record()
    torch.cuda.synchronize()
    elapsed_s = s.elapsed_time(e) * 1e-3
    bw = (2 * src.numel() * src.element_size() * iters) / elapsed_s / 1e9
    del src, dst
    torch.cuda.empty_cache()
    return bw


@torch.inference_mode()
def compute_perplexity(model, tokenizer, text: str = EVAL_PASSAGE) -> float:
    """在固定技术段落上计算 teacher-forcing 困惑度（越低越好，用于衡量量化精度损失）。"""
    ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
    logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
    targets = ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    return math.exp(loss.item())


def build_prompt_ids(tokenizer, prompt_len: int) -> torch.Tensor:
    ids = tokenizer.encode(EVAL_PASSAGE, add_special_tokens=False)
    while len(ids) < prompt_len:
        ids = ids + ids
    return torch.tensor([ids[:prompt_len]], dtype=torch.long, device="cuda")


def bench_one_config(
    model_path: str,
    config_name: str,
    quant: str,
    int4_backend: str,
    quant_lm_head: str | None,
    cache_mode: str,
    compile_decode: bool,
    prompt_len: int,
    gen_len: int,
    runs: int,
    gpu_bw_gbps: float,
) -> BenchRow:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if gen_len < 2:
        raise ValueError(f"Decode benchmark requires gen_len >= 2, got {gen_len}")
    model, tokenizer, load_stats = load_model(
        model_path,
        quant=quant,
        group_size=128,
        int4_backend=int4_backend,
        quant_lm_head=quant_lm_head,
        device="cuda",
    )
    weight_bytes = model_tensor_bytes(model)
    ppl = compute_perplexity(model, tokenizer)
    prompt_ids = build_prompt_ids(tokenizer, prompt_len)

    eng = InferenceEngine(
        model,
        cache_mode=cache_mode,
        max_cache_len=prompt_len + gen_len + 32,
        compile_decode=compile_decode,
    )
    eng.warmup(prompt_len=prompt_len, decode_steps=4)
    # 若开编译再跑一轮短生成确保 graph 捕获稳定
    if compile_decode:
        eng.generate(prompt_ids, max_new_tokens=16)

    ttfts, tpots, peaks, kvs = [], [], [], []
    for _ in range(runs):
        res = eng.generate(prompt_ids, max_new_tokens=gen_len)
        ttfts.append(res.ttft_ms)
        tpots.append(res.tpot_ms)
        peaks.append(res.peak_vram_mib)
        kvs.append(res.kv_mib)

    med_ttft = statistics.median(ttfts)
    med_tpot = statistics.median(tpots)
    med_peak = statistics.median(peaks)
    med_kv_bytes = statistics.median(kvs) * (1024 ** 2)
    decode_tps = 1000.0 / med_tpot

    # 有效显存带宽：每步读取的活跃权重 + 平均 KV Cache
    # 注意：当 tie_word_embeddings=False（如 Qwen2.5-7B）时，embed_tokens 每步只查 1 行，
    # 不读取整张词表矩阵，必须从活跃读取字节数中扣除，避免高估 MBU！
    active_weight_bytes = weight_bytes
    if not getattr(model.config, "tie_word_embeddings", False):
        emb = model.model.embed_tokens.weight
        active_weight_bytes -= emb.numel() * emb.element_size()
    total_kv_len = prompt_len + gen_len - 1
    avg_kv_len = prompt_len + (gen_len - 1) / 2.0
    avg_kv_bytes = med_kv_bytes * (avg_kv_len / max(total_kv_len, 1))
    eff_bw = (active_weight_bytes + avg_kv_bytes) / (med_tpot * 1e-3) / 1e9
    mbu = (eff_bw / gpu_bw_gbps) * 100.0

    del eng, model
    gc.collect()
    torch.cuda.empty_cache()

    return BenchRow(
        config_name=config_name,
        quant=quant,
        backend=int4_backend if quant == "int4" else quant,
        cache_mode=cache_mode,
        compiled=compile_decode,
        load_s=round(load_stats.load_time_s, 2),
        weight_mib=round(load_stats.weight_mib, 1),
        peak_vram_mib=round(med_peak, 1),
        ttft_ms=round(med_ttft, 2),
        tpot_ms=round(med_tpot, 2),
        decode_tps=round(decode_tps, 1),
        eff_bw_gbps=round(eff_bw, 1),
        mbu_pct=round(mbu, 1),
        ppl=round(ppl, 3),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--skip-bf16", action="store_true", help="7B 等在 8GB 下 BF16 会 OOM 时跳过 BF16/INT8")
    parser.add_argument("--quant-lm-head", type=str, default=None, choices=[None, "int8", "int4"])
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()
    if args.gen_len < 2:
        parser.error("--gen-len must be >= 2 for decode throughput benchmarking")

    gpu_bw = measure_gpu_bw_gbps()
    model_name = Path(args.model).name
    print(f"=== Quantization & Engine Benchmark: {model_name} (GPU Peak BW = {gpu_bw:.1f} GB/s) ===")

    configs = []
    if not args.skip_bf16:
        configs.extend([
            ("BF16 + Dynamic", "bf16", "tinygemm", None, "dynamic", False),
            ("BF16 + Static + Compile", "bf16", "tinygemm", None, "static", True),
            ("INT8 + Dynamic", "int8", "tinygemm", None, "dynamic", False),
            ("INT4(PyTorch) + Dynamic", "int4", "pytorch", args.quant_lm_head, "dynamic", False),
        ])
    configs.extend([
        ("INT4(TinyGEMM) + Dynamic", "int4", "tinygemm", args.quant_lm_head, "dynamic", False),
        ("INT4(TinyGEMM) + Static", "int4", "tinygemm", args.quant_lm_head, "static", False),
        ("INT4(TinyGEMM) + Static + Compile", "int4", "tinygemm", args.quant_lm_head, "static", True),
    ])

    rows: list[BenchRow] = []
    for name, quant, backend, qlmh, cmode, comp in configs:
        print(f"Running [{name}] ...", flush=True)
        try:
            row = bench_one_config(
                args.model, name, quant, backend, qlmh, cmode, comp,
                args.prompt_len, args.gen_len, args.runs, gpu_bw
            )
            rows.append(row)
            print(
                f"  -> Weight={row.weight_mib:6.1f} MiB | Peak={row.peak_vram_mib:6.1f} MiB | "
                f"TTFT={row.ttft_ms:6.2f} ms | TPOT={row.tpot_ms:5.2f} ms ({row.decode_tps:5.1f} tok/s) | "
                f"BW={row.eff_bw_gbps:5.1f} GB/s (MBU={row.mbu_pct:4.1f}%) | PPL={row.ppl:.3f}",
                flush=True,
            )
        except Exception as e:
            print(f"  -> FAILED: {e!r}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    print("\n| 配置 | 权重显存 (MiB) | 峰值显存 (MiB) | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | 有效带宽 (GB/s) | MBU (%) | PPL |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r.config_name} | {r.weight_mib:.1f} | {r.peak_vram_mib:.1f} | "
            f"{r.ttft_ms:.2f} | {r.tpot_ms:.2f} | **{r.decode_tps:.1f}** | "
            f"{r.eff_bw_gbps:.1f} | {r.mbu_pct:.1f}% | {r.ppl:.3f} |"
        )

    out_path = Path(args.out_json) if args.out_json else (PROJECT_ROOT / "reports" / f"quant_bench_{model_name}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"model": model_name, "gpu_bw_gbps": round(gpu_bw, 1), "rows": [asdict(r) for r in rows]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
